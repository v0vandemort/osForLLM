#!/usr/bin/env python3
"""Resolve a model for the llm.asm bare-metal OS into a ready .asmbin.

Sources (pick one):
  --local PATH         an existing .asmbin file, or a Hugging Face model folder
                       (config.json + tokenizer.json + *.safetensors) that gets exported
  --hf REPO            download from Hugging Face (or a mirror via --endpoint / HF_ENDPOINT)
                       and export. Qwen/Qwen3-0.6B and Qwen/Qwen3-1.7B use pinned revisions with
                       built-in SHA-256; other repos are verified against the LFS SHA-256 the Hub reports.

Writes {"model": "/abs/path.asmbin", "label": "..."} to --result.
Dense Qwen3 (tied or untied embeddings, e.g. 0.6B .. 32B) with a Q8_0 .asmbin up to 64 GiB.
The result is padded to a 2 MiB multiple: QEMU maps it zero-copy as a pc-dimm above guest RAM.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

MAX_ASMBIN = 64 << 30           # kernel identity map is 128 GiB: guest RAM + model must fit
DIMM_ALIGN = 2 << 20            # QEMU memory-backend-file / pc-dimm size granularity

PRESETS = {  # from llm.asm scripts/ci_fetch_model.sh
    "qwen/qwen3-0.6b": {
        "repo": "Qwen/Qwen3-0.6B", "rev": "c1899de289a04d12100db370d81485cdf75e47ca",
        "sha": {"config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
                "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
                "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}},
    "qwen/qwen3-1.7b": {
        "repo": "Qwen/Qwen3-1.7B", "rev": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "sha": {"config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
                "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
                "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
                "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"}},
}


class Fail(Exception):
    pass


def say(*a):
    print("[model]", *a, flush=True)


def slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_").lower()


# --------------------------------------------------------------------------- checks
def check_asmbin(path):
    with open(path, "rb") as f:
        h = f.read(128)
    if len(h) < 128 or h[:4] != b"ASML":
        raise Fail(f"{path}: это не .asmbin (нет сигнатуры ASML)")
    version, dim, _hid, n_layers = struct.unpack_from("<IIII", h, 4)
    flags = struct.unpack_from("<I", h, 60)[0]
    hdr_size, off_lm = struct.unpack_from("<QQ", h, 104)
    size = os.path.getsize(path)
    if hdr_size > size:
        raise Fail(f"{path}: файл обрезан ({size} из {hdr_size} байт)")
    if not flags & 1 and not off_lm:
        raise Fail(f"{path}: модель с раздельными эмбеддингами, но без lm_head: экспортируй её заново")
    if hdr_size > MAX_ASMBIN:
        raise Fail(f"{path}: {hdr_size >> 20} МиБ, больше предела {MAX_ASMBIN >> 30} ГиБ")
    tied = "tied" if flags & 1 else "untied"
    return f"v{version}, dim={dim}, layers={n_layers}, {tied}, {hdr_size >> 20} MiB"


def pad_to_dimm(path):
    """Append zeros up to a 2 MiB multiple (the kernel reads the real size from the header)."""
    size = os.path.getsize(path)
    if size % DIMM_ALIGN:
        with open(path, "ab") as f:
            f.write(b"\0" * (DIMM_ALIGN - size % DIMM_ALIGN))


def check_config(cfg, where):
    arch = cfg.get("architectures") or []
    if cfg.get("model_type") != "qwen3" or (arch and "Qwen3ForCausalLM" not in arch):
        raise Fail(f"{where}: model_type={cfg.get('model_type')!r}, architectures={arch}. "
                   "llm.asm поддерживает только обычный Qwen3 (Qwen3ForCausalLM)")
    if cfg.get("quantization_config"):
        q = cfg["quantization_config"].get("quant_method", "?")
        raise Fail(f"{where}: веса уже квантованы ({q}). Нужен оригинальный репозиторий в BF16/FP16")
    d, ff, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    hd = cfg.get("head_dim") or d // cfg["num_attention_heads"]
    q, kv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    emb = cfg["vocab_size"] * d * (1 if cfg.get("tie_word_embeddings", True) else 2)
    params = emb + L * (d * (q + 2 * kv) + q * d + 3 * d * ff)
    est = int(params * 1.0625)               # Q8_0 with fp16 block scales
    if est > MAX_ASMBIN:
        raise Fail(f"{where}: ~{params / 1e9:.1f}B параметров -> ~{est >> 30} ГиБ .asmbin; "
                   f"предел {MAX_ASMBIN >> 30} ГиБ (самая большая подходящая: Qwen3-32B, ~35 ГиБ)")
    return params


def check_dir(d):
    need = ["config.json", "tokenizer.json"]
    miss = [f for f in need if not os.path.isfile(os.path.join(d, f))]
    shards = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    if miss or not shards:
        ggufs = [f for f in os.listdir(d) if f.lower().endswith(".gguf")]
        hint = (" GGUF не поддерживается: нужен оригинальный репозиторий с safetensors."
                if ggufs else "")
        raise Fail(f"{d}: нужны config.json, tokenizer.json и *.safetensors; нет "
                   f"{miss + ([] if shards else ['*.safetensors'])}.{hint}")
    with open(os.path.join(d, "config.json")) as f:
        params = check_config(json.load(f), d)
    if "model.safetensors" in shards:
        shards = ["model.safetensors"]
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(idx) and shards != ["model.safetensors"]:
        with open(idx) as f:
            want = sorted(set(json.load(f)["weight_map"].values()))
        miss = [w for w in want if w not in shards]
        if miss:
            raise Fail(f"{d}: не хватает шардов {miss[:3]}{'...' if len(miss) > 3 else ''}")
        shards = want
    return shards, params


def free_mib(path):
    return shutil.disk_usage(path).free >> 20


# --------------------------------------------------------------------------- export
def export(llm_dir, src_dir, out):
    """Q8_0 export with the (patched) llm.asm exporter, which reads HF shards directly."""
    exporter = os.path.join(llm_dir, "scripts", "export_weights.py")
    tmp = out + ".tmp"
    say(f"конвертирую в {out} (Q8_0, fp16): от минут для 0.6B до часа для 32B")
    try:
        subprocess.run([sys.executable, exporter, "--model-dir", src_dir, "--out", tmp,
                        "--scale-dtype", "fp16"], check=True, cwd=llm_dir)
        pad_to_dimm(tmp)
        os.replace(tmp, out)
    except subprocess.CalledProcessError as e:
        raise Fail(f"конвертация не удалась (код {e.returncode}), подробности выше") from e
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    say("ready:", check_asmbin(out))


def need_disk(models_dir, mib, what):
    free = free_mib(models_dir)
    if free < mib + 1024:
        raise Fail(f"мало места на диске WSL для {what}: нужно ~{mib >> 10} ГиБ, свободно {free >> 10} ГиБ")


def from_local(path, llm_dir, models_dir):
    path = os.path.abspath(path)
    if os.path.isfile(path):
        if path.lower().endswith(".gguf"):
            raise Fail("GGUF llm.asm не читает. Выбери .asmbin или папку с оригинальными "
                       "safetensors (config.json, tokenizer.json, *.safetensors)")
        if path.lower().endswith((".json", ".safetensors")):
            path = os.path.dirname(path)
        else:
            info = check_asmbin(path)
            inside = os.path.abspath(path).startswith(os.path.abspath(models_dir) + os.sep)
            if inside and os.path.getsize(path) % DIMM_ALIGN == 0:
                say("using", path, "-", info)
                return path, os.path.basename(path)
            # copy into WSL's own disk: mmap from /mnt/c is slow, and QEMU needs a 2 MiB multiple
            base = os.path.basename(path)
            out = os.path.join(models_dir, slug(base[:-len(".asmbin")] if base.endswith(".asmbin") else base) + ".asmbin")
            st = os.stat(path)
            if os.path.isfile(out) and os.path.getmtime(out) >= st.st_mtime and \
                    os.path.getsize(out) >= st.st_size and os.path.getsize(out) % DIMM_ALIGN == 0:
                say("already copied:", out)
            else:
                need_disk(models_dir, st.st_size >> 20, "копии модели")
                say(f"копирую {path} -> {out} ({st.st_size >> 20} МиБ)")
                shutil.copyfile(path, out + ".tmp")
                pad_to_dimm(out + ".tmp")
                os.replace(out + ".tmp", out)
            say("using", out, "-", info)
            return out, base
    if not os.path.isdir(path):
        raise Fail(f"не найдено: {path}")
    shards, params = check_dir(path)
    out = os.path.join(models_dir, slug(os.path.basename(path.rstrip("/"))) + "-q8_0.asmbin")
    newest = max(os.path.getmtime(os.path.join(path, f)) for f in shards + ["config.json", "tokenizer.json"])
    if os.path.isfile(out) and os.path.getmtime(out) > newest:
        say("already exported:", out, "-", check_asmbin(out))
    else:
        need_disk(models_dir, int(params * 1.07) >> 20, "результата конвертации")
        export(llm_dir, path, out)
    return out, f"{os.path.basename(path)} (local, {params / 1e9:.2f}B)"


# --------------------------------------------------------------------------- Hugging Face
def http(url, token, extra=None):
    h = {"User-Agent": "asm-llm-magnitude/1"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    h.update(extra or {})
    for attempt in range(4):           # Hugging Face rate limits (429) and hiccups (5xx, network): back off
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 5 * 2 ** attempt
        except urllib.error.URLError:
            if attempt == 3:
                raise
            wait = 5 * 2 ** attempt
        say(f"Hugging Face не ответил, повтор через {min(wait, 60)} с")
        time.sleep(min(wait, 60))


def hf_error(e, repo):
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403, 404):
            return Fail(f"{repo}: репозиторий или ревизия не найдены, либо он закрытый (HTTP {e.code}). "
                        "Проверь имя; для закрытых: прими лицензию на huggingface.co и передай -HfToken")
        return Fail(f"{repo}: HTTP {e.code}")
    return Fail(f"{repo}: ошибка сети: {e}. Если huggingface.co недоступен: -HfEndpoint https://hf-mirror.com")


def download(url, dest, token, sha=None, size=None):
    if os.path.isfile(dest) and (size is None or os.path.getsize(dest) == size) and \
            (sha is None or sha256(dest) == sha):
        say(f"{os.path.basename(dest)}: already downloaded")
        return
    part = dest + ".part"
    for attempt in range(1, 6):
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        try:
            r = http(url, token, {"Range": f"bytes={have}-"} if have else None)
            if have and r.status != 206:
                have = 0
            total = have + int(r.headers.get("Content-Length") or 0)
            with open(part, "ab" if have else "wb") as f:
                done, t0, last = have, time.monotonic(), 0.0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    done += len(b)
                    now = time.monotonic()
                    if now - last > 2 or done == total:
                        last = now
                        speed = (done - have) / max(now - t0, 1e-3) / (1 << 20)
                        pct = f"{100 * done / total:5.1f}%" if total else ""
                        print(f"\r[model] {os.path.basename(dest)}: {pct} {done >> 20}/{total >> 20} MiB "
                              f"{speed:.1f} MiB/s   ", end="", flush=True)
            print(flush=True)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:            # range past the end: file is complete
                break
            if e.code in (401, 403, 404) or attempt == 5:
                raise
        except (urllib.error.URLError, OSError) as e:
            if attempt == 5:
                raise
            say(f"retry {attempt}/5 after error: {e}")
            time.sleep(3 * attempt)
    if sha and sha256(part) != sha:
        os.remove(part)
        raise Fail(f"{os.path.basename(dest)}: SHA-256 не совпал, файл удалён; запусти ещё раз")
    os.replace(part, dest)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def from_hf(repo, rev, endpoint, token, llm_dir, models_dir, keep):
    preset = PRESETS.get(repo.lower()) if rev in ("", "main", None) else None
    base = endpoint.rstrip("/")
    q = urllib.parse.quote
    if preset:
        repo, rev, files, shas, sizes = preset["repo"], preset["rev"], list(preset["sha"]), preset["sha"], {}
        say(f"{repo} @ {rev[:10]} (pinned, SHA-256 verified)")
    else:
        rev = rev or "main"
        try:
            meta = json.load(http(f"{base}/api/models/{repo}/revision/{q(rev, safe='')}?blobs=true", token))
        except Exception as e:
            raise hf_error(e, repo) from e
        rev = meta.get("sha") or rev
        sib = {s["rfilename"]: s for s in meta.get("siblings", [])}
        names = [n for n in sib if "/" not in n]
        st = sorted(n for n in names if n.endswith(".safetensors"))
        if "model.safetensors" in st:
            st = ["model.safetensors"]
        if not st:
            gg = [n for n in sib if n.lower().endswith(".gguf")]
            raise Fail(f"{repo}: нет весов .safetensors" +
                       (" (только GGUF, который llm.asm не читает; возьми оригинальный репозиторий Qwen3)" if gg else ""))
        for need in ("config.json", "tokenizer.json"):
            if need not in names:
                raise Fail(f"{repo}: нет файла {need}")
        files = ["config.json", "tokenizer.json"] + st
        shas = {n: (sib[n].get("lfs") or {}).get("sha256") for n in st}
        sizes = {n: sib[n].get("size") or (sib[n].get("lfs") or {}).get("size") for n in st}
        say(f"{repo} @ {rev[:10]}: {len(st)} weight file(s), "
            f"{sum(v or 0 for v in sizes.values()) >> 20} MiB")

    out = os.path.join(models_dir, slug(repo.replace("/", "__")) + f"-{rev[:10]}-q8_0.asmbin")
    label = f"{repo} @ {rev[:10]}"
    if os.path.isfile(out):
        say("already exported:", out, "-", check_asmbin(out))
        return out, label

    dl = os.path.join(models_dir, "hf", slug(repo.replace("/", "__")) + "-" + rev[:10])
    os.makedirs(dl, exist_ok=True)
    url = lambda f: f"{base}/{repo}/resolve/{rev}/{q(f)}"
    try:
        download(url("config.json"), os.path.join(dl, "config.json"), token, shas.get("config.json"))
        with open(os.path.join(dl, "config.json")) as f:
            params = check_config(json.load(f), repo)       # reject big/foreign models before weights
        want = sum(v or 0 for v in sizes.values()) or params * 2
        need_disk(models_dir, int(want + params * 1.07) >> 20, "загрузки и конвертации")
        for f in files[1:]:
            download(url(f), os.path.join(dl, f), token, shas.get(f), sizes.get(f))
    except Fail:
        raise
    except Exception as e:
        raise hf_error(e, repo) from e
    check_dir(dl)
    export(llm_dir, dl, out)
    if not keep:
        shutil.rmtree(dl, ignore_errors=True)
    return out, label


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--local")
    src.add_argument("--hf")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT") or "https://huggingface.co")
    ap.add_argument("--llm-dir", default=os.path.join(here, "..", "llm.asm"))
    ap.add_argument("--models-dir", default=os.path.join(here, "..", "models"))
    ap.add_argument("--keep-download", action="store_true")
    ap.add_argument("--result")
    a = ap.parse_args()
    os.makedirs(a.models_dir, exist_ok=True)
    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    try:
        if a.local:
            path, label = from_local(a.local, a.llm_dir, a.models_dir)
        else:
            path, label = from_hf(a.hf.strip().strip("/"), a.revision, a.endpoint, token,
                                  a.llm_dir, a.models_dir, a.keep_download)
    except Fail as e:
        print(f"[model] ОШИБКА: {e}", file=sys.stderr, flush=True)
        return 2
    if a.result:
        with open(a.result, "w") as f:
            json.dump({"model": os.path.abspath(path), "label": label}, f, ensure_ascii=False)
    say("model:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
