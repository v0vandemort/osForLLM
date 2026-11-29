#!/usr/bin/env python3
"""Kernel patch verification (run inside the asmllm-dev container, see tests/run_kernel_parity.sh).

/orig = upstream llm.asm at the pinned commit, /new = patched copy, /work = this repo.
Checks:
  1. new exporter (reads HF shards directly) == upstream exporter (merged file), byte for byte, tied model
  2. Phase 1 Linux engine (FAST_Q8=0, exact fp32 activations) vs numpy reference: tied and untied.
     FAST_Q8=1 quantizes activations to int8, so on random tiny weights its greedy path may legitimately
     differ from the fp32 reference; for it we check untied-with-lm_head==embeddings == tied instead.
  3. upstream and patched Phase 1 produce the same tokens on the tied model
  4. bare-metal OS tokens == Phase 1 tokens for: -initrd (legacy), pc-dimm above 4 GiB (scan),
     pc-dimm + model_addr=, 6 GiB guest (arena above 4 GiB), untied model
"""
import os
import re
import shutil
import subprocess
import sys

TOK = "/tok/tokenizer.json"
PROMPT = "Hello there, how are you?"
NTOK = 8
FAILS = []


def run(cmd, **kw):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    return subprocess.run(cmd, check=True, **kw)


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {info}"), flush=True)
    if not ok:
        FAILS.append(name)


def gen_tokens(text):
    m = re.findall(r"GEN_TOKENS:([0-9,]*)", text)
    return m[-1] if m else None


def build(root, fast=1):
    run(["make", "-s", "-C", root, "os", "inference", f"FAST_Q8={fast}"], stdout=subprocess.DEVNULL)


def phase1(root, model):
    p = subprocess.run([f"{root}/build/asm-llm", "-m", model, "-p", PROMPT, "-n", str(NTOK), "-t", "2",
                        "--print-tokens"], capture_output=True, text=True, check=True)
    return gen_tokens(p.stderr + p.stdout)


def padded(model):
    out = model + ".pad2m"
    shutil.copyfile(model, out)
    size = os.path.getsize(out)
    with open(out, "ab") as f:
        f.write(b"\0" * (-size % (2 << 20)))
    return out, os.path.getsize(out)


def qemu(root, model, mode, ram="512M", addr=None):
    append = f'prompt="{PROMPT}" max_tokens={NTOK} print_tokens=1 shutdown=1 ctx=256'
    cmd = ["qemu-system-x86_64", "-machine", "pc", "-accel", "tcg,thread=multi", "-cpu", "max", "-smp", "2",
           "-kernel", f"{root}/build/asm-llm-os.elf", "-display", "none", "-serial", "stdio",
           "-monitor", "none", "-no-reboot"]
    if mode == "initrd":
        cmd += ["-m", ram, "-initrd", model]
    else:
        pad, size = padded(model)
        gib = 1 << 30
        ram_bytes = int(ram[:-1]) * (gib if ram.endswith("G") else 1 << 20)
        maxmem = ram_bytes + size + gib
        cmd += ["-m", f"{ram},slots=1,maxmem={maxmem // (1 << 20)}M",
                "-object", f"memory-backend-file,id=mdl,mem-path={pad},size={size // (1 << 20)}M,share=off,readonly=on",
                "-device", "pc-dimm,id=dimm0,memdev=mdl" + (f",addr={addr:#x}" if addr else "")]
        if addr:
            append += f" model_addr={addr:#x}"
        if ram_bytes > 3 * gib:   # host has no room: lazy, unreserved guest RAM
            cmd += ["-object", f"memory-backend-ram,id=ram0,size={ram},reserve=off", "-machine", "memory-backend=ram0"]
    cmd += ["-append", append]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    out = p.stdout + p.stderr
    banner = [l for l in out.splitlines() if "Model :" in l or "RAM   :" in l or "FATAL" in l or "qemu" in l.lower()]
    for l in banner:
        print("   |", l.strip())
    return gen_tokens(out), out


def main():
    # --- models
    for kind in ("tied", "untied", "untied-copy"):
        run([sys.executable, "/work/tests/make_tiny_qwen3.py", f"/m/{kind}", TOK, f"--{kind}"], stdout=subprocess.DEVNULL)

    # 1. exporter regression on the tied model
    os.makedirs("/m/tied-merged", exist_ok=True)
    for f in ("config.json", "tokenizer.json"):
        shutil.copyfile(f"/m/tied/{f}", f"/m/tied-merged/{f}")
    run([sys.executable, "/orig/scripts/merge_safetensors.py", "/m/tied-merged/model.safetensors",
         "/m/tied/model-00001-of-00002.safetensors", "/m/tied/model-00002-of-00002.safetensors"], stdout=subprocess.DEVNULL)
    run([sys.executable, "/orig/scripts/export_weights.py", "--model-dir", "/m/tied-merged", "--out", "/m/tied-orig.asmbin"],
        stdout=subprocess.DEVNULL)
    run([sys.executable, "/new/scripts/export_weights.py", "--model-dir", "/m/tied", "--out", "/m/tied.asmbin"],
        stdout=subprocess.DEVNULL)
    for kind in ("untied", "untied-copy"):
        run([sys.executable, "/new/scripts/export_weights.py", "--model-dir", f"/m/{kind}", "--out", f"/m/{kind}.asmbin"],
            stdout=subprocess.DEVNULL)
    same = open("/m/tied-orig.asmbin", "rb").read() == open("/m/tied.asmbin", "rb").read()
    check("exporter: shards (new) == merged file (upstream), byte-identical", same)
    import struct
    flags, off_lm = struct.unpack_from("<I", open("/m/untied.asmbin", "rb").read(128), 60)[0], \
        struct.unpack_from("<Q", open("/m/untied.asmbin", "rb").read(128), 112)[0]
    check("exporter: untied -> TIED flag clear, off_lm_head set", not (flags & 1) and off_lm > 0, (flags, off_lm))

    # build both trees
    build("/orig")
    build("/new")
    shutil.copytree("/new", "/new0")
    run(["make", "-s", "-C", "/new0", "clean"], stdout=subprocess.DEVNULL)
    build("/new0", fast=0)

    # 2./3. Phase 1
    ref = {}
    for kind in ("tied", "untied"):
        p = subprocess.run([sys.executable, "/new/scripts/verify_ref.py", "--model", f"/m/{kind}.asmbin", "--prompt", PROMPT,
                            "--max-tokens", str(NTOK), "--compare-asm", "/new0/build/asm-llm", "--threads", "2"],
                           capture_output=True, text=True, cwd="/new0")
        out = p.stdout + p.stderr
        cos = re.search(r"cosine_similarity: ([\d.]+)", out)
        gm = re.search(r"greedy_match\s*: (\w+) \((\d+)/(\d+)", out)
        print("\n".join(l for l in out.splitlines() if "cosine" in l or "greedy_match" in l or "Error" in l))
        check(f"phase1 FAST_Q8=0 vs numpy ref ({kind}): logits cosine > 0.999999", cos and float(cos.group(1)) > 0.999999, out[-800:])
        check(f"phase1 FAST_Q8=0 vs numpy ref ({kind}): greedy tokens equal", gm and gm.group(1) == "True", out[-400:])
    for kind in ("tied", "untied", "untied-copy"):
        ref[kind] = phase1("/new", f"/m/{kind}.asmbin")
        print(f"   phase1 {kind}: {ref[kind]}")
    check("phase1 FAST_Q8=1: untied path with lm_head==embeddings == tied", ref["untied-copy"] == ref["tied"],
          (ref["untied-copy"], ref["tied"]))
    orig_tied = phase1("/orig", "/m/tied.asmbin")
    check("phase1 upstream == patched (tied)", orig_tied == ref["tied"], (orig_tied, ref["tied"]))
    try:
        orig_untied = phase1("/orig", "/m/untied.asmbin")
    except subprocess.CalledProcessError:
        orig_untied = "error"
    check("upstream engine got untied wrong (shows the lm_head path matters)", orig_untied != ref["untied"],
          (orig_untied, ref["untied"]))

    # 4. bare-metal OS
    cases = [
        ("os tied, -initrd (legacy path)", "/new", "/m/tied.asmbin", "initrd", "512M", None),
        ("os tied, pc-dimm above 4 GiB (scan)", "/new", "/m/tied.asmbin", "dimm", "512M", None),
        ("os untied, pc-dimm + model_addr=", "/new", "/m/untied.asmbin", "dimm", "512M", 0x100000000),
        ("os untied-copy, pc-dimm (scan)", "/new", "/m/untied-copy.asmbin", "dimm", "512M", None),
        ("os untied, 6 GiB guest: arena and model above 4 GiB", "/new", "/m/untied.asmbin", "dimm", "6G", None),
        ("upstream os, -initrd (baseline)", "/orig", "/m/tied.asmbin", "initrd", "512M", None),
    ]
    for name, root, model, mode, ram, addr in cases:
        toks, out = qemu(root, model, mode, ram, addr)
        kind = os.path.basename(model)[:-len(".asmbin")]
        check(name + " == phase1 tokens", toks == ref[kind], (toks, ref[kind], out[-600:]))
    toks, out = qemu("/orig", "/m/tied.asmbin", "dimm", "512M")
    check("upstream os cannot use pc-dimm (needs the patch)", toks is None, out[-300:])

    print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
