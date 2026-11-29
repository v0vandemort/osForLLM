#!/usr/bin/env python3
"""Tests: bridge.py against tests/fake_os.py over real HTTP, plus unit checks. Run: python3 tests/test_all.py"""
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
import bridge          # noqa: E402
import prepare_model   # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {info}"))
    if not cond:
        FAILS.append(name)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port, body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    raw = r.read().decode()
    if not stream:
        return r.status, json.loads(raw)
    events = [json.loads(l[6:]) for l in raw.split("\n\n") if l.startswith("data: ") and l != "data: [DONE]"]
    return r.status, (events, raw.rstrip().endswith("data: [DONE]"))


def stream_text(events):
    return "".join(c["choices"][0]["delta"].get("content", "") for c in events if c.get("choices"))


def test_bridge():
    port = free_port()
    env = dict(os.environ, FAKE_CTX="60")
    p = subprocess.Popen([sys.executable, os.path.join(SRC, "bridge.py"), "--fake", os.path.join(HERE, "fake_os.py"),
                          "--host", "127.0.0.1", "--port", str(port), "--label", "Qwen/Qwen3-0.6B test"],
                         stderr=subprocess.PIPE, env=env, text=True)
    try:
        for _ in range(100):
            try:
                h = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1))
                if h["state"] == "ready":
                    break
            except OSError:
                pass
            time.sleep(0.1)
        check("boot -> ready", h["state"] == "ready", h)

        m = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models"))
        check("/v1/models", m["data"][0]["id"] == "qwen3-asm", m)
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        check("chat page served from chat.html", "asm-llm" in page and 'aria-label="Сообщение"' in page, page[:200])
        check("/health has label", h.get("label") == "Qwen/Qwen3-0.6B test", h)

        code, r = post(port, {"model": "qwen3-asm", "messages": [
            {"role": "system", "content": "be brief"}, {"role": "user", "content": "привет мир"}]})
        txt = r["choices"][0]["message"]["content"]
        check("non-stream answer", code == 200 and txt.startswith("Ответ на «привет мир» ✓"), r)
        check("usage parsed", r["usage"]["completion_tokens"] == 7 and r["usage"]["decode_tok_s"] == 55.43, r["usage"])

        # continuation: same history -> no /clear, kernel ctx grows (12 -> 24)
        hist = [{"role": "user", "content": "привет мир"}, {"role": "assistant", "content": txt},
                {"role": "user", "content": "дальше"}]
        code, (ev, done) = post(port, {"stream": True, "stream_options": {"include_usage": True},
                                       "messages": hist}, stream=True)
        t2 = stream_text(ev)
        check("stream answer", code == 200 and t2.startswith("Ответ на «дальше» ✓"), t2)
        check("stream continues KV-cache (ctx=23)", t2.endswith("ctx=23"), t2)
        check("stream role chunk first", ev[0]["choices"][0]["delta"].get("role") == "assistant", ev[0])
        check("stream finish_reason stop", any(c.get("choices") and c["choices"][0]["finish_reason"] == "stop" for c in ev))
        check("stream usage chunk", ev[-1].get("usage", {}).get("completion_tokens") == 7, ev[-1])
        check("stream [DONE]", done)
        check("stream is incremental", len(ev) > 5, len(ev))

        # new conversation -> /clear, ctx restarts
        _, r = post(port, {"messages": [{"role": "user", "content": "новый"}]})
        check("divergent history -> /clear", r["choices"][0]["message"]["content"].endswith("ctx=11"), r)

        # control chars / slash command / truncation
        _, r = post(port, {"messages": [{"role": "user", "content": "/halt\nnow\x04"}]})
        c = r["choices"][0]["message"]["content"]
        check("slash command escaped, newlines flattened", "／halt now" in c, c)
        long = "я" * 900                           # 1800 bytes
        _, r = post(port, {"messages": [{"role": "user", "content": long}]})
        c = r["choices"][0]["message"]["content"]
        check("long prompt truncated to <=1000 bytes", c.count("я") == 500, c.count("я"))

        # context full in the kernel -> history unknown -> next turn starts with /clear
        hist = [{"role": "user", "content": "a " * 30}]
        _, r = post(port, {"messages": hist})
        hist += [{"role": "assistant", "content": r["choices"][0]["message"]["content"]},
                 {"role": "user", "content": "b " * 30}]
        _, r = post(port, {"messages": hist})
        check("context-full line not leaked into text", "[chat]" not in r["choices"][0]["message"]["content"], r)
        _, r = post(port, {"messages": [{"role": "user", "content": "x"}]})
        check("after ctx reset -> resync with /clear", r["choices"][0]["message"]["content"].endswith("ctx=11"), r)

        code, body = post(port, {"messages": [{"role": "assistant", "content": "x"}]})
        check("400 when last message is not user", code == 400, (code, body))
        code, body = post(port, {"nomessages": 1})
        check("400 on bad body", code == 400, (code, body))

        # content as list of parts (OpenAI multi-part)
        _, r = post(port, {"messages": [{"role": "user", "content": [{"type": "text", "text": "части"}]}]})
        check("multi-part content", "«части»" in r["choices"][0]["message"]["content"], r)

        # usage carries context fill; context_dropped only when earlier messages are not in the KV cache
        _, r = post(port, {"messages": [{"role": "user", "content": "раз"}]})
        check("usage has ctx_used/ctx_max", r["usage"].get("ctx_used") == 11 and r["usage"].get("ctx_max") == 2048, r["usage"])
        check("fresh chat: context not dropped", r["x_context_dropped"] is False, r)
        hist = [{"role": "user", "content": "раз"}, {"role": "assistant", "content": r["choices"][0]["message"]["content"]},
                {"role": "user", "content": "два"}]
        _, r = post(port, {"messages": hist})
        check("continued chat: context kept", r["x_context_dropped"] is False, r)
        _, r = post(port, {"messages": [{"role": "user", "content": "старое"}, {"role": "assistant", "content": "x"},
                                        {"role": "user", "content": "новое"}]})
        check("foreign history: context_dropped flagged", r["x_context_dropped"] is True, r)

        # thinking: separate reasoning stream, no tags in content
        _, r = post(port, {"think": True, "messages": [{"role": "user", "content": "подумай"}]})
        m = r["choices"][0]["message"]
        check("think (non-stream): reasoning_content separate",
              m.get("reasoning_content") == "Думаю о «подумай»." and m["content"].startswith("Ответ на «подумай»")
              and "<think>" not in m["content"], m)
        code, (ev, done) = post(port, {"stream": True, "reasoning_effort": "high",
                                       "messages": [{"role": "user", "content": "ещё"}]}, stream=True)
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in ev if c.get("choices"))
        content = stream_text(ev)
        check("think (stream): reasoning deltas + clean content",
              reasoning.strip() == "Думаю о «ещё»." and content.startswith("Ответ на «ещё»") and "think>" not in content,
              (reasoning, content))
        _, r = post(port, {"messages": [{"role": "user", "content": "без раздумий"}]})
        check("think off again: no reasoning", "reasoning_content" not in r["choices"][0]["message"], r)

        # cancel: client drops the connection mid-generation -> OS stopped, next request works
        sk = socket.create_connection(("127.0.0.1", port))
        body = json.dumps({"stream": True, "messages": [{"role": "user", "content": "долго"}]}).encode()
        sk.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                   b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        sk.recv(4096)
        time.sleep(0.6)
        sk.close()
        t0 = time.time()
        while time.time() - t0 < 10:
            h = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5))
            if h["state"] == "stopped":
                break
            time.sleep(0.2)
        check("cancel: OS stopped after client left", h["state"] == "stopped", h)
        _, r = post(port, {"messages": [{"role": "user", "content": "после отмены"}]})
        check("cancel: next request boots the OS again and answers",
              r["choices"][0]["message"]["content"].startswith("Ответ на «после отмены»"), r)
    finally:
        p.terminate()
        try:
            _, err = p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            _, err = p.communicate()
    leftover = subprocess.run(["pgrep", "-f", "fake_os.py"], capture_output=True, text=True).stdout.strip()
    check("bridge stops the OS process", not leftover, leftover)
    check("no tracebacks in bridge log", "Traceback" not in err, err[-1500:])
    check("SIGTERM -> graceful stop (kills the OS)", "[bridge] stopping" in err, err[-300:])


def write_asmbin(path, layers=28, kv=8, hd=128, seq=4096, size=643_469_504, tied=True, off_lm=0, pad=True):
    h = bytearray(128)
    h[:4] = b"ASML"
    struct.pack_into("<IIIIIIII", h, 4, 2, 1024, 3072, layers, 16, kv, hd, 151936)
    struct.pack_into("<I", h, 36, seq)
    struct.pack_into("<I", h, 60, 7 if tied else 6)
    struct.pack_into("<QQ", h, 104, size, off_lm)
    if pad:
        size += -size % (2 << 20)
    with open(path, "wb") as f:
        f.write(h)
        f.truncate(size)


def test_units():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.asmbin")
        write_asmbin(p)
        hdr = bridge.read_header(p)
        check("read_header", hdr["n_layers"] == 28 and hdr["n_kv_heads"] == 8 and hdr["max_seq_len"] == 4096, hdr)
        ctx, ram, dimm, warn = bridge.plan_vm(hdr, 2048, avail=8000)
        check("plan_vm 0.6B: ctx 2048, RAM = KV only (~700 MiB), model as 2 MiB-aligned dimm",
              ctx == 2048 and 650 <= ram <= 760 and dimm % 2 == 0 and dimm >= 614 and not warn, (ctx, ram, dimm, warn))
        ctx, ram, dimm, warn = bridge.plan_vm(hdr, 2048, avail=900)
        check("plan_vm shrinks ctx on low RAM", ctx < 2048 and ram <= 900 - 256, (ctx, ram))
        check("plan_vm warns when weights do not fit page cache", bool(warn), warn)
        try:
            bridge.plan_vm(hdr, 2048, avail=600)
            check("plan_vm fails when nothing fits", False)
        except RuntimeError:
            check("plan_vm fails when nothing fits", True)
        big = dict(hdr, n_layers=64, file_size=35 << 30)          # ~Qwen3-32B
        ctx, ram, dimm, warn = bridge.plan_vm(big, 2048, avail=48000)
        check("plan_vm 32B: 1 GiB KV, no warning with 48 GiB", ctx == 2048 and 1200 <= ram <= 1400 and not warn,
              (ctx, ram, dimm, warn))
        check("dimm_base: small RAM -> 4 GiB, 8 GiB RAM -> 9 GiB",
              bridge.dimm_base(1024) == 4 << 30 and bridge.dimm_base(8192) == 9 << 30,
              (bridge.dimm_base(1024), bridge.dimm_base(8192)))
        try:
            bridge.plan_vm(dict(hdr, file_size=130 << 30), 2048, avail=0)
            check("plan_vm rejects > 128 GiB map", False)
        except RuntimeError:
            check("plan_vm rejects > 128 GiB map", True)
        check("prepare: asmbin accepted", "layers=28" in prepare_model.check_asmbin(p))
        u = os.path.join(d, "u.asmbin")
        write_asmbin(u, tied=False, off_lm=1 << 20)
        check("prepare: untied asmbin accepted", "untied" in prepare_model.check_asmbin(u))
        for name, kw in (("untied without lm_head", dict(tied=False)), ("truncated", dict(size=1 << 30, pad=False))):
            b = os.path.join(d, "b.asmbin")
            write_asmbin(b, **kw)
            if name == "truncated":
                os.truncate(b, 1 << 20)
            try:
                prepare_model.check_asmbin(b)
                check(f"prepare: {name} rejected", False)
            except prepare_model.Fail:
                check(f"prepare: {name} rejected", True)
        bad = os.path.join(d, "x.asmbin")
        open(bad, "wb").write(b"GGUF" + b"\0" * 200)
        try:
            prepare_model.check_asmbin(bad)
            check("prepare: non-asmbin rejected", False)
        except prepare_model.Fail:
            check("prepare: non-asmbin rejected", True)
        pp = os.path.join(d, "pad.bin")
        open(pp, "wb").write(b"x" * 5_000_000)
        prepare_model.pad_to_dimm(pp)
        check("pad_to_dimm -> 2 MiB multiple", os.path.getsize(pp) == 6 << 20, os.path.getsize(pp))

    q06 = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": 1024,
           "intermediate_size": 3072, "num_hidden_layers": 28, "num_attention_heads": 16,
           "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": True}
    q17 = dict(q06, hidden_size=2048, intermediate_size=6144)
    q4 = dict(q06, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32)
    q32 = dict(q06, hidden_size=5120, intermediate_size=25600, num_hidden_layers=64, num_attention_heads=64,
               tie_word_embeddings=False)
    n06 = prepare_model.check_config(q06, "0.6B")
    check("config 0.6B ~0.6B params", 0.55e9 < n06 < 0.65e9, n06)
    n17 = prepare_model.check_config(q17, "1.7B")
    check("config 1.7B accepted", 1.6e9 < n17 < 2.1e9, n17)
    n4 = prepare_model.check_config(q4, "4B")
    check("config 4B accepted", 3.9e9 < n4 < 4.1e9, n4)
    n32 = prepare_model.check_config(q32, "32B")
    check("config 32B (untied) accepted, ~32.8B", 32.5e9 < n32 < 33.0e9, n32)
    huge = dict(q32, num_hidden_layers=140)
    for name, cfg in (("huge >64 GiB", huge), ("quantized FP8", dict(q06, quantization_config={"quant_method": "fp8"})),
                      ("llama", dict(q06, model_type="llama", architectures=["LlamaForCausalLM"])),
                      ("moe", dict(q06, model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"]))):
        try:
            prepare_model.check_config(cfg, name)
            check(f"config {name} rejected", False)
        except prepare_model.Fail:
            check(f"config {name} rejected", True)

    check("encode_line plain", bridge.encode_line("hi  there") == b"hi there")
    check("encode_line utf8 boundary", bridge.encode_line("ж" * 700).decode("utf-8") == "ж" * 500)
    check("encode_line empty", bridge.encode_line("\n\n") == b".")


if __name__ == "__main__":
    test_units()
    test_bridge()
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
