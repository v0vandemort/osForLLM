#!/usr/bin/env python3
"""Emulates the llm.asm bare-metal serial console closely enough to test bridge.py."""
import os
import sys
import time

out = sys.stdout.buffer
ctx = 0
MAXC = int(os.environ.get("FAKE_CTX", "60"))


def w(b, slow=False):
    if slow:
        for i in range(0, len(b), 3):
            out.write(b[i:i + 3])
            out.flush()
            time.sleep(0.002)
    else:
        out.write(b)
        out.flush()


w(b"[asm-llm-os] boot banner\r\n  Model : Qwen3-0.6B Q8_0\n")
w(b"Interactive Bare-Metal Chat (/clear, ...)\n")
while True:
    w(b"\nasm-llm> ")
    line = b""
    while True:
        c = sys.stdin.buffer.read(1)
        if not c:
            sys.exit(0)
        if c in b"\r\n":
            break
        line += c
        w(c)                              # echo
    w(b"\n")
    s = line.strip()
    if not s:
        continue
    if s == b"/clear":
        ctx = 0
        w(b"[chat] history cleared (ctx=0/2048)\n")
        continue
    if s == b"/crash":
        sys.exit(1)
    n = len(s.split())
    if ctx + n + 10 > MAXC:
        w(b"[chat] context full, resetting KV-cache\n")
        ctx = 0
    ctx += n + 10
    text = "Ответ на «".encode() + s + "» ✓ ctx=".encode() + str(ctx).encode()
    w(text + b"\n", slow=True)
    w(b"[asm-llm-os] prefill: %d tok in 1.00 ms (999.00 tok/s)\n" % n)
    w(b"[asm-llm-os] decode : 7 tok in 2.00 ms (55.43 tok/s, cores=2) ctx=%d/2048)\n" % ctx)
