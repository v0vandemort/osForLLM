#!/usr/bin/env python3
"""Emulates the llm.asm bare-metal serial console closely enough to test bridge.py and the chat UI.
Prompts containing "markdown" get a Markdown answer, "долго"/"slow" a slow 10 s answer;
/think makes answers start with <think>...</think> like Qwen3."""
import os
import sys
import time

out = sys.stdout.buffer
ctx = 0
think = False
MAXC = int(os.environ.get("FAKE_CTX", "60"))
DELAY = float(os.environ.get("FAKE_DELAY", "0.002"))


def w(b, delay=0.0):
    if delay:
        for i in range(0, len(b), 3):
            out.write(b[i:i + 3])
            out.flush()
            time.sleep(delay)
    else:
        out.write(b)
        out.flush()


w(b"[asm-llm-os] boot banner\r\n  asm-llm OS v2.0 | fake\n  Model : Qwen3-0.6B Q8_0\n")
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
    if s in (b"/think", b"/nothink"):
        think = s == b"/think"
        w(b"[mode] think=%d\n" % think)
        continue
    n = len(s.split())
    if ctx + n + 10 > MAXC:
        w(b"[chat] context full, resetting KV-cache\n")
        ctx = 0
    ctx += n + 10
    text = s.decode("utf-8", "replace")
    low = text.lower()
    if "markdown" in low:
        answer = ("Вот **жирный** текст, *курсив* и `код`.\n\n## Заголовок\n\n- пункт один\n- пункт два\n\n"
                  "```python\nprint(\"<script>alert(1)</script>\")\n```\n\nСсылка: [пример](https://example.com)")
    else:
        answer = f"Ответ на «{text}» ✓ ctx={ctx}"
    delay = DELAY
    if "долго" in low or "slow" in low:
        answer = "Очень длинный ответ. " * 40
        delay = 0.08
    body = (f"<think>\nДумаю о «{text}».\n</think>\n\n" if think else "") + answer
    w(body.encode() + b"\n", delay=delay)
    w(b"[asm-llm-os] prefill: %d tok in 1.00 ms (999.00 tok/s)\n" % n)
    w(b"[asm-llm-os] decode : 7 tok in 2.00 ms (55.43 tok/s, cores=2) ctx=%d/2048)\n" % ctx)
