#!/usr/bin/env python3
"""Build dist/asm-llm-magnitude.ps1: the template with the Linux-side files embedded (base64)."""
import base64
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, DIST = os.path.join(HERE, "src"), os.path.join(HERE, "dist")
EMBED = {"setup.sh": "src/setup.sh", "bridge.py": "src/bridge.py", "prepare_model.py": "src/prepare_model.py",
         "chat.html": "src/chat.html", "llm-asm-bigmem.patch": "patches/llm-asm-bigmem.patch"}


def main():
    tpl = open(os.path.join(SRC, "asm-llm-magnitude.template.ps1"), encoding="utf-8").read()
    lines = ["$Files = [ordered]@{"]
    for name, rel in EMBED.items():
        data = open(os.path.join(HERE, rel), "rb").read().replace(b"\r\n", b"\n")
        lines.append(f"  '{name}' = '{base64.b64encode(data).decode()}'")
    lines.append("}")
    marker = "# __EMBEDDED_FILES__"
    assert tpl.count(marker) == 1
    out = tpl.replace(marker, "\n".join(lines)).replace("\r\n", "\n").replace("\n", "\r\n")
    os.makedirs(DIST, exist_ok=True)
    ps1 = os.path.join(DIST, "asm-llm-magnitude.ps1")
    # BOM: Windows PowerShell 5.1 reads BOM-less files as ANSI and breaks Cyrillic
    with open(ps1, "w", encoding="utf-8-sig", newline="") as f:
        f.write(out)
    with open(os.path.join(DIST, "run.cmd"), "w", encoding="ascii", newline="") as f:
        f.write('@echo off\r\n'
                'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0asm-llm-magnitude.ps1" %*\r\n'
                'if errorlevel 1 pause\r\n')
    print(ps1, os.path.getsize(ps1), "bytes")


if __name__ == "__main__":
    main()
