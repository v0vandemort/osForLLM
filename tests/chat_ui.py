#!/usr/bin/env python3
"""Browser test of the built-in chat (acceptance D2/D3), Playwright + Chromium.

  --fake            start bridge.py with tests/fake_os.py and run every scenario
  --url URL         use a running bridge (real OS): ask one question, expect --expect in the answer
"""
import argparse
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import expect, sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
for _stream in (sys.stdout, sys.stderr):      # Windows consoles default to cp1252
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {info}"), flush=True)
    if not ok:
        FAILS.append(name)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_ready(url, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            body = urllib.request.urlopen(url + "/health", timeout=5).read().decode()
            if '"state": "ready"' in body or '"state": "stopped"' in body:
                return True
        except OSError:
            pass
        time.sleep(1)
    return False


def last_answer(page):
    return page.locator(".msg.assistant").last


def ask(page, text, timeout_ms):
    page.get_by_role("textbox", name="Сообщение").fill(text)
    page.get_by_role("button", name="Отправить").click()
    # done when the stop button turned back into send
    expect(page.get_by_role("button", name="Отправить")).to_be_visible(timeout=timeout_ms)
    return last_answer(page)


def fake_scenarios(page):
    a = ask(page, "привет", 20_000)
    expect(a.locator(".body")).to_contain_text("Ответ на «привет»")
    check("answer streamed and rendered", True)
    check("stats under the answer (tokens, tok/s)", bool(re.search(r"\d+ ток · [\d.]+ ток/с", a.locator(".stats").inner_text())),
          a.locator(".stats").inner_text())
    check("status pill shows the OS", page.locator("#status").inner_text().strip() != "", page.locator("#status").inner_text())
    check("context meter shown", "контекст" in page.locator("#ctx").inner_text(), page.locator("#ctx").inner_text())
    check("chat titled after the first message", page.locator(".chat-item.cur").inner_text().startswith("привет"))

    a = ask(page, "покажи markdown", 20_000)
    body = a.locator(".body")
    check("markdown: bold, italic, heading, list",
          body.locator("strong").count() == 1 and body.locator("em").count() == 1 and body.locator("h2").count() == 1
          and body.locator("li").count() == 2, body.inner_html()[:400])
    check("markdown: code block with language + copy button",
          body.locator(".code-head").inner_text().startswith("python") and body.locator(".copy-code").count() == 1)
    check("markdown: model output cannot inject HTML", page.locator("script").count() == 1
          and "<script>alert(1)</script>" in body.locator("pre").inner_text(), body.locator("pre").inner_text())
    link = body.locator("a")
    check("markdown: link opens in a new tab, safe rel", link.get_attribute("href") == "https://example.com"
          and link.get_attribute("target") == "_blank" and "noopener" in (link.get_attribute("rel") or ""))
    check("syntax highlight: string token", body.locator(".tk-str").count() >= 1)

    page.get_by_role("button", name="Размышлять").click()
    a = ask(page, "подумай", 20_000)
    th = a.locator("details.think")
    check("thinking: separate collapsible block", th.count() == 1 and "Думаю о «подумай»" in th.text_content(), a.inner_html()[:300])
    check("thinking: answer has no tags", "think>" not in a.locator(".body").inner_text())
    page.get_by_role("button", name="Размышлять").click()

    # stop mid-generation -> marked stopped; the next question works (bridge restarted the OS)
    page.get_by_role("textbox", name="Сообщение").fill("долго")
    page.get_by_role("button", name="Отправить").click()
    expect(page.get_by_role("button", name="Остановить")).to_be_visible(timeout=5_000)
    page.wait_for_timeout(1200)
    page.get_by_role("button", name="Остановить").click()
    expect(page.get_by_role("button", name="Отправить")).to_be_visible(timeout=10_000)
    check("stop: answer marked as stopped", "остановлено" in last_answer(page).locator(".meta").inner_text())
    a = ask(page, "после остановки", 20_000)
    check("stop: next question answered", "Ответ на «после остановки»" in a.inner_text(), a.inner_text())

    # new chat, persistence, context-dropped note
    page.get_by_role("button", name="Новый чат").click()
    expect(page.locator("#empty h1")).to_have_text("Чем помочь?")
    ask(page, "второй чат", 20_000)
    page.reload()
    check("chats persist across reload", page.locator(".chat-item").count() == 2, page.locator(".chat-item").count())
    page.locator(".chat-item button.open").nth(1).click()                 # back to the first chat
    a = ask(page, "снова первый", 20_000)
    check("returning to an older chat: honest context note", a.locator(".note").count() == 1, a.inner_html()[:300])
    page.locator(".chat-item").first.hover()
    page.locator(".chat-item .del").first.click()
    check("delete chat", page.locator(".chat-item").count() == 1)


def real_scenario(page, expect_word, timeout_ms):
    a = ask(page, "What is the capital of France? Answer in one word.", timeout_ms)
    text = a.locator(".body").inner_text()
    check(f"real OS answers in the chat ({text!r})", expect_word.lower() in text.lower(), a.inner_text())
    check("stats under the answer", "ток" in a.locator(".stats").inner_text(), a.locator(".stats").inner_text())
    print(f"::notice title=built-in chat answer::{text} | {a.locator('.stats').inner_text()} | "
          f"{page.locator('#status').inner_text()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--expect", default="Paris")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per answer (real OS)")
    ap.add_argument("--screenshot", default="chat-ui.png")
    a = ap.parse_args()
    proc = None
    url = a.url
    if a.fake:
        port = free_port()
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "src", "bridge.py"), "--fake",
                                 os.path.join(HERE, "fake_os.py"), "--host", "127.0.0.1", "--port", str(port),
                                 "--label", "Qwen3-0.6B (fake)"], env=dict(os.environ, FAKE_CTX="400"))
        url = f"http://127.0.0.1:{port}"
    try:
        check("bridge ready", wait_ready(url, 60 if a.fake else a.timeout))
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 860})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url + "/")
            try:
                if a.fake:
                    fake_scenarios(page)
                else:
                    real_scenario(page, a.expect, a.timeout * 1000)
            finally:
                page.screenshot(path=a.screenshot, full_page=True)
                check("no JavaScript errors", not errors, errors)
                browser.close()
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)
    print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
