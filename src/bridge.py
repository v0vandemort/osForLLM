#!/usr/bin/env python3
"""OpenAI-compatible HTTP bridge to the llm.asm bare-metal OS (02-baremetal-os).

The OS has no network stack: it talks over COM1. This bridge owns one QEMU
process, drives its serial console through stdio and exposes:

  GET  /v1/models
  POST /v1/chat/completions   (stream and non-stream)
  GET  /health                (boot state, accel, RAM, ctx)
  GET  /                      (minimal chat page, works without Magnitude)

Serial protocol of the kernel (kernel.asm / drivers.asm):
  "\nasm-llm> " is the prompt; a line ends with '\r' and is echoed back;
  after Enter: optional "[chat] context full..." line, generated text, then
  "\n[asm-llm-os] prefill: ...", "[asm-llm-os] decode : ...", prompt again.
Only the Python standard library is used.
"""
import argparse
import codecs
import json
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROMPT = b"asm-llm> "
STATS = b"\n[asm-llm-os] prefill:"
FATAL = b"[FATAL]"
CHAT_TAG = b"[chat]"
CTX_FULL = b"[chat] context full"
LINE_MAX = 1000          # kernel LINE_BUF_SIZE is 1024
MIB = 1 << 20
LOWMEM_LIMIT_MIB = 3400  # kernel identity-maps 0..4 GiB; QEMU pc keeps RAM below 3.5 GiB


def log(*a):
    print("[bridge]", *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- model header
def read_header(path):
    with open(path, "rb") as f:
        h = f.read(128)
    if len(h) < 128 or h[:4] != b"ASML":
        raise ValueError(f"{path}: not an .asmbin (magic ASML not found)")

    def u32(off):
        return struct.unpack_from("<I", h, off)[0]
    return {
        "version": u32(4), "dim": u32(8), "n_layers": u32(16), "n_heads": u32(20),
        "n_kv_heads": u32(24), "head_dim": u32(28), "max_seq_len": u32(36),
        "file_size": os.path.getsize(path),
    }


def mem_available_mib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def plan_vm(hdr, want_ctx, want_ram_mib=0, avail=None):
    """Pick ctx and guest RAM. The kernel's KV cache is fp32 K+V for every layer."""
    kv_per_tok = hdr["n_layers"] * hdr["n_kv_heads"] * hdr["head_dim"] * 2 * 4
    ctx = min(want_ctx, hdr["max_seq_len"] or want_ctx)
    avail = mem_available_mib() if avail is None else avail
    while True:
        need = (hdr["file_size"] + kv_per_tok * ctx) // MIB + 192
        ram = max(need, want_ram_mib, 512)
        if ram <= LOWMEM_LIMIT_MIB and (avail == 0 or ram <= avail - 256):
            return ctx, ram
        if ctx <= 256:
            raise RuntimeError(
                f"model needs ~{need} MiB of guest RAM; available in WSL: {avail} MiB "
                f"(hard limit {LOWMEM_LIMIT_MIB} MiB). Close programs or raise [wsl2] memory= in .wslconfig")
        ctx //= 2


# --------------------------------------------------------------------------- OS process
class AsmOS:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.proc = None
        self.buf = b""
        self.history = None      # [(role, text)] currently held in the kernel KV-cache; None = unknown
        self.state = "stopped"
        self.error = ""
        self.info = {}

    # ---- low level
    def _cmd(self):
        a = self.args
        if a.fake:
            self.info = {"accel": "fake", "ctx": a.ctx, "max_tokens": a.max_tokens}
            return [sys.executable, a.fake]
        hdr = read_header(a.model)
        ctx, ram = plan_vm(hdr, a.ctx, a.ram)
        kvm = a.accel != "tcg" and os.access("/dev/kvm", os.R_OK | os.W_OK)
        if a.accel == "kvm" and not kvm:
            raise RuntimeError("/dev/kvm is not available (nested virtualization is off)")
        smp = a.smp or min(os.cpu_count() or 1, 16)
        accel = ["-accel", "kvm", "-cpu", "host"] if kvm else ["-accel", "tcg,thread=multi", "-cpu", "max"]
        self.info = {"accel": "kvm" if kvm else "tcg (no KVM, slow)", "ram_mib": ram, "ctx": ctx,
                     "smp": smp, "model": a.model, "model_mib": hdr["file_size"] // MIB,
                     "layers": hdr["n_layers"], "dim": hdr["dim"], "max_tokens": a.max_tokens}
        return [a.qemu, "-machine", "pc", *accel, "-m", f"{ram}M", "-smp", str(smp),
                "-kernel", a.kernel, "-initrd", a.model,
                "-append", f"max_tokens={a.max_tokens} ctx={ctx} think=0",
                "-display", "none", "-serial", "stdio", "-monitor", "none", "-no-reboot"]

    def _read(self, timeout):
        if self.proc is None:
            raise RuntimeError("OS is not running")
        r, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not r:
            return b""
        chunk = os.read(self.proc.stdout.fileno(), 65536)
        if not chunk:
            code = self.proc.wait()
            tail = self.buf[-800:].decode("utf-8", "replace")
            self.proc = None
            raise RuntimeError(f"OS exited (code {code}). Last output:\n{tail}")
        return chunk

    def _fill(self, pred, timeout, what):
        deadline = time.monotonic() + timeout
        while not pred():
            if FATAL in self.buf:
                line = self.buf[self.buf.index(FATAL):].split(b"\n")[0]
                raise RuntimeError(line.decode("utf-8", "replace"))
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"timeout waiting for {what}")
            self.buf += self._read(min(rem, 0.5))

    def _read_until(self, marker, timeout):
        self._fill(lambda: marker in self.buf, timeout, repr(marker))
        head, self.buf = self.buf.split(marker, 1)
        return head

    def _send(self, line):
        self.proc.stdin.write(line + b"\r")
        self.proc.stdin.flush()

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None
        self.history = None

    # ---- lifecycle
    def boot(self):
        self.kill()
        self.state, self.error, self.buf = "booting", "", b""
        try:
            cmd = self._cmd()
            log("start:", " ".join(cmd))
            log("vm:", json.dumps(self.info, ensure_ascii=False))
            t0 = time.monotonic()
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            banner = self._read_until(PROMPT, self.args.boot_timeout)
            self.info["boot_s"] = round(time.monotonic() - t0, 2)
            for line in banner.decode("utf-8", "replace").splitlines():
                if line.strip():
                    log("os:", line.rstrip())
            self.history = []
            self.state = "ready"
            log(f"READY in {self.info['boot_s']} s")
        except Exception as e:
            self.state, self.error = "error", str(e)
            log("boot failed:", e)
            self.kill()
            raise

    def ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self.boot()

    def clear(self):
        self._send(b"/clear")
        self._read_until(PROMPT, 60)
        self.history = []

    # ---- one chat turn
    def turn(self, user_text, on_text):
        """Feed one user line, stream decoded text into on_text. Returns (text, usage, ctx_reset)."""
        self._send(encode_line(user_text))
        self._read_until(b"\n", 60)                         # the kernel echoes the line
        timeout = self.args.gen_timeout
        ctx_reset = False
        while True:                                         # status lines before generation
            self._fill(lambda: len(self.buf) >= len(CHAT_TAG), timeout, "output")
            if not self.buf.startswith(CHAT_TAG):
                break
            line = self._read_until(b"\n", 60)
            ctx_reset = ctx_reset or line.startswith(CTX_FULL)
            log("os:", line.decode("utf-8", "replace"))
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        out = []

        def emit(raw, final=False):
            piece = dec.decode(raw, final=final)
            if piece:
                out.append(piece)
                on_text(piece)

        deadline = time.monotonic() + timeout
        while STATS not in self.buf:
            safe = len(self.buf) - len(STATS)               # keep a possible partial marker
            if safe > 0:
                emit(self.buf[:safe])
                self.buf = self.buf[safe:]
            if time.monotonic() > deadline:
                raise TimeoutError("generation timeout")
            if FATAL in self.buf:
                raise RuntimeError(self.buf.decode("utf-8", "replace"))
            self.buf += self._read(0.5)
        body, rest = self.buf.split(STATS, 1)
        self.buf = rest
        emit(body, final=True)
        stats = "prefill:" + self._read_until(PROMPT, 60).decode("utf-8", "replace")
        log("os:", " | ".join(s.strip() for s in stats.strip().splitlines() if s.strip()))
        return "".join(out).strip("\n"), parse_usage(stats), ctx_reset

    def chat(self, messages, on_text):
        conv = [(m.get("role"), content_text(m.get("content"))) for m in messages
                if m.get("role") in ("user", "assistant")]
        if not conv or conv[-1][0] != "user":
            raise ValueError("the last message must have role 'user'")
        prev = [(r, norm(t)) for r, t in conv[:-1]]
        with self.lock:
            try:
                self.ensure()
                continued = self.history is not None and prev == self.history
                if not continued:
                    if self.history != []:
                        log("conversation differs from KV-cache -> /clear")
                        self.clear()
                    if prev:
                        log(f"{len(prev)} earlier messages are not in the KV-cache; answering the last one")
                text, usage, ctx_reset = self.turn(conv[-1][1], on_text)
                if ctx_reset:
                    self.history = None   # kernel dropped history itself; resync with /clear next time
                else:
                    self.history = (prev if continued else []) + \
                        [("user", norm(conv[-1][1])), ("assistant", norm(text))]
                return text, usage
            except ValueError:
                raise
            except Exception:
                log("turn failed; the OS will be restarted on the next request")
                self.kill()
                if self.state != "error":
                    self.state = "stopped"
                raise


def norm(t):
    return " ".join((t or "").split())


def content_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def encode_line(text):
    """One kernel input line: no control chars, not a /command, at most LINE_MAX UTF-8 bytes."""
    t = " ".join("".join(ch if ch >= " " and ch != "\x7f" else " " for ch in text).split())
    if t.startswith("/"):
        t = "／" + t[1:]
    b = t.encode("utf-8")
    if len(b) > LINE_MAX:
        b = b[:LINE_MAX].decode("utf-8", "ignore").encode("utf-8")
        log(f"prompt truncated to {LINE_MAX} bytes (kernel line limit)")
    return b or b"."


def parse_usage(stats):
    p = re.search(r"prefill:\s*(\d+) tok", stats)
    d = re.search(r"decode\s*:\s*(\d+) tok.*?\(([\d.]+) tok/s", stats)
    pt, ct = (int(p.group(1)) if p else 0), (int(d.group(1)) if d else 0)
    u = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
    if d:
        u["decode_tok_s"] = float(d.group(2))
    return u


# --------------------------------------------------------------------------- HTTP
CHAT_PAGE = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>asm-llm</title>
<style>
:root{color-scheme:light dark;--b:#8884}body{font:15px/1.5 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:16px}
#log{display:flex;flex-direction:column;gap:10px;margin:12px 0 90px}.m{padding:8px 12px;border-radius:10px;white-space:pre-wrap;border:1px solid var(--b)}
.u{align-self:flex-end;background:#3b82f622}.a{align-self:flex-start}.s{font-size:12px;opacity:.65}
form{position:fixed;bottom:0;left:0;right:0;padding:12px;background:Canvas;border-top:1px solid var(--b)}
form div{max-width:760px;margin:0 auto;display:flex;gap:8px}input{flex:1;padding:10px;font:inherit}button{padding:10px 16px;font:inherit}
</style></head><body><h3>asm-llm · bare-metal Qwen3</h3><div class="s" id="st">…</div><div id="log"></div>
<form id="f"><div><input id="q" autocomplete="off" placeholder="Сообщение (до ~1000 байт)"><button>→</button>
<button type="button" id="n">Новый чат</button></div></form>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),st=document.getElementById('st');let msgs=[];
const health=()=>fetch('/health').then(r=>r.json()).then(h=>{st.textContent=h.state+(h.error?' — '+h.error:'')+
 (h.accel?' · '+h.accel:'')+(h.ctx?' · ctx '+h.ctx:'')+(h.smp?' · '+h.smp+' vCPU':'');if(h.state==='booting')setTimeout(health,2000)});health();
function add(c,t){const d=document.createElement('div');d.className='m '+c;d.textContent=t;log.append(d);d.scrollIntoView();return d}
document.getElementById('n').onclick=()=>{msgs=[];log.innerHTML=''};
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const t=q.value.trim();if(!t)return;q.value='';
 add('u',t);msgs.push({role:'user',content:t});const d=add('a','…');let acc='';
 const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'content-type':'application/json'},
  body:JSON.stringify({model:'asm',stream:true,stream_options:{include_usage:true},messages:msgs})});
 if(!r.ok){d.textContent='Ошибка: '+await r.text();msgs.pop();return}
 const rd=r.body.getReader(),dc=new TextDecoder();let b='';
 for(;;){const{value,done}=await rd.read();if(done)break;b+=dc.decode(value,{stream:true});let i;
  while((i=b.indexOf('\n\n'))>=0){const ev=b.slice(0,i);b=b.slice(i+2);if(!ev.startsWith('data: ')||ev==='data: [DONE]')continue;
   const j=JSON.parse(ev.slice(6));if(j.error){d.textContent='Ошибка: '+j.error.message;continue}
   const c=j.choices&&j.choices[0];if(c&&c.delta&&c.delta.content){acc+=c.delta.content;d.textContent=acc}
   if(j.usage&&j.usage.decode_tok_s)add('s',j.usage.completion_tokens+' tok · '+j.usage.decode_tok_s+' tok/s')}}
 msgs.push({role:'assistant',content:acc});health()};
</script></body></html>"""


def make_handler(osm, model_id):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            log(self.address_string(), fmt % a)

        def _body(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._body(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode())

        def _err(self, code, msg):
            kind = "invalid_request_error" if code < 500 else "server_error"
            self._json(code, {"error": {"message": msg, "type": kind}})

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [
                    {"id": model_id, "object": "model", "created": 0, "owned_by": "llm.asm"}]})
            elif path == "/health":
                self._json(200, {"state": osm.state, "error": osm.error, **osm.info})
            elif path == "":
                self._body(200, "text/html; charset=utf-8", CHAT_PAGE.encode())
            else:
                self._err(404, "not found")

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            if path not in ("/v1/chat/completions", "/chat/completions"):
                return self._err(404, "not found")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
                messages = req["messages"]
                if not isinstance(messages, list):
                    raise TypeError("messages must be a list")
            except Exception as e:
                return self._err(400, f"bad request: {e}")
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            model = req.get("model") or model_id

            if not req.get("stream"):
                try:
                    text, usage = osm.chat(messages, lambda _p: None)
                except ValueError as e:
                    return self._err(400, str(e))
                except Exception as e:
                    return self._err(503, str(e))
                return self._json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": usage})

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            alive = [True]

            def send(raw):
                if not alive[0]:
                    return
                try:
                    self.wfile.write(raw)
                    self.wfile.flush()
                except OSError:
                    alive[0] = False   # client left: keep draining the OS output, stop sending

            def emit(obj):
                send(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

            def chunk(delta, finish=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            emit(chunk({"role": "assistant", "content": ""}))
            try:
                _text, usage = osm.chat(messages, lambda p: emit(chunk({"content": p})))
            except Exception as e:
                emit({"error": {"message": str(e), "type": "server_error"}})
                send(b"data: [DONE]\n\n")
                return
            emit(chunk({}, "stop"))
            if (req.get("stream_options") or {}).get("include_usage"):
                emit({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                      "choices": [], "usage": usage})
            send(b"data: [DONE]\n\n")
    return H


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="OpenAI-compatible bridge to the llm.asm bare-metal OS")
    ap.add_argument("--model", help=".asmbin weights")
    ap.add_argument("--kernel", default=os.path.join(here, "..", "llm.asm", "build", "asm-llm-os.elf"))
    ap.add_argument("--qemu", default=shutil.which("qemu-system-x86_64") or "qemu-system-x86_64")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--model-id", default="qwen3-asm")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--ram", type=int, default=0, help="guest RAM in MiB (0 = auto)")
    ap.add_argument("--smp", type=int, default=0, help="vCPUs (0 = all, at most 16)")
    ap.add_argument("--accel", choices=["auto", "kvm", "tcg"], default="auto")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--boot-timeout", type=float, default=900)
    ap.add_argument("--gen-timeout", type=float, default=1800)
    ap.add_argument("--fake", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if not a.fake:
        if not a.model:
            ap.error("--model is required")
        a.model, a.kernel = os.path.abspath(a.model), os.path.abspath(a.kernel)
        for p in (a.model, a.kernel):
            if not os.path.isfile(p):
                ap.error(f"not found: {p}")

    osm = AsmOS(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(osm, a.model_id))
    srv.daemon_threads = True

    def boot_now():
        with osm.lock:
            try:
                osm.ensure()
            except Exception:
                pass                      # logged; /health shows it; the next request retries
    threading.Thread(target=boot_now, daemon=True).start()

    def on_signal(_sig, _frame):          # closing the window / wsl --shutdown send SIGHUP / SIGTERM
        raise KeyboardInterrupt
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, on_signal)
    log(f"listening on {a.host}:{a.port}  (OpenAI base URL http://127.0.0.1:{a.port}/v1)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        log("stopping")
        osm.kill()


if __name__ == "__main__":
    main()
