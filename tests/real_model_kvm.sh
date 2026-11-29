#!/usr/bin/env bash
# Real-weights check under KVM (CI: ubuntu runner with /dev/kvm). Run as root after src/setup.sh.
# usage: tests/real_model_kvm.sh <hf-repo> <models-dir> <expected substring in the answer>
# 1. prepare_model --hf (download, export, pad)
# 2. Phase 1 Linux engine answers a question -> reference tokens
# 3. bare-metal OS under KVM, model as pc-dimm above guest RAM -> must give the same tokens
# 4. bridge OpenAI API under KVM -> answer must contain the expected word
set -euo pipefail
REPO=$1 MODELS=$2 EXPECT=$3
BASE=/opt/asm-llm
PROMPT="What is the capital of France? Answer in one word."
NTOK=16
step() { printf '\n=== %s\n' "$*"; }

[[ -r /dev/kvm && -w /dev/kvm ]] || { echo "no /dev/kvm"; exit 1; }
mkdir -p "$MODELS"

step "prepare $REPO"
python3 "$BASE/bin/prepare_model.py" --hf "$REPO" --models-dir "$MODELS" --result /tmp/r.json
MODEL=$(python3 -c 'import json;print(json.load(open("/tmp/r.json"))["model"])')
SIZE=$(stat -c %s "$MODEL")
echo "model: $MODEL ($((SIZE >> 20)) MiB)"
df -h "$MODELS" | tail -1

step "phase 1 (Linux engine) reference"
make -s -C "$BASE/llm.asm" inference FAST_Q8=1 >/dev/null
"$BASE/llm.asm/build/asm-llm" -m "$MODEL" -p "$PROMPT" -n $NTOK -t "$(nproc)" --print-tokens >/tmp/p1.out 2>/tmp/p1.err
cat /tmp/p1.out; grep -E "decode" /tmp/p1.err || true
P1=$(grep -o 'GEN_TOKENS:[0-9,]*' /tmp/p1.err | tail -1)
echo "phase1 $P1"

step "bare-metal OS under KVM, model as pc-dimm"
DIMM=$((SIZE >> 20))
timeout 600 qemu-system-x86_64 -machine pc -accel kvm -cpu host -smp "$(nproc)" \
  -m 2G,slots=1,maxmem=$((2048 + DIMM))M \
  -object memory-backend-file,id=model,mem-path="$MODEL",size=${DIMM}M,share=off,readonly=on \
  -device pc-dimm,id=model0,memdev=model \
  -kernel "$BASE/llm.asm/build/asm-llm-os.elf" \
  -append "prompt=\"$PROMPT\" max_tokens=$NTOK print_tokens=1 shutdown=1 ctx=1024" \
  -display none -serial stdio -monitor none -no-reboot >/tmp/os.out 2>&1 || true
grep -E "Model :|RAM   :|SMP   :|FATAL|decode|prefill" /tmp/os.out || true
OS=$(grep -ao 'GEN_TOKENS:[0-9,]*' /tmp/os.out | tail -1)
echo "os     $OS"
[[ -n $P1 && $P1 == "$OS" ]] || { echo "FAIL: bare-metal tokens differ from phase 1"; tail -30 /tmp/os.out; exit 1; }
grep -q "@ 0x00000001" /tmp/os.out || { echo "FAIL: model not mapped above 4 GiB"; exit 1; }
echo "PASS: bare-metal == phase 1, model above 4 GiB"
echo "::notice title=$REPO bare-metal::$(grep -a 'Model :' /tmp/os.out | head -1 | tr -s ' ') | $(grep -a 'decode' /tmp/os.out | tail -1 | tr -s ' ')"

step "bridge API under KVM"
python3 -u "$BASE/bin/bridge.py" --model "$MODEL" --kernel "$BASE/llm.asm/build/asm-llm-os.elf" \
  --port 8099 --ctx 1024 --max-tokens $NTOK >/tmp/bridge.log 2>&1 &
BR=$!
for _ in $(seq 1 150); do
  st=$(curl -s localhost:8099/health | python3 -c 'import json,sys;print(json.load(sys.stdin)["state"])' 2>/dev/null || true)
  [[ $st == ready || $st == error ]] && break
  sleep 2
done
grep -E "vm:|READY|WARNING|failed" /tmp/bridge.log || true
[[ $st == ready ]] || { echo "FAIL: bridge did not boot"; cat /tmp/bridge.log; kill $BR; exit 1; }
curl -s localhost:8099/v1/chat/completions -H 'content-type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}]}" | tee /tmp/a.json; echo
kill -TERM $BR; wait $BR || true
python3 - "$EXPECT" <<'EOF'
import json, sys
r = json.load(open("/tmp/a.json"))
text = r["choices"][0]["message"]["content"]
print("answer:", repr(text), "usage:", r["usage"])
assert sys.argv[1].lower() in text.lower(), f"expected {sys.argv[1]!r} in the answer"
print("PASS: API answer contains", sys.argv[1])
print(f"::notice title=API answer::{text!r} ({r['usage'].get('completion_tokens')} tok, {r['usage'].get('decode_tok_s')} tok/s)")
EOF
rm -f "$MODEL"
