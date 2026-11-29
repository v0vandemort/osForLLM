#!/usr/bin/env bash
# End-to-end inside a clean Ubuntu 24.04 container (the same userland as WSL Ubuntu-24.04):
# setup.sh -> tiny 2-shard Qwen3 from a local folder -> export -> QEMU (TCG) boot via bridge -> OpenAI calls.
# usage (host): docker run --rm -v "$PWD":/work:ro ubuntu:24.04 bash /work/tests/e2e_docker.sh
set -euo pipefail
step() { printf '\n=== %s\n' "$*"; }

step "setup.sh"
cp -r /work/src /tmp/src
cp /work/patches/llm-asm-bigmem.patch /tmp/src/
apt-get update -qq && apt-get install -y -qq procps >/dev/null
bash /tmp/src/setup.sh /tmp/src

step "real tokenizer (pinned, sha256) + tiny local model"
python3 - <<'EOF'
import sys; sys.path.insert(0, "/opt/asm-llm/bin")
import prepare_model as pm
p = pm.PRESETS["qwen/qwen3-0.6b"]
pm.download(f"https://huggingface.co/{p['repo']}/resolve/{p['rev']}/tokenizer.json", "/tmp/tokenizer.json",
            None, p["sha"]["tokenizer.json"])
EOF
python3 /work/tests/make_tiny_qwen3.py "/tmp/my models/tiny qwen3" /tmp/tokenizer.json --untied

step "prepare_model --local (folder, 2 shards)"
python3 /opt/asm-llm/bin/prepare_model.py --local "/tmp/my models/tiny qwen3" --result /tmp/r.json
MODEL=$(python3 -c 'import json;print(json.load(open("/tmp/r.json"))["model"])')
echo "MODEL=$MODEL"; cat /tmp/r.json; echo
step "prepare_model again (cached) and with the .asmbin directly"
python3 /opt/asm-llm/bin/prepare_model.py --local "/tmp/my models/tiny qwen3" --result /tmp/r2.json | grep -q "already exported"
python3 /opt/asm-llm/bin/prepare_model.py --local "$MODEL" --result /tmp/r3.json | grep -q "using"
echo ok

python3 - "$MODEL" <<'EOF'
import os, sys
assert os.path.getsize(sys.argv[1]) % (2 << 20) == 0, "not padded to 2 MiB"
print("padded to 2 MiB: ok")
EOF
step "setup.sh again: idempotent, patch already applied"
bash /tmp/src/setup.sh /tmp/src | grep -v "applying" >/dev/null
grep -q "model_addr" /opt/asm-llm/llm.asm/02-baremetal-os/kernel.asm && echo "patched kernel source: ok"

step "bridge + QEMU (TCG), model as pc-dimm"
python3 -u /opt/asm-llm/bin/bridge.py --model "$MODEL" --kernel /opt/asm-llm/llm.asm/build/asm-llm-os.elf \
  --port 8099 --accel tcg --smp 2 --ctx 256 --max-tokens 12 >/tmp/bridge.log 2>&1 &
BR=$!
for i in $(seq 1 300); do
  st=$(curl -s localhost:8099/health | python3 -c 'import json,sys;print(json.load(sys.stdin)["state"])' 2>/dev/null || true)
  [[ $st == ready || $st == error ]] && break
  sleep 2
done
cat /tmp/bridge.log
curl -s localhost:8099/health; echo
grep -q "pc-dimm" /tmp/bridge.log || { echo "E2E FAIL: bridge did not use pc-dimm"; exit 1; }
grep -q "@ 0x0000000100000000" /tmp/bridge.log || { echo "E2E FAIL: model not found above 4 GiB"; exit 1; }
[[ $st == ready ]] || { echo "E2E FAIL: OS did not boot"; exit 1; }

step "chat completion (non-stream)"
curl -s localhost:8099/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen3-asm","messages":[{"role":"user","content":"Привет! Как дела?"}]}' | tee /tmp/a.json; echo
python3 -c 'import json;r=json.load(open("/tmp/a.json"));assert r["choices"][0]["finish_reason"]=="stop";assert r["usage"]["completion_tokens"]>0, r'

step "chat completion (stream)"
curl -sN localhost:8099/v1/chat/completions -H 'content-type: application/json' \
  -d '{"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hello"}]}' | tee /tmp/s.txt | tail -4
grep -q 'data: \[DONE\]' /tmp/s.txt
grep -q '"completion_tokens"' /tmp/s.txt

kill -TERM $BR; wait $BR || true
sleep 1
if pgrep -f asm-llm-os.elf >/dev/null; then echo "E2E FAIL: qemu left running"; exit 1; fi
tail -3 /tmp/bridge.log
echo; echo "E2E PASSED"
