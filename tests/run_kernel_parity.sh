#!/usr/bin/env bash
# Kernel patch parity test in a throwaway container. usage: tests/run_kernel_parity.sh
# Needs: docker image asmllm-dev:24.04 (Ubuntu 24.04 + nasm qemu numpy), network for the tokenizer.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=$(grep -oP 'LLM_REV:-\K[0-9a-f]{40}' src/setup.sh)
TMP=${TMPDIR:-/tmp}/asmllm-parity.$$
mkdir -p "$TMP/tok"
python3 - "$TMP/tok/tokenizer.json" <<'EOF'
import sys; sys.path.insert(0, "src")
import prepare_model as pm
p = pm.PRESETS["qwen/qwen3-0.6b"]
pm.download(f"https://huggingface.co/{p['repo']}/resolve/{p['rev']}/tokenizer.json", sys.argv[1], None, p["sha"]["tokenizer.json"])
EOF
docker run --rm --memory 1400m -v "$PWD":/work:ro -v "$TMP/tok":/tok:ro asmllm-dev:24.04 bash -c "
  set -e
  git clone -q https://github.com/alesha-pro/llm.asm /orig && git -C /orig checkout -q $REV
  cp -r /orig /new && cd /new && git apply /work/patches/llm-asm-bigmem.patch && cd /
  mkdir -p /m && python3 /work/tests/kernel_parity.py"
rm -rf "$TMP"
