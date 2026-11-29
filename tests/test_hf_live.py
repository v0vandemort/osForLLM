#!/usr/bin/env python3
"""Live Hugging Face checks without downloading weights. Run: python3 tests/test_hf_live.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import prepare_model as pm  # noqa: E402

EP = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
fails = 0


def expect_fail(name, repo, needle):
    global fails
    with tempfile.TemporaryDirectory() as d:
        try:
            pm.from_hf(repo, "main", EP, None, "/nonexistent", d, False)
            print("FAIL", name, "-> no error")
            fails += 1
        except pm.Fail as e:
            ok = needle in str(e)
            fails += not ok
            print("PASS" if ok else "FAIL", name, "->", e)
        left = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.endswith(".safetensors")]
        if left:
            print("FAIL", name, "downloaded weights:", left)
            fails += 1


expect_fail("MoE repo rejected before weights", "Qwen/Qwen3-30B-A3B", "только обычный Qwen3")
expect_fail("pre-quantized repo rejected before weights", "Qwen/Qwen3-8B-FP8", "уже квантованы")
expect_fail("GGUF-only repo rejected", "Qwen/Qwen3-0.6B-GGUF", "GGUF")
expect_fail("Llama repo rejected", "HuggingFaceTB/SmolLM2-135M", "только обычный Qwen3")
expect_fail("missing repo -> 404 message", "Qwen/definitely-not-a-repo-xyz", "не найдены")

pre = pm.PRESETS["qwen/qwen3-0.6b"]
with tempfile.TemporaryDirectory() as d:
    for f in ("config.json", "tokenizer.json"):
        url = f"{EP}/{pre['repo']}/resolve/{pre['rev']}/{f}"
        try:
            pm.download(url, os.path.join(d, f), None, pre["sha"][f])
            print("PASS preset", f, "sha256 verified")
        except Exception as e:  # noqa: BLE001
            print("FAIL preset", f, e)
            fails += 1
    try:
        pm.download(f"{EP}/{pre['repo']}/resolve/{pre['rev']}/config.json", os.path.join(d, "bad.json"), None, "0" * 64)
        print("FAIL sha mismatch not detected")
        fails += 1
    except pm.Fail as e:
        print("PASS sha mismatch detected ->", e)

print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
