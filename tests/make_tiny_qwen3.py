#!/usr/bin/env python3
"""Write a tiny random-weight Qwen3 in Hugging Face layout, split into 2 safetensors shards.

usage: make_tiny_qwen3.py OUT_DIR TOKENIZER_JSON [--untied]
Real vocab (151936) so the real tokenizer.json fits; everything else is small.
"""
import json
import os
import shutil
import struct
import sys

import numpy as np

OUT, TOK = sys.argv[1], sys.argv[2]
UNTIED = "--untied" in sys.argv[3:]
COPY = "--untied-copy" in sys.argv[3:]      # untied code path, lm_head == embeddings (must equal tied)
UNTIED = UNTIED or COPY
D, FF, L, H, KV, HD, V = 256, 512, 2, 8, 1, 128, 151936   # GQA 8:1 and q_dim > dim, like Qwen3-32B
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def bf16(a):
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def t(*shape, scale=0.02, ones=False):
    return bf16(np.ones(shape) if ones else rng.standard_normal(shape) * scale)


tensors = {"model.embed_tokens.weight": t(V, D), "model.norm.weight": t(D, ones=True)}
if UNTIED:
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].copy() if COPY else t(V, D, scale=0.05)
for i in range(L):
    p = f"model.layers.{i}."
    tensors.update({
        p + "input_layernorm.weight": t(D, ones=True), p + "post_attention_layernorm.weight": t(D, ones=True),
        p + "self_attn.q_norm.weight": t(HD, ones=True), p + "self_attn.k_norm.weight": t(HD, ones=True),
        p + "self_attn.q_proj.weight": t(H * HD, D), p + "self_attn.k_proj.weight": t(KV * HD, D),
        p + "self_attn.v_proj.weight": t(KV * HD, D), p + "self_attn.o_proj.weight": t(D, H * HD),
        p + "mlp.gate_proj.weight": t(FF, D), p + "mlp.up_proj.weight": t(FF, D), p + "mlp.down_proj.weight": t(D, FF),
    })


def write_st(path, items):
    hdr, off, blobs = {}, 0, []
    for name, arr in items:
        b = arr.tobytes()
        hdr[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


names = sorted(tensors)
half = len(names) // 2
shards = {"model-00001-of-00002.safetensors": names[:half], "model-00002-of-00002.safetensors": names[half:]}
for fname, part in shards.items():
    write_st(os.path.join(OUT, fname), [(n, tensors[n]) for n in part])
json.dump({"metadata": {}, "weight_map": {n: f for f, part in shards.items() for n in part}},
          open(os.path.join(OUT, "model.safetensors.index.json"), "w"))
cfg = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": D, "intermediate_size": FF,
       "num_hidden_layers": L, "num_attention_heads": H, "num_key_value_heads": KV, "head_dim": HD,
       "vocab_size": V, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": not UNTIED,
       "max_position_embeddings": 4096, "torch_dtype": "bfloat16"}
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"))
shutil.copyfile(TOK, os.path.join(OUT, "tokenizer.json"))
print("tiny qwen3 written to", OUT)
