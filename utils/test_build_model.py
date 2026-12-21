#!/usr/bin/env python3
"""Test the public builder: synthetic HF Qwen3 dir -> SDT GGUF ->
llama.cpp forward vs float64 reference (utils/test_e2e.py TinyRef).

Builds a tiny checkpoint (config.json + model.safetensors +
tokenizer.json byte-BPE) with random weights, runs
utils/sdt_build_model.py, then the same e2e driver check as
test_e2e.py. Also builds a tied-embedding variant and checks it
loads (output.weight omitted, head duplicates vocab6 embedding).
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_e2e import TinyRef, find_lib, run, check, FAILURES, PROMPT, STEPS  # noqa: E402
from sdt_make_tiny_qwen3 import _gpt2_byte_tokens  # noqa: E402

BUILDER = os.path.join(HERE, "sdt_build_model.py")
SDT_DIR = os.path.join(HERE, "..", "src", "sdt")
LLAMA = os.path.join(HERE, "..", "3rdparty", "llama.cpp")

N_EMBD, N_LAYER, N_HEAD, N_KV, N_FF, N_VOCAB, HEAD_DIM = 128, 2, 4, 2, 256, 257, 32


def write_safetensors(path, tensors):
    header = {}
    data = b""
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(data)


def make_hf_dir(path, tied, seed=99):
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": N_EMBD,
        "num_hidden_layers": N_LAYER,
        "num_attention_heads": N_HEAD,
        "num_key_value_heads": N_KV,
        "intermediate_size": N_FF,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "vocab_size": N_VOCAB,
        "tie_word_embeddings": tied,
        "bos_token_id": 256,
        "eos_token_id": 256,
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    W = {}
    W["model.embed_tokens.weight"] = rng.normal(
        0, 0.05, size=(N_VOCAB, N_EMBD)).astype(np.float32)
    W["model.norm.weight"] = (
        1.0 + rng.normal(0, 0.02, size=N_EMBD)).astype(np.float32)
    if not tied:
        W["lm_head.weight"] = rng.normal(
            0, 0.05, size=(N_VOCAB, N_EMBD)).astype(np.float32)
    for il in range(N_LAYER):
        p = f"model.layers.{il}."
        W[p + "input_layernorm.weight"] = (
            1.0 + rng.normal(0, 0.02, size=N_EMBD)).astype(np.float32)
        W[p + "self_attn.q_norm.weight"] = (
            1.0 + rng.normal(0, 0.02, size=HEAD_DIM)).astype(np.float32)
        W[p + "self_attn.k_norm.weight"] = (
            1.0 + rng.normal(0, 0.02, size=HEAD_DIM)).astype(np.float32)
        W[p + "post_attention_layernorm.weight"] = (
            1.0 + rng.normal(0, 0.02, size=N_EMBD)).astype(np.float32)
        W[p + "self_attn.q_proj.weight"] = rng.normal(
            0, 0.05, size=(N_EMBD, N_EMBD)).astype(np.float32)
        W[p + "self_attn.k_proj.weight"] = rng.normal(
            0, 0.05, size=(N_KV * HEAD_DIM, N_EMBD)).astype(np.float32)
        W[p + "self_attn.v_proj.weight"] = rng.normal(
            0, 0.05, size=(N_KV * HEAD_DIM, N_EMBD)).astype(np.float32)
        W[p + "self_attn.o_proj.weight"] = rng.normal(
            0, 0.05, size=(N_EMBD, N_HEAD * HEAD_DIM)).astype(np.float32)
        W[p + "mlp.gate_proj.weight"] = rng.normal(
            0, 0.05, size=(N_FF, N_EMBD)).astype(np.float32)
        W[p + "mlp.up_proj.weight"] = rng.normal(
            0, 0.05, size=(N_FF, N_EMBD)).astype(np.float32)
        W[p + "mlp.down_proj.weight"] = rng.normal(
            0, 0.05, size=(N_EMBD, N_FF)).astype(np.float32)
    write_safetensors(os.path.join(path, "model.safetensors"), W)
    tokens = _gpt2_byte_tokens()
    tokenizer = {
        "model": {"type": "BPE",
                  "vocab": {t: i for i, t in enumerate(tokens)},
                  "merges": []},
        "added_tokens": [{"id": 256, "content": "<|endoftext|>",
                          "special": True}],
    }
    with open(os.path.join(path, "tokenizer.json"), "w") as f:
        json.dump(tokenizer, f)


def main():
    tmp = tempfile.mkdtemp(prefix="sdt_build_")
    libs = []
    for pat in ("libllama.so", "libggml.so", "libggml-cpu.so",
                "libggml-base.so"):
        hit = find_lib(pat)
        if hit:
            libs.append(hit)
    check(bool(libs), "llama.cpp libs present")
    if not libs:
        return 1
    test_bin = os.path.join(SDT_DIR, "build", "test_e2e")
    if not os.path.exists(test_bin):
        incs = [os.path.join(LLAMA, "include"),
                os.path.join(LLAMA, "ggml", "include")]
        cmd = ["g++", "-O2", "-std=c++17"]
        for d in incs:
            cmd += ["-I", d]
        cmd += [os.path.join(SDT_DIR, "test_e2e.cpp")] + libs
        for d in sorted({os.path.dirname(l) for l in libs}):
            cmd += [f"-Wl,-rpath,{d}"]
        cmd += ["-o", test_bin, "-lpthread", "-ldl"]
        r = run(cmd, expect=0)
        check(r.returncode == 0, "test_e2e builds")
        if r.returncode != 0:
            return 1

    for tag, tied in (("untied", False), ("tied", True)):
        hf_dir = os.path.join(tmp, f"hf-{tag}")
        make_hf_dir(hf_dir, tied=tied)
        model = os.path.join(tmp, f"built-{tag}.gguf")
        npz_path = os.path.join(tmp, f"built-{tag}.npz")
        r = run([sys.executable, BUILDER, "--model-dir", hf_dir,
                 "--output", model, "--npz", npz_path], expect=0)
        check(r.returncode == 0, f"[{tag}] builder runs")
        if r.returncode != 0:
            print(r.stdout, r.stderr)
            return 1
        report = json.loads(r.stdout)
        check(3.0 < report["total_bpw"] < 4.5,
              f"[{tag}] total bpw {report['total_bpw']} in range")
        out_json = os.path.join(tmp, f"logits-{tag}.json")
        prompt_s = ",".join(str(t) for t in PROMPT)
        r = run([test_bin, "--model", model, "--prompt", prompt_s,
                 "--steps", str(STEPS), "--out", out_json], expect=0)
        check(r.returncode == 0, f"[{tag}] built model forward runs")
        if r.returncode != 0:
            print(r.stdout, r.stderr)
            return 1
        got = json.load(open(out_json))
        ref = TinyRef(npz_path)
        if tied:
            # Reference head = embedding bank (llama.cpp duplicates it).
            ref.W["output.weight"] = ref.W["token_embd.weight"]
            ref.beta["output.weight"] = ref.beta["token_embd.weight"]
        check(got["vocab"] == N_VOCAB, f"[{tag}] vocab {got['vocab']}")
        for i, step in enumerate(got["steps"]):
            ref_logits = ref.logits(step["tokens"])[-1]
            got_logits = np.array(step["logits"], dtype=np.float64)
            err = float(np.abs(ref_logits - got_logits).max())
            check(err < 1e-6,
                  f"[{tag}] step {i}: built model vs reference "
                  f"max err {err:.2e}")

    print()
    if FAILURES:
        print(f"FAILURES ({len(FAILURES)}):")
        for m in FAILURES:
            print("  -", m)
        return 1
    print("ALL BUILD-MODEL TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
