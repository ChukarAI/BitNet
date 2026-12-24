#!/usr/bin/env python3
"""Build an SDT model from a HuggingFace checkpoint (public tool).

Reads a HF model directory (config.json + safetensors, single file or
sharded) and writes an SDT GGUF file for this fork: every linear is
dual-ternary T2 (full second-plane coverage, the current operating
point), embedding and lm_head are vocab6 (symmetric 6-bit), norms
pass through as F32. The tokenizer is converted from tokenizer.json
when present (byte-level BPE), so the result loads in llama-server
and can tokenize text.

Quantization here is plain PTQ (no calibration data): row bias =
row mean, per-(row, group) alpha1/alpha2 by MSE grid search with
joint 9-level snapping, ratio clamped to [0.25, 0.44]. That is a
baseline, not the research pipeline: trained scales / GPTQ banks
from the SDT research code go through utils/sdt_export.py instead,
and quality numbers (KLD) belong to that pipeline. This tool's job
is that anyone can turn a checkpoint into a runnable SDT file.

Supported architecture: Qwen3 (model_type "qwen3"). Other
architectures need a name mapping + hparam block; the structure
below is meant to grow by adding those, not by rewriting.

numpy only (no torch): safetensors is parsed directly.

Usage:
    python3 utils/sdt_build_model.py --model-dir ./Qwen3-1.7B \\
        --output qwen3-1.7b-sdt.gguf
    # optional verification sidecar (banks + F32, as in the tiny
    # fixture) for utils/test_e2e.py-style reference checks:
    python3 utils/sdt_build_model.py --model-dir ./tiny \\
        --output tiny-sdt.gguf --npz tiny-sdt.npz
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sdt_export import (  # noqa: E402
    ALIGNMENT, GROUP_SIZE, SDT_T2, SDT_V6, V6_LEVELS, _arr_u64, _f32,
    _gguf_metadata, _gguf_string, _pack_codes_trit, _pack_codes_v6,
    _pad_columns, _s, _u32,
    MT_ARRAY, MT_FLOAT32, MT_STRING, MT_UINT32,
)
from sdt_make_tiny_qwen3 import _arr_f32, _arr_i32, _arr_str, _bool  # noqa: E402

GGML_F32 = 0
RATIO_MIN, RATIO_MAX = 0.25, 0.44


class BuildError(ValueError):
    pass


# --- safetensors -----------------------------------------------------------

_DTYPES = {
    "F64": (np.float64, 8), "F32": (np.float32, 4), "F16": (np.float16, 2),
    "I64": (np.int64, 8), "I32": (np.int32, 4), "I16": (np.int16, 2),
    "I8": (np.int8, 1), "U8": (np.uint8, 1), "BOOL": (np.bool_, 1),
}


def _read_safetensors_file(path):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 8:
        raise BuildError(f"{path}: too small for safetensors")
    (hlen,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = info["shape"]
        start, end = info["data_offsets"]
        if dtype == "BF16":
            bits = np.frombuffer(raw, dtype="<u2", count=(end - start) // 2,
                                 offset=base + start)
            arr = (bits.astype(np.uint32) << 16).view(np.float32)
        elif dtype in _DTYPES:
            np_dtype, _ = _DTYPES[dtype]
            arr = np.frombuffer(raw, dtype=np_dtype, offset=base + start,
                                count=int(np.prod(shape)) if shape else 1)
            arr = arr.astype(np.float32) if np_dtype != np.float32 else arr
        else:
            raise BuildError(f"{path}: unsupported dtype {dtype} for {name}")
        out[name] = np.ascontiguousarray(arr.reshape(shape), dtype=np.float32)
    return out


class LazyWeights:
    """Dict-like lazy safetensors access: headers parsed up front,
    each tensor read from disk (and converted to float32) only when
    accessed, nothing cached. Keeps peak memory at one tensor, so
    multi-GB checkpoints build on small machines."""

    def __init__(self, model_dir, shard_files):
        self._entries = {}  # name -> (path, base, dtype, shape, start, end)
        for shard in shard_files:
            path = os.path.join(model_dir, shard)
            with open(path, "rb") as f:
                head = f.read(8)
                if len(head) < 8:
                    raise BuildError(f"{path}: too small for safetensors")
                (hlen,) = struct.unpack("<Q", head)
                header = json.loads(f.read(hlen).decode("utf-8"))
            base = 8 + hlen
            fsize = os.path.getsize(path)
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                if name in self._entries:
                    raise BuildError(f"duplicate tensor {name} in shards")
                start, end = info["data_offsets"]
                dtype, shape = info["dtype"], info["shape"]
                if dtype != "BF16" and dtype not in _DTYPES:
                    raise BuildError(f"{path}: unsupported dtype {dtype} for {name}")
                itemsize = 2 if dtype in ("BF16", "F16") else _DTYPES[dtype][1]
                n = 1
                for d in shape:
                    n *= d
                if start < 0 or end < start or base + end > fsize or end - start != n * itemsize:
                    raise BuildError(f"{path}: bad data_offsets for {name}")
                self._entries[name] = (path, base, dtype, shape, start, end)

    def __contains__(self, name):
        return name in self._entries

    def shape(self, name):
        return self._entries[name][3]

    def row_blocks(self, name, max_elems=1 << 19):
        """Yield (start_row, float32 block) for a 2-D tensor, reading
        and converting one row block at a time (bounded memory)."""
        path, base, dtype, shape, start, end = self._entries[name]
        if len(shape) != 2:
            raise BuildError(f"{name}: row_blocks needs 2-D, got {shape}")
        rows, cols = shape
        itemsize = 2 if dtype in ("BF16", "F16") else _DTYPES[dtype][1]
        block_rows = max(1, max_elems // max(1, cols))
        with open(path, "rb") as f:
            for r0 in range(0, rows, block_rows):
                r1 = min(rows, r0 + block_rows)
                f.seek(base + start + r0 * cols * itemsize)
                raw = f.read((r1 - r0) * cols * itemsize)
                n = (r1 - r0) * cols
                if dtype == "F32":
                    block = np.frombuffer(raw, dtype=np.float32).copy()
                elif dtype == "BF16":
                    bits = np.frombuffer(raw, dtype="<u2")
                    block = (bits.astype(np.uint32) << 16).view(np.float32)
                elif dtype in _DTYPES:
                    block = np.frombuffer(
                        raw, dtype=_DTYPES[dtype][0]).astype(np.float32)
                else:
                    raise BuildError(
                        f"{path}: unsupported dtype {dtype} for {name}")
                yield r0, np.ascontiguousarray(
                    block.reshape(r1 - r0, cols), dtype=np.float32)

    def __getitem__(self, name):
        path, base, dtype, shape, start, end = self._entries[name]
        with open(path, "rb") as f:
            f.seek(base + start)
            raw = f.read(end - start)
        n = int(np.prod(shape)) if shape else 1
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype != "BF16" and dtype not in _DTYPES:
            raise BuildError(f"{path}: unsupported dtype {dtype} for {name}")
        out = np.empty(n, dtype=np.float32)
        step = 1 << 20
        for i in range(0, n, step):
            j = min(n, i + step)
            if dtype == "BF16":
                bits = np.frombuffer(raw, dtype="<u2", count=j - i,
                                     offset=2 * i)
                out[i:j] = (bits.astype(np.uint32) << 16).view(np.float32)
            else:
                np_dtype, itemsize = _DTYPES[dtype]
                out[i:j] = np.frombuffer(raw, dtype=np_dtype, count=j - i,
                                         offset=itemsize * i)
        return out.reshape(shape)


def load_checkpoint(model_dir):
    """Return (config dict, LazyWeights)."""
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise BuildError(f"no config.json in {model_dir}")
    with open(cfg_path) as f:
        config = json.load(f)
    index = os.path.join(model_dir, "model.safetensors.index.json")
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(index):
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        shards = sorted(set(weight_map.values()))
        weights = LazyWeights(model_dir, shards)
        missing = sorted(set(weight_map) - set(weights._entries))
        extra = sorted(set(weights._entries) - set(weight_map))
        if missing or extra:
            raise BuildError(f"safetensors index mismatch: missing={missing[:5]} extra={extra[:5]}")
        return config, weights
    elif os.path.exists(single):
        shards = ["model.safetensors"]
    else:
        raise BuildError(f"no safetensors weights in {model_dir}")
    return config, LazyWeights(model_dir, shards)


# --- PTQ quantizers --------------------------------------------------------

def _quantize_t2_rows(W):
    """W float32 [O, I] -> dual-ternary bank (full coverage).

    beta = row mean; per (row, group) grid search over alpha1 scale
    and ratio in [0.25, 0.44] with joint snapping to the 9 levels
    a1*c1 + a2*c2, minimizing group MSE; then two least-squares
    alpha refinements given the codes (ratio re-clamped).
    """
    W = W.astype(np.float32)
    O, I = W.shape
    G = (I + GROUP_SIZE - 1) // GROUP_SIZE
    I_pad = G * GROUP_SIZE
    if I_pad != I:
        W = np.pad(W, ((0, 0), (0, I_pad - I)))
    beta = W[:, :I].mean(axis=1).astype(np.float32)
    X2 = W - beta[:, None]
    if I_pad != I:
        X2[:, I:] = 0.0  # pad columns are not data, keep residual zero
    X = X2.reshape(O, G, GROUP_SIZE)
    absmean = np.abs(X).mean(axis=2)              # [O, G]
    absmax = np.abs(X).max(axis=2)
    # Candidate alpha1 multipliers on absmean (ternary levels are
    # denser than absmax suggests); include absmax/2 as a candidate.
    if os.environ.get("SDT_FAST_GRID"):
        # Reduced grid for speed tests: fewer (mult, ratio) combos,
        # same snapping/LS refinement. PTQ quality slightly lower.
        mults = np.array([0.8, 1.2, 1.9], dtype=np.float32)
        ratios = np.array([0.25, 1.0 / 3.0, 0.44], dtype=np.float32)
    else:
        mults = np.array([0.6, 0.8, 1.0, 1.2, 1.5, 1.9, 2.4],
                         dtype=np.float32)
        ratios = np.array([0.25, 0.30, 1.0 / 3.0, 0.38, 0.44],
                          dtype=np.float32)
    pairs = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)],
                     dtype=np.float32)            # [9, 2]
    best_err = np.full((O, G), np.inf, dtype=np.float32)
    best_a1 = np.maximum(absmean, 1e-12)
    best_ratio = np.full((O, G), 1.0 / 3.0, dtype=np.float32)
    best_idx = np.zeros((O, G, GROUP_SIZE), dtype=np.int8)
    for m in mults:
        a1 = np.maximum(absmean * m, 1e-12)
        Xn = X / a1[:, :, None]
        for r in ratios:
            # Unit levels pairs[:,0] + r*pairs[:,1] are ascending for
            # r < 0.5, so nearest-level snapping is a threshold search
            # on X/a1 (same grid/objective as the broadcast argmin,
            # ~10x less memory traffic). Exact midpoint ties resolve
            # to the lower level, matching argmin first-min.
            unit = pairs[:, 0] + r * pairs[:, 1]          # [9] ascending
            mids = (unit[:-1] + unit[1:]) * np.float32(0.5)
            idx = np.searchsorted(mids, Xn.ravel()).astype(
                np.int8).reshape(X.shape)
            resid = X - a1[:, :, None] * unit[idx]
            err = (resid * resid).sum(axis=2)
            better = err < best_err
            if better.any():
                best_err = np.where(better, err, best_err)
                best_a1 = np.where(better, a1, best_a1)
                best_ratio = np.where(better, np.float32(r), best_ratio)
                best_idx = np.where(better[:, :, None], idx, best_idx)
    code1 = pairs[best_idx, 0].astype(np.int8).reshape(O, I_pad)
    code2 = pairs[best_idx, 1].astype(np.int8).reshape(O, I_pad)
    alpha1 = best_a1.astype(np.float32)
    alpha2 = (best_a1 * best_ratio).astype(np.float32)
    # Least-squares alpha refinement given codes (2 rounds), ratio
    # re-clamped into [0.25, 0.44] by scaling alpha2 only.
    c1 = code1.reshape(O, G, GROUP_SIZE).astype(np.float32)
    c2 = code2.reshape(O, G, GROUP_SIZE).astype(np.float32)
    for _ in range(2):
        # Solve [a1, a2] per group: normal equations 2x2.
        s11 = (c1 * c1).sum(axis=2)
        s22 = (c2 * c2).sum(axis=2)
        s12 = (c1 * c2).sum(axis=2)
        b1 = (c1 * X).sum(axis=2)
        b2 = (c2 * X).sum(axis=2)
        det = s11 * s22 - s12 * s12
        ok = det > 1e-6
        a1_new = np.where(ok, (b1 * s22 - b2 * s12) / np.where(ok, det, 1), alpha1)
        a2_new = np.where(ok, (b2 * s11 - b1 * s12) / np.where(ok, det, 1), alpha2)
        a1_new = np.maximum(a1_new, 1e-12)
        ratio = np.clip(a2_new / a1_new, RATIO_MIN, RATIO_MAX)
        alpha1 = a1_new.astype(np.float32)
        alpha2 = (a1_new * ratio).astype(np.float32)
        # Re-snap codes with refined alphas.
        levels = alpha1[:, :, None] * (
            pairs[:, 0] + (alpha2 / alpha1)[:, :, None] * pairs[:, 1])
        d = np.abs(X[:, :, :, None] - levels[:, :, None, :])
        idx = np.argmin(d, axis=3).astype(np.int8)
        code1 = pairs[idx, 0].astype(np.int8).reshape(O, I_pad)
        code2 = pairs[idx, 1].astype(np.int8).reshape(O, I_pad)
        c1 = code1.reshape(O, G, GROUP_SIZE).astype(np.float32)
        c2 = code2.reshape(O, G, GROUP_SIZE).astype(np.float32)
    return {"code1": code1[:, :I], "code2": code2[:, :I],
            "alpha1": alpha1, "alpha2": alpha2, "row_bias": beta}


def _quantize_v6_rows(W):
    """Vocab6 bank: scale = absmax(group)/31, codes in [-31, 31]."""
    W = W.astype(np.float32)
    O, I = W.shape
    G = (I + GROUP_SIZE - 1) // GROUP_SIZE
    I_pad = G * GROUP_SIZE
    if I_pad != I:
        W = np.pad(W, ((0, 0), (0, I_pad - I)))
    g = W.reshape(O, G, GROUP_SIZE)
    scale = np.abs(g).max(axis=2) / np.float32(V6_LEVELS)
    scale = np.maximum(scale, np.float32(1e-12)).astype(np.float32)
    code = np.clip(np.round(g / scale[:, :, None]),
                   -V6_LEVELS, V6_LEVELS).astype(np.int8).reshape(O, I_pad)
    return {"v6code": code[:, :I], "v6scale": scale}


def _chunk_rows(W, max_elems=1 << 19):
    """Yield row blocks of W with at most ~max_elems elements each."""
    rows = max(1, max_elems // max(1, W.shape[1]))
    for i in range(0, W.shape[0], rows):
        yield W[i:i + rows]


def quantize_t2(W):
    """quantize_t2 over row chunks (identical math, bounded memory)."""
    parts = [_quantize_t2_rows(b) for b in _chunk_rows(W)]
    if len(parts) == 1:
        return parts[0]
    return {k: np.concatenate([p[k] for p in parts], axis=0)
            for k in parts[0]}


def quantize_v6(W):
    """quantize_v6 over row chunks (identical math, bounded memory)."""
    parts = [_quantize_v6_rows(b) for b in _chunk_rows(W)]
    if len(parts) == 1:
        return parts[0]
    return {k: np.concatenate([p[k] for p in parts], axis=0)
            for k in parts[0]}


def _pack_chunked(pack_fn, codes, G):
    padded = _pad_columns(codes, G)
    return b"".join(pack_fn(block) for block in _chunk_rows(padded))


def t2_blob(bank):
    G = bank["alpha1"].shape[1]
    blob = _pack_chunked(_pack_codes_trit, bank["code1"], G)
    blob += _pack_chunked(_pack_codes_trit, bank["code2"], G)
    blob += bank["alpha1"].astype(np.float16).astype("<f2").tobytes(order="C")
    blob += bank["alpha2"].astype(np.float16).astype("<f2").tobytes(order="C")
    blob += bank["row_bias"].astype(np.float16).astype("<f2").tobytes(order="C")
    return blob


def v6_blob(bank):
    G = bank["v6scale"].shape[1]
    blob = _pack_chunked(_pack_codes_v6, bank["v6code"], G)
    blob += bank["v6scale"].astype(np.float16).astype("<f2").tobytes(order="C")
    return blob


def stored_t2(bank):
    return {"code1": bank["code1"], "code2": bank["code2"],
            "alpha1": bank["alpha1"].astype(np.float16).astype(np.float32),
            "alpha2": bank["alpha2"].astype(np.float16).astype(np.float32),
            "row_bias": bank["row_bias"].astype(np.float16).astype(np.float32)}


def stored_v6(bank):
    return {"v6code": bank["v6code"],
            "v6scale": bank["v6scale"].astype(np.float16).astype(np.float32)}


# --- tokenizer -------------------------------------------------------------

def tokenizer_metadata(model_dir, config):
    """GGUF tokenizer metadata from tokenizer.json, or None.

    Byte-level BPE (Qwen family): model.vocab token->id, model.merges,
    added_tokens become CONTROL (special) or USER_DEFINED. The
    pre-tokenizer name follows the model family: qwen2 for Qwen2/3.
    """
    path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        tok = json.load(f)
    model = tok.get("model", {})
    if model.get("type") != "BPE":
        return None
    vocab = model.get("vocab", {})
    if not vocab:
        return None
    added = {a["content"]: a for a in tok.get("added_tokens", [])}
    n_vocab = config.get("vocab_size") or (
        max(list(vocab.values()) + [a["id"] for a in added.values()]) + 1)
    tokens = [""] * n_vocab
    types = [1] * n_vocab  # NORMAL
    for text, tid in vocab.items():
        if 0 <= tid < n_vocab:
            tokens[tid] = text
    for text, a in added.items():
        tid = a["id"]
        if 0 <= tid < n_vocab:
            tokens[tid] = text
            types[tid] = 3 if a.get("special") else 4  # CONTROL / USER_DEFINED
    for i in range(n_vocab):
        if not tokens[i]:
            tokens[i] = f"[PAD{i}]"
            types[i] = 5  # UNUSED
    merges = []
    for m in model.get("merges", []):
        merges.append(m if isinstance(m, str) else " ".join(m))
    meta = [
        ("tokenizer.ggml.model", MT_STRING, _s("gpt2")),
        ("tokenizer.ggml.pre_tokenizer", MT_STRING, _s("qwen2")),
        ("tokenizer.ggml.tokens", MT_ARRAY, _arr_str(tokens)),
        ("tokenizer.ggml.scores", MT_ARRAY, _arr_f32([0.0] * n_vocab)),
        ("tokenizer.ggml.token_type", MT_ARRAY, _arr_i32(types)),
        ("tokenizer.ggml.merges", MT_ARRAY, _arr_str(merges)),
    ]
    # bos/eos: generation_config.json first, then config.json.
    gen = {}
    gen_path = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(gen_path):
        with open(gen_path) as f:
            gen = json.load(f)
    bos = gen.get("bos_token_id", config.get("bos_token_id"))
    eos = gen.get("eos_token_id", config.get("eos_token_id"))
    if isinstance(eos, list):
        eos = eos[0] if eos else None
    if isinstance(bos, int):
        meta.append(("tokenizer.ggml.bos_token_id", MT_UINT32, _u32(bos)))
    if isinstance(eos, int):
        meta.append(("tokenizer.ggml.eos_token_id", MT_UINT32, _u32(eos)))
    meta.append(("tokenizer.ggml.add_bos_token", 7, _bool(False)))
    meta.append(("tokenizer.ggml.add_eos_token", 7, _bool(False)))
    return meta, n_vocab


# --- Qwen3 mapping ---------------------------------------------------------

def build_qwen3(config, weights, model_dir, model_name,
                keep_banks=True, spool_dir=None):
    n_embd = config["hidden_size"]
    n_layer = config["num_hidden_layers"]
    n_head = config["num_attention_heads"]
    n_head_kv = config["num_key_value_heads"]
    n_ff = config["intermediate_size"]
    head_dim = config.get("head_dim", n_embd // n_head)
    eps = config.get("rms_norm_eps", 1e-6)
    rope_theta = config.get("rope_theta", 10000.0)
    ctx = config.get("max_position_embeddings", 4096)
    tied = bool(config.get("tie_word_embeddings", False))

    tensors = []   # (name, type_id, dims, blob)
    banks = {}     # stored banks for the npz sidecar
    f32t = {}
    stats = {"body_params": 0, "body_bits": 0,
             "vocab_params": 0, "vocab_bits": 0}

    def need(name):
        if name not in weights:
            raise BuildError(f"checkpoint is missing {name}")
        return weights[name]

    # Spool fingerprint (bug hunt 2026-12-25): resume must never
    # reuse blobs from a different checkpoint or grid setting.
    _fp = hashlib.sha256()
    _fp.update(os.path.abspath(model_dir).encode())
    _fp.update(json.dumps(config, sort_keys=True).encode())
    _fp.update(b"fast" if os.environ.get("SDT_FAST_GRID") else b"full")
    if hasattr(weights, "_entries"):
        for _path in sorted({e[0] for e in weights._entries.values()}):
            _st = os.stat(_path)
            _fp.update(f"{_path}:{_st.st_size}:{_st.st_mtime_ns}".encode())
    spool_tag = _fp.hexdigest()[:12]

    def spool_path(key):
        safe = "".join(c if c.isalnum() or c in "._-" else "_"
                       for c in key)
        return os.path.join(spool_dir, f".sdt-spool-{spool_tag}-" + safe)

    def spool(blob, key):
        """Write blob to a deterministic spool file (tmp + rename so
        a killed build never leaves a partial blob under the final
        name); return ('file', path, size). Keeps accumulated tensor
        blobs out of RAM on big models, and lets a restarted build
        reuse finished tensors via spool_resume()."""
        if spool_dir is None:
            return blob
        path = spool_path(key)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, path)
        return ("file", path, len(blob))

    def spool_resume(key, expect_size):
        """Finished spool blob from an earlier interrupted build."""
        if spool_dir is None or keep_banks:
            return None
        path = spool_path(key)
        if os.path.isfile(path) and os.path.getsize(path) == expect_size:
            return ("file", path, expect_size)
        return None

    def blob_len(blob):
        return blob[2] if isinstance(blob, tuple) else len(blob)

    def check_shape(src, expect):
        if expect is None:
            return
        got = tuple(weights.shape(src)) if hasattr(weights, "shape") else tuple(need(src).shape)
        if got != tuple(expect):
            raise BuildError(f"{src}: shape {got} != config {tuple(expect)}")

    def add_t2(name, src, expect=None):
        if src not in weights:
            raise BuildError(f"checkpoint is missing {src}")
        check_shape(src, expect)
        O_r, I_r = (weights.shape(src) if hasattr(weights, "shape")
                    else need(src).shape)
        G_r = (I_r + GROUP_SIZE - 1) // GROUP_SIZE
        resumed = spool_resume(name, O_r * G_r * 56 + O_r * 2)
        if resumed is not None:
            tensors.append((name, SDT_T2,
                            [((I_r + 127) // 128) * 128, O_r], resumed))
            stats["body_params"] += O_r * I_r
            stats["body_bits"] += blob_len(resumed) * 8
            return
        if keep_banks or not hasattr(weights, "row_blocks"):
            W = need(src)
            bank = quantize_t2(W)
            blob = spool(t2_blob(bank), name)
            O, I = W.shape
            if keep_banks:
                banks[name] = stored_t2(bank)
        else:
            if src not in weights:
                raise BuildError(f"checkpoint is missing {src}")
            O, I = weights.shape(src)
            G = (I + GROUP_SIZE - 1) // GROUP_SIZE
            sec1, sec2, seca1, seca2, secb = [], [], [], [], []
            for _, block in weights.row_blocks(src):
                bank = _quantize_t2_rows(block)
                sec1.append(_pack_chunked(_pack_codes_trit,
                                          bank["code1"], G))
                sec2.append(_pack_chunked(_pack_codes_trit,
                                          bank["code2"], G))
                seca1.append(bank["alpha1"].astype(np.float16)
                             .astype("<f2").tobytes(order="C"))
                seca2.append(bank["alpha2"].astype(np.float16)
                             .astype("<f2").tobytes(order="C"))
                secb.append(bank["row_bias"].astype(np.float16)
                            .astype("<f2").tobytes(order="C"))
            blob = spool(b"".join(sec1 + sec2 + seca1 + seca2 + secb), name)
        tensors.append((name, SDT_T2, [((I + 127) // 128) * 128, O], blob))
        stats["body_params"] += O * I
        stats["body_bits"] += blob_len(blob) * 8

    def add_v6(name, src, expect=None):
        if src not in weights:
            raise BuildError(f"checkpoint is missing {src}")
        check_shape(src, expect)
        O_r, I_r = (weights.shape(src) if hasattr(weights, "shape")
                    else need(src).shape)
        G_r = (I_r + GROUP_SIZE - 1) // GROUP_SIZE
        resumed = spool_resume(name, O_r * G_r * 98)
        if resumed is not None:
            tensors.append((name, SDT_V6,
                            [((I_r + 127) // 128) * 128, O_r], resumed))
            stats["vocab_params"] += O_r * I_r
            stats["vocab_bits"] += blob_len(resumed) * 8
            return
        if keep_banks or not hasattr(weights, "row_blocks"):
            W = need(src)
            bank = quantize_v6(W)
            blob = spool(v6_blob(bank), name)
            O, I = W.shape
            if keep_banks:
                banks[name] = stored_v6(bank)
        else:
            if src not in weights:
                raise BuildError(f"checkpoint is missing {src}")
            O, I = weights.shape(src)
            G = (I + GROUP_SIZE - 1) // GROUP_SIZE
            secc, secs = [], []
            for _, block in weights.row_blocks(src):
                bank = _quantize_v6_rows(block)
                secc.append(_pack_chunked(_pack_codes_v6,
                                          bank["v6code"], G))
                secs.append(bank["v6scale"].astype(np.float16)
                            .astype("<f2").tobytes(order="C"))
            blob = spool(b"".join(secc + secs), name)
        tensors.append((name, SDT_V6, [((I + 127) // 128) * 128, O], blob))
        stats["vocab_params"] += O * I
        stats["vocab_bits"] += blob_len(blob) * 8

    def add_f32(name, arr, expect=None):
        if expect is not None and tuple(arr.shape) != tuple(expect):
            raise BuildError(f"{name}: shape {arr.shape} != config {tuple(expect)}")
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, GGML_F32, list(reversed(arr.shape)),
                        arr.tobytes(order="C")))
        f32t[name] = arr

    if "model.embed_tokens.weight" not in weights:
        raise BuildError("checkpoint is missing model.embed_tokens.weight")
    n_vocab = (weights.shape("model.embed_tokens.weight")[0]
               if hasattr(weights, "shape")
               else need("model.embed_tokens.weight").shape[0])
    add_v6("token_embd.weight", "model.embed_tokens.weight", (n_vocab, n_embd))
    add_f32("output_norm.weight", need("model.norm.weight"), (n_embd,))
    if not tied:
        if "lm_head.weight" not in weights:
            raise BuildError("untied model is missing lm_head.weight")
        add_v6("output.weight", "lm_head.weight", (n_vocab, n_embd))
    # Tied: no output.weight; llama.cpp duplicates token_embd (vocab6
    # vec_dot serves the head). output_sdt_b stays absent.

    for il in range(n_layer):
        p = f"model.layers.{il}."
        q = f"blk.{il}."
        add_f32(q + "attn_norm.weight", need(p + "input_layernorm.weight"), (n_embd,))
        if p + "self_attn.q_norm.weight" in weights:
            add_f32(q + "attn_q_norm.weight",
                    weights[p + "self_attn.q_norm.weight"], (head_dim,))
            add_f32(q + "attn_k_norm.weight",
                    weights[p + "self_attn.k_norm.weight"], (head_dim,))
        add_f32(q + "ffn_norm.weight",
                need(p + "post_attention_layernorm.weight"), (n_embd,))
        add_t2(q + "attn_q.weight", p + "self_attn.q_proj.weight", (n_head * head_dim, n_embd))
        add_t2(q + "attn_k.weight", p + "self_attn.k_proj.weight", (n_head_kv * head_dim, n_embd))
        add_t2(q + "attn_v.weight", p + "self_attn.v_proj.weight", (n_head_kv * head_dim, n_embd))
        add_t2(q + "attn_output.weight", p + "self_attn.o_proj.weight", (n_embd, n_head * head_dim))
        add_t2(q + "ffn_gate.weight", p + "mlp.gate_proj.weight", (n_ff, n_embd))
        add_t2(q + "ffn_up.weight", p + "mlp.up_proj.weight", (n_ff, n_embd))
        add_t2(q + "ffn_down.weight", p + "mlp.down_proj.weight", (n_embd, n_ff))

    cols_list = [t[2][0] for t in tensors]
    metadata = [
        ("general.architecture", MT_STRING, _s("qwen3")),
        ("general.name", MT_STRING, _s(model_name)),
        ("general.alignment", MT_UINT32, _u32(ALIGNMENT)),
        ("general.file_type", MT_UINT32, _u32(45)),
        ("qwen3.context_length", MT_UINT32, _u32(ctx)),
        ("qwen3.embedding_length", MT_UINT32, _u32(n_embd)),
        ("qwen3.block_count", MT_UINT32, _u32(n_layer)),
        ("qwen3.feed_forward_length", MT_UINT32, _u32(n_ff)),
        ("qwen3.attention.head_count", MT_UINT32, _u32(n_head)),
        ("qwen3.attention.head_count_kv", MT_UINT32, _u32(n_head_kv)),
        ("qwen3.attention.layer_norm_rms_epsilon", MT_FLOAT32, _f32(eps)),
        ("qwen3.rope.freq_base", MT_FLOAT32, _f32(rope_theta)),
        ("qwen3.rope.dimension_count", MT_UINT32, _u32(head_dim)),
        ("qwen3.vocab_size", MT_UINT32, _u32(n_vocab)),
        ("sdt.format_version", MT_UINT32, _u32(3)),
        ("sdt.group_size", MT_UINT32, _u32(GROUP_SIZE)),
        ("sdt.packing", MT_STRING, _s("trit")),
        ("sdt.source", MT_STRING,
         _s("sdt_build_model PTQ (full T2 + vocab6)")),
        ("sdt.cols", MT_ARRAY, _arr_u64(cols_list)),
    ]
    tok = tokenizer_metadata(model_dir, config)
    if tok is not None:
        meta_tok, tok_vocab = tok
        if tok_vocab != n_vocab:
            raise BuildError(
                f"tokenizer vocab {tok_vocab} != embedding rows {n_vocab}")
        metadata += meta_tok
    else:
        metadata.append(("tokenizer.ggml.model", MT_STRING, _s("no_vocab")))
        print("warning: no usable tokenizer.json; writing no_vocab "
              "(server text prompts will not work)", file=sys.stderr)
    cfg = [n_embd, n_layer, n_head, n_head_kv, n_ff, n_vocab, head_dim]
    return tensors, metadata, banks, f32t, cfg, stats


def write_gguf(tensors, metadata, output_path):
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata))
    meta_bytes = _gguf_metadata(metadata)
    info_blobs = []
    for name, type_id, dims, blob in tensors:
        info = _gguf_string(name)
        info += struct.pack("<I", len(dims))
        for d in dims:
            info += struct.pack("<Q", d)
        info += struct.pack("<I", type_id)
        info += struct.pack("<Q", 0)
        info_blobs.append(info)
    infos_len = sum(len(b) for b in info_blobs)
    data_start = len(header) + len(meta_bytes) + infos_len
    data_start = (data_start + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    def _blen(blob):
        return blob[2] if isinstance(blob, tuple) else len(blob)

    offsets = []
    offset = 0
    for (_, _, _, blob) in tensors:
        offset = (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        offsets.append(offset)
        offset += _blen(blob)
    infos = b"".join(info[:-8] + struct.pack("<Q", off)
                     for info, off in zip(info_blobs, offsets))
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(meta_bytes)
        f.write(infos)
        f.write(b"\x00" * (data_start - f.tell()))
        written = 0
        for (_, _, _, blob), off in zip(tensors, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            if isinstance(blob, tuple):
                with open(blob[1], "rb") as sf:
                    while True:
                        chunk = sf.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                os.unlink(blob[1])
            else:
                f.write(blob)
            written += _blen(blob)
    return data_start + offset


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True,
                    help="HF checkpoint directory (config + safetensors)")
    ap.add_argument("--output", required=True, help="output .gguf file")
    ap.add_argument("--npz", default=None,
                    help="optional verification sidecar (banks + F32)")
    ap.add_argument("--name", default=None, help="model name metadata")
    args = ap.parse_args(argv)

    config, weights = load_checkpoint(args.model_dir)
    model_type = config.get("model_type", "")
    if model_type != "qwen3":
        raise BuildError(
            f"unsupported model_type {model_type!r} (only qwen3 so far)")
    name = args.name or os.path.basename(
        os.path.abspath(args.model_dir)) + "-sdt"
    tensors, metadata, banks, f32t, cfg, stats = build_qwen3(
        config, weights, args.model_dir, name,
        keep_banks=bool(args.npz),
        spool_dir=(None if os.environ.get("SDT_NO_SPOOL")
                   else os.path.dirname(os.path.abspath(args.output))))
    n_bytes = write_gguf(tensors, metadata, args.output)
    if args.npz:
        save = {}
        for tname, bank in banks.items():
            for k, v in bank.items():
                save[f"{tname}.{k}"] = v
        for tname, arr in f32t.items():
            save[f"F32:{tname}"] = arr
        save["__config__"] = np.array(cfg, dtype=np.int64)
        np.savez(args.npz, **save)
    body_bpw = stats["body_bits"] / stats["body_params"]
    vocab_bpw = stats["vocab_bits"] / stats["vocab_params"]
    total_params = stats["body_params"] + stats["vocab_params"]
    total_bpw = (stats["body_bits"] + stats["vocab_bits"]) / total_params
    print(json.dumps({
        "model": name,
        "tensors": len(tensors),
        "body_params": stats["body_params"],
        "body_bpw": round(body_bpw, 4),
        "vocab_params": stats["vocab_params"],
        "vocab_bpw": round(vocab_bpw, 4),
        "total_bpw": round(total_bpw, 4),
        "file_bytes": n_bytes,
        "quantizer": "PTQ joint grid (no calibration); trained-scale "
                     "banks go through sdt_export.py",
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
