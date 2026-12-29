#!/usr/bin/env python3
"""Build a tiny synthetic Qwen3 model with SDT-quantized linears.

Writes a mixed GGUF v3 file: SDT tensors (types 1000/1001) for every
linear (q/k/v/o, gate/up/down, lm_head) and F32 tensors for the token
embedding and all norms. Also writes an .npz with the exact stored
banks (fp16-cast scales, as in the file) plus the F32 tensors, so the
Python reference forward (utils/test_e2e.py) can reproduce the model
bit-for-bit from the same numbers llama.cpp reads.

Tiny config (all linear input dims are multiples of 128, so no column
padding is needed; the model path requires exact shape matches):
  n_embd=128, n_layer=2, n_head=4, n_head_kv=2, n_ff=256,
  n_vocab=256, head_dim=32, rope_theta=10000, eps=1e-6.

Layer mix (exercises every SDT path):
  layer 0: all linears T2 tied (ratio 1/3 -> 9-level path)
  layer 1: all linears T2 free (ratio 0.38), except attn_v which is T1
  lm_head: T2 tied

Usage:
    python3 utils/sdt_make_tiny_qwen3.py --output model.gguf --npz model.npz
"""
import argparse
import json
import struct
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sdt_export import (
    ALIGNMENT, GROUP_SIZE, SDT_T1, SDT_T2, SDT_V6, SDT_I4, SDT_I8,
    SDT_RCO, SDT_T1R, SDT_T2R, SDT_V6R, V6_LEVELS, _arr_u64,
    _f32, _gguf_metadata, _gguf_string, _pack_codes_trit, _pack_codes_v6,
    _pad_columns, _rans_encode, _rco_blob, _s, _u32,
    MT_ARRAY, MT_FLOAT32, MT_STRING, MT_UINT32,
)

N_EMBD = 128
N_LAYER = 2
N_HEAD = 4
N_HEAD_KV = 2
N_FF = 256
N_VOCAB = 256
HEAD_DIM = 32
ROPE_THETA = 10000.0
EPS = 1e-6
CTX = 512

GGML_F32 = 0


def quantize_sdt(W, t2=True, ratio=1.0 / 3.0, beta_scale=0.005, rng=None):
    """W: float32 [O, I] (I multiple of 128) -> SDT bank dict.

    alpha1 = per-(row, group) max|W|; code1 = clip(round(W/alpha1)).
    T2: alpha2 = ratio * alpha1; code2 = clip(round(residual/alpha2)).
    row_bias ~ N(0, beta_scale). The bank is what the file stores
    (after the fp16 cast in the writer); the reference dequantizes
    from the stored values.
    """
    W = W.astype(np.float32)
    O, I = W.shape
    assert I % GROUP_SIZE == 0
    G = I // GROUP_SIZE
    code1 = np.zeros_like(W, dtype=np.int8)
    alpha1 = np.zeros((O, G), dtype=np.float32)
    for g in range(G):
        blk = W[:, g * GROUP_SIZE:(g + 1) * GROUP_SIZE]
        a1 = np.abs(blk).max(axis=1).astype(np.float32)
        a1 = np.where(a1 == 0, np.float32(1.0), a1)
        alpha1[:, g] = a1
        code1[:, g * GROUP_SIZE:(g + 1) * GROUP_SIZE] = np.clip(
            np.round(blk / a1[:, None]), -1, 1).astype(np.int8)
    bank = {"code1": code1, "alpha1": alpha1}
    if t2:
        a1e = np.repeat(alpha1, GROUP_SIZE, axis=1)
        resid = W - code1.astype(np.float32) * a1e
        alpha2 = (alpha1 * np.float32(ratio)).astype(np.float32)
        a2e = np.repeat(alpha2, GROUP_SIZE, axis=1)
        code2 = np.clip(np.round(resid / a2e), -1, 1).astype(np.int8)
        bank["code2"] = code2
        bank["alpha2"] = alpha2
    bank["row_bias"] = rng.normal(0.0, beta_scale, size=O).astype(np.float32)
    return bank


def sdt_blob(bank, entropy=False):
    """Pack one bank to a file blob (trit or rANS, fp16 scales)."""
    kind_t2 = "code2" in bank
    code1 = _pad_columns(bank["code1"], bank["alpha1"].shape[1])
    if entropy:
        blob = _rans_encode((code1.astype(np.int64) + 1).reshape(-1), 3)
    else:
        blob = _pack_codes_trit(code1)
    if kind_t2:
        code2 = _pad_columns(bank["code2"], bank["alpha1"].shape[1])
        if entropy:
            blob += _rans_encode((code2.astype(np.int64) + 1).reshape(-1), 3)
        else:
            blob += _pack_codes_trit(code2)
    a1h = bank["alpha1"].astype(np.float16)
    blob += a1h.astype("<f2").tobytes(order="C")
    if kind_t2:
        if abs(float(bank["alpha2"][0, 0] / bank["alpha1"][0, 0]) - 1.0 / 3.0) < 1e-6:
            # Tied: closest fp16 to a 1/3 ratio against stored alpha1.
            a2h = (a1h.astype(np.float32) / 3.0).astype(np.float16)
        else:
            a2h = bank["alpha2"].astype(np.float16)
        blob += a2h.astype("<f2").tobytes(order="C")
    bh = bank["row_bias"].astype(np.float16)
    blob += bh.astype("<f2").tobytes(order="C")
    if entropy:
        return blob, SDT_T2R if kind_t2 else SDT_T1R
    return blob, SDT_T2 if kind_t2 else SDT_T1


def quantize_v6(W):
    """W: float32 [O, I] (I multiple of 128) -> vocab6 bank dict.

    Research contract (fake_quant_vocab): per (row, group)
    scale = absmax/31, code = clamp(round(W/scale), -31, 31).
    """
    W = W.astype(np.float32)
    O, I = W.shape
    assert I % GROUP_SIZE == 0
    G = I // GROUP_SIZE
    g = W.reshape(O, G, GROUP_SIZE)
    scale = np.abs(g).max(axis=2) / np.float32(V6_LEVELS)
    scale = np.maximum(scale, np.float32(1e-12)).astype(np.float32)
    code = np.clip(np.round(g / scale[:, :, None]),
                   -V6_LEVELS, V6_LEVELS).astype(np.int8).reshape(O, I)
    return {"v6code": code, "v6scale": scale}


def v6_blob(bank, entropy=False):
    code = _pad_columns(bank["v6code"], bank["v6scale"].shape[1])
    if entropy:
        blob = _rans_encode((code.astype(np.int64) + 31).reshape(-1), 63)
    else:
        blob = _pack_codes_v6(code)
    blob += bank["v6scale"].astype(np.float16).astype("<f2").tobytes(order="C")
    return blob, SDT_V6R if entropy else SDT_V6



def quantize_int(W, levels):
    """Asym group128 INT4/INT8 (research definition):
    mn = group min, scale = (max-min)/(levels-1), codes unsigned."""
    W = W.astype(np.float32)
    O, I = W.shape
    assert I % GROUP_SIZE == 0
    G = I // GROUP_SIZE
    g = W.reshape(O, G, GROUP_SIZE)
    mn = g.min(axis=2)
    mx = g.max(axis=2)
    scale = np.maximum((mx - mn) / np.float32(levels - 1),
                       np.float32(1e-12)).astype(np.float32)
    code = np.clip(np.round((g - mn[:, :, None]) / scale[:, :, None]),
                   0, levels - 1).astype(np.int64).reshape(O, I)
    prefix = "i4" if levels == 16 else "i8"
    return {prefix + "code": code, prefix + "scale": scale,
            prefix + "min": mn.astype(np.float32)}


def int_blob(bank):
    prefix = "i4" if "i4code" in bank else "i8"
    code = bank[prefix + "code"]
    if prefix == "i4":
        nib = code.reshape(code.shape[0], -1, 2)
        blob = (nib[:, :, 0] | (nib[:, :, 1] << 4)).astype(np.uint8).tobytes()
    else:
        blob = code.astype(np.uint8).tobytes()
    blob += bank[prefix + "scale"].astype(np.float16).astype("<f2").tobytes(order="C")
    blob += bank[prefix + "min"].astype(np.float16).astype("<f2").tobytes(order="C")
    return blob, SDT_I4 if prefix == "i4" else SDT_I8


def stored_int_bank(bank):
    prefix = "i4" if "i4code" in bank else "i8"
    return {prefix + "code": bank[prefix + "code"],
            prefix + "scale": bank[prefix + "scale"].astype(np.float16).astype(np.float32),
            prefix + "min": bank[prefix + "min"].astype(np.float16).astype(np.float32)}


def stored_v6_bank(bank):
    return {"v6code": bank["v6code"],
            "v6scale": bank["v6scale"].astype(np.float16).astype(np.float32)}


def stored_bank(bank):
    """The exact values the file stores (fp16-cast scales)."""
    out = {"code1": bank["code1"]}
    a1h = bank["alpha1"].astype(np.float16).astype(np.float32)
    out["alpha1"] = a1h
    if "code2" in bank:
        out["code2"] = bank["code2"]
        if abs(float(bank["alpha2"][0, 0] / bank["alpha1"][0, 0]) - 1.0 / 3.0) < 1e-6:
            out["alpha2"] = (a1h / 3.0).astype(np.float16).astype(np.float32)
        else:
            out["alpha2"] = bank["alpha2"].astype(np.float16).astype(np.float32)
    out["row_bias"] = bank["row_bias"].astype(np.float16).astype(np.float32)
    return out


def _gpt2_byte_tokens():
    """GPT-2 bytes_to_unicode mapping: token text for each byte 0-255.

    Printable bytes map to themselves; the other 68 bytes map to
    codepoints 256..323. llama.cpp's BPE tokenizer looks a raw byte
    up through exactly this mapping (unicode_byte_to_utf8), so these
    256 tokens make any ASCII text tokenizable byte by byte.
    """
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def _arr_str(values):
    out = struct.pack("<IQ", MT_STRING, len(values))
    for v in values:
        out += _gguf_string(v)
    return out


def _arr_f32(values):
    return struct.pack("<IQ", MT_FLOAT32, len(values)) + b"".join(
        struct.pack("<f", v) for v in values)


def _arr_i32(values):
    return struct.pack("<IQ", 5, len(values)) + b"".join(
        struct.pack("<i", v) for v in values)


def _bool(v):
    return struct.pack("<B", 1 if v else 0)


# LLAMA_TOKEN_TYPE (include/llama.h): BYTE = 6, CONTROL = 3.
VOCAB_EOS_ID = 256  # "<|endoftext|>"


def build(seed=1234, vocab=False, vocab6=False, v4=False, tied9=False, head_i4=False, nibble9=False, packed=False, head_screen=False, i8_head=False):
    # With --vocab the model gets a minimal real BPE vocab (GPT-2 byte
    # tokens + one <|endoftext|>) so the server can tokenize text
    # prompts; without it the model keeps tokenizer "no_vocab" (the
    # Stage-4 e2e fixture). n_vocab grows by one in the vocab case.
    n_vocab = N_VOCAB + 1 if vocab else N_VOCAB
    rng = np.random.default_rng(seed)
    banks = {}   # name -> stored bank (for the reference)
    f32t = {}    # name -> float32 array (for the reference + file)
    tensors = []  # (name, type_id, dims [ne0, ne1...], blob bytes)

    def add_sdt(name, W, t2=True, ratio=1.0 / 3.0):
        bank = quantize_sdt(W, t2=t2, ratio=ratio, rng=rng)
        blob, tid = sdt_blob(bank, entropy=v4)
        O, I = W.shape
        tensors.append((name, tid, [I, O], blob))
        banks[name] = stored_bank(bank)
        if v4 and name == "blk.0.attn_q.weight":
            # RCO sparse corrections on top of the dual base.
            idx = np.array([0, 5, 130, 1000, O * I - 1], dtype=np.int64)
            val = np.array([0.01, -0.02, 0.03, -0.015, 0.025], dtype=np.float32)
            rbank = {"rco_idx": idx, "rco_val": val}
            tensors.append((name + ".rco", SDT_RCO, [I, O],
                            _rco_blob(name, rbank, O, I)))
            banks[name]["rco_idx"] = idx
            banks[name]["rco_val"] = val.astype(np.float16).astype(np.float32)

    def add_int(name, W, levels):
        bank = quantize_int(W, levels)
        blob, tid = int_blob(bank)
        O, I = W.shape
        tensors.append((name, tid, [I, O], blob))
        banks[name] = stored_int_bank(bank)

    def add_v6(name, W):
        bank = quantize_v6(W)
        blob, tid = v6_blob(bank, entropy=v4)
        O, I = W.shape
        tensors.append((name, tid, [I, O], blob))
        banks[name] = stored_v6_bank(bank)

    def add_f32(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        # GGUF dims are [ne0, ne1, ...] (ne0 fastest); a numpy (R, C)
        # array stores C-contiguous rows, i.e. ne0=C, ne1=R.
        tensors.append((name, GGML_F32, list(reversed(arr.shape)),
                        arr.tobytes(order="C")))
        f32t[name] = arr

    # Embeddings + output. Default: F32 embd, SDT lm_head. With
    # vocab6 (Stage 6 operating point): both are vocab6 tensors.
    embd_w = rng.normal(0, 0.05, size=(n_vocab, N_EMBD)).astype(np.float32)
    if vocab6:
        add_v6("token_embd.weight", embd_w)
    else:
        add_f32("token_embd.weight", embd_w)
    add_f32("output_norm.weight",
            (1.0 + rng.normal(0, 0.02, size=N_EMBD)).astype(np.float32))
    head_w = rng.normal(0, 0.05, size=(n_vocab, N_EMBD)).astype(np.float32)
    if i8_head:
        # Real elastic files store the asym6 head in an INT8
        # container (codes 0..63); packed converts it to V6P.
        add_int("output.weight", head_w, 64)
    elif vocab6:
        add_v6("output.weight", head_w)
    else:
        add_sdt("output.weight", head_w, t2=True, ratio=1.0 / 3.0)

    for il in range(N_LAYER):
        p = f"blk.{il}."
        add_f32(p + "attn_norm.weight",
                (1.0 + rng.normal(0, 0.02, size=N_EMBD)).astype(np.float32))
        add_f32(p + "attn_q_norm.weight",
                (1.0 + rng.normal(0, 0.02, size=HEAD_DIM)).astype(np.float32))
        add_f32(p + "attn_k_norm.weight",
                (1.0 + rng.normal(0, 0.02, size=HEAD_DIM)).astype(np.float32))
        add_f32(p + "ffn_norm.weight",
                (1.0 + rng.normal(0, 0.02, size=N_EMBD)).astype(np.float32))
        tied = il == 0
        ratio = 1.0 / 3.0 if tied else 0.38
        add_sdt(p + "attn_q.weight",
                rng.normal(0, 0.05, size=(N_EMBD, N_EMBD)).astype(np.float32),
                t2=True, ratio=ratio)
        add_sdt(p + "attn_k.weight",
                rng.normal(0, 0.05, size=(N_HEAD_KV * HEAD_DIM, N_EMBD)).astype(np.float32),
                t2=True, ratio=ratio)
        add_sdt(p + "attn_v.weight",
                rng.normal(0, 0.05, size=(N_HEAD_KV * HEAD_DIM, N_EMBD)).astype(np.float32),
                t2=tied, ratio=ratio)  # layer 0: T2 tied; layer 1: T1-only
        add_sdt(p + "attn_output.weight",
                rng.normal(0, 0.05, size=(N_EMBD, N_HEAD * HEAD_DIM)).astype(np.float32),
                t2=True, ratio=ratio)
        gate_w = rng.normal(0, 0.05, size=(N_FF, N_EMBD)).astype(np.float32)
        if v4 and il == 0:
            add_int(p + "ffn_gate.weight", gate_w, 16)
        else:
            add_sdt(p + "ffn_gate.weight", gate_w, t2=True, ratio=ratio)
        add_sdt(p + "ffn_up.weight",
                rng.normal(0, 0.05, size=(N_FF, N_EMBD)).astype(np.float32),
                t2=True, ratio=ratio)
        down_w = rng.normal(0, 0.05, size=(N_EMBD, N_FF)).astype(np.float32)
        if v4 and il == 1:
            add_int(p + "ffn_down.weight", down_w, 256)
        else:
            add_sdt(p + "ffn_down.weight", down_w, t2=True, ratio=ratio)

    cols_list = [t[2][0] for t in tensors]  # unpadded ne0 per tensor
    metadata = [
        ("general.architecture", MT_STRING, _s("qwen3")),
        ("general.name", MT_STRING, _s("tiny-qwen3-sdt")),
        ("general.alignment", MT_UINT32, _u32(ALIGNMENT)),
        ("general.file_type", MT_UINT32, _u32(44)),
        ("qwen3.context_length", MT_UINT32, _u32(CTX)),
        ("qwen3.embedding_length", MT_UINT32, _u32(N_EMBD)),
        ("qwen3.block_count", MT_UINT32, _u32(N_LAYER)),
        ("qwen3.feed_forward_length", MT_UINT32, _u32(N_FF)),
        ("qwen3.attention.head_count", MT_UINT32, _u32(N_HEAD)),
        ("qwen3.attention.head_count_kv", MT_UINT32, _u32(N_HEAD_KV)),
        ("qwen3.attention.layer_norm_rms_epsilon", MT_FLOAT32, _f32(EPS)),
        ("qwen3.rope.freq_base", MT_FLOAT32, _f32(ROPE_THETA)),
        ("qwen3.rope.dimension_count", MT_UINT32, _u32(HEAD_DIM)),
        ("qwen3.vocab_size", MT_UINT32, _u32(n_vocab)),
        ("tokenizer.ggml.model", MT_STRING,
         _s("gpt2" if vocab else "no_vocab")),
        ("sdt.format_version", MT_UINT32, _u32(4 if (v4 or i8_head) else 3 if vocab6 else 2)),
        ("sdt.group_size", MT_UINT32, _u32(GROUP_SIZE)),
        ("sdt.packing", MT_STRING, _s("rans" if v4 else "trit")),
        ("sdt.tied9", MT_UINT32, _u32(1 if tied9 else 0)),
        ("sdt.head_i4", MT_UINT32, _u32(1 if head_i4 else 0)),
        ("sdt.nibble9", MT_UINT32, _u32(1 if nibble9 else 0)),
        ("sdt.packed", MT_UINT32, _u32(1 if packed else 0)),
        ("sdt.head_screen", MT_UINT32, _u32(1 if head_screen else 0)),
        ("sdt.cols", MT_ARRAY, _arr_u64(cols_list)),
    ]
    if vocab:
        # Minimal real BPE vocab: 256 GPT-2 byte tokens + <|endoftext|>,
        # no merges (BPE with zero merges tokenizes byte by byte).
        # bos/eos are the endoftext token; no BOS/EOS is auto-added.
        tokens = _gpt2_byte_tokens() + ["<|endoftext|>"]
        metadata += [
            ("tokenizer.ggml.tokens", MT_ARRAY, _arr_str(tokens)),
            ("tokenizer.ggml.scores", MT_ARRAY, _arr_f32([0.0] * n_vocab)),
            # Byte tokens are NORMAL (1), not BYTE (6): this llama.cpp
            # token_to_byte() expects SPM-style "<0xXX>" text for BYTE
            # tokens and substr-crashes on GPT-2-style 1-char tokens,
            # while byte_to_token()/llama_decode_text() handle the
            # GPT-2 mapping through NORMAL tokens. CONTROL (3) for
            # <|endoftext|>.
            ("tokenizer.ggml.token_type", MT_ARRAY,
             _arr_i32([1] * N_VOCAB + [3])),
            ("tokenizer.ggml.merges", MT_ARRAY, _arr_str([])),
            ("tokenizer.ggml.bos_token_id", MT_UINT32, _u32(VOCAB_EOS_ID)),
            ("tokenizer.ggml.eos_token_id", MT_UINT32, _u32(VOCAB_EOS_ID)),
            ("tokenizer.ggml.add_bos_token", 7, _bool(False)),
            ("tokenizer.ggml.add_eos_token", 7, _bool(False)),
        ]
    return tensors, metadata, banks, f32t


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
    offset = 0
    infos = b""
    data = b""
    for (_, _, _, blob), info in zip(tensors, info_blobs):
        offset = (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        infos += info[:-8] + struct.pack("<Q", offset)
        data += b"\x00" * (offset - len(data))
        data += blob
        offset += len(blob)
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(meta_bytes)
        f.write(infos)
        f.write(b"\x00" * (data_start - f.tell()))
        f.write(data)
    return data_start + len(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, help="output .gguf file")
    ap.add_argument("--npz", required=True, help="output .npz with banks")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--vocab", action="store_true",
                    help="minimal real BPE vocab (GPT-2 byte tokens) "
                    "instead of no_vocab, for the server test")
    ap.add_argument("--tied9", action="store_true",
                    help="sdt.tied9 metadata: converter combines dual "
                         "planes into one 9-level nibble plane")
    ap.add_argument("--packed-i8-head", action="store_true",
                    help="packed fixture with the asym6 lm_head in an "
                         "INT8 container (real elastic file shape)")
    ap.add_argument("--packed", action="store_true",
                    help="sdt.packed metadata: resident packed kernel")
    ap.add_argument("--nibble9", action="store_true",
                    help="sdt.nibble9 metadata: exact pair-nibble kernel")
    ap.add_argument("--head-screen", action="store_true",
                    help="sdt.head_screen metadata: INT4 approx head "
                         "+ exact top-256 rerank (implies packed)")
    ap.add_argument("--head-i4", action="store_true",
                    help="sdt.head_i4 metadata: converter turns the "
                         "vocab6 lm_head into INT4")
    ap.add_argument("--v4", action="store_true",
                    help="format v4 fixture: INT4 gate, INT8 down, RCO "
                         "corrections, rANS entropy code sections")
    ap.add_argument("--vocab6", action="store_true",
                    help="embedding + lm_head as vocab6 tensors "
                    "(format v3, Stage 6 operating point)")
    args = ap.parse_args(argv)
    tensors, metadata, banks, f32t = build(seed=args.seed, vocab=args.vocab,
                                           vocab6=args.vocab6 or args.v4 or args.head_i4 or args.packed or args.head_screen or args.packed_i8_head,
                                           v4=args.v4, tied9=args.tied9, head_i4=args.head_i4, nibble9=args.nibble9, packed=args.packed or args.head_screen or args.packed_i8_head, head_screen=args.head_screen, i8_head=args.packed_i8_head)
    n_bytes = write_gguf(tensors, metadata, args.output)
    save = {}
    for name, bank in banks.items():
        for k, v in bank.items():
            save[f"{name}.{k}"] = v
    for name, arr in f32t.items():
        save[f"F32:{name}"] = arr
    n_vocab = N_VOCAB + 1 if args.vocab else N_VOCAB
    save["__head_i4__"] = np.array([1 if args.head_i4 else 0], dtype=np.int64)
    save["__tied9__"] = np.array([1 if args.tied9 else 0], dtype=np.int64)
    save["__config__"] = np.array([N_EMBD, N_LAYER, N_HEAD, N_HEAD_KV,
                                   N_FF, n_vocab, HEAD_DIM], dtype=np.int64)
    np.savez(args.npz, **save)
    n_sdt = sum(1 for t in tensors if t[1] in (SDT_T1, SDT_T2, SDT_V6))
    print(json.dumps({"tensors": len(tensors), "sdt_tensors": n_sdt,
                      "f32_tensors": len(tensors) - n_sdt,
                      "file_bytes": n_bytes}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
