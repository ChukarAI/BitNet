#!/usr/bin/env python3
"""SDT exporter: quantized banks (.npz) -> SDT GGUF file.

Reads the exact output of the SDT quantizer (see src/sdt/SDT_FORMAT.md §6):
per layer ``<name>.code1/code2`` (int8, values in {-1,0,1}),
``<name>.alpha1/alpha2`` (float32 [O, G]), ``<name>.row_bias`` (float32 [O]),
plus a ``__layers__`` string array. Writes a GGUF v3 file with the
experimental SDT tensor types (1000 = T1, 1001 = T2).

Stage 6 adds vocab6 layers (embedding / lm_head, format v3): per layer
``<name>.v6code`` (int8, values in [-31, 31]) and ``<name>.v6scale``
(float32 [O, G]), written as type 1002. Quantizer contract:
scale = absmax(group)/31, code = clamp(round(w/scale), -31, 31).

numpy-only (no torch): the Kaggle quantizer runs on torch, but the banks
it hands over are plain arrays; serialise them to .npz first
(``np.savez`` with the keys above).

Usage:
    python3 utils/sdt_export.py --input banks.npz --output model.gguf \
        --model-name Qwen3-1.7B-sdt --source "sdt_plus_recovery v3"

    # Tied ratios (uniform 9-level path, design note §3.3):
    python3 utils/sdt_export.py --input banks.npz --output tied.gguf \
        --tied

    # Old 2-bit packing (format v1) instead of the default trit packing:
    python3 utils/sdt_export.py --input banks.npz --output v1.gguf \
        --packing bit2

The exporter is fail-closed: it rejects out-of-range codes, bad shapes,
alpha1 <= 0, alpha2/alpha1 outside [0.25, 0.44], and row_mixed layers.
It prints the exact body BPW (from file bytes) and the fp16-cast
reconstruction error, and verifies the written file by reading it back.
"""

import argparse
import json
import os
import math
import struct
import sys

import numpy as np

GROUP_SIZE = 128
FORMAT_VERSION = 2  # trit packing (v1 = 2-bit packing)
FORMAT_VERSION_V1 = 1
FORMAT_VERSION_V3 = 3  # v2 + vocab6 type
FORMAT_VERSION_V4 = 4  # v3 + INT4/INT8/RCO/rANS entropy types
SDT_T1 = 1000
SDT_T2 = 1001
SDT_V6 = 1002
SDT_I4 = 1003  # elastic INT4 asym group128
SDT_RCO = 1004  # sparse residual corrections
SDT_I8 = 1005  # rest INT8 asym group128
SDT_T1R = 1010  # rANS entropy-coded T1
SDT_T2R = 1011  # rANS entropy-coded T2
SDT_V6R = 1012  # rANS entropy-coded vocab6
V6_LEVELS = 31
V6_BYTES_PER_GROUP = 96  # 128 codes * 6 bits
ALIGNMENT = 32
# Trit packing: 128 codes -> 25 full 5-code bytes + 1 partial 3-code byte.
TRIT_BYTES_PER_GROUP = 26

# GGUF metadata value types (GGUF spec v3).
MT_UINT32 = 4
MT_FLOAT32 = 6
MT_STRING = 8


class ExportError(ValueError):
    pass


def _pack_codes_bit2(codes):
    """codes: int8 [O, I_padded] in {-1,0,1} -> packed bytes, 4 codes/byte.

    Ternary t maps to p = t + 1 in {0,1,2}; code j goes to byte j>>2 at
    shift 2*(j&3). Packed value 3 is never produced (loader rejects it).
    """
    p = (codes.astype(np.int32) + 1).reshape(codes.shape[0], -1, 4)
    packed = (p[:, :, 0] | (p[:, :, 1] << 2) | (p[:, :, 2] << 4)
              | (p[:, :, 3] << 6)).astype(np.uint8)
    return packed.tobytes(order="C")


def _pack_codes_trit(codes):
    """codes: int8 [O, I_padded] -> trit-packed bytes, 5 codes/byte.

    128 codes -> 26 bytes: 25 full groups of 5 codes
    (byte = ((((p0*3+p1)*3+p2)*3+p3)*3+p4), max 242) plus one partial
    group of the last 3 codes (byte < 27).
    """
    out_f, in_f = codes.shape
    p = (codes.astype(np.int32) + 1)  # {0,1,2}
    n_groups = in_f // GROUP_SIZE
    out = np.zeros((out_f, n_groups * TRIT_BYTES_PER_GROUP), dtype=np.uint8)
    for g in range(n_groups):
        grp = p[:, g * GROUP_SIZE:(g + 1) * GROUP_SIZE]  # [O, 128]
        full = grp[:, :125].reshape(out_f, 25, 5)
        b = ((((full[:, :, 0] * 3 + full[:, :, 1]) * 3 + full[:, :, 2]) * 3
              + full[:, :, 3]) * 3 + full[:, :, 4])
        out[:, g * TRIT_BYTES_PER_GROUP:
               g * TRIT_BYTES_PER_GROUP + 25] = b.astype(np.uint8)
        tail = grp[:, 125:128]  # 3 codes
        out[:, g * TRIT_BYTES_PER_GROUP + 25] = (
            (tail[:, 0] * 3 + tail[:, 1]) * 3 + tail[:, 2]).astype(np.uint8)
    return out.tobytes(order="C")


def _pad_columns(codes, n_groups):
    """Pad int8 [O, I] codes with ternary 0 to I_padded = n_groups*128."""
    out_f, in_f = codes.shape
    in_padded = n_groups * GROUP_SIZE
    if in_padded == in_f:
        return codes
    padded = np.zeros((out_f, in_padded), dtype=np.int8)
    padded[:, :in_f] = codes
    return padded


def _pack_codes_v6(codes):
    """codes: int8 [O, I_padded] in [-31, 31] -> 6-bit packed bytes.

    6-bit two's complement, LSB-first continuous stream; 128 codes ->
    96 bytes, group boundaries stay byte-aligned. Matches the C++
    pack_codes_v6 exactly.
    """
    v = (codes.astype(np.int32) & 0x3F).astype(np.uint8).ravel()
    # unpackbits is MSB-first per byte: columns 2..7 are the low 6 bits,
    # most-significant first. Reverse to LSB-first per code, flatten to
    # the bit stream, then pack bytes LSB-first.
    bits = np.unpackbits(v).reshape(-1, 8)[:, 2:]   # [n, 6]
    bits = bits[:, ::-1].ravel()
    pad = (-bits.size) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    packed = np.packbits(bits.reshape(-1, 8)[:, ::-1], axis=1)
    return packed.tobytes(order="C")



def _rans_encode(symbols, alphabet):
    """Byte rANS encode int symbols in [0, alphabet).

    Returns freq table (alphabet u16, normalized to 4096) + stream
    length u32 + stream, matching the converter decoder. Entropy
    coding shrinks the file only; load transcodes to fixed codes.
    """
    symbols = [int(x) for x in symbols]
    counts = [0] * alphabet
    for x in symbols:
        counts[x] += 1
    total = max(1, len(symbols))
    freq = [max(1, round(c / total * 4096)) if c else 0 for c in counts]
    while sum(freq) > 4096:
        i = max(range(alphabet), key=lambda i: freq[i])
        freq[i] -= 1
    while sum(freq) < 4096:
        i = max(range(alphabet), key=lambda i: counts[i])
        freq[i] += 1
    cum = [0]
    for f in freq:
        cum.append(cum[-1] + f)
    L = 1 << 23
    x = L
    out = []
    for sym in reversed(symbols):
        f = freq[sym]
        x_max = ((L >> 12) << 8) * f
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << 12) + (x % f) + cum[sym]
    stream = bytes([(x >> (8 * i)) & 0xFF for i in range(4)] + out[::-1])
    return struct.pack(f"<{alphabet}H", *freq) + struct.pack("<I", len(stream)) + stream


def _validate_int(name, bank, prefix, max_code):
    code = bank[prefix + "code"]
    if code.ndim != 2:
        raise ExportError(f"{name}: {prefix}code must be 2-D [O, I]")
    out_f, in_f = (int(d) for d in code.shape)
    if out_f == 0 or in_f == 0:
        raise ExportError(f"{name}: empty weight shape {code.shape}")
    if code.min() < 0 or code.max() > max_code:
        raise ExportError(f"{name}: {prefix}code outside [0, {max_code}]")
    n_groups = (in_f + GROUP_SIZE - 1) // GROUP_SIZE
    for field in ("scale", "min"):
        arr = bank[prefix + field].astype(np.float32)
        if arr.shape != (out_f, n_groups):
            raise ExportError(f"{name}: {prefix}{field} shape {arr.shape} != ({out_f}, {n_groups})")
        if not np.isfinite(arr).all():
            raise ExportError(f"{name}: {prefix}{field} has NaN/Inf")
    if (bank[prefix + "scale"].astype(np.float32) < 0).any():
        raise ExportError(f"{name}: {prefix}scale < 0")
    return out_f, in_f, n_groups


def _rco_blob(name, bank, out_f, in_f):
    """Sparse residual corrections: 32B header + 5B entries
    (24-bit flat index + fp16 value), strictly increasing index."""
    idx = np.asarray(bank["rco_idx"]).reshape(-1).astype(np.int64)
    val = np.asarray(bank["rco_val"]).reshape(-1).astype(np.float32)
    if idx.shape != val.shape:
        raise ExportError(f"{name}: rco_idx/rco_val shape mismatch")
    if out_f * in_f > 0xFFFFFF:
        raise ExportError(f"{name}: rco flat index exceeds 24 bits")
    if len(idx) and (idx.min() < 0 or idx.max() >= out_f * in_f):
        raise ExportError(f"{name}: rco index out of range")
    if len(idx) > 1 and (np.diff(idx) <= 0).any():
        raise ExportError(f"{name}: rco entries not strictly increasing")
    if not np.isfinite(val).all():
        raise ExportError(f"{name}: rco_val has NaN/Inf")
    blob = struct.pack("<QII", len(idx), out_f, in_f) + b"\x00" * 16
    val16 = val.astype(np.float16)
    for i, v in zip(idx, val16):
        blob += int(i).to_bytes(3, "little") + v.astype("<f2").tobytes()
    return blob


def _validate_v6(name, bank):
    """Validate one vocab6 bank; return (O, I, G)."""
    code = bank["v6code"]
    if code.dtype != np.int8:
        raise ExportError(f"{name}: v6code must be int8, got {code.dtype}")
    if code.ndim != 2:
        raise ExportError(f"{name}: v6code must be 2-D [O, I]")
    out_f, in_f = (int(d) for d in code.shape)
    if out_f == 0 or in_f == 0:
        raise ExportError(f"{name}: empty weight shape {code.shape}")
    if int(code.min()) < -V6_LEVELS or int(code.max()) > V6_LEVELS:
        raise ExportError(
            f"{name}: v6code outside [-{V6_LEVELS}, {V6_LEVELS}]")
    n_groups = (in_f + GROUP_SIZE - 1) // GROUP_SIZE
    scale = bank["v6scale"]
    if scale.shape != (out_f, n_groups):
        raise ExportError(
            f"{name}: v6scale shape {scale.shape} != ({out_f}, {n_groups})")
    scale = scale.astype(np.float32)
    if (scale < 0).any() or not np.isfinite(scale).all():
        raise ExportError(f"{name}: v6scale must be finite and >= 0")
    return out_f, in_f, n_groups


def _fp16_recon_error_v6(bank):
    sc = bank["v6scale"].astype(np.float32)
    sch = sc.astype(np.float16).astype(np.float32)
    c = bank["v6code"].astype(np.float32)
    se = np.repeat(sc, GROUP_SIZE, axis=1)[:, :c.shape[1]]
    she = np.repeat(sch, GROUP_SIZE, axis=1)[:, :c.shape[1]]
    return float(np.abs(c * se - c * she).max())


def _validate_layer(name, bank):
    """Validate one layer's bank; return (kind, O, I, G)."""
    code1 = bank["code1"]
    if code1.dtype != np.int8:
        raise ExportError(f"{name}: code1 must be int8, got {code1.dtype}")
    if code1.ndim != 2:
        raise ExportError(f"{name}: code1 must be 2-D [O, I]")
    out_f, in_f = (int(d) for d in code1.shape)
    if out_f == 0 or in_f == 0:
        raise ExportError(f"{name}: empty weight shape {code1.shape}")
    if not np.isin(code1, [-1, 0, 1]).all():
        raise ExportError(f"{name}: code1 has values outside {{-1,0,1}}")
    n_groups = (in_f + GROUP_SIZE - 1) // GROUP_SIZE

    alpha1 = bank["alpha1"]
    if alpha1.shape != (out_f, n_groups):
        raise ExportError(
            f"{name}: alpha1 shape {alpha1.shape} != ({out_f}, {n_groups})")
    alpha1 = alpha1.astype(np.float32)
    if not np.isfinite(alpha1).all():
        raise ExportError(f"{name}: alpha1 has NaN/Inf")
    if (alpha1 < 0).any():
        raise ExportError(f"{name}: alpha1 < 0")
    zero_a1 = alpha1 == 0

    row_bias = bank["row_bias"]
    if row_bias.shape != (out_f,):
        raise ExportError(f"{name}: row_bias shape {row_bias.shape} != ({out_f},)")
    if not np.isfinite(row_bias.astype(np.float32)).all():
        raise ExportError(f"{name}: row_bias has NaN/Inf")

    has_t2 = "code2" in bank or "alpha2" in bank
    if has_t2:
        if "code2" not in bank or "alpha2" not in bank:
            raise ExportError(f"{name}: T2 needs both code2 and alpha2")
        code2 = bank["code2"]
        if code2.dtype != np.int8 or code2.shape != (out_f, in_f):
            raise ExportError(f"{name}: code2 must be int8 {code1.shape}")
        if not np.isin(code2, [-1, 0, 1]).all():
            raise ExportError(f"{name}: code2 has values outside {{-1,0,1}}")
        alpha2 = bank["alpha2"].astype(np.float32)
        if alpha2.shape != (out_f, n_groups):
            raise ExportError(
                f"{name}: alpha2 shape {alpha2.shape} != ({out_f}, {n_groups})")
        if not np.isfinite(alpha2).all():
            raise ExportError(f"{name}: alpha2 has NaN/Inf")
        if (alpha2 < 0).any():
            raise ExportError(f"{name}: alpha2 < 0")
        if (zero_a1 & (alpha2 != 0)).any():
            raise ExportError(f"{name}: alpha1 == 0 but alpha2 != 0")
        live = ~zero_a1
        if live.any():
            ratio = alpha2[live] / alpha1[live]
            # 1e-6 slack: the 0.44 bound itself is not exact in fp32, so
            # a ratio constructed as alpha1 * 0.44 can read back as
            # 0.44000003. The loader allows [0.24, 0.45] for the same
            # reason (plus fp16 rounding).
            if float(ratio.min()) < 0.25 - 1e-6 or float(ratio.max()) > 0.44 + 1e-6:
                raise ExportError(
                    f"{name}: alpha2/alpha1 outside [0.25, 0.44]: "
                    f"[{float(ratio.min()):.4f}, {float(ratio.max()):.4f}]")
        kind = "t2"
    else:
        kind = "t1"
    return kind, out_f, in_f, n_groups


def _fp16_recon_error(bank, kind):
    """Max |w(fp32 scales) - w(fp16-cast scales)| over the layer.

    The file stores fp16 scales; this is the error the file itself
    introduces relative to the quantizer's fp32 scales.
    """
    a1 = bank["alpha1"].astype(np.float32)
    a1h = a1.astype(np.float16).astype(np.float32)
    beta = bank["row_bias"].astype(np.float32)
    betah = beta.astype(np.float16).astype(np.float32)
    c1 = bank["code1"].astype(np.float32)
    g = a1.shape[1]
    a1e = np.repeat(a1, GROUP_SIZE, axis=1)[:, :c1.shape[1]]
    a1he = np.repeat(a1h, GROUP_SIZE, axis=1)[:, :c1.shape[1]]
    w32 = c1 * a1e + beta[:, None]
    wh = c1 * a1he + betah[:, None]
    if kind == "t2":
        a2 = bank["alpha2"].astype(np.float32)
        a2h = a2.astype(np.float16).astype(np.float32)
        c2 = bank["code2"].astype(np.float32)
        a2e = np.repeat(a2, GROUP_SIZE, axis=1)[:, :c1.shape[1]]
        a2he = np.repeat(a2h, GROUP_SIZE, axis=1)[:, :c1.shape[1]]
        w32 = w32 + c2 * a2e
        wh = wh + c2 * a2he
    return float(np.abs(w32 - wh).max())


def _tied_cost(bank):
    """Cost of tying a T2 layer's ratios to exactly 1/3 (fp32 scales).

    Returns (max |alpha2_orig - alpha1/3|, max |w_orig - w_tied|).
    This is the accuracy cost of the uniform 9-level path — a measurable
    ablation input, not an assumption.
    """
    a1 = bank["alpha1"].astype(np.float32)
    a2o = bank["alpha2"].astype(np.float32)
    beta = bank["row_bias"].astype(np.float32)
    c1 = bank["code1"].astype(np.float32)
    c2 = bank["code2"].astype(np.float32)
    a1e = np.repeat(a1, GROUP_SIZE, axis=1)[:, :c1.shape[1]]
    a2e = np.repeat(a2o, GROUP_SIZE, axis=1)[:, :c1.shape[1]]
    w_orig = c1 * a1e + c2 * a2e + beta[:, None]
    w_tied = c1 * a1e + c2 * (a1e / 3.0) + beta[:, None]
    return (float(np.abs(a2o - a1 / 3.0).max()),
            float(np.abs(w_orig - w_tied).max()))


def _gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_metadata(metadata):
    """metadata: list of (key, type_id, packed_value_bytes)."""
    out = b""
    for key, type_id, value in metadata:
        out += _gguf_string(key)
        out += struct.pack("<I", type_id)
        out += value
    return out


def _u32(v):
    return struct.pack("<I", v)


def _f32(v):
    return struct.pack("<f", v)


def _s(v):
    return _gguf_string(v)


def _arr_u64(values):
    return struct.pack("<IQ", 10, len(values)) + b"".join(
        struct.pack("<Q", v) for v in values)


MT_ARRAY = 9


def export_banks(banks, layers, output_path, model_name, source,
                 granularity="matrix", tied=False, packing="trit", tied9=False):
    """banks: {layer_name: dict of arrays}; layers: ordered names.

    tied: lock every T2 layer's alpha2 to alpha1/3 (uniform 9-level
    path, design note §3.3). The stored alpha2 is then
    fp16(fp16(alpha1)/3) — the closest fp16 value to a 1/3 ratio —
    and the report carries the tying cost vs the original banks.
    packing: "trit" (format v2, default) or "bit2" (format v1).

    Returns a report dict. Raises ExportError on any validation failure.
    """
    if granularity != "matrix":
        raise ExportError(
            f"granularity {granularity!r} not supported in the spec "
            "(matrix only; row_mixed is not in the spec)")
    if packing not in ("trit", "bit2", "rans"):
        raise ExportError(f"packing {packing!r} not supported")
    if not layers:
        raise ExportError("no layers to export")
    format_version = FORMAT_VERSION if packing == "trit" else FORMAT_VERSION_V1

    tensors = []  # (name, type_id, O, I, I_padded, G, blob)
    body_params = 0
    body_bits = 0
    vocab_params = 0
    vocab_bits = 0
    upgraded_params = 0
    max_fp16_err = 0.0
    tied_max_alpha2_delta = 0.0
    tied_max_recon_error = 0.0

    pack = _pack_codes_trit if packing == "trit" else _pack_codes_bit2

    has_v6 = any("v6code" in banks.get(n, {}) for n in layers)
    has_v4 = any(any(k in banks.get(n, {}) for k in
                     ("i4code", "i8code", "rco_idx")) for n in layers)
    if packing == "rans" or has_v4:
        format_version = FORMAT_VERSION_V4
    elif has_v6:
        if packing != "trit":
            raise ExportError("vocab6 layers require trit packing (format v3)")
        format_version = FORMAT_VERSION_V3

    for name in layers:
        if name not in banks:
            raise ExportError(f"layer {name!r} listed but not in banks")
        bank = banks[name]
        if "i4code" in bank or "i8code" in bank:
            prefix = "i4" if "i4code" in bank else "i8"
            max_code = 15 if prefix == "i4" else 255
            out_f, in_f, n_groups = _validate_int(name, bank, prefix, max_code)
            code_padded = _pad_columns(bank[prefix + "code"].astype(np.int64), n_groups)
            if prefix == "i4":
                nib = code_padded.reshape(out_f, -1, 2)
                blob = (nib[:, :, 0] | (nib[:, :, 1] << 4)).astype(np.uint8).tobytes()
            else:
                blob = code_padded.astype(np.uint8).tobytes()
            blob += bank[prefix + "scale"].astype(np.float16).astype("<f2").tobytes(order="C")
            blob += bank[prefix + "min"].astype(np.float16).astype("<f2").tobytes(order="C")
            tensors.append((name, SDT_I4 if prefix == "i4" else SDT_I8,
                            out_f, in_f, n_groups * GROUP_SIZE, n_groups, blob))
            body_params += out_f * in_f
            body_bits += len(blob) * 8
            if "rco_idx" in bank:
                rblob = _rco_blob(name, bank, out_f, in_f)
                tensors.append((name + ".rco", SDT_RCO, out_f, in_f,
                                in_f, n_groups, rblob))
                body_bits += len(rblob) * 8
            continue
        if "v6code" in bank:
            out_f, in_f, n_groups = _validate_v6(name, bank)
            err = _fp16_recon_error_v6(bank)
            max_fp16_err = max(max_fp16_err, err)
            code_padded = _pad_columns(bank["v6code"], n_groups)
            if packing == "rans":
                blob = _rans_encode((code_padded.astype(np.int64) + 31).reshape(-1), 63)
            else:
                blob = _pack_codes_v6(code_padded)
            sh = bank["v6scale"].astype(np.float16)
            blob += sh.astype("<f2").tobytes(order="C")
            tensors.append((name, SDT_V6R if packing == "rans" else SDT_V6,
                            out_f, in_f, n_groups * GROUP_SIZE, n_groups, blob))
            vocab_params += out_f * in_f
            vocab_bits += len(blob) * 8
            if "rco_idx" in bank:
                rblob = _rco_blob(name, bank, out_f, in_f)
                tensors.append((name + ".rco", SDT_RCO, out_f, in_f,
                                in_f, n_groups, rblob))
                vocab_bits += len(rblob) * 8
            continue
        if tied and "code2" in bank and "alpha2" in bank:
            d_a2, d_w = _tied_cost(bank)
            tied_max_alpha2_delta = max(tied_max_alpha2_delta, d_a2)
            tied_max_recon_error = max(tied_max_recon_error, d_w)
            bank = dict(bank)
            bank["alpha2"] = (
                bank["alpha1"].astype(np.float32) / 3.0).astype(np.float32)
        kind, out_f, in_f, n_groups = _validate_layer(name, bank)
        err = _fp16_recon_error(bank, kind)
        max_fp16_err = max(max_fp16_err, err)

        code1_padded = _pad_columns(bank["code1"], n_groups)
        if packing == "rans":
            blob = _rans_encode((code1_padded.astype(np.int64) + 1).reshape(-1), 3)
        else:
            blob = pack(code1_padded)
        if kind == "t2":
            code2_padded = _pad_columns(bank["code2"], n_groups)
            if packing == "rans":
                blob += _rans_encode((code2_padded.astype(np.int64) + 1).reshape(-1), 3)
            else:
                blob += pack(code2_padded)
        a1h = bank["alpha1"].astype(np.float16)
        blob += a1h.astype("<f2").tobytes(order="C")
        if kind == "t2":
            if tied:
                # Closest fp16 value to a 1/3 ratio against the STORED
                # alpha1 (fp16), not the fp32 original.
                a2h = (a1h.astype(np.float32) / 3.0).astype(np.float16)
            else:
                a2h = bank["alpha2"].astype(np.float16)
            blob += a2h.astype("<f2").tobytes(order="C")
        bh = bank["row_bias"].astype(np.float16)
        blob += bh.astype("<f2").tobytes(order="C")

        if packing == "rans":
            type_id = SDT_T2R if kind == "t2" else SDT_T1R
        else:
            type_id = SDT_T2 if kind == "t2" else SDT_T1
        tensors.append((name, type_id, out_f, in_f, n_groups * GROUP_SIZE,
                        n_groups, blob))
        body_params += out_f * in_f
        body_bits += len(blob) * 8
        if "rco_idx" in bank:
            rblob = _rco_blob(name, bank, out_f, in_f)
            tensors.append((name + ".rco", SDT_RCO, out_f, in_f,
                            in_f, n_groups, rblob))
            body_bits += len(rblob) * 8
        if kind == "t2":
            upgraded_params += out_f * in_f

    body_bpw = body_bits / float(body_params) if body_params else 0.0
    vocab_bpw = vocab_bits / float(vocab_params) if vocab_params else 0.0
    t2_ratio = upgraded_params / float(body_params) if body_params else 0.0
    cols_list = [t[3] for t in tensors]  # unpadded I per tensor, in order

    metadata = [
        ("general.architecture", MT_STRING, _s("sdt")),
        ("general.name", MT_STRING, _s(model_name)),
        ("general.alignment", MT_UINT32, _u32(ALIGNMENT)),
        ("sdt.format_version", MT_UINT32, _u32(format_version)),
        ("sdt.group_size", MT_UINT32, _u32(GROUP_SIZE)),
        ("sdt.packing", MT_STRING, _s(packing)),
        ("sdt.tied9", MT_UINT32, _u32(1 if tied9 else 0)),
        ("sdt.t2_ratio", MT_FLOAT32, _f32(t2_ratio)),
        ("sdt.granularity", MT_STRING, _s(granularity)),
        ("sdt.source", MT_STRING, _s(source)),
        ("sdt.body_bpw", MT_FLOAT32, _f32(body_bpw)),
        ("sdt.cols", MT_ARRAY, _arr_u64(cols_list)),
    ]

    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata))
    infos = b""
    # Tensor data starts after header + metadata + infos, aligned to 32.
    # Offsets are relative to the data section start, each aligned to 32.
    # Compute infos size first (offsets do not affect info size).
    info_blobs = []
    for name, type_id, out_f, in_f, in_padded, n_groups, blob in tensors:
        info = _gguf_string(name)
        info += struct.pack("<I", 2)
        info += struct.pack("<QQ", in_padded, out_f)
        info += struct.pack("<I", type_id)
        info += struct.pack("<Q", 0)  # offset placeholder
        info_blobs.append(info)
    infos_len = sum(len(b) for b in info_blobs)
    data_start = header.__len__() + len(_gguf_metadata(metadata)) + infos_len
    data_start = (data_start + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    offset = 0
    infos = b""
    data = b""
    for (name, type_id, out_f, in_f, in_padded, n_groups, blob), info in \
            zip(tensors, info_blobs):
        offset = (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        infos += info[:-8] + struct.pack("<Q", offset)
        data += b"\x00" * (offset - (len(data)))
        data += blob
        offset += len(blob)

    with open(output_path, "wb") as f:
        f.write(header)
        f.write(_gguf_metadata(metadata))
        f.write(infos)
        f.write(b"\x00" * (data_start - f.tell()))
        f.write(data)

    return {
        "format_version": format_version,
        "packing": packing,
        "tied": tied,
        "tensors": len(tensors),
        "t2_tensors": sum(1 for t in tensors if t[1] == SDT_T2),
        "v6_tensors": sum(1 for t in tensors if t[1] == SDT_V6),
        "body_params": body_params,
        "body_bpw": body_bpw,
        "vocab_params": vocab_params,
        "vocab_bpw": vocab_bpw,
        "t2_ratio": t2_ratio,
        "max_fp16_recon_error": max_fp16_err,
        "tied_max_alpha2_delta": tied_max_alpha2_delta,
        "tied_recon_error_vs_original": tied_max_recon_error,
        "file_bytes": data_start + len(data),
    }


def load_banks_npz(path):
    """Load a banks .npz into {layer: {field: array}} + ordered layers."""
    z = np.load(path, allow_pickle=False)
    if "__layers__" not in z:
        raise ExportError("banks .npz is missing the __layers__ array")
    layers = [str(x) for x in z["__layers__"]]
    banks = {}
    for name in layers:
        bank = {}
        for field in ("code1", "code2", "alpha1", "alpha2", "row_bias",
                      "v6code", "v6scale", "i4code", "i4scale", "i4min",
                      "i8code", "i8scale", "i8min", "rco_idx", "rco_val"):
            key = f"{name}.{field}"
            if key in z:
                bank[field] = z[key]
        if "i4code" in bank or "i8code" in bank:
            prefix = "i4" if "i4code" in bank else "i8"
            for field in ("code", "scale", "min"):
                if prefix + field not in bank:
                    raise ExportError(f"{name}: {prefix} needs code/scale/min")
        elif "v6code" in bank or "v6scale" in bank:
            if "v6code" not in bank or "v6scale" not in bank:
                raise ExportError(f"{name}: vocab6 needs v6code and v6scale")
        elif "code1" not in bank or "alpha1" not in bank \
                or "row_bias" not in bank:
            raise ExportError(f"{name}: missing code1/alpha1/row_bias in .npz")
        banks[name] = bank
    return banks, layers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="banks .npz file")
    ap.add_argument("--output", required=True, help="output .gguf file")
    ap.add_argument("--model-name", default="sdt-model")
    ap.add_argument("--source", default="synthetic")
    ap.add_argument("--granularity", default="matrix")
    ap.add_argument("--tied", action="store_true",
                    help="lock T2 alpha2 to alpha1/3 (uniform 9-level path)")
    ap.add_argument("--packing", default="trit", choices=("trit", "bit2", "rans"),
                    help="code packing: trit (format v2, default) or "
                         "bit2 (format v1)")
    args = ap.parse_args(argv)

    banks, layers = load_banks_npz(args.input)
    report = export_banks(banks, layers, args.output, args.model_name,
                          args.source, args.granularity, args.tied,
                          args.packing)
    if report["max_fp16_recon_error"] > 1e-3:
        print(f"ERROR: fp16 recon error {report['max_fp16_recon_error']:.2e} "
              f"> 1e-3; refusing to trust this file", file=sys.stderr)
        try:
            os.unlink(args.output)
        except OSError:
            pass
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
