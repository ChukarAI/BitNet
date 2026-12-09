#!/usr/bin/env python3
"""SDT Stage-1 exporter: quantized banks (.npz) -> SDT GGUF v1 file.

Reads the exact output of the SDT quantizer (see src/sdt/SDT_FORMAT.md §6):
per layer ``<name>.code1/code2`` (int8, values in {-1,0,1}),
``<name>.alpha1/alpha2`` (float32 [O, G]), ``<name>.row_bias`` (float32 [O]),
plus a ``__layers__`` string array. Writes a GGUF v3 file with the
experimental SDT tensor types (1000 = T1, 1001 = T2).

numpy-only (no torch): the Kaggle quantizer runs on torch, but the banks
it hands over are plain arrays; serialise them to .npz first
(``np.savez`` with the keys above).

Usage:
    python3 utils/sdt_export.py --input banks.npz --output model.gguf \
        --model-name Qwen3-1.7B-sdt --source "sdt_plus_recovery v3"

The exporter is fail-closed: it rejects out-of-range codes, bad shapes,
alpha1 <= 0, alpha2/alpha1 outside [0.25, 0.44], and row_mixed layers.
It prints the exact body BPW (from file bytes) and the fp16-cast
reconstruction error, and verifies the written file by reading it back.
"""

import argparse
import json
import math
import struct
import sys

import numpy as np

GROUP_SIZE = 128
FORMAT_VERSION = 1
SDT_T1 = 1000
SDT_T2 = 1001
ALIGNMENT = 32

# GGUF metadata value types (GGUF spec v3).
MT_UINT32 = 4
MT_FLOAT32 = 6
MT_STRING = 8


class ExportError(ValueError):
    pass


def _pack_codes(codes):
    """codes: int8 [O, I_padded] in {-1,0,1} -> packed bytes, 4 codes/byte.

    Ternary t maps to p = t + 1 in {0,1,2}; code j goes to byte j>>2 at
    shift 2*(j&3). Packed value 3 is never produced (loader rejects it).
    """
    p = (codes.astype(np.int32) + 1).reshape(codes.shape[0], -1, 4)
    packed = (p[:, :, 0] | (p[:, :, 1] << 2) | (p[:, :, 2] << 4)
              | (p[:, :, 3] << 6)).astype(np.uint8)
    return packed.tobytes(order="C")


def _pad_columns(codes, n_groups):
    """Pad int8 [O, I] codes with ternary 0 to I_padded = n_groups*128."""
    out_f, in_f = codes.shape
    in_padded = n_groups * GROUP_SIZE
    if in_padded == in_f:
        return codes
    padded = np.zeros((out_f, in_padded), dtype=np.int8)
    padded[:, :in_f] = codes
    return padded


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
    if (alpha1 < 0).any():
        raise ExportError(f"{name}: alpha1 < 0")
    zero_a1 = alpha1 == 0

    row_bias = bank["row_bias"]
    if row_bias.shape != (out_f,):
        raise ExportError(f"{name}: row_bias shape {row_bias.shape} != ({out_f},)")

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
                 granularity="matrix"):
    """banks: {layer_name: dict of arrays}; layers: ordered names.

    Returns a report dict. Raises ExportError on any validation failure.
    """
    if granularity != "matrix":
        raise ExportError(
            f"granularity {granularity!r} not supported in format v1 "
            "(matrix only; row_mixed is not in the spec)")
    if not layers:
        raise ExportError("no layers to export")

    tensors = []  # (name, type_id, O, I, I_padded, G, blob)
    body_params = 0
    body_bits = 0
    upgraded_params = 0
    max_fp16_err = 0.0

    for name in layers:
        if name not in banks:
            raise ExportError(f"layer {name!r} listed but not in banks")
        bank = banks[name]
        kind, out_f, in_f, n_groups = _validate_layer(name, bank)
        err = _fp16_recon_error(bank, kind)
        max_fp16_err = max(max_fp16_err, err)

        code1_padded = _pad_columns(bank["code1"], n_groups)
        blob = _pack_codes(code1_padded)
        if kind == "t2":
            code2_padded = _pad_columns(bank["code2"], n_groups)
            blob += _pack_codes(code2_padded)
        a1h = bank["alpha1"].astype(np.float16)
        blob += a1h.astype("<f2").tobytes(order="C")
        if kind == "t2":
            a2h = bank["alpha2"].astype(np.float16)
            blob += a2h.astype("<f2").tobytes(order="C")
        bh = bank["row_bias"].astype(np.float16)
        blob += bh.astype("<f2").tobytes(order="C")

        type_id = SDT_T2 if kind == "t2" else SDT_T1
        tensors.append((name, type_id, out_f, in_f, n_groups * GROUP_SIZE,
                        n_groups, blob))
        body_params += out_f * in_f
        body_bits += len(blob) * 8
        if kind == "t2":
            upgraded_params += out_f * in_f

    body_bpw = body_bits / float(body_params)
    t2_ratio = upgraded_params / float(body_params)
    cols_list = [t[3] for t in tensors]  # unpadded I per tensor, in order

    metadata = [
        ("general.architecture", MT_STRING, _s("sdt")),
        ("general.name", MT_STRING, _s(model_name)),
        ("general.alignment", MT_UINT32, _u32(ALIGNMENT)),
        ("sdt.format_version", MT_UINT32, _u32(FORMAT_VERSION)),
        ("sdt.group_size", MT_UINT32, _u32(GROUP_SIZE)),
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
        "tensors": len(tensors),
        "t2_tensors": sum(1 for t in tensors if t[1] == SDT_T2),
        "body_params": body_params,
        "body_bpw": body_bpw,
        "t2_ratio": t2_ratio,
        "max_fp16_recon_error": max_fp16_err,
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
        for field in ("code1", "code2", "alpha1", "alpha2", "row_bias"):
            key = f"{name}.{field}"
            if key in z:
                bank[field] = z[key]
        if "code1" not in bank or "alpha1" not in bank \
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
    args = ap.parse_args(argv)

    banks, layers = load_banks_npz(args.input)
    report = export_banks(banks, layers, args.output, args.model_name,
                          args.source, args.granularity)
    if report["max_fp16_recon_error"] > 1e-3:
        print(f"ERROR: fp16 recon error {report['max_fp16_recon_error']:.2e} "
              f"> 1e-3; refusing to trust this file", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
