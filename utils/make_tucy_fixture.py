#!/usr/bin/env python3
"""Tiny Tucy-format fixture for the stage-1 loader test.

Writes <out>.sdt plus <out>.expected.json with dequantized values
computed from the exact codes/gp/beta stored, so the C++ test can
roundtrip every scheme: dual_gptq, int4_gptq, int4_vocab,
rest_int4, rest_int8 matrix, rest_int8 1D, raw bf16.
rANS encoder mirrors the Tucy export (14-bit freq, 4 streams).
"""
import hashlib
import json
import random
import struct
import sys

import numpy as np


def norm_freq(codes, alpha):
    cnt = np.bincount(codes, minlength=alpha).astype(float)
    freq = np.clip(np.round(cnt / cnt.sum() * 16384), 1, None).astype(int)
    while freq.sum() > 16384:
        freq[int(np.argmax(freq))] -= 1
    while freq.sum() < 16384:
        freq[int(np.argmax(cnt))] += 1
    return [int(x) for x in freq]


def rans_encode(codes, alpha):
    freq = norm_freq(codes, alpha)
    cum = [0]
    for fr in freq:
        cum.append(cum[-1] + fr)
    out = bytearray()
    n = len(codes)
    for s in range(4):
        a, b = n * s // 4, n * (s + 1) // 4
        x = 1 << 23
        emitted = bytearray()
        for i in range(b - 1, a - 1, -1):
            fr = freq[codes[i]]
            xmax = ((1 << 23) >> 14 << 8) * fr
            while x >= xmax:
                emitted.append(x & 0xFF)
                x >>= 8
            x = ((x // fr) << 14) + (x % fr) + cum[codes[i]]
        out += struct.pack("<II", x, len(emitted))
        out += emitted[::-1]
    return freq, bytes(out)


def fp16(v):
    return float(np.float16(v))


def main():
    out_path = sys.argv[1]
    rng = random.Random(20261229)
    entries, rest, expected = [], [], {}
    payload = bytearray()

    def add_coded(bucket, name, scheme, shape, alpha, codes, gp, beta=None):
        freq, enc = rans_encode(codes, alpha)
        gp_b = np.array(gp, dtype=np.float16).tobytes()
        beta_b = np.array(beta, dtype=np.float16).tobytes() if beta is not None else b""
        e = {"name": name, "scheme": scheme, "shape": shape, "alpha": alpha,
             "freq": freq, "rans_offset": len(payload), "rans_len": len(enc),
             "gp_offset": len(payload) + len(enc), "gp_len": len(gp_b),
             "codes_sha256": hashlib.sha256(bytes(codes)).hexdigest()}
        if bucket is entries:
            e["beta_offset"] = len(payload) + len(enc) + len(gp_b)
            e["beta_len"] = len(beta_b)
        bucket.append(e)
        payload.extend(enc)
        payload.extend(gp_b)
        payload.extend(beta_b)
        return e

    # dual_gptq 4x256: gp rows*groups x [a1, a2], beta per row
    rows, cols = 4, 256
    codes = [rng.randrange(9) for _ in range(rows * cols)]
    gp = [[0.05 + 0.01 * i, 0.02 + 0.003 * i] for i in range(rows * cols // 128)]
    beta = [0.001 * (i - 2) for i in range(rows)]
    add_coded(entries, "dual.weight", "dual_gptq", [rows, cols], 9, codes, gp, beta)
    vals = []
    for i, c in enumerate(codes):
        a1, a2 = (fp16(x) for x in gp[i // 128])
        vals.append(a1 * (c // 3 - 1) + a2 * (c % 3 - 1) + fp16(beta[i // cols]))
    expected["dual.weight"] = vals

    # int4 schemes share the kernel form scale*(code-8)+fp16(mn+8*scale)
    def add_int4(bucket, name, scheme, shape):
        n = int(np.prod(shape))
        codes = [rng.randrange(16) for _ in range(n)]
        gp = [[-0.3 + 0.01 * i, 0.04] for i in range(n // 128)]
        add_coded(bucket, name, scheme, shape, 16, codes, gp,
                  beta=[] if bucket is entries else None)
        vals = []
        for i, c in enumerate(codes):
            mn, scale = (fp16(x) for x in gp[i // 128])
            vals.append(fp16(scale) * (c - 8) + fp16(mn + 8 * scale))
        expected[name] = vals

    add_int4(entries, "int4.weight", "int4_gptq", [2, 256])
    add_int4(entries, "lm_head.weight", "int4_vocab", [3, 128])
    add_int4(rest, "a_proj.weight", "rest_int4", [2, 128])

    # rest_int8 matrix 2x128: kernel form scale*(code-128)+fp16(mn+128*scale)
    codes = [rng.randrange(256) for _ in range(256)]
    gp = [[-1.0, 0.008], [-0.5, 0.004]]
    add_coded(rest, "cond.weight", "rest_int8", [2, 128], 256, codes, gp)
    expected["cond.weight"] = [
        fp16(gp[i // 128][1]) * (c - 128) + fp16(fp16(gp[i // 128][0]) + 128 * fp16(gp[i // 128][1]))
        for i, c in enumerate(codes)]

    # rest_int8 1D vector (96): dequantized fp32 resident, exact form
    codes = [rng.randrange(256) for _ in range(96)]
    gp = [[-0.25, 0.002]]
    add_coded(rest, "dt_bias", "rest_int8", [96], 256, codes, gp)
    expected["dt_bias"] = [fp16(-0.25) + c * fp16(0.002) for c in codes]

    # raw bf16 norm
    vals = [rng.uniform(-1, 1) for _ in range(128)]
    raw = np.array(vals, dtype=np.float32).astype(np.uint32)
    bf = (raw >> 16).astype(np.uint16)
    raw_b = bf.tobytes()
    rest.append({"name": "norm.weight", "shape": [128], "dtype": "torch.bfloat16",
                 "scheme": "raw", "offset": len(payload), "len": len(raw_b),
                 "sha256": hashlib.sha256(raw_b).hexdigest()})
    payload.extend(raw_b)
    expected["norm.weight"] = [float(np.float32(v << 16).view(np.float32)) for v in bf]

    manifest = {"format": "tucy-elastic-rest-rans-v3",
                "params": sum(len(v) for v in expected.values()),
                "group": 128, "entries": entries, "rest": rest}
    mb = json.dumps(manifest).encode()
    with open(out_path, "wb") as f:
        f.write(b"TUCYSDT1")
        f.write(struct.pack("<Q", len(mb)))
        f.write(mb)
        f.write(payload)
    with open(out_path + ".expected.json", "w") as f:
        json.dump(expected, f)
    print("fixture", out_path, "tensors", len(entries) + len(rest))


if __name__ == "__main__":
    main()
