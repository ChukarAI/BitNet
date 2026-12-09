#!/usr/bin/env python3
"""Stage-1 tests for the SDT exporter + C++ loader/kernel.

Covers, end to end (Python exporter -> GGUF file -> C++ sdt_check):
  * exporter validation rejects bad banks (codes, ratio, granularity)
  * GGUF bytes match the spec (independent reader, no exporter code)
  * metadata + BPW are exact
  * C++ kernel matches Python-computed y on fp32 and int8 paths
  * C++ loader rejects corrupted files (bad magic, packed value 3,
    truncated file)

Run from the repo root:  python3 utils/test_sdt_export.py
Requires: numpy, g++ (via make in src/sdt).
"""

import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTER = os.path.join(ROOT, "utils", "sdt_export.py")
SDT_DIR = os.path.join(ROOT, "src", "sdt")
GROUP = 128

FAILURES = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def round_half_away(x):
    """torch.round semantics (half away from zero), unlike np.round."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def make_banks(rng):
    """Synthetic banks: mixed T1/T2, incl. I not a multiple of 128,
    a dead column (codes 0), and ratios 0.25 / 1/3 / 0.44."""
    specs = [
        ("model.layers.0.mlp.down_proj.weight", 64, 100, "t2", 0.25),
        ("model.layers.0.mlp.gate_proj.weight", 37, 128, "t2", 1.0 / 3.0),
        ("model.layers.1.attn.q_proj.weight", 128, 384, "t1", None),
        ("model.layers.1.mlp.up_proj.weight", 16, 256, "t2", 0.44),
        ("model.layers.2.attn.v_proj.weight", 8, 129, "t1", None),
    ]
    banks = {}
    layers = []
    for name, out_f, in_f, kind, ratio in specs:
        n_groups = (in_f + GROUP - 1) // GROUP
        code1 = rng.integers(-1, 2, size=(out_f, in_f)).astype(np.int8)
        alpha1 = rng.uniform(0.005, 0.05, size=(out_f, n_groups)).astype(np.float32)
        beta = rng.uniform(-0.05, 0.05, size=(out_f,)).astype(np.float32)
        bank = {"code1": code1, "alpha1": alpha1, "row_bias": beta}
        if kind == "t2":
            code2 = rng.integers(-1, 2, size=(out_f, in_f)).astype(np.int8)
            # Dead column: codes 0 in column 5 of every row.
            code1[:, 5] = 0
            code2[:, 5] = 0
            alpha2 = (alpha1 * np.float32(ratio)).astype(np.float32)
            bank["code2"] = code2
            bank["alpha2"] = alpha2
        banks[name] = bank
        layers.append(name)
    return banks, layers


def save_npz(path, banks, layers):
    data = {"__layers__": np.array(layers)}
    for name, bank in banks.items():
        for field, arr in bank.items():
            data[f"{name}.{field}"] = arr
    np.savez(path, **data)


# --- independent GGUF reader (shares no code with the exporter) ----------

def _read_str(buf, pos):
    (ln,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return buf[pos:pos + ln].decode(), pos + ln


def read_gguf(path):
    buf = open(path, "rb").read()
    magic, version, n_tensors, n_meta = struct.unpack_from("<IIQQ", buf, 0)
    assert magic == 0x46554747 and version == 3, (hex(magic), version)
    pos = 24
    meta = {}
    for _ in range(n_meta):
        key, pos = _read_str(buf, pos)
        (typ,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if typ == 4:
            (v,) = struct.unpack_from("<I", buf, pos)
            pos += 4
        elif typ == 6:
            (v,) = struct.unpack_from("<f", buf, pos)
            pos += 4
        elif typ == 8:
            v, pos = _read_str(buf, pos)
        elif typ == 9:
            (elem, ln) = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            assert elem == 10, elem
            v = list(struct.unpack_from(f"<{ln}Q", buf, pos))
            pos += 8 * ln
        else:
            raise AssertionError(f"unexpected metadata type {typ}")
        meta[key] = v
    tensors = []
    for _ in range(n_tensors):
        name, pos = _read_str(buf, pos)
        (n_dims,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        assert n_dims == 2
        ne0, ne1 = struct.unpack_from("<QQ", buf, pos)
        pos += 16
        (typ,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        (off,) = struct.unpack_from("<Q", buf, pos)
        pos += 8
        tensors.append({"name": name, "ne0": ne0, "ne1": ne1,
                        "type": typ, "offset": off})
    data_start = (pos + 31) // 32 * 32
    for t in tensors:
        o, i, g = t["ne1"], t["ne0"], t["ne0"] // GROUP
        nbytes = o * g * 32 * (2 if t["type"] == 1001 else 1) \
            + o * g * 2 * (2 if t["type"] == 1001 else 1) + o * 2
        blob = buf[data_start + t["offset"]: data_start + t["offset"] + nbytes]
        assert len(blob) == nbytes, (t["name"], len(blob), nbytes)
        t["blob"] = blob
    return meta, tensors, data_start


def unpack_codes(blob, n_codes):
    p = np.frombuffer(blob, dtype=np.uint8)
    vals = np.empty((len(p), 4), dtype=np.int8)
    for k in range(4):
        vals[:, k] = ((p >> (2 * k)) & 0x3) - 1
    return vals.reshape(-1)[:n_codes]


def dequant_tensor(t, banks):
    o, i_pad, g = t["ne1"], t["ne0"], t["ne0"] // GROUP
    blob = t["blob"]
    pos = 0
    n = o * i_pad
    c1 = unpack_codes(blob[pos:pos + n // 4], n).reshape(o, i_pad)
    pos += n // 4
    c2 = None
    if t["type"] == 1001:
        c2 = unpack_codes(blob[pos:pos + n // 4], n).reshape(o, i_pad)
        pos += n // 4
    a1 = np.frombuffer(blob[pos:pos + o * g * 2], dtype="<f2").astype(np.float32).reshape(o, g)
    pos += o * g * 2
    a2 = None
    if t["type"] == 1001:
        a2 = np.frombuffer(blob[pos:pos + o * g * 2], dtype="<f2").astype(np.float32).reshape(o, g)
        pos += o * g * 2
    beta = np.frombuffer(blob[pos:pos + o * 2], dtype="<f2").astype(np.float32)
    a1e = np.repeat(a1, GROUP, axis=1)
    w = c1.astype(np.float32) * a1e + beta[:, None]
    if c2 is not None:
        w = w + c2.astype(np.float32) * np.repeat(a2, GROUP, axis=1)
    return w


def main():
    rng = np.random.default_rng(7)
    tmp = tempfile.mkdtemp(prefix="sdt_test_")
    banks, layers = make_banks(rng)
    npz_path = os.path.join(tmp, "banks.npz")
    gguf_path = os.path.join(tmp, "model.gguf")
    save_npz(npz_path, banks, layers)

    # 1. Exporter runs and reports exact BPW.
    r = subprocess.run([sys.executable, EXPORTER, "--input", npz_path,
                        "--output", gguf_path, "--model-name", "test-sdt",
                        "--source", "synthetic-test"],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"exporter exit 0 (stderr: {r.stderr.strip()[:200]})")
    report = json.loads(r.stdout)
    body_params = sum(b["code1"].size for b in banks.values())
    # Exact BPW from tensor blobs (spec §5), not file size (alignment pad).
    meta, tensors, _ = read_gguf(gguf_path)
    blob_bits = sum(len(t["blob"]) * 8 for t in tensors)
    expect_bpw = blob_bits / body_params
    check(abs(report["body_bpw"] - expect_bpw) < 1e-6,
          f"BPW report {report['body_bpw']:.6f} == file BPW {expect_bpw:.6f}")
    check(abs(meta["sdt.body_bpw"] - expect_bpw) < 1e-4,
          "sdt.body_bpw metadata matches")
    check(meta["sdt.format_version"] == 1 and meta["sdt.group_size"] == 128,
          "format_version/group_size metadata")
    check(meta["general.architecture"] == "sdt", "architecture metadata")
    check(meta["sdt.granularity"] == "matrix", "granularity metadata")
    check(len(meta["sdt.cols"]) == len(layers), "sdt.cols length")
    for t, name in zip(tensors, layers):
        check(t["name"] == name, f"tensor order {name}")
        check(meta["sdt.cols"][layers.index(name)] == banks[name]["code1"].shape[1],
              f"sdt.cols for {name}")

    # 2. Independent reader: codes / scales / bias match the banks.
    for t in tensors:
        bank = banks[t["name"]]
        o, i_pad, g = t["ne1"], t["ne0"], t["ne0"] // GROUP
        blob = t["blob"]
        pos = 0
        n = o * i_pad
        c1 = unpack_codes(blob[pos:pos + n // 4], n).reshape(o, i_pad)
        pos += n // 4
        in_f = bank["code1"].shape[1]
        check(np.array_equal(c1[:, :in_f], bank["code1"]),
              f"code1 matches bank for {t['name']}")
        check((c1[:, in_f:] == 0).all(), f"pad codes are 0 for {t['name']}")
        if t["type"] == 1001:
            c2 = unpack_codes(blob[pos:pos + n // 4], n).reshape(o, i_pad)
            pos += n // 4
            check(np.array_equal(c2[:, :in_f], bank["code2"]),
                  f"code2 matches bank for {t['name']}")
        a1 = np.frombuffer(blob[pos:pos + o * g * 2], dtype="<f2").astype(np.float32).reshape(o, g)
        pos += o * g * 2
        check(np.array_equal(a1, bank["alpha1"].astype(np.float16).astype(np.float32)),
              f"alpha1 fp16 matches bank for {t['name']}")
        if t["type"] == 1001:
            a2 = np.frombuffer(blob[pos:pos + o * g * 2], dtype="<f2").astype(np.float32).reshape(o, g)
            pos += o * g * 2
            check(np.array_equal(a2, bank["alpha2"].astype(np.float16).astype(np.float32)),
                  f"alpha2 fp16 matches bank for {t['name']}")

    # 3. Fixture: expected y from the STORED fp16 values, fp32 + int8.
    fixture = os.path.join(tmp, "fixture.txt")
    with open(fixture, "w") as f:
        for t in tensors:
            name = t["name"]
            w_full = dequant_tensor(t, banks)
            in_f = banks[name]["code1"].shape[1]
            out_f = banks[name]["code1"].shape[0]
            w = w_full[:, :in_f]
            ntok = 3
            x = rng.uniform(-2, 2, size=(ntok, in_f)).astype(np.float32)
            y32 = (x @ w.T).astype(np.float32)
            scale = np.abs(x).max(axis=1, keepdims=True) / 127.0
            scale = np.maximum(scale, 1e-8).astype(np.float32)
            q = np.clip(round_half_away(x / scale), -127, 127)
            xq = (q * scale).astype(np.float32)
            y8 = (xq @ w.T).astype(np.float32)
            f.write(f"TENSOR {name} {ntok}\n")
            for row in x:
                f.write(" ".join(f"{v:.9g}" for v in row) + "\n")
            for row in y32:
                f.write(" ".join(f"{v:.9g}" for v in row) + "\n")
            for row in y8:
                f.write(" ".join(f"{v:.9g}" for v in row) + "\n")

    # 4. Build C++ and run the fixture checker.
    r = subprocess.run(["make", "-C", SDT_DIR, "all"],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"C++ build ok (stderr: {r.stderr.strip()[-300:]})")
    r = subprocess.run([os.path.join(SDT_DIR, "build", "test_sdt")],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"C++ unit tests pass:\n{r.stdout.strip()}")
    print(r.stdout)
    r = subprocess.run([os.path.join(SDT_DIR, "build", "sdt_check"),
                        "--gguf", gguf_path, "--vectors", fixture],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"C++ fixture check passes:\n{r.stdout.strip()}")
    print(r.stdout)

    # 5. Loader rejects corrupted files.
    raw = open(gguf_path, "rb").read()
    bad = bytearray(raw)
    bad[0:4] = b"XXXX"
    bad_path = os.path.join(tmp, "bad_magic.gguf")
    open(bad_path, "wb").write(bad)
    r = subprocess.run([os.path.join(SDT_DIR, "build", "sdt_check"),
                        "--gguf", bad_path, "--vectors", fixture],
                       capture_output=True, text=True)
    check(r.returncode != 0, "loader rejects bad magic")

    trunc_path = os.path.join(tmp, "trunc.gguf")
    open(trunc_path, "wb").write(raw[: len(raw) // 2])
    r = subprocess.run([os.path.join(SDT_DIR, "build", "sdt_check"),
                        "--gguf", trunc_path, "--vectors", fixture],
                       capture_output=True, text=True)
    check(r.returncode != 0, "loader rejects truncated file")

    # Packed value 3: corrupt the first code byte of the first tensor.
    _, tensors2, data_start = read_gguf(gguf_path)
    t0 = tensors2[0]
    bad2 = bytearray(raw)
    bad2[data_start + t0["offset"]] |= 0x03
    bad3_path = os.path.join(tmp, "bad_code.gguf")
    open(bad3_path, "wb").write(bad2)
    r = subprocess.run([os.path.join(SDT_DIR, "build", "sdt_check"),
                        "--gguf", bad3_path, "--vectors", fixture],
                       capture_output=True, text=True)
    check(r.returncode != 0, "loader rejects packed value 3")

    # 6. Exporter rejects bad banks.
    bad_banks, _ = make_banks(np.random.default_rng(11))
    name0 = layers[0]
    bad_banks[name0]["code1"][0, 0] = 2
    bad_npz = os.path.join(tmp, "bad_codes.npz")
    save_npz(bad_npz, bad_banks, layers)
    r = subprocess.run([sys.executable, EXPORTER, "--input", bad_npz,
                        "--output", os.path.join(tmp, "x.gguf")],
                       capture_output=True, text=True)
    check(r.returncode != 0, "exporter rejects code value 2")

    bad_banks2, _ = make_banks(np.random.default_rng(12))
    bad_banks2[name0]["alpha2"] = (bad_banks2[name0]["alpha1"] * 0.5).astype(np.float32)
    bad_npz2 = os.path.join(tmp, "bad_ratio.npz")
    save_npz(bad_npz2, bad_banks2, layers)
    r = subprocess.run([sys.executable, EXPORTER, "--input", bad_npz2,
                        "--output", os.path.join(tmp, "x.gguf")],
                       capture_output=True, text=True)
    check(r.returncode != 0, "exporter rejects ratio 0.50")

    r = subprocess.run([sys.executable, EXPORTER, "--input", npz_path,
                        "--output", os.path.join(tmp, "x.gguf"),
                        "--granularity", "row_mixed"],
                       capture_output=True, text=True)
    check(r.returncode != 0, "exporter rejects row_mixed granularity")

    print(f"\n{len(FAILURES)} failures" if FAILURES else "\nALL PYTHON TESTS PASS")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
