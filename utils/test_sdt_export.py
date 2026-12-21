#!/usr/bin/env python3
"""Stage-2 tests for the SDT exporter + C++ loader/kernel.

Covers, end to end (Python exporter -> GGUF file -> C++ sdt_check):
  * exporter validation rejects bad banks (codes, ratio, granularity)
  * GGUF bytes match the spec (independent reader, no exporter code)
  * metadata + BPW are exact (format v2 trit packing by default)
  * C++ kernel matches Python-computed y on fp32 and int8 paths
  * C++ loader rejects corrupted files (bad magic, packed value 3,
    invalid trit byte, truncated file)
  * --tied export locks ratios to 1/3 and the 9-level path still matches
  * --packing bit2 writes format v1 and the loader still reads it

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
    packing = meta.get("sdt.packing", "bit2")
    code_bytes_per_group = 26 if packing == "trit" else 32
    for t in tensors:
        o, i, g = t["ne1"], t["ne0"], t["ne0"] // GROUP
        if t["type"] == 1002:  # vocab6: 96 code bytes/group + fp16 scale
            nbytes = o * g * 96 + o * g * 2
        else:
            planes = 2 if t["type"] == 1001 else 1
            nbytes = o * g * code_bytes_per_group * planes \
                + o * g * 2 * planes + o * 2
        blob = buf[data_start + t["offset"]: data_start + t["offset"] + nbytes]
        assert len(blob) == nbytes, (t["name"], len(blob), nbytes)
        t["blob"] = blob
        t["packing"] = packing
    return meta, tensors, data_start


def unpack_codes_bit2(blob, n_codes):
    p = np.frombuffer(blob, dtype=np.uint8)
    vals = np.empty((len(p), 4), dtype=np.int8)
    for k in range(4):
        vals[:, k] = ((p >> (2 * k)) & 0x3) - 1
    return vals.reshape(-1)[:n_codes]


def unpack_codes_trit(blob, n_codes):
    """Independent trit unpack: 5 codes/byte, base-3, 26 bytes per 128.

    The stream is per 128-code block: 25 full 5-code groups, then one
    partial group of 3 codes. (A sequential unpack that only treats the
    very last byte as partial desyncs after the first row.)
    """
    p = np.frombuffer(blob, dtype=np.uint8)
    out = np.empty(n_codes, dtype=np.int8)
    b = 0
    o = 0
    while o < n_codes:
        for _ in range(25):
            v = int(p[b])
            b += 1
            assert v <= 242, f"invalid trit byte {v}"
            for k in range(4, -1, -1):
                out[o + k] = (v % 3) - 1
                v //= 3
            o += 5
        v = int(p[b])
        b += 1
        assert v <= 26, f"invalid trit partial byte {v}"
        for k in range(2, -1, -1):
            out[o + k] = (v % 3) - 1
            v //= 3
        o += 3
    return out


def unpack_codes(blob, n_codes, packing="bit2"):
    if packing == "trit":
        return unpack_codes_trit(blob, n_codes)
    return unpack_codes_bit2(blob, n_codes)


def dequant_tensor(t, banks):
    o, i_pad, g = t["ne1"], t["ne0"], t["ne0"] // GROUP
    blob = t["blob"]
    packing = t.get("packing", "bit2")
    code_len = (o * i_pad // GROUP) * (26 if packing == "trit" else 32)
    pos = 0
    n = o * i_pad
    c1 = unpack_codes(blob[pos:pos + code_len], n, packing).reshape(o, i_pad)
    pos += code_len
    c2 = None
    if t["type"] == 1001:
        c2 = unpack_codes(blob[pos:pos + code_len], n, packing).reshape(o, i_pad)
        pos += code_len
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
    check(meta["sdt.format_version"] == 2 and meta["sdt.group_size"] == 128,
          "format_version/group_size metadata")
    check(meta.get("sdt.packing") == "trit", "packing metadata is trit")
    check(meta["general.architecture"] == "sdt", "architecture metadata")
    check(meta["sdt.granularity"] == "matrix", "granularity metadata")
    check(len(meta["sdt.cols"]) == len(layers), "sdt.cols length")
    for t, name in zip(tensors, layers):
        check(t["name"] == name, f"tensor order {name}")
        check(meta["sdt.cols"][layers.index(name)] == banks[name]["code1"].shape[1],
              f"sdt.cols for {name}")

    # 2. Independent reader: codes / scales / bias match the banks.
    packing = meta.get("sdt.packing", "bit2")
    for t in tensors:
        bank = banks[t["name"]]
        o, i_pad, g = t["ne1"], t["ne0"], t["ne0"] // GROUP
        blob = t["blob"]
        pos = 0
        n = o * i_pad
        code_len = (n // GROUP) * (26 if packing == "trit" else 32)
        c1 = unpack_codes(blob[pos:pos + code_len], n, packing).reshape(o, i_pad)
        pos += code_len
        in_f = bank["code1"].shape[1]
        check(np.array_equal(c1[:, :in_f], bank["code1"]),
              f"code1 matches bank for {t['name']}")
        check((c1[:, in_f:] == 0).all(), f"pad codes are 0 for {t['name']}")
        if t["type"] == 1001:
            c2 = unpack_codes(blob[pos:pos + code_len], n, packing).reshape(o, i_pad)
            pos += code_len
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

    # 7. --tied export: ratios locked to 1/3, 9-level path still matches.
    def fixture_and_check(gguf, tag):
        m, ts, _ = read_gguf(gguf)
        fx = os.path.join(tmp, f"fixture_{tag}.txt")
        with open(fx, "w") as f:
            for t in ts:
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
        r = subprocess.run([os.path.join(SDT_DIR, "build", "sdt_check"),
                            "--gguf", gguf, "--vectors", fx],
                           capture_output=True, text=True)
        check(r.returncode == 0, f"sdt_check passes for {tag}:\n{r.stdout.strip()}")
        return r

    tied_path = os.path.join(tmp, "tied.gguf")
    r = subprocess.run([sys.executable, EXPORTER, "--input", npz_path,
                        "--output", tied_path, "--model-name", "test-sdt-tied",
                        "--source", "synthetic-test", "--tied"],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"tied exporter exit 0 (stderr: {r.stderr.strip()[:200]})")
    rep_tied = json.loads(r.stdout)
    check(rep_tied["tied"] is True and rep_tied["format_version"] == 2,
          "tied report: tied=true, format v2")
    check(rep_tied["tied_recon_error_vs_original"] > 0,
          f"tying costs something: recon error vs original "
          f"{rep_tied['tied_recon_error_vs_original']:.2e}")
    meta7, tensors7, _ = read_gguf(tied_path)
    for t in tensors7:
        if t["type"] != 1001:
            continue
        o, g = t["ne1"], t["ne0"] // GROUP
        code_len = o * g * 26
        pos = 2 * code_len
        a1 = np.frombuffer(t["blob"][pos:pos + o * g * 2], dtype="<f2").astype(np.float32).reshape(o, g)
        pos += o * g * 2
        a2 = np.frombuffer(t["blob"][pos:pos + o * g * 2], dtype="<f2").astype(np.float32).reshape(o, g)
        ratio = a2[a1 > 0] / a1[a1 > 0]
        check(bool(np.all(np.abs(ratio - 1.0 / 3.0) <= 0.0015 + 1e-6)),
              f"tied ratios within 0.0015 of 1/3 for {t['name']} "
              f"(max dev {np.abs(ratio - 1.0/3.0).max():.2e})")
    fixture_and_check(tied_path, "tied")

    # 8. --packing bit2 writes format v1; the loader still reads it.
    v1_path = os.path.join(tmp, "v1.gguf")
    r = subprocess.run([sys.executable, EXPORTER, "--input", npz_path,
                        "--output", v1_path, "--model-name", "test-sdt-v1",
                        "--source", "synthetic-test", "--packing", "bit2"],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"bit2 exporter exit 0 (stderr: {r.stderr.strip()[:200]})")
    rep_v1 = json.loads(r.stdout)
    check(rep_v1["format_version"] == 1 and rep_v1["packing"] == "bit2",
          "bit2 report: format v1")
    check(rep_v1["body_bpw"] > report["body_bpw"],
          f"v1 BPW {rep_v1['body_bpw']:.3f} > v2 BPW {report['body_bpw']:.3f}")
    fixture_and_check(v1_path, "v1")

    # 9. Loader rejects an invalid trit byte (0xFF > 242).
    bad_trit = bytearray(raw)
    _, tensors9, data_start9 = read_gguf(gguf_path)
    bad_trit[data_start9 + tensors9[0]["offset"]] = 0xFF
    bad_trit_path = os.path.join(tmp, "bad_trit.gguf")
    open(bad_trit_path, "wb").write(bad_trit)
    r = subprocess.run([os.path.join(SDT_DIR, "build", "sdt_check"),
                        "--gguf", bad_trit_path, "--vectors", fixture],
                       capture_output=True, text=True)
    check(r.returncode != 0, "loader rejects invalid trit byte 0xFF")

    # 10. Vocab6 layer (Stage 6): format v3, type 1002, kernel match.
    def unpack_v6(blob, n_codes):
        bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))
        bits = bits.reshape(-1, 8)[:, ::-1].ravel()  # LSB-first stream
        bits = bits[:n_codes * 6].reshape(n_codes, 6)
        v = (bits * (1 << np.arange(6))).sum(axis=1).astype(np.int32)
        assert not (v == 0x20).any(), "invalid -32 code in file"
        return np.where(v >= 0x20, v - 64, v).astype(np.int8)

    v6_banks, v6_layers = make_banks(np.random.default_rng(21))
    vocab_name = "model.embed_tokens.weight"
    v6_code = rng.integers(-31, 32, size=(257, 256)).astype(np.int8)
    v6_scale = rng.uniform(0.0005, 0.005, size=(257, 2)).astype(np.float32)
    v6_banks[vocab_name] = {"v6code": v6_code, "v6scale": v6_scale}
    v6_layers = v6_layers + [vocab_name]
    v6_npz = os.path.join(tmp, "banks_v6.npz")
    save_npz(v6_npz, v6_banks, v6_layers)
    v6_path = os.path.join(tmp, "model_v6.gguf")
    r = subprocess.run([sys.executable, EXPORTER, "--input", v6_npz,
                        "--output", v6_path, "--model-name", "test-sdt-v6",
                        "--source", "synthetic-test"],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"v6 exporter exit 0 (stderr: {r.stderr.strip()[:200]})")
    rep_v6 = json.loads(r.stdout)
    check(rep_v6["format_version"] == 3 and rep_v6["v6_tensors"] == 1,
          "v6 report: format v3, one v6 tensor")
    expect_vocab_bpw = (257 * 2 * 96 + 257 * 2 * 2) * 8 / (257 * 256)
    check(abs(rep_v6["vocab_bpw"] - expect_vocab_bpw) < 1e-6,
          f"vocab BPW {rep_v6['vocab_bpw']:.4f} == {expect_vocab_bpw:.4f}")
    meta10, tensors10, _ = read_gguf(v6_path)
    check(meta10["sdt.format_version"] == 3, "v6 file format_version metadata")
    vt = [t for t in tensors10 if t["name"] == vocab_name][0]
    check(vt["type"] == 1002, "vocab tensor type 1002")
    code_len = 257 * 2 * 96
    codes_back = unpack_v6(vt["blob"][:code_len], 257 * 256).reshape(257, 256)
    check(bool((codes_back == v6_code).all()), "v6 codes round-trip exact")
    scales_back = np.frombuffer(
        vt["blob"][code_len:code_len + 257 * 2 * 2],
        dtype="<f2").astype(np.float32).reshape(257, 2)
    check(bool((scales_back == v6_scale.astype(np.float16).astype(np.float32)).all()),
          "v6 scales are fp16-cast of bank scales")
    # Kernel fixture over all tensors incl. vocab6.
    fx = os.path.join(tmp, "fixture_v6.txt")
    with open(fx, "w") as f:
        for t in tensors10:
            name = t["name"]
            if t["type"] == 1002:
                w = codes_back.astype(np.float32) * np.repeat(
                    scales_back, GROUP, axis=1)
                in_f, out_f = 256, 257
            else:
                t2 = dict(t)
                t2["packing"] = "trit"
                w_full = dequant_tensor(t2, v6_banks)
                in_f = v6_banks[name]["code1"].shape[1]
                out_f = v6_banks[name]["code1"].shape[0]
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
    r = subprocess.run([os.path.join(SDT_DIR, "build", "sdt_check"),
                        "--gguf", v6_path, "--vectors", fx],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"sdt_check passes for v6:\n{r.stdout.strip()}")
    # Exporter rejects out-of-range v6 code.
    bad_v6 = dict(v6_banks)
    bad_v6[vocab_name] = {"v6code": np.full((4, 128), 32, dtype=np.int8),
                          "v6scale": np.ones((4, 1), dtype=np.float32)}
    bad_v6_npz = os.path.join(tmp, "bad_v6.npz")
    save_npz(bad_v6_npz, bad_v6, v6_layers)
    r = subprocess.run([sys.executable, EXPORTER, "--input", bad_v6_npz,
                        "--output", os.path.join(tmp, "x.gguf")],
                       capture_output=True, text=True)
    check(r.returncode != 0, "exporter rejects v6 code 32")

    print(f"\n{len(FAILURES)} failures" if FAILURES else "\nALL PYTHON TESTS PASS")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
