#!/usr/bin/env python3
"""Stage-3 tests: SDT GGUF files load through llama.cpp.

Builds the C++ smoke test (src/sdt/test_llama_load.cpp) against the
llama.cpp build in 3rdparty/llama.cpp/build, exports synthetic v2
(trit), v1 (bit2) and tied files with the Stage-2 exporter, and checks:

  * each file loads through llama_model_loader (types 43/44 + F32
    .row_bias tensors) and the ggml_mul_mat forward matches the
    Stage-2 kernel within 1e-6 (done by the C++ binary)
  * the converted file (<file>.sdt-converted.gguf) has the expected
    tensors (2x count, ggml types, bias tensors)
  * corrupt files are rejected by the loader (invalid trit byte,
    truncated file, unknown tensor type 999)

Run from the repo root:  python3 utils/test_llama_load.py
Requires: 3rdparty/llama.cpp/build (cmake + make, see
src/sdt/llama-patch/README.md). Exit code 0 = all pass.
"""
import glob
import json
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import numpy as np
from test_sdt_export import make_banks, save_npz, read_gguf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SDT_DIR = os.path.join(ROOT, "src", "sdt")
EXPORTER = os.path.join(ROOT, "utils", "sdt_export.py")
LLAMA = os.path.join(ROOT, "3rdparty", "llama.cpp")
LLAMA_BUILD = os.path.join(LLAMA, "build")

FAILURES = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def run(cmd, expect=0, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if expect is not None and r.returncode != expect:
        print("  cmd:", " ".join(cmd))
        print("  rc:", r.returncode, "expected:", expect)
        print("  stdout:", r.stdout[-2000:])
        print("  stderr:", r.stderr[-2000:])
    return r


def find_lib(pattern):
    hits = glob.glob(os.path.join(LLAMA_BUILD, "**", pattern), recursive=True)
    if not hits:
        return None
    # Prefer the static archive when both exist.
    hits.sort(key=lambda p: (".so" in p, len(p)))
    return hits[0]


def main():
    rng = np.random.default_rng(7)
    tmp = tempfile.mkdtemp(prefix="sdt_llama_")
    banks, layers = make_banks(rng)
    npz_path = os.path.join(tmp, "banks.npz")
    save_npz(npz_path, banks, layers)

    # --- build the C++ smoke test ------------------------------------
    # The build produces shared libs (build/bin/*.so); link them with
    # rpaths so the test binary runs without LD_LIBRARY_PATH.
    libs = []
    for pat in ("libllama.so", "libggml.so", "libggml-cpu.so", "libggml-base.so",
                "libllama.a", "libggml.a", "libggml-cpu.a", "libggml-base.a"):
        hit = find_lib(pat)
        if hit:
            libs.append(hit)
    check(any("libllama" in l for l in libs) and any("libggml.so" in l or "libggml.a" in l for l in libs),
          f"llama.cpp libs present ({libs})")
    if not libs:
        print("Build llama.cpp first: cmake -B 3rdparty/llama.cpp/build "
              "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "
              "-DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release && "
              "cmake --build 3rdparty/llama.cpp/build -j4 --target llama")
        return 1
    test_bin = os.path.join(SDT_DIR, "build", "test_llama_load")
    os.makedirs(os.path.join(SDT_DIR, "build"), exist_ok=True)
    incs = [os.path.join(SDT_DIR), os.path.join(LLAMA, "src"),
            os.path.join(LLAMA, "include"), os.path.join(LLAMA, "ggml", "include"),
            os.path.join(LLAMA, "ggml", "src"), os.path.join(LLAMA, "common")]
    cmd = ["g++", "-O2", "-std=c++17"]
    for d in incs:
        cmd += ["-I", d]
    cmd += [os.path.join(SDT_DIR, "test_llama_load.cpp"),
            os.path.join(SDT_DIR, "sdt_kernel.cpp"),
            os.path.join(SDT_DIR, "sdt_gguf.cpp")] + libs
    for d in sorted({os.path.dirname(l) for l in libs}):
        cmd += [f"-Wl,-rpath,{d}"]
    cmd += ["-o", test_bin, "-lpthread", "-ldl"]
    r = run(cmd, expect=0)
    check(r.returncode == 0, "test_llama_load builds")
    if r.returncode != 0:
        return 1

    # --- export v2, v1, tied ------------------------------------------
    files = {}
    for tag, extra in (("v2", []), ("v1", ["--packing", "bit2"]),
                       ("tied", ["--tied"])):
        out = os.path.join(tmp, f"model-{tag}.gguf")
        r = run([sys.executable, EXPORTER, "--input", npz_path,
                 "--output", out, "--model-name", "test-sdt",
                 "--source", "synthetic-test"] + extra, expect=0)
        check(r.returncode == 0, f"export {tag}")
        files[tag] = out

    # --- smoke test on each file --------------------------------------
    for tag, path in files.items():
        r = run([test_bin, path], expect=0)
        check(r.returncode == 0, f"llama.cpp load + forward matches Stage-2 kernel ({tag})")
        if r.returncode != 0:
            print("  --- output ---")
            print(r.stdout[-1500:])
            print(r.stderr[-1500:])

    # --- converted file structure (v2) --------------------------------
    # read_gguf assumes the SDT layout (2-D tensors), so parse the
    # converted file's header with a small local reader.
    conv = files["v2"] + ".sdt-converted.gguf"
    check(os.path.exists(conv), "converted file written next to the source")
    if os.path.exists(conv):
        conv_tensors = _read_gguf_header(conv)
        names = [t[0] for t in conv_tensors]
        check(len(conv_tensors) == 2 * len(layers), "converted tensor count is 2x")
        for name in layers:
            check(name in names, f"converted has {name}")
            check(name + ".row_bias" in names, f"converted has {name}.row_bias")
        for name, dims, typ in conv_tensors:
            if name.endswith(".row_bias"):
                check(typ == 0, f"{name} is F32")
                check(dims == [banks[name.removesuffix(".row_bias")]["row_bias"].shape[0]],
                      f"{name} shape is [O]")
            else:
                check(typ in (43, 44), f"{name} type is 43/44 (got {typ})")
                check(len(dims) == 2, f"{name} is 2-D")

    # --- corrupt files are rejected -----------------------------------
    v2 = files["v2"]
    raw = open(v2, "rb").read()
    meta, tensors, _ = read_gguf(v2)

    # (a) invalid trit byte: first data byte of the first tensor -> 0xFF.
    # Locate the first tensor's data offset by parsing the GGUF header.
    with open(v2, "rb") as f:
        hdr = f.read(24)
        _, _, n_tensors, n_kv = struct.unpack("<IIQQ", hdr)
        for _ in range(n_kv):
            (klen,) = struct.unpack("<Q", f.read(8))
            f.seek(klen, 1)
            (vtype,) = struct.unpack("<I", f.read(4))
            _skip_value(f, vtype)
        # Tensor infos.
        infos = []
        for _ in range(n_tensors):
            (nlen,) = struct.unpack("<Q", f.read(8))
            name = f.read(nlen).decode()
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % ndims, f.read(8 * ndims))
            (ttype,) = struct.unpack("<I", f.read(4))
            (toff,) = struct.unpack("<Q", f.read(8))
            infos.append((name, dims, ttype, toff))
        data_start = (f.tell() + 31) // 32 * 32
    first_off = data_start + infos[0][3]
    bad = bytearray(raw)
    bad[first_off] = 0xFF
    bad_path = os.path.join(tmp, "bad-trit.gguf")
    open(bad_path, "wb").write(bytes(bad))
    r = run([test_bin, bad_path], expect=None)
    check(r.returncode != 0, "invalid trit byte 0xFF rejected by the loader")

    # (b) truncated file.
    trunc_path = os.path.join(tmp, "bad-trunc.gguf")
    open(trunc_path, "wb").write(raw[: len(raw) // 2])
    r = run([test_bin, trunc_path], expect=None)
    check(r.returncode != 0, "truncated file rejected by the loader")

    # (c) unknown tensor type 999: patch the first tensor info's type.
    with open(v2, "rb") as f:
        f.read(24)
        for _ in range(n_kv):
            (klen,) = struct.unpack("<Q", f.read(8))
            f.seek(klen, 1)
            (vtype,) = struct.unpack("<I", f.read(4))
            _skip_value(f, vtype)
        type_pos = f.tell()
        (nlen,) = struct.unpack("<Q", f.read(8))
        f.seek(nlen, 1)
        (ndims,) = struct.unpack("<I", f.read(4))
        f.seek(8 * ndims, 1)
        type_pos = f.tell()
    bad2 = bytearray(raw)
    struct.pack_into("<I", bad2, type_pos, 999)
    bad2_path = os.path.join(tmp, "bad-type.gguf")
    open(bad2_path, "wb").write(bytes(bad2))
    r = run([test_bin, bad2_path], expect=None)
    check(r.returncode != 0, "unknown tensor type 999 rejected by the loader")

    print()
    if FAILURES:
        print(f"FAILURES ({len(FAILURES)}):")
        for m in FAILURES:
            print("  -", m)
        return 1
    print("ALL LLAMA-LOAD TESTS PASS")
    return 0


def _read_gguf_header(path):
    """Minimal GGUF header reader: returns [(name, dims, type)]."""
    with open(path, "rb") as f:
        hdr = f.read(24)
        _, _, n_tensors, n_kv = struct.unpack("<IIQQ", hdr)
        for _ in range(n_kv):
            (klen,) = struct.unpack("<Q", f.read(8))
            f.seek(klen, 1)
            (vtype,) = struct.unpack("<I", f.read(4))
            _skip_value(f, vtype)
        out = []
        for _ in range(n_tensors):
            (nlen,) = struct.unpack("<Q", f.read(8))
            name = f.read(nlen).decode()
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack("<%dQ" % ndims, f.read(8 * ndims)))
            (ttype,) = struct.unpack("<I", f.read(4))
            f.read(8)
            out.append((name, dims, ttype))
        return out


def _skip_value(f, vtype):
    sizes = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        f.seek(sizes[vtype], 1)
    elif vtype == 8:
        (ln,) = struct.unpack("<Q", f.read(8))
        f.seek(ln, 1)
    elif vtype == 9:
        elem, ln = struct.unpack("<IQ", f.read(12))
        for _ in range(ln):
            _skip_value(f, elem)
    else:
        raise ValueError(f"bad metadata type {vtype}")


if __name__ == "__main__":
    sys.exit(main())
