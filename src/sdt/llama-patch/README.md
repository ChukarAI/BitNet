# llama.cpp patch for SDT (Stage 3)

This directory holds the patch that wires SDT into the vendored
`llama.cpp` fork (`3rdparty/llama.cpp`, pinned at
`390c307752ab78fd8189f359d6954c9ba1be74af`). The patch is a **working
copy change in the submodule**, not a commit there: the submodule
belongs to another fork and cannot be pushed from here. The patch file
is the committable artifact; apply it to reproduce the build.

## Apply

```sh
cd 3rdparty/llama.cpp
git apply ../../src/sdt/llama-patch/0001-sdt-ggml-registration-and-loader.patch
# or: ../../src/sdt/llama-patch/apply-patch.sh
```

## Build + test

```sh
# llama.cpp (needs the patch applied)
cmake -B build -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4 --target llama

# Stage 1+2 tests (must stay green) + Stage-3 loader tests
make -C src/sdt test
python3 utils/test_sdt_export.py
python3 utils/test_llama_load.py
```

## Design (why it looks this way)

**File type ids are NOT ggml type ids.** The SDT file format
(`src/sdt/SDT_FORMAT.md`) uses type ids 1000 (T1) / 1001 (T2). ggml
type ids must be a dense 0..COUNT range (they index the traits
tables), so the loader maps 1000/1001 to local ggml ids 43/44
(`GGML_TYPE_SDT_T1/T2`). Upstream allocation later changes the local
ids, never the file ids. Only 1000/1001 ever go in a file.

**The file layout is not the ggml layout.** An SDT file stores one
blob per tensor (all code1, then code2, scales, bias). ggml expects
per-block data (128 weights per block). The loader converts: it
detects SDT files by the `sdt.format_version` metadata key, repacks
blobs into canonical blocks, and writes a converted GGUF next to the
source (`<file>.sdt-converted.gguf`, a cache) which the stock loader
then reads. v1 (2-bit) files convert losslessly to the same canonical
blocks as v2 (trit).

**Canonical block (in memory only):** 128 weights, trit-packed codes
(26 bytes) + fp16 scales: T1 = 28 bytes, T2 = 56 bytes.

**row_bias is a separate tensor.** The block holds codes + scales
only; the loader creates `<name>.row_bias` (F32, `[O]`) per layer.
`vec_dot` and `dequantize` compute the scale part only
(`a1*T1 + a2*T2`); the caller adds `beta * sum(x)`. This matches the
Stage-2 kernel, which computes the bias term separately.

**Tie dispatch is part of the type semantics.** A group with
`a2/a1 == 1/3` (within 0.0015) is a 9-level code
(`L = 3*T1 + T2`, scale `a1/3`). `vec_dot` and `dequantize` apply the
same rule as the Stage-2 kernel, so the ggml forward matches the
kernel within 1e-6 (verified by `test_llama_load.cpp`).

**Validation is fail-closed twice.** The converter validates the SDT
file with the same rules as the Stage-2 loader (magic, version,
group size, blob sizes, trit byte limits, scale finiteness, ratio
range) and throws on any problem. `ggml_validate_row_data` also
accepts the SDT types (checks fp16 scales + trit bytes), so
`check_tensors=true` works.

## Test results (2026-12-10, AMD EPYC, GCC 13.3.0, Release)

`python3 utils/test_llama_load.py` — **ALL LLAMA-LOAD TESTS PASS**:

- Synthetic v2, v1, and tied files all load through
  `llama_model_loader`; `ggml_mul_mat` + `beta * sum(x)` matches the
  Stage-2 kernel on all 5 tensors, max err **1.19e-07** (tolerance
  1e-6).
- Converted-file structure verified: 2× tensors, types 43/44, F32
  `.row_bias` `[O]`.
- Invalid trit byte `0xFF`, truncated file, and unknown tensor type
  999 are all rejected by the loader.
- Stage 1+2 tests stay green: `test_sdt.cpp` 399 checks, 0 failures;
  `utils/test_sdt_export.py` ALL PASS.

Bug found and fixed while testing (worth knowing if you touch this
code): the converter's `unpack_trit` computed the group size from the
codes left in the *tensor* (`min(5, n_codes - done)`), so at the last
byte of each 128-code block it decoded 5 codes from a 3-code partial
byte and desynced every following block (v2 files failed with max
err 0.47–2.64 while v1 files passed). The fix bounds the group by the
codes left in the *current 128-code block*. Same fix applied to
`pack_trit` for safety.

## What the patch touches (and what it does not)

- `ggml/include/ggml.h`: enum 43/44, COUNT 45.
- `ggml/src/ggml-common.h`: block structs + constants.
- `ggml/src/ggml-quants.{h,c}`: trit unpack, dequantize, row validation.
- `ggml/src/ggml.c`: base traits (block size, type size, dequantize).
- `ggml/src/ggml-cpu/quants.{h,c}`: scalar `vec_dot` (double accumulation).
- `ggml/src/ggml-cpu/ggml-cpu.c`: CPU traits (`vec_dot`, `vec_dot_type=F32`).
- `include/llama.h`, `src/llama-model-loader.cpp`: `LLAMA_FTYPE` 44/45,
  name mapping, loader hook (detect + convert).
- `src/sdt-convert.{h,cpp}` (new): detection + conversion + GGUF writer.
- `src/CMakeLists.txt`: adds `sdt-convert.cpp`.

It does NOT touch model architecture code, the sampler, the server,
or any existing quantizer. No upstream PR is intended for this patch:
the type ids are a local experimental allocation, and the file format
is ChukarAI's own. If upstream allocation is ever granted, only the
local ids (43/44) change.

## Known limits

- Scalar `vec_dot` only, single-threaded in the test; no SIMD yet.
- The converted file is a cache next to the source; the loader does
  not delete it. A later stage can move conversion in-memory.
- `llama.cpp` still cannot run a full SDT *model* end to end: that
  needs architecture wiring (a model whose layers are SDT tensors),
  which is Stage 4, not this patch.
