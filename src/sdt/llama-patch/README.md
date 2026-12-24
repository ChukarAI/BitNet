# llama.cpp patch for SDT (Stages 3–4, 6)

This directory holds the patch that wires SDT into the vendored
`llama.cpp` fork (`3rdparty/llama.cpp`, pinned at
`390c307752ab78fd8189f359d6954c9ba1be74af`). The patch is a **working
copy change in the submodule**, not a commit there: the submodule
belongs to another fork and cannot be pushed from here. The patch file
is the committable artifact; apply it to reproduce the build.

Stage 3 registered the ggml types and the loader. Stage 4 adds
in-memory conversion (no cache file), passthrough for non-SDT
tensors, and full-model Qwen3 wiring (row-bias in the graph). Stage 6
adds vocab6 (file type 1002, local ggml id 45): symmetric 6-bit
embedding/lm_head, converter support, `get_rows` for the SDT types.
The patch file is cumulative: one file, `0001-...patch`, covers
Stages 3-4 and 6 plus the 2026-12-22 phone-test kernel and the 2026-12-24 2x2-tile vec_dot plus LUT mul_mat path (tiled, 21 files).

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

# Stage 1+2 tests (must stay green) + Stage-3/4 loader and e2e tests
make -C src/sdt test
python3 utils/test_sdt_export.py
python3 utils/test_llama_load.py
python3 utils/test_e2e.py
```

## Design (why it looks this way)

**File type ids are NOT ggml type ids.** The SDT file format
(`src/sdt/SDT_FORMAT.md`) uses type ids 1000 (T1) / 1001 (T2) / 1002
(vocab6). ggml type ids must be a dense 0..COUNT range (they index
the traits tables), so the loader maps them to local ggml ids
43/44/45 (`GGML_TYPE_SDT_T1/T2/V6`). Upstream allocation later
changes the local ids, never the file ids. Only 1000/1001/1002 ever
go in a file.

**The file layout is not the ggml layout.** An SDT file stores one
blob per tensor (all code1, then code2, scales, bias). ggml expects
per-block data (128 weights per block). The loader converts: it
detects SDT files by the `sdt.format_version` metadata key and
repacks blobs into canonical blocks. **Stage 4: the conversion is in
memory** — `sdt_gguf_convert_to_buffer` returns GGUF bytes, the
loader owns them, and a memory-backed `llama_file` (mmap disabled
for it) feeds `gguf_init_from_buffer`. No `<file>.sdt-converted.gguf`
cache is written, so read-only directories work. v1 (2-bit) files
convert losslessly to the same canonical blocks as v2 (trit).
Non-SDT tensors pass through unchanged (plain scalar types only),
so F32 embeddings/norms can live in the same file as SDT linears.

**Canonical block (in memory only):** 128 weights, 2-bit packed codes
(32 bytes per plane, converter repacks the trit-packed file) + fp16
scales: T1 = 34 bytes, T2 = 68 bytes. Phone 2a 2026-12-24: trit
table-unpack vec_dot 3.6 tok/s, scalar LUT mul_mat 0.4/1.3 tok/s,
Q3_K_S 8.2 tok/s; 2-bit codes unpack in NEON registers into sdot. Vocab6:
128 int8 codes + fp16 scale = 130 bytes (converter unpacks the
file's 96 packed bytes), no row bias; embedding lookup goes
through `get_rows` dequantize.

**row_bias is a separate tensor.** The block holds codes + scales
only; the loader creates `<name>.row_bias` (F32, `[O]`) per layer.
`vec_dot` and `dequantize` compute the scale part only
(`a1*T1 + a2*T2`); the caller adds `beta * sum(x)`. This matches the
Stage-2 kernel, which computes the bias term separately.

**Tie dispatch:** `dequantize` applies the 9-level rule (group with
`a2/a1 == 1/3` within 0.0015 uses scale `a1/3` on `3*T1 + T2`).
`vec_dot` uses the stored a2 directly (tied groups store
`a2 = fp16(a1/3)`), so the two differ only by that fp16 rounding.
`vec_dot` takes Q8_0 activations; test references mirror the
quantization and match within ~1e-7.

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
- No converted cache file is written (Stage 4); a file in a
  read-only directory loads fine.
- Invalid trit byte `0xFF`, truncated file, and unknown tensor type
  999 are all rejected by the loader — and, via the new
  `--loader-only` mode (which constructs only the llama.cpp loader,
  no Stage-2 reference load first), proven to be rejected by the
  llama.cpp loader itself. A good file is accepted by
  `--loader-only` as a control.
- Stage 1+2 tests stay green: `test_sdt.cpp` 399 checks, 0 failures;
  `utils/test_sdt_export.py` ALL PASS.

`python3 utils/test_e2e.py` — **ALL E2E TESTS PASS**: a tiny
synthetic Qwen3 SDT model (2 layers, mixed tied/free/T1 linears)
runs a full forward + 3 greedy generation steps through the public
llama.cpp API; every step's logits match an independent float64
numpy reference within **3.6e-07** (tolerance 1e-6), greedy tokens
match the reference argmax at every step. The driver uses F32 KV
cache and disabled flash attention so the comparison measures SDT
math (default F16 KV moves the logits ~5e-4, flash attention
~1.2e-3 — both measured, both llama.cpp runtime properties).

Server smoke test: `llama-server` loads the tiny SDT model,
`/health` returns ok. `/completion` crashes the server process
because the fixture has `tokenizer.ggml.model=no_vocab` (vocab type
NONE) — a fixture limitation, not an SDT failure; generation is
proven by the C-API e2e test above.

Bug found and fixed while testing (worth knowing if you touch this
code): the converter's `unpack_trit` computed the group size from the
codes left in the *tensor* (`min(5, n_codes - done)`), so at the last
byte of each 128-code block it decoded 5 codes from a 3-code partial
byte and desynced every following block (v2 files failed with max
err 0.47–2.64 while v1 files passed). The fix bounds the group by the
codes left in the *current 128-code block*. Same fix applied to
`pack_trit` for safety.

## What the patch touches (and what it does not)

- `ggml/include/ggml.h`: enum 43/44/45, COUNT 46.
- `ggml/src/ggml-common.h`: block structs + constants.
- `ggml/src/ggml-quants.{h,c}`: trit unpack, dequantize, row validation.
- `ggml/src/ggml.c`: base traits (block size, type size, dequantize).
- `ggml/src/ggml-cpu/quants.{h,c}`: `vec_dot` on Q8_0 activations (trit table unpack + int8 dot, NEON sdot where available).
- `ggml/src/ggml-cpu/ggml-cpu.c`: CPU traits (`vec_dot`, `vec_dot_type=Q8_0`).
- `ggml/src/ggml-cpu/ops.cpp` (Stage 6): `get_rows` accepts the SDT
  types (quantized dequantize path; embedding lookup).
- `include/llama.h`, `src/llama-model-loader.{cpp,h}`: `LLAMA_FTYPE`
  44/45/46, name mapping, loader hook (detect + convert in memory),
  `sdt_converted_buf` owned by the loader.
- `src/llama-mmap.{h,cpp}`: memory-backed `llama_file` (caller-owned
  buffer, mmap disabled for it).
- `src/llama-model.h`, `src/llama-graph.{h,cpp}`,
  `src/models/qwen3.cpp` (Stage 4): per-layer SDT row-bias fields,
  `build_sdt_mm` (linear + `beta * sum(x)` outer product), Qwen3
  q/k/v/o + FFN + lm_head wiring.
- `src/sdt-convert.{h,cpp}` (new): detection + conversion + GGUF writer.
- `src/CMakeLists.txt`: adds `sdt-convert.cpp`.

It does NOT touch the sampler, the server, or any existing
quantizer. No upstream PR is intended for this patch: the type ids
are a local experimental allocation, and the file format is
ChukarAI's own. If upstream allocation is ever granted, only the
local ids (43/44/45) change.

## Known limits

- Scalar `vec_dot` only, single-threaded in the test; no SIMD yet.
- SDT loading disables mmap and copies from the converted in-memory
  buffer; not zero-copy.
- Detection scans only the first 1 MiB of metadata; `FILE*`/split
  loading paths are not converted.
- Passthrough is limited to plain scalar tensor types and 1-D/2-D
  tensors.
- Only Qwen3 is wired for full-model SDT; other architectures do
  not load/use `.row_bias`. Fused-QKV and BitNet-per-projection-norm
  combinations are not wired.
- The server `/completion` path needs a real vocab; the tiny test
  model has `no_vocab` and the server aborts on any completion
  (fixture limitation, see test results).
