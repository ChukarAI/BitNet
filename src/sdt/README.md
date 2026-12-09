# SDT engine — Stage 1 (correctness)

Self-contained SDT support inside the BitNet fork. No `llama.cpp`
changes, no `ggml_type` changes, no existing BitNet code touched — the
submodule `3rdparty/llama.cpp` is untouched. Everything SDT lives here
(`src/sdt/`) and in `utils/sdt_export.py`.

## What Stage 1 is

- **Format** — `SDT_FORMAT.md` (frozen): GGUF v3 with experimental
  tensor types `1000` (T1) / `1001` (T2), group size 128, fp16 scales,
  2-bit code packing, `sdt.*` metadata, exact BPW accounting.
- **Exporter** — `utils/sdt_export.py`: quantizer banks (`.npz`,
  `code1/code2/alpha1/alpha2/row_bias` per layer, exactly the
  `gptq_block_codes` output shape) → `.gguf`. Fail-closed validation,
  fp16-cast reconstruction report, exact body BPW.
- **Loader + kernel** — `sdt_gguf.{h,cpp}`, `sdt_kernel.{h,cpp}`:
  minimal GGUF reader (validates everything, rejects bad files) and
  the literal two-pass kernel from the design note: pass 1
  `y = a1·(x·T1) + beta·sum(x)`, pass 2 `y += a2·(x·T2)`. T1 layers run
  pass 1 only. INT8 per-token activations (`absmax/127`, same as the
  Python quantizer) included.
- **Tests** — `test_sdt.cpp` (303 checks) and
  `utils/test_sdt_export.py` (exporter → GGUF → C++ cross-check).
  All green as of 2026-12-09.

## Build & test

```sh
make -C src/sdt test        # C++ unit tests
python3 utils/test_sdt_export.py   # full pipeline incl. GGUF round-trip
```

## Known Stage-1 limits (honest)

- 2-bit code packing, so body BPW is ~2.13 (T1) / ~4.26 (T2) at
  I=2048 — **not** the design note's §2.4 table (1.73 / 3.46), which
  assumes 1.585-bit trit packing. Trit packing is a planned storage
  change; the kernel works on unpacked codes either way.
- Stock `llama.cpp` cannot load these files (type ids 1000/1001 are
  not registered there). End-to-end model inference needs the Stage 3
  wiring (ggml type registration + `llama-model` loader).
- No speed claims: the kernel is the two-pass correctness kernel.
  The fused single-pass kernel + the 9-level single-accumulator path
  (ratio exactly 1/3) are Stage 2.

## Stage 2 starts here

1. Fuse the two passes into one traversal with two accumulators
   (`sdt_kernel.cpp`: `pass1_*` + `pass2_*` → single loop).
2. Add the 9-level path: when `a2/a1 == 1/3` (within tolerance) for a
   group, dispatch to a single-accumulator kernel.
3. Measure tok/s vs Q4_K_M on the same machine (prefill and decode
   separately) — no speed claim goes in the paper before that.
4. Trit packing (5 trits/byte) in exporter + loader, before quoting
   the §2.4 BPW numbers.
