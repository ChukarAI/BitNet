# SDT engine — Stage 2 (fused kernel + trit packing + benchmark)

Self-contained SDT support inside the BitNet fork. No `llama.cpp`
changes, no `ggml_type` changes, no existing BitNet code touched — the
submodule `3rdparty/llama.cpp` is untouched. Everything SDT lives here
(`src/sdt/`) and in `utils/sdt_export.py`.

Stage 1 (2026-12-09, branch `sdt/stage-1`, commit `b7e7ef8`) proved
format + exporter + loader + two-pass kernel. Stage 2 (2026-12-10)
fuses the kernel, adds the 9-level path, ships trit packing, and
measures the kernel against a scalar Q4_K_M baseline.

## What Stage 2 is

- **Format v2** — `SDT_FORMAT.md` (current): GGUF v3, experimental
  tensor types `1000` (T1) / `1001` (T2), group size 128, fp16 scales,
  **trit packing** (5 codes/byte, 26 bytes per 128 codes), `sdt.*`
  metadata incl. `sdt.packing`. The loader reads v1 (2-bit) and v2;
  the exporter writes v2 by default, v1 with `--packing bit2`. Real
  v2 BPW: T1 ≈ 1.758, T2 ≈ 3.508 at I=2048 (measured from file bytes;
  the design note's §2.4 table assumed ideal packing with no
  partial-byte waste and is 0.02–0.05 BPW low — quote the file BPW).
- **Fused kernel** — `sdt_kernel.{h,cpp}`: one traversal of `x` per
  (row, group) with per-group dispatch: T1 → one accumulator, T2 free
  ratio → two accumulators, T2 tied ratio (`a2/a1 == 1/3` within
  0.0015) → single-accumulator 9-level path (`L = 3*T1 + T2`, scale
  `a1/3`). The Stage-1 two-pass kernel is kept as `*_twopass` for
  reference. Rows-outer matmat (`matmat_*_rows`) reads weights once
  per row for all tokens (prefill). INT8 per-token activations
  (`absmax/127`, same as Python) included on all paths.
- **Exporter `--tied`** — locks every T2 ratio to 1/3 (stored
  `alpha2 = fp16(fp16(alpha1)/3)`) and reports the tying cost vs the
  original banks (`tied_recon_error_vs_original`).
- **Benchmark** — `bench_sdt.cpp` + `q4k_baseline.{h,cpp}` (ggml's
  real Q4_K quantizer/dequantizer, scalar matmul on top). Results in
  `bench_results_stage2.json`.
- **Tests** — `test_sdt.cpp` (399 checks) and
  `utils/test_sdt_export.py` (exporter → GGUF → C++ cross-check,
  incl. tied files and v1 files). All green as of 2026-12-10.

## Build & test

```sh
make -C src/sdt test        # C++ unit tests
python3 utils/test_sdt_export.py   # full pipeline incl. GGUF round-trip
make -C src/sdt bench       # benchmark (takes ~2 min, single thread)
```

## Benchmark results (honest, scalar only)

One AMD EPYC thread, `-O2`, scalar, no SIMD, Qwen3-1.7B shapes
(28 layers × 7 linears), decode = 1 token, prefill = 8 tokens,
per-layer times summed. Full numbers in `bench_results_stage2.json`.

| config | decode tok/s | prefill tok/s |
|---|---|---|
| SDT-75% two-pass fp32 | 0.30 | 0.29 |
| SDT-75% fused fp32 | 0.42 | 0.43 |
| SDT-75% tied fp32 | 0.48 | 0.49 |
| SDT-50% fused fp32 | 0.45 | 0.44 |
| SDT-0% fused fp32 | 0.49 | 0.47 |
| SDT-75% fused int8 | 0.41 | 0.39 |
| SDT-75% tied int8 | 0.43 | 0.42 |
| Q4_K fp32 (scalar baseline) | 0.35 | 0.57 |

What the numbers say — and what they don't:

- **Fusion works**: +43% decode, +48% prefill vs two-pass at 75% T2.
- **The 9-level path works**: +14% decode, +13% prefill over fused
  free ratios at 75% T2.
- **Decode**: SDT-75% fused beats scalar Q4_K by ~20% (0.42 vs 0.35);
  tied by ~37% (0.48 vs 0.35).
- **Prefill**: scalar Q4_K beats SDT-75% fused by ~33% (0.57 vs
  0.43). Cause **unproven** — the float-accumulation experiment was
  decode-only (+5%: double accumulation is not the decode bottleneck),
  so the prefill gap could be double accumulation, dequant
  amortization, or loop structure. Needs a float-acc prefill run.
- **INT8 activations buy nothing** in this scalar double kernel
  (0.41 vs 0.42 decode) — they only save activation traffic, and the
  kernel converts to double anyway. They'd matter in an int8-native
  or SIMD kernel.
- **Absolute tok/s (~0.3–0.6) is meaningless**: this is a scalar
  correctness kernel. Only the ratios are evidence. No speed claim
  goes in the paper before a SIMD kernel is measured against
  llama.cpp's SIMD Q4_K_M.

## Known Stage-2 limits (honest)

- Stock `llama.cpp` cannot load these files (type ids 1000/1001 are
  not registered there). End-to-end model inference needs the Stage 3
  wiring (ggml type registration + `llama-model` loader).
- The Q4_K baseline is scalar, not llama.cpp's SIMD kernel — the
  comparison is "SDT scalar vs Q4_K scalar", not "SDT vs llama.cpp".
- The SDT kernel accumulates in double; the Q4_K baseline in float.
  That asymmetry favors Q4_K.
- Real-model generation probes still wait on SDT+ (Kaggle queue);
  all tests use synthetic weights, as in Stage 1.

## Stage 3 starts here

1. ggml type registration + `llama-model` loader wiring so stock
   llama.cpp tooling can load SDT files end to end.
2. Float-accumulation prefill experiment (to explain the prefill gap),
   then SIMD kernel work — the actual speed stage.
3. Elastic runtime switch (light/heavy from one file).
4. Real-model export + 8 generation probes once SDT+ lands.
