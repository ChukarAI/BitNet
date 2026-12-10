# SDT engine — Stage 4 (full-model Qwen3 wiring + in-memory conversion + e2e)

Self-contained SDT support inside the BitNet fork, plus a patch for the
vendored `llama.cpp` submodule (`src/sdt/llama-patch/`) that registers
the SDT quant types in ggml and teaches the `llama-model` loader to
read SDT GGUF files. No existing BitNet code touched; plain BitNet
still works. The submodule patch is a file in this repo, not a commit
in the submodule (the submodule belongs to another fork).

Stage 1 (2026-12-09, branch `sdt/stage-1`, commit `b7e7ef8`) proved
format + exporter + loader + two-pass kernel. Stage 2 (2026-12-10,
branch `sdt/stage-2`, commit `0ab2978`) fused the kernel, added the
9-level path, shipped trit packing, and measured the kernel against a
scalar Q4_K_M baseline. Stage 3 (2026-12-10, branch `sdt/stage-3`,
commit `4326f1d`) wires SDT into ggml/llama.cpp and runs the float-acc
prefill experiment. Stage 4 (2026-12-10, branch `sdt/stage-4`) wires
a full Qwen3 model end to end, converts in memory, and re-measures
the Stage-3 float-acc anomaly with interleaved runs.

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
  Stage 3 adds `test_llama_load.cpp` + `utils/test_llama_load.py`
  (llama.cpp load + forward match, see below).

## Stage 3: ggml registration + llama.cpp loader

Full design in `llama-patch/README.md`. Short version:

- **File ids vs ggml ids** — `1000`/`1001` are file ids only; ggml
  needs dense ids, so the patch registers `GGML_TYPE_SDT_T1 = 43`,
  `GGML_TYPE_SDT_T2 = 44` locally (upstream allocation later would
  change these, not the file ids).
- **Canonical block, 128 weights** — T1: 26 trit bytes + fp16 `a1`
  (28 B); T2: 2×26 trit bytes + fp16 `a1` + fp16 `a2` (56 B).
  `row_bias` is **not** in the block: the loader creates a separate
  F32 tensor `<name>.row_bias` `[O]`. `vec_dot`/`dequantize` compute
  the scale part only; the caller must add `beta * sum(x)`.
- **Loader conversion** — SDT files are sectioned blobs, not ggml
  per-block layout, so the loader (`src/sdt-convert.cpp`) detects an
  SDT file, validates it fail-closed (same rules as the Stage-2
  loader), and repacks it into canonical ggml blocks. **Stage 4:
  the conversion is in memory** (`sdt_gguf_convert_to_buffer` +
  memory-backed `llama_file` + `gguf_init_from_buffer`); no
  `<file>.sdt-converted.gguf` cache is written, so read-only
  directories work (tested). v1 (2-bit) converts losslessly to trit.
  Corrupt files throw before any tensor loads. mmap is disabled for
  SDT files (data is copied from the converted buffer) — a
  performance/memory limitation, not zero-copy yet.
- **Smoke test** — `utils/test_llama_load.py` loads synthetic v2, v1
  and tied files through `llama_model_loader`, runs `ggml_mul_mat`
  + bias, and compares against the Stage-2 kernel: **all 5 tensors
  match, max err 1.19e-07** (tolerance 1e-6). Invalid trit byte
  `0xFF`, truncated file, and unknown type 999 are all rejected by
  the loader. **Stage 4 adds `--loader-only` mode** to the C++
  driver: it constructs only the llama.cpp loader (no Stage-2
  reference load first), proving the llama.cpp loader itself
  rejects the three corrupt files — the normal mode loads the
  Stage-2 reference first and would mask that. A good file is
  accepted by `--loader-only` as a control. **ALL LLAMA-LOAD TESTS
  PASS.**
- **Known limits** — `FILE*`/split paths are not converted;
  detection scans only the first 1 MiB of metadata; passthrough is
  limited to plain scalar types (F32/F16/I8/I16/I32/I64/F64) and
  1-D/2-D tensors; only the mul_mat path is implemented; full model
  architecture wiring is Stage 4 (below).

## Stage 4: full-model Qwen3 wiring + in-memory conversion + e2e

- **In-memory conversion** — see the Stage 3 loader note above:
  `sdt_gguf_convert_to_buffer` returns GGUF bytes, the loader owns
  them in `sdt_converted_buf`, and a memory-backed `llama_file`
  (mmap disabled for it) feeds `gguf_init_from_buffer`. No cache file
  is written; a file in a read-only directory loads fine (tested).
  The converter also passes non-SDT tensors through unchanged, so
  F32 embeddings/norms can live in the same file as SDT linears.
- **Qwen3 wiring** — `llama-model.h` holds per-layer SDT row-bias
  fields (`wq_sdt_b`, `wk_sdt_b`, `wv_sdt_b`, `wo_sdt_b`,
  `ffn_gate_sdt_b`, `ffn_down_sdt_b`, `ffn_up_sdt_b`) plus
  `output_sdt_b` for the lm_head. `llm_graph_context::build_sdt_mm`
  runs the linear then adds `beta * sum(x)` as an outer product
  (`ggml_sum_rows` + `ggml_mul_mat` of reshaped beta). `qwen3.cpp`
  uses it for q/k/v, the attention output projection (attention
  output first, then the SDT linear — `build_attn` cannot add the
  input-dependent beta term), the explicit SwiGLU FFN branch, and
  the lm_head. Only Qwen3 is wired; other architectures do not
  load/use `.row_bias`. Fused-QKV and BitNet-per-projection-norm
  combinations are not wired.
- **End-to-end test** — `utils/sdt_make_tiny_qwen3.py` builds a tiny
  synthetic Qwen3 SDT model (n_embd 128, 2 layers, 4 heads, 2 kv
  heads, n_ff 256, vocab 256; layer 0 all T2 tied, layer 1 all T2
  free except attn_v T1, lm_head T2 tied; F32 embedding/norms) plus
  an `.npz` of the exact stored banks. `utils/test_e2e.py` runs it
  through the public llama.cpp API (prompt `[3, 17, 42, 9, 200]`,
  3 greedy steps) and compares every step's logits against an
  independent float64 numpy reference: **all 4 steps pass, max err
  3.2e-07 / 3.6e-07 / 2.7e-07 / 2.8e-07** (tolerance 1e-6), greedy
  tokens match the reference argmax at every step. The driver uses
  F32 KV cache and disabled flash attention so the comparison
  measures SDT math: the default F16 KV cache moves the logits by
  ~5e-4 and flash attention by ~1.2e-3 (both measured 2026-12-10),
  which are llama.cpp runtime properties, not SDT.
- **Server smoke test** — `llama-server` loads the tiny SDT model
  and `/health` returns ok (in-memory conversion works through the
  server path). `/completion` (text or token-id prompt) crashes the
  server process: the fixture has `tokenizer.ggml.model=no_vocab`,
  so the vocab type is NONE and llama.cpp asserts in
  `llama-vocab.cpp` when it tries to tokenize/detokenize. This is a
  fixture limitation, not an SDT failure — generation through the
  server path is unproven until the fixture has a minimal real
  vocab; generation itself is proven by the C-API e2e test above.
- **Float-acc anomaly: resolved as an artifact** — see below.

## Build & test

```sh
make -C src/sdt test        # C++ unit tests
python3 utils/test_sdt_export.py   # full pipeline incl. GGUF round-trip
python3 utils/test_llama_load.py   # llama.cpp load + forward (needs the llama.cpp build, see llama-patch/README.md)
python3 utils/test_e2e.py          # full-model Qwen3 forward + greedy generation vs float64 reference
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

- **Fusion works**: +43% decode, +45% prefill vs two-pass at 75% T2
  (from milliseconds; an earlier draft said +48% prefill — wrong).
- **The 9-level path works**: +13% decode, +15% prefill over fused
  free ratios at 75% T2 (earlier draft said +13% prefill — wrong).
- **Decode**: SDT-75% fused beats scalar Q4_K by ~23% (0.42 vs 0.35);
  tied by ~38% (0.48 vs 0.35).
- **Prefill**: scalar Q4_K beats SDT-75% fused by ~34% (0.57 vs
  0.43). **Cause now measured, not guessed** — see the float-acc
  prefill experiment below.
- **INT8 activations buy nothing** in this scalar double kernel
  (0.41 vs 0.42 decode) — they only save activation traffic, and the
  kernel converts to double anyway. They'd matter in an int8-native
  or SIMD kernel.
- **Absolute tok/s (~0.3–0.6) is meaningless**: this is a scalar
  correctness kernel. Only the ratios are evidence. No speed claim
  goes in the paper before a SIMD kernel is measured against
  llama.cpp's SIMD Q4_K_M.

## Float-acc prefill experiment (Stage 3)

`bench_sdt.cpp` gained a float-accumulation rows-outer variant
(bench-only mirror of the shipped kernel, same loop order/dispatch,
all accumulators float) plus tied float-acc configs, and the prefill
timing reps went from median-of-2 to median-of-5. Raw numbers in
`bench_results_stage3.json`.

Isolated measurements (interleaved, same machine/method):

- **Inner loop only** (128 weights × 8 tokens, best of 2000):
  free double 2.23 µs → float 1.66 µs (74%); tied double 1.61 µs →
  float 1.34 µs (83%). A Q4_K-like one-FMA loop with weights already
  float: 0.68 µs (30% of free-double).
- **Single layer, interleaved** (gate 6144×2048, 8 tokens, best of
  20): free double 225.32 ms → float 216.57 ms (96%); tied double
  148.48 ms → float 133.34 ms (90%).
- **All 7 Qwen3-1.7B linear shapes**, 8 tokens: float is 95% of
  double time on the free path and 92–93% on the tied path, on every
  shape.

Conclusion: **double accumulation is NOT the main prefill
bottleneck.** Float accumulation buys ~5% (free) / ~7–8% (tied) in
isolated layer tests — far from closing the Q4_K prefill gap (tied
float-acc prefill ~0.51–0.52 tok/s vs scalar Q4_K ~0.59–0.61). The
remaining gap is operation count / loop structure / dequantization
amortization: the free path accumulates `sg`, `s1`, `s2` per weight,
the tied path `sg` and `sL`, while Q4_K does one float FMA per
dequantized weight. The micro Q4_K-like loop supports op-count as a
major factor, but it used already-float weights, so it does not prove
the exact allocation of the Q4_K advantage.

**Stage-4 re-measurement: the anomaly was a bench-order artifact.**
`src/sdt/bench_floatacc_interleaved.cpp` re-runs the four prefill
configs at full-bench scale (all 7 Qwen3-1.7B shapes, 8 tokens, x28
layer blocks) but interleaved round by round (15 rounds, rotating
order), so load drift hits every config equally. Median results:
free double 0.43 tok/s, free float 0.45 tok/s (ratio 0.955),
tied double 0.50 tok/s, tied float 0.53 tok/s (ratio 0.932),
scalar Q4_K 0.61 tok/s. Free float is now FASTER than double, matching
the isolated tests (95-96%) — the Stage-3 full-bench 0.35 tok/s does
not repeat under interleaving and is not quoted as an effect. The
bottleneck conclusion stands: float accumulation buys ~4.5% (free) /
~7% (tied) and does not close the Q4_K prefill gap.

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

## What is next

1. SIMD kernel work — the actual speed stage — measured against
   llama.cpp's SIMD Q4_K_M on the same machine.
2. Elastic runtime switch (light/heavy from one file).
3. Real-model export + 8 generation probes once SDT+ lands.
4. Minimal-vocab fixture so the server `/completion` smoke test can
   run end to end (the `no_vocab` fixture crashes the server on any
   completion — see Stage 4 above).
5. Wiring SDT row-bias into architectures other than Qwen3, if a
   real model needs it (fused QKV and BitNet-norm combinations
   included).
