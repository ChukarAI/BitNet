# SDT engine — Stage 6 (vocab6 + LUT kernel + public builder)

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
prefill experiment. Stage 4 (2026-12-10, branch `sdt/stage-4`,
commit `3da61f9`) wires a full Qwen3 model end to end, converts in
memory, and re-measures the Stage-3 float-acc anomaly with
interleaved runs. Stage 5 (2026-12-10, branch `sdt/stage-5`) vectorizes
the kernel (AVX2 on x86_64, NEON on ARM64) and proves the server
`/completion` path with a minimal real vocab. Stage 6 (2026-12-21,
branch `sdt/stage-6`) moves to the current operating point (full
second-plane coverage, vocab6, trained scales; best honest KLD
0.38282, release gate under 0.3 not reached): vocab6 format +
ggml registration, the LUT add/subtract int8 kernel from the
2026-12-17 co-design requirement, and a public builder tool that
turns a HF checkpoint into a runnable SDT file.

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
  **Stage 5 resolves this**: with the `--vocab` fixture,
  `/completion` returns 200 with content (see Stage 5).
- **Float-acc anomaly: resolved as an artifact** — see below.

## Stage 5: SIMD kernel (AVX2 + NEON) + real-vocab server test

- **Vector kernel** — `sdt_kernel_simd.h` + `sdt_kernel_avx2.cpp`
  (compiled with `-mavx2 -mfma`) + `sdt_kernel_neon.cpp` (ARM64) +
  `sdt_kernel_simd.cpp` (dispatch). Same math as the scalar fused
  kernel: double group sums, same per-group tie dispatch, beta term
  from a per-group `sum(x)` precomputed once. The scalar kernel is
  unchanged and is the fallback when the CPU has no AVX2/NEON.
  `matvec_fp32_simd` (decode), `matmat_fp32_rows_simd` (prefill,
  rows-outer over a transposed-x scratch), `matmat_fp32_simd`
  (prefill, token-outer). The scalar files are compiled WITHOUT
  `-mavx2`, so the scalar baseline in the benchmark is a true scalar
  baseline, not auto-vectorized code.
- **Tests** — `test_sdt.cpp` gained a SIMD suite (57 checks, total
  now **456 checks, 0 failures**): SIMD matvec vs scalar (1e-6) and
  vs the FP32 dequantized reference, SIMD rows/token-outer vs scalar
  rows/token-outer (1e-6), shapes include partial groups (cols 100,
  127, 200) and token counts 1/3/4/8.
- **NEON status** — the NEON file compiles cleanly under the NDK
  aarch64 clang (and its FMLA instructions are present in the
  object). It has NOT been executed on ARM hardware; run the SIMD
  tests on a real ARM64 device before trusting it in a release
  build. (Two real bugs were caught by the NDK compile check:
  `__ARM_NEON__` is not the predefined macro — it is `__ARM_NEON` —
  and NEON has no direct int32→float64 intrinsic, so codes widen
  through int64 first.)
- **Benchmark** — `bench_results_stage5.json`, same machine/method
  as Stages 2–3 (AMD EPYC 9D25, GCC 13.3.0, -O2, 1 thread, Qwen3-1.7B
  shapes ×28 layers, prefill 8 tokens; two runs, numbers stable
  except sdt-50%-simd decode, which swung 1.62–1.90 tok/s between
  runs — shared-VM noise, reported as a range):

  | Config | Decode tok/s | Prefill tok/s |
  |---|---:|---:|
  | SDT-75% scalar fused | 0.43 | 0.36 |
  | SDT-75% tied scalar | 0.48 | 0.48 |
  | SDT-75% SIMD | 1.66 | 2.63 |
  | SDT-75% tied SIMD | 2.35 | 2.63 |
  | SDT-0% SIMD | 2.79 | 2.85 |
  | SDT-75% SIMD token-outer prefill | 1.66 | 1.67 |
  | scalar Q4_K | 0.36 | 0.60 |

  SIMD decode is **3.9×** the scalar fused kernel at 75% free
  (1.66 vs 0.43) and **4.6×** scalar Q4_K (1.66 vs 0.36); tied
  decode is **4.9×** scalar tied and **6.5×** Q4_K. SIMD prefill
  (rows-outer) is **7.3×** scalar fused (2.63 vs 0.36) and **4.4×**
  Q4_K (2.63 vs 0.60). Rows-outer prefill beats token-outer
  prefill 1.57× (2.63 vs 1.67) — weights read once per row wins.
  Absolute tok/s is still scalar-kernel-only scale (single thread,
  no attention/norms/sampling) and not production-meaningful; the
  Q4_K baseline is still the scalar one, NOT llama.cpp's SIMD
  Q4_K_M. No production speed claim.
- **Real-vocab server test** — `utils/sdt_make_tiny_qwen3.py
  --vocab` builds the same tiny model with a minimal real BPE vocab
  (256 GPT-2 byte tokens + `<|endoftext|>`, zero merges, bos=eos=256,
  no auto BOS/EOS). `utils/test_server_vocab.py` starts
  `llama-server`, checks `/health`, then POSTs `/completion` with
  prompt `"hello"`: **200, content `'sss'`, tokens_predicted=3**,
  server alive after. **ALL SERVER-VOCAB TESTS PASS.** Two things
  found on the way: (1) this llama.cpp's `token_to_byte()` expects
  SPM-style `<0xXX>` text for BYTE tokens and substr-crashes on
  GPT-2-style 1-char tokens, so the byte tokens are marked NORMAL
  (1) — `byte_to_token()`/`llama_decode_text()` handle the GPT-2
  mapping through NORMAL tokens; (2) the untrained model emits
  random non-UTF8 bytes, which the server's chat-content parser
  rejects with 500, so the test constrains generation with a
  `[a-z]+` GBNF grammar — a property of the random fixture output,
  not of SDT.

## Stage 6: vocab6 + LUT kernel + public builder (2026-12-21)

Operating point change (from the SDT chat): full T2 coverage,
vocab6 embedding/lm_head, trained per-group scales. The engine
supports all three; the packed layout is still **not frozen**
(freeze gate below: KLD under 0.3 AND Phone 2a bandwidth numbers).

- **Vocab6 format v3** — file type 1002, symmetric 6-bit codes in
  [-31, 31] (6-bit two's complement LSB-first stream, 96 bytes per
  128 codes) + fp16 per-group scale, no row bias; 6.125 bpw incl.
  scales. Quantizer contract: `scale = absmax(group)/31`,
  `code = clamp(round(w/scale), -31, 31)` (research
  `fake_quant_vocab`). Exporter banks: `<name>.v6code` +
  `<name>.v6scale`; any vocab6 layer makes the file format v3.
  Standalone loader/kernel dispatch on `is_v6`; ggml local id 45
  (`GGML_TYPE_SDT_V6`), converter repacks, embedding
  lookup via `get_rows` dequantize (SDT types added to the quantized
  get_rows case, without it the server aborts on vocab6 embedding),
  lm_head via vec_dot with no bias tensor. Tied embeddings
  work (head duplicates the vocab6 embedding).
- **LUT kernel** — `sdt_kernel_lut.h/.cpp`: weights stay trit-packed
  (5 codes/byte, 0.203 bytes/weight), activations int8. Per 5-column
  subgroup the 243 signed sums are precomputed; inner loop is one
  table lookup + integer add per packed byte per plane. No
  unpack-to-float, no multiply in the weight path. Column cache
  tiling (default 256 cols; per-token LUTs ~25 KB), prefill
  rows-outer builds all-token LUTs per tile and reads each row's
  packed weights once. Group sums are exact integers and
  accumulation order matches the scalar int8 kernel, so results are
  **bit-identical** to it (tested, err == 0.0, incl. partial groups
  and tile sizes 128–4096). NEON form
  (`sdt_kernel_lut_neon.h/.cpp`): mask-blend add/subtract on
  unpacked codes (NEON has no gather; unpacked traffic is ~4.9x
  the packed form, so packed LUT is the bandwidth path and the
  NEON kernel is the compute-side reference). NDK compile-verified
  only, NOT run on ARM hardware.
- **Benchmark** — `bench_lut_interleaved.cpp`,
  `bench_results_stage6.json`. Full-coverage configs, interleaved
  rounds with rotating order (Stage-4 lesson), median, 1 thread,
  Qwen3-1.7B shapes ×28, prefill 8 tokens, activation quantization
  inside the timed loop. Machine: Intel Xeon Platinum 8321HC
  (shared VM under heavy external load, load avg 7–18 on 1.5 CPUs:
  absolute tok/s is depressed, ratios are the evidence; two runs):

  | Config (100% T2) | Decode ms | Prefill ms |
  |---|---:|---:|
  | scalar fused int8 | 11393 | 100323 |
  | LUT int8 | 2813 | 22893 |
  | tied LUT int8 | 2757 | 22245 |
  | SIMD fp32 (Stage 5) | 2892 | 16284 |
  | scalar Q4_K | 14907 | 75625 |

  LUT decode **matches AVX2 SIMD decode** (1.02–1.03× across two
  runs) while reading trit-packed weights instead of unpacked int8
  code arrays (~1/5 the weight traffic) — the bandwidth-relevant
  result. LUT decode is 3.1–4.1× scalar int8 and 4.2–5.3× scalar
  Q4_K. Prefill is compute-bound and SIMD still wins it (LUT/SIMD
  0.56–0.71×); LUT prefill is 3.1–4.4× scalar int8, 2.2–3.3×
  scalar Q4_K. Q4_K baseline is scalar, NOT llama.cpp SIMD Q4_K_M.
  No production speed claim; Phone 2a numbers still missing.
- **Public builder** — `utils/sdt_build_model.py`: HF checkpoint
  (config.json + safetensors, sharded ok, numpy only) -> SDT GGUF:
  all linears full-coverage T2, embedding/lm_head vocab6, norms F32,
  tokenizer converted from tokenizer.json (byte-level BPE, qwen2
  pre-tokenizer). Quantization is plain PTQ (row-mean bias, MSE grid
  over alpha1/ratio with joint 9-level snapping, least-squares alpha
  refinement) — a baseline so anyone can build a runnable file;
  trained-scale/GPTQ banks from the research pipeline go through
  `sdt_export.py`, and quality numbers belong to that pipeline.
  Qwen3 only so far. Proven end to end on a synthetic checkpoint
  (`utils/test_build_model.py`, untied + tied): built model forward
  matches the float64 reference within 4.6e-07, and llama-server
  `/completion` answers on the built file (real tokenizer).
- **Tests** — `test_sdt.cpp` **507 checks, 0 failures** (vocab6
  codec/kernel, LUT exactness, NEON fallback exactness);
  `test_sdt_export.py` ALL PASS (vocab6 round-trip + rejection);
  `test_e2e.py` ALL PASS both fixtures (default max err 2.8e-07,
  vocab6 max err 4.4e-07); `test_llama_load.py` ALL PASS;
  `test_server_vocab.py` ALL PASS; `test_build_model.py` ALL PASS.
  Patch regenerated cumulatively (1715 lines, 21 files) and
  verified to apply cleanly to the pinned submodule commit.


- **Phone-test kernel (2026-12-22)** — ggml `vec_dot` for all SDT
  types now takes Q8_0 activations (per-32 absmax/127, quantized
  once per mul_mat): trit codes unpack via byte tables (digit order:
  first code is the most significant base-3 digit) into int8
  scratch, then integer dot with the activations (NEON `sdot` where
  available, scalar integer dot otherwise; x86 auto-vectorizes).
  Integer sums are exact; the only approximation vs the old
  F32-activation vec_dot is Q8_0 activation quantization. No tie
  dispatch (stored a2 encodes a1/3). Vocab6 canonical block changed
  to int8 codes (130 bytes; file format unchanged, converter
  unpacks) so lm_head has no unpack. E2E/llama-load references
  mirror Q8_0 quantization and stay at ~1e-7. NEON path is
  compile-verified (NDK arm64 build); Phone 2a measurement is the
  pending test this was built for.


## Kernel co-design requirement (2026-12-17, decided with Nikan)

Source: `workspace/projects/sdt/kernel-codesign-2026-12-17.md` (SDT
chat). Phone measurement on the Nothing Phone 2a: Ternary Bonsai 2 2B
(521 MB) decodes 6.3 tok/s thinking-off / 5.1 on, prefill 8–9 →
~3.3 GB/s effective read; LFM3-1.7B Q4_K_M (1.02 GB) sustains
11.4 tok/s decode → ~11.6 GB/s. The current ternary kernel uses
~1/4 of achievable bandwidth — the bottleneck is compute /
weight-unpacking, not memory. At LFM3 bandwidth Bonsai would decode
~22 tok/s.

**Requirement:** the SDT method does not change, but the weight
format/layout is co-designed with the phone kernel from the start —
no unpack-to-float at inference:

- Block layout matched to a LUT kernel (add/subtract instead of
  multiply).
- int8 activations, NEON instructions.
- Fusion + cache tiling.

Low bits on paper give no speed without the right kernel.
**Freeze gate:** the exact packed block layout (group=128 scales,
T1/T2 plane interleaving, row_bias placement) is NOT frozen against
a LUT/NEON kernel tile shape yet. Freeze the layout only with
kernel-prototype numbers (bandwidth saturation on the Phone 2a),
before any public format release. Speed claims still only with
same-machine measurement vs Q4_K_M.

**Alignment of Stages 1–5 with this requirement:**

- Aligned already: int8 per-token activations implemented
  (`quant_act_int8_per_token`, `matmat_int8` + rows variant);
  unstructured/scattered T2 forbidden by the format (per-tensor
  T1/T2, no bitmask); no speed claim without same-machine
  measurement (Q4_K baseline is scalar and labeled as such); the
  tied 9-level path (ratio 1/3) is LUT-friendly in principle.
- Misaligned / open: the Stage-5 SIMD kernel unpacks codes to
  double and FMAs — exactly the unpack-to-float the requirement
  forbids for the phone kernel (the NEON file mirrors that
  structure; it is compile-verified only, never run on ARM). No LUT
  add/subtract kernel exists in any stage. The packed layout (file
  blob = code1 plane, code2 plane, fp16 scales, row_bias; canonical
  ggml block 34B T1 / 68B T2 (2-bit repack, 2026-12-24); separate T1/T2 planes, no
  interleaving; row_bias a separate tensor in the ggml path;
  group=128) is unvalidated against a LUT/NEON tile shape. Decode
  matvec has no cache tiling. No bandwidth-saturation number on the
  Phone 2a exists yet, so the freeze gate cannot be passed today.
  ggml `vec_dot` is still scalar.

## Build & test

```sh
make -C src/sdt test        # C++ unit tests
python3 utils/test_sdt_export.py   # full pipeline incl. GGUF round-trip
python3 utils/test_llama_load.py   # llama.cpp load + forward (needs the llama.cpp build, see llama-patch/README.md)
python3 utils/test_e2e.py          # full-model Qwen3 forward + greedy generation vs float64 reference
python3 utils/test_server_vocab.py # llama-server /health + /completion on the vocab model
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

0. **Kernel co-design (2026-12-17 requirement, see section above):**
   LUT kernel prototype landed in Stage 6 (x86 measured, NEON
   compile-only). Still missing: bandwidth-saturation measurement
   on the Phone 2a. **Freeze gate:** the packed layout (group size,
   T1/T2 interleaving, row_bias placement, scale granularity) is
   frozen only with those prototype numbers AND KLD under 0.3,
   before any public format release. Same-machine speed claims vs
   Q4_K_M only.
1. Phone 2a measurement of the ggml NEON vec_dot (landed
   2026-12-22, see Stage 6 phone-test kernel) vs Q4_K_M in the same
   llama.cpp binary; then decide if trit unpack or the vocab6
   int8 canonical layout is the bottleneck.
2. Run the SIMD tests on real ARM64 hardware (phone) before trusting
   the NEON path in a release build; measure NEON tok/s there.
3. Elastic runtime switch (light/heavy from one file).
4. Real-model export + 8 generation probes once SDT+ lands.
5. INT8-activation SIMD in the standalone kernel (the ggml vec_dot
   already dots int8 codes with Q8_0 activations; standalone INT8
   configs are still scalar apart from the LUT kernel).
6. Multithreading (the bench is single-threaded; a real engine
   needs thread-parallel rows) — measured against llama.cpp's SIMD
   Q4_K_M on the same machine before any production speed claim.
