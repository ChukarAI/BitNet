# SDT GGUF Format v1 (Stage 1 — frozen)

Status: **frozen for Stage 1** (2026-12-09). This is the on-disk format the
Python exporter writes and the C++ loader in `src/sdt/` reads. It is a
**superset-compatible, experimental** format: plain BitNet b1.58 (T1-only)
layers are representable in it, and stock `llama.cpp`/`ggml` **cannot**
load these files yet — registering the type ids with ggml is Stage 3/4
work, not Stage 1.

Source of truth for the math: `SDT_SPEC.md` §2 and
`workspace/projects/sdt/engine-design.md` §2–§3. If this file and the
design note disagree, this file wins for Stage 1 and the disagreement is
listed under "Known divergences" below.

## 1. Type ids (experimental, private range)

| Kind | GGUF type id | Meaning |
|---|---|---|
| `SDT_T1` | 1000 | T1-only layer: one ternary plane |
| `SDT_T2` | 1001 | Dual-ternary layer: two ternary planes |

These ids are **not** in the `ggml_type` enum (the fork's `llama.cpp`
has `GGML_TYPE_COUNT = 43`). They live far above any current ggml id on
purpose, so a future upstream allocation cannot silently collide with
them. Upstream allocation (a real ggml type number) is Stage 4 work.

## 2. Math (exact)

Per output row `o`, input column `i`, group `g(i) = i / 128`:

```
w[o,i] = a1[o,g] * T1[o,i] + a2[o,g] * T2[o,i] + beta[o]      (T2 layers)
w[o,i] = a1[o,g] * T1[o,i] + beta[o]                          (T1 layers)
y[o]   = sum_g ( a1[o,g] * sum_{i in g} x[i]*T1[o,i]
               + a2[o,g] * sum_{i in g} x[i]*T2[o,i]
               + beta[o] * S[g] ),   S[g] = sum_{i in g} x[i]
```

- `T1, T2 ∈ {-1, 0, +1}`. For T1 layers `T2` is absent (not zero-filled).
- `a1, a2` are per-group scales, `beta` is a per-row bias. All three are
  stored **fp16** (see §4) and used in the kernel as fp32 after conversion.
- `group_size = 128`, fixed in v1.
- `0.25 <= a2/a1 <= 0.44` wherever `a1 > 0` (the anti-level-collapse
  clamp from `SDT_SPEC.md` §2.3). The exporter enforces it on the fp32
  values (with 1e-6 slack for the inexact fp32 literal `0.44`); the
  loader enforces it with ±0.01 fp16 slack, i.e. rejects
  ratios outside `[0.24, 0.45]`.
- Degenerate all-zero group: `a1 == 0` requires `a2 == 0` too; the ratio
  check is skipped for that group.
- Padded columns (`I` is padded up to a multiple of 128): codes are
  `0`, the input there is defined as `0`, so they contribute nothing.
- Dead columns (`dead_mask` in the quantizer): the quantizer stores
  codes `0` for them, so their stored weight is `beta[o]` — exactly the
  `reconstruct_from_codes` semantics. The kernel implements that, **not**
  the zeroed-`Q` variant. The two agree only when `x[dead] == 0`, which
  is what `diag_h == 0` means (`E[x²] = 0`). The C++ tests assert the
  `reconstruct_from_codes` behaviour explicitly.

### INT8 activations (W1.58A8 / W3.16A8 parity with Python)

Per token, exactly as `QuantizedLinearWrapper._quant_act_int8_per_token`:

```
scale = max|x| / 127,  floored at 1e-8
q     = clamp(round(x / scale), -127, 127)      (int8)
x_q   = q * scale
```

The INT8 kernel path computes `y` from `q` and `scale`:
`y[o] = scale * (a1*Σq*T1 + a2*Σq*T2 + beta[o]*Σq)`.
Note the β term uses the **quantized** input sum `Σq`, because in
Python the quantized activation is what multiplies the reconstructed
weight (which already contains β).

## 3. Tensor layout (little-endian, one blob per tensor)

GGUF tensor dims: `ne[0] = I_padded` (multiple of 128), `ne[1] = O`.
The unpadded `I` is stored in the `sdt.cols` metadata array (one entry
per tensor, in order), so the loader knows the exact input width.
`G = I_padded / 128`. Sections, in order:

| # | Section | Size (bytes) | Notes |
|---|---|---|---|
| 1 | `code1` packed | `O*G*32` | 2 bits/code, 4 codes/byte |
| 2 | `code2` packed | `O*G*32` | T2 layers only |
| 3 | `alpha1` | `O*G*2` | fp16 LE, row-major `[o][g]` |
| 4 | `alpha2` | `O*G*2` | T2 layers only, fp16 LE |
| 5 | `row_bias` | `O*2` | fp16 LE, `[o]` |

Packing: ternary value `t ∈ {-1,0,+1}` maps to `p = t + 1 ∈ {0,1,2}`.
Code `j` of a group goes into byte `j >> 2` at bit shift `2*(j & 3)`.
Packed value `3` is **invalid**; the loader rejects it. Padded and dead
columns use `t = 0`, i.e. `p = 1`.

Total data bytes: T1 `O*(34*G + 2)`, T2 `O*(68*G + 2)`.
The loader verifies the stored byte size against this formula.

## 4. GGUF container

GGUF v3 (`magic "GGUF"`, version `3`), tensor data aligned to 32 bytes
(`general.alignment = 32` is written as metadata; offsets are aligned
up).

Metadata (all keys as in GGUF spec; value types: `uint32 = 4`,
`float32 = 6`, `string = 8`):

| Key | Type | Value |
|---|---|---|
| `general.architecture` | string | `"sdt"` |
| `general.name` | string | model name, e.g. `"Qwen3-1.7B-sdt"` |
| `general.alignment` | uint32 | `32` |
| `sdt.format_version` | uint32 | `1` |
| `sdt.group_size` | uint32 | `128` |
| `sdt.t2_ratio` | float32 | fraction of body params upgraded to T2 |
| `sdt.granularity` | string | `"matrix"` (v1; `row_mixed` is NOT supported) |
| `sdt.source` | string | e.g. `"sdt_plus_recovery v3"`, `"synthetic"` |
| `sdt.body_bpw` | float32 | exact bits/body-weight from file bytes (see §5) |
| `sdt.cols` | array of uint64 | unpadded input width `I` per tensor, in tensor order (the stored `ne[0]` is the padded width) |

No per-tensor metadata: the layer kind is the tensor's type id, and
the layer name is the tensor name (original HF name, e.g.
`model.layers.0.mlp.down_proj.weight`).

## 5. BPW accounting (exact, from file bytes)

```
body_params = sum over tensors of O * I_unpadded
body_bits   = sum over tensors of (data bytes * 8)
body_bpw    = body_bits / body_params
```

The exporter prints this and stores it as `sdt.body_bpw`. It is the
number that must be quoted for a Stage-1 file — not the design note's
§2.4 table.

### Known divergence: 2-bit packing vs the §2.4 BPW table

The design note's §2.4 table (0% → 1.732, 50% → 2.597, 75% → 3.033,
100% → 3.457 body BPW) assumes **1.585-bit trit packing**
(5 trits/byte, as in `compute_bpw_metrics`), while its §2.1 says each
code is stored in **2 bits**. Those two cannot both hold. Stage 1
resolves the conflict in favour of §2.1: **2-bit packing** (simple,
unambiguous, easy to verify). Consequence, measured exactly:

- T1 layer: `2.0 + 16/128 + 16/I` bits/weight
  (≈ 2.133 at I=2048, ≈ 2.128 at I=6144)
- T2 layer: `4.0 + 32/128 + 16/I` bits/weight
  (≈ 4.258 at I=2048, ≈ 4.253 at I=6144)
- 50% mixed (I=2048): ≈ 3.195 body BPW; 75%: ≈ 3.726

Trit packing (5 trits/byte, 1.585 bits/code) is a planned storage
optimisation: the kernel works on unpacked int8 codes either way, so
only the pack/unpack codec changes, not the matmul. It must land
**before** any size/BPW claim that quotes the §2.4 table.

### fp16 scales

`alpha1/alpha2/row_bias` are stored fp16 per the design note (§2.1).
The exporter verifies the cast: it reconstructs weights from the
**fp16-cast** scales and reports `max |Δw|` against the fp32 scales
(typical value ~2e-5; the exporter fails above 1e-3). All kernel tests
compare against the stored (fp16) values, never the pre-cast fp32 ones.

## 6. Exporter input contract (`.npz` banks)

One `.npz` (numpy) file, keys per layer `<name>.code1`, `<name>.code2`,
`<name>.alpha1`, `<name>.alpha2`, `<name>.row_bias`, plus a
`__layers__` string array listing layer names in order:

- `code1`: int8 `[O, I]`, values in `{-1, 0, 1}` (required)
- `code2`: int8 `[O, I]`, values in `{-1, 0, 1}` (T2 layers only)
- `alpha1`: float32 `[O, G]`, `G = ceil(I/128)` (required)
- `alpha2`: float32 `[O, G]` (T2 layers only)
- `row_bias`: float32 `[O]` (required)
- A layer with `code2`/`alpha2` present is T2; without them it is T1.

This is exactly what `gptq_block_codes` returns in
`sdt_plus_recovery.py` (`code1/code2/alpha1/alpha2/row_bias`, with
`alpha2 = None` for T1), serialised to `.npz`. `dead_mask` is **not**
stored (see §2): the quantizer already zeroed those codes.

## 7. Loader validation (fail-closed)

The C++ loader rejects a file if any of these fail: bad magic or
version ≠ 3, `sdt.format_version ≠ 1`, `sdt.group_size ≠ 128`,
unknown tensor type, `ne[0] % 128 ≠ 0`, stored byte size ≠ §3 formula,
any packed value `== 3`, any `alpha1 < 0`, any `alpha2 < 0`, any
`alpha1 == 0` with `alpha2 != 0`, any ratio outside `[0.24, 0.45]`,
truncated file, or a tensor offset outside the file.

## 8. What Stage 1 is NOT

- Not a ggml type: no `llama.cpp` changes, no `ggml_type` enum entry.
  The submodule `3rdparty/llama.cpp` is untouched.
- Not end-to-end inference: no `llama-model` wiring, no sampler, no
  server. The loader + kernel operate on single linear layers.
- Not fast: the kernel is the literal two-pass kernel from the design
  note §3.1 (`x·T1ᵀ` then `x·T2ᵀ`). The fused single-pass kernel and
  the 9-level single-accumulator path are Stage 2. No speed claims.
- Not elastic at runtime yet (Stage 3): a file holds both planes, but
  there is no light/heavy runtime switch — the loader loads everything.
