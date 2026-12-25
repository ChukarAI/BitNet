# SDT GGUF Format v4 (2026-12-25, current)

Status: **v4 is current** (2026-12-25). The loader reads **v1, v2,
v3 and v4**; the exporter writes **v2 by default** (`--packing
trit`), v1 on request (`--packing bit2`), **v3 when the banks
contain vocab6 layers**, and **v4 with INT4/INT8/RCO banks or
`--packing rans`** (section 10). v1 (Stage 1, 2026-12-09) differs only in the code packing
(§3): 2 bits/code instead of trit packing. v3 (Stage 6) adds the
vocab6 tensor type (§9) and changes nothing else. Everything else in
this file applies to all versions unless stated.

Layout freeze status: the packed layout is **not frozen**. Per the
2026-12-17 kernel co-design requirement it freezes only with
LUT/NEON kernel-prototype bandwidth-saturation numbers on the
Nothing Phone 2a, before any public format release.

This is the on-disk format the Python exporter writes and the C++
loader in `src/sdt/` reads. It is a **superset-compatible,
experimental** format: plain BitNet b1.58 (T1-only) layers are
representable in it, and stock `llama.cpp`/`ggml` **cannot** load these
files yet — registering the type ids with ggml is Stage 3/4 work.

Source of truth for the math: `SDT_SPEC.md` §2 and
`workspace/projects/sdt/engine-design.md` §2–§3. If this file and the
design note disagree, this file wins for Stage 1 and the disagreement is
listed under "Known divergences" below.

## 1. Type ids (experimental, private range)

| Kind | GGUF type id | Meaning |
|---|---|---|
| `SDT_T1` | 1000 | T1-only layer: one ternary plane |
| `SDT_T2` | 1001 | Dual-ternary layer: two ternary planes |
| `SDT_V6` | 1002 | Vocab6 layer: symmetric 6-bit (embedding / lm_head) |

These ids are **not** in the `ggml_type` enum. They live far above any
current ggml id on purpose, so a future upstream allocation cannot
silently collide with them. Inside the fork's llama.cpp they map to
local ggml ids 43/44/45 via the loader converter
(`src/sdt/llama-patch/`); only 1000/1001/1002 ever go in a file.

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

### Tied ratios and the 9-level path (Stage 2)

When `a2/a1 == 1/3` for a group (within `kTieTol = 0.0015`, see
`sdt_kernel.h`), the pair `(T1, T2)` is one uniform 9-level code:

```
L = 3*T1 + T2  in {-4, -3, -2, -1, 0, +1, +2, +3, +4}
w[o,i] = (a1[o,g]/3) * L[o,i] + beta[o]
y contribution per group = (a1/3) * sum(x*L) + beta * sum(x)
```

The kernel dispatches **per group** to a single-accumulator loop in
that case. It uses scale `a1/3`, not the stored `a2`: the two differ
by the fp16 tie error (at most `a1 * 0.0015` per weight), so the
9-level path is an approximation on stored files, exact only when the
stored ratio is exactly 1/3. The exporter `--tied` mode locks every
T2 ratio to 1/3 (stored `alpha2 = fp16(fp16(alpha1)/3)`, the closest
fp16 value to a 1/3 ratio; measured max deviation 1.1e-4 on the
synthetic tests) and reports the tying cost against the original
banks (`tied_recon_error_vs_original`) — the accuracy cost of tying
is a measurable ablation input, not an assumption. A free ratio of
`0.33` is 0.0033 away from 1/3 and does **not** take the 9-level path.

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
| 1 | `code1` packed | `O*G*26` (v2) / `O*G*32` (v1) | trit (v2) or 2-bit (v1) packing |
| 2 | `code2` packed | `O*G*26` (v2) / `O*G*32` (v1) | T2 layers only |
| 3 | `alpha1` | `O*G*2` | fp16 LE, row-major `[o][g]` |
| 4 | `alpha2` | `O*G*2` | T2 layers only, fp16 LE |
| 5 | `row_bias` | `O*2` | fp16 LE, `[o]` |

Packing, v2 (trit): ternary value `t ∈ {-1,0,+1}` maps to
`p = t + 1 ∈ {0,1,2}`. Five codes pack into one byte, base-3:
`byte = ((((p0*3+p1)*3+p2)*3+p3)*3+p4)`. Each 128-code group becomes
26 bytes: 25 full 5-code groups plus one partial group of the last 3
codes (`byte < 27`). A full-group byte must be `<= 242` (`3^5 - 1`); a
partial-group byte must be `<= 26` (`3^3 - 1`). Anything larger is
**invalid**; the loader rejects it. Padded and dead columns use
`t = 0`, i.e. `p = 1`.

Packing, v1 (2-bit): code `j` of a group goes into byte `j >> 2` at
bit shift `2*(j & 3)`. Packed value `3` is **invalid**; the loader
rejects it.

Total data bytes (v2): T1 `O*(28*G + 2)`, T2 `O*(56*G + 2)`.
Total data bytes (v1): T1 `O*(34*G + 2)`, T2 `O*(68*G + 2)`.
The loader verifies the stored byte size against the formula for the
file's format version.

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
| `sdt.format_version` | uint32 | `2` (v2; v1 files say `1`) |
| `sdt.group_size` | uint32 | `128` |
| `sdt.packing` | string | `"trit"` (v2) or `"bit2"` (v1) |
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
number that must be quoted for a Stage-2 file — not the design note's
§2.4 table.

### v2 (trit packing) — current numbers, measured exactly

Trit packing stores 5 codes per byte, i.e. 1.6 bits/code ideally —
but each 128-code group wastes the tail byte (3 codes in 1 byte), so
the real code cost is `26*8/128 = 1.625` bits/code:

- T1 layer: `1.625 + 16/128 + 16/I` bits/weight
  (≈ 1.758 at I=2048, ≈ 1.753 at I=6144)
- T2 layer: `3.25 + 32/128 + 16/I` bits/weight
  (≈ 3.508 at I=2048, ≈ 3.503 at I=6144)
- 50% mixed (I=2048): ≈ 2.633 body BPW; 75%: ≈ 3.070

The design note's §2.4 table (0% → 1.732, 50% → 2.597, 75% → 3.033,
100% → 3.457) assumed ideal 1.585-bit packing with no partial-byte
waste; the real v2 numbers are 0.02–0.05 BPW above the table. Quote
the measured file BPW, not the table.

### v1 (2-bit packing) — superseded numbers, for old files

- T1 layer: `2.0 + 16/128 + 16/I` bits/weight
  (≈ 2.133 at I=2048, ≈ 2.128 at I=6144)
- T2 layer: `4.0 + 32/128 + 16/I` bits/weight
  (≈ 4.258 at I=2048, ≈ 4.253 at I=6144)
- 50% mixed (I=2048): ≈ 3.195 body BPW; 75%: ≈ 3.726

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
version ≠ 3, `sdt.format_version` not 1 or 2, `sdt.group_size ≠ 128`,
unknown tensor type, `ne[0] % 128 ≠ 0`, stored byte size ≠ §3 formula
for the file's version, any packed value `== 3` (v1) or any trit byte
`> 242` / partial byte `> 26` (v2), any `alpha1 < 0`, any `alpha2 < 0`,
any `alpha1 == 0` with `alpha2 != 0`, any ratio outside `[0.24, 0.45]`,
truncated file, or a tensor offset outside the file.

## 8. What Stage 2 is NOT (and what it measured)

- Not a ggml type: no `llama.cpp` changes, no `ggml_type` enum entry.
  The submodule `3rdparty/llama.cpp` is untouched.
- Not end-to-end inference: no `llama-model` wiring, no sampler, no
  server. The loader + kernel operate on single linear layers.
- Not fast in production terms: the kernel is scalar, single-threaded,
  no SIMD, double accumulation. `bench_sdt` (`make -C src/sdt bench`,
  results in `bench_results_stage2.json`) measures it against a scalar
  Q4_K_M baseline on Qwen3-1.7B shapes on one AMD EPYC thread: fusion
  +43% decode / +48% prefill vs two-pass, 9-level tied path +14% /
  +13% over fused, decode SDT-75% 0.42 tok/s vs scalar Q4_K 0.35
  (+20%), prefill Q4_K 0.57 vs SDT-75% 0.43 (Q4_K wins prefill; cause
  unproven — the float-accumulation experiment was decode-only).
  Absolute tok/s (~0.3–0.6) is meaningless; only the ratios are
  evidence. No speed claim goes in the paper before a SIMD kernel is
  measured against llama.cpp's SIMD Q4_K_M.
- Not elastic at runtime yet (Stage 3): a file holds both planes, but
  there is no light/heavy runtime switch — the loader loads everything.

## 9. Vocab6 (format v3, Stage 6)

The current operating point (2026-12-21) is full second-plane
coverage plus **vocab6**: embedding and lm_head quantized symmetric
6-bit, per-group scales, group = 128. Quantizer contract (research
pipeline `fake_quant_vocab`):

```
scale[o,g] = absmax(w[o,g]) / 31
code[o,i]  = clamp(round(w[o,i] / scale[o,g]), -31, 31)
w_hat[o,i] = code[o,i] * scale[o,g]        (no row bias)
```

Tensor blob layout (one blob per tensor, little-endian):

1. Packed codes: 6-bit two's complement, LSB-first continuous bit
   stream, row-major. 128 codes = 96 bytes exactly, so group
   boundaries stay byte-aligned. Code -32 (bit pattern `0b100000`)
   is invalid; loaders reject it.
2. fp16 scales `[O, G]`, row-major.

Blob size = `O * G * 96 + O * G * 2` bytes = 6.125 bits/weight
including scales. Dims are `[I_padded, O]` like T1/T2; unpadded `I`
rides in `sdt.cols`. In ggml the canonical block is 128 weights =
128 int8 codes + fp16 scale (130 bytes, local type
`GGML_TYPE_SDT_V6`); the converter unpacks the file's 96 packed
bytes so lm_head vec_dot is a plain int8 dot product with no unpack
in the hot path (internal layout only, not frozen). Embedding
lookup dequantizes via the type traits. There is no `.row_bias`
tensor for vocab6. All SDT vec_dot types take Q8_0 activations
(per-32 absmax/127, quantized once per mul_mat by ggml).

Exporter input: `<name>.v6code` (int8 in [-31, 31]) and
`<name>.v6scale` (float32 [O, G]) in the banks .npz. A file with any
vocab6 tensor is format v3; a vocab6 tensor in a pre-v3 file is
rejected by both loaders.

## 10. Format v4 (2026-12-25): elastic INT4, rest INT8, RCO, rANS

v4 adds the tensor kinds the research checkpoints actually use
(elastic allocation and residual corrections, measured 2026-12-25:
Qwen3-1.7B elastic+RCO KLD 0.28366 at 878,007,568 bytes; Tucy
margin rest-quantized plus rANS estimated 1,936,652,989 bytes).
The v1-v3 kinds are unchanged. A v4 file may mix all kinds.

| Kind | GGUF type id | Meaning |
|---|---|---|
| `SDT_I4` | 1003 | Elastic INT4 matrix, asym group128 |
| `SDT_RCO` | 1004 | Sparse residual corrections for a base matrix |
| `SDT_I8` | 1005 | Rest INT8 tensor, asym group128 |
| `SDT_T1R` | 1010 | T1 with rANS entropy-coded codes |
| `SDT_T2R` | 1011 | T2 with rANS entropy-coded codes |
| `SDT_V6R` | 1012 | Vocab6 with rANS entropy-coded codes |

Inside the fork they map to local ggml ids 46/48/47 and 43/44/45.

### INT4 / INT8 (asym group128, research definition)

Blob: codes, then fp16 scales `[rows*groups]`, then fp16 mins.
INT4 codes are unsigned nibbles, low nibble first, `rows*cols/2`
bytes. INT8 codes are unsigned bytes. Math per group:
`w = code*scale + min`, no row_bias. Dead columns are zero in the
dequantized research weight; the exporter must bake that in (a
dead column with code 0 and min 0, or equivalent), the format
stores no dead mask. Canonical in-memory blocks store signed
codes (`code-8` / `code-128`) and `min' = fp16(min + 8*scale)` /
`fp16(min + 128*scale)`, so vec_dot is a signed sdot plus
`min'*sum(x)`. The fp16 rounding of `min'` is the only deviation
from the research dequantization.

### RCO sparse residual corrections

A tensor named `<base>.rco` with dims `[cols, rows]` of the base
matrix. Blob: 32-byte header (`count` u64, `rows` u32, `cols`
u32, reserved), then `count` entries of 5 bytes: 24-bit little
endian flat index `row*cols+col` plus fp16 residual value.
Entries are strictly increasing by index. Math:
`y[row] += value * x[col]` on the original F32 input, added after
the base matmul and row_bias term. Flat index must fit 24 bits
(rows*cols <= 16,777,215), which covers Qwen3-1.7B/4B linears.

### rANS entropy code sections

Types 1010-1012 replace each packed code section with: freq
table (alphabet u16 values normalized to sum 4096), stream
length u32, byte-rANS stream. Alphabet is 3 for ternary codes
(symbol = code+1) and 63 for vocab6 (symbol = code+31). Scales
and row_bias follow exactly as in the plain types. Decoding is
load-time transcode only: resident weights are the canonical
fixed-code blocks, entropy shrinks the file, not the RAM. The
exporter writes these with `--packing rans`.
