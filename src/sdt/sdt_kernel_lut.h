// SDT Stage 6: LUT add/subtract kernel (phone co-design requirement,
// 2026-12-17). No unpack-to-float: weights stay trit-packed (5 codes
// per byte, 0.203 bytes/weight) and activations are int8. For each
// subgroup of 5 columns the 243 possible signed sums
// sum_j code_j * q_j (code_j in {-1,0,1}) are precomputed into a
// table; the inner loop is then one table lookup + integer add per
// packed byte, per plane. Group sums are exact integers, so results
// are bit-identical to the scalar int8 fused kernel.
//
// Why this shape: decode is bandwidth-bound. The packed form reads
// ~4.9x fewer weight bytes than unpacked int8 codes; a lookup per
// 5 weights keeps compute below the memory stream. The 5-weight
// subgroup is exactly the trit byte, so format and kernel tile are
// one design (layout still NOT frozen: freeze needs Phone 2a
// bandwidth-saturation numbers, see README).
//
// Cache tiling: columns are processed in tiles (default 256 cols =
// 2 scale groups) so the per-token LUTs (52 subgroups x 243 int16 =
// ~25 KB) stay L1/L2-resident while rows stream past them. Prefill
// builds LUTs for all tokens in the tile first, then reads each
// row's packed weights once for all tokens.
#pragma once

#include <cstdint>
#include <vector>

#include "sdt_kernel.h"

namespace sdt {

// Trit-packed tensor for the LUT kernel. Built from a Tensor by
// pack_for_lut(); the loader path can fill it directly from a file
// blob later (same byte layout as format v2/v3 code sections).
struct PackedTensor {
    std::string name;
    bool is_t2 = false;
    int64_t rows = 0;
    int64_t cols = 0;         // unpadded
    int64_t cols_padded = 0;  // multiple of 128
    int64_t groups = 0;       // cols_padded / 128
    std::vector<uint8_t> packed1;  // [rows * groups * 26] trit bytes
    std::vector<uint8_t> packed2;  // T2 only
    std::vector<float> alpha1;     // [rows * groups]
    std::vector<float> alpha2;     // T2 only
    std::vector<float> row_bias;   // [rows]
};

// Pack a T1/T2 Tensor for the LUT kernel. Returns false for vocab6
// tensors (different code alphabet; vocab6 keeps its own path).
bool pack_for_lut(const Tensor& t, PackedTensor& out);

// Decode: one token, int8 activations q[cols], per-token scale.
// y[o] = scale * (sum_g a1*S1 + a2*S2 + beta*sum(q in g)), exact
// integer S1/S2 via LUT. tile_cols must be a multiple of 128.
void matvec_int8_lut(const PackedTensor& t, const int8_t* q, float scale,
                     float* y, int64_t tile_cols = 256);

// Prefill rows-outer: q is [n_tokens * cols], scales per token,
// y is [n_tokens * rows] token-major.
void matmat_int8_rows_lut(const PackedTensor& t, const int8_t* q,
                          const float* scales, int64_t n_tokens, float* y,
                          int64_t tile_cols = 256);

}  // namespace sdt
