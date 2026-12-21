// SDT Stage 6 LUT kernel implementation. See sdt_kernel_lut.h.
#include "sdt_kernel_lut.h"

#include <algorithm>
#include <cstring>

namespace sdt {
namespace {

// Subgroups per 128-col scale group: 25 full (5 codes) + 1 partial
// (3 codes) = 26, matching the trit byte count.
constexpr int64_t kSubPerGroup = 26;
constexpr int kLutFull = 243;   // 3^5
constexpr int kLutPart = 27;    // 3^3

// Build the 243-entry signed-sum table for 5 int8 activations.
// Byte b = ((((p0*3+p1)*3+p2)*3+p3)*3+p4), p_j = code_j + 1, so
// value(b) = sum_j (p_j - 1) * x_j. Nested loops accumulate the
// running sum; every entry is one add/subtract from its parent.
void build_lut5(const int8_t* x, int16_t* lut) {
    int idx = 0;
    for (int p0 = -1; p0 <= 1; ++p0) {
        const int s0 = p0 * x[0];
        for (int p1 = -1; p1 <= 1; ++p1) {
            const int s1 = s0 + p1 * x[1];
            for (int p2 = -1; p2 <= 1; ++p2) {
                const int s2 = s1 + p2 * x[2];
                for (int p3 = -1; p3 <= 1; ++p3) {
                    const int s3 = s2 + p3 * x[3];
                    lut[idx++] = static_cast<int16_t>(s3 - x[4]);
                    lut[idx++] = static_cast<int16_t>(s3);
                    lut[idx++] = static_cast<int16_t>(s3 + x[4]);
                }
            }
        }
    }
}

void build_lut3(const int8_t* x, int16_t* lut) {
    int idx = 0;
    for (int p0 = -1; p0 <= 1; ++p0) {
        const int s0 = p0 * x[0];
        for (int p1 = -1; p1 <= 1; ++p1) {
            const int s1 = s0 + p1 * x[1];
            lut[idx++] = static_cast<int16_t>(s1 - x[2]);
            lut[idx++] = static_cast<int16_t>(s1);
            lut[idx++] = static_cast<int16_t>(s1 + x[2]);
        }
    }
}

// LUTs for one column tile of one token: [tile_subgroups][243]
// (partial subgroups use the first 27 entries). x points at the
// tile's first column; cols_left is the unpadded width remaining.
// Columns past cols (padding) read as zero activations.
void build_tile_luts(const int8_t* x, int64_t tile_groups,
                     int64_t cols_left, int16_t* luts) {
    for (int64_t g = 0; g < tile_groups; ++g) {
        const int64_t base = g * kGroupSize;
        for (int64_t sub = 0; sub < 25; ++sub) {
            const int64_t c0 = base + sub * 5;
            int8_t xv[5] = {0, 0, 0, 0, 0};
            for (int j = 0; j < 5; ++j) {
                if (c0 + j < cols_left) xv[j] = x[c0 + j];
            }
            build_lut5(xv, luts + (g * kSubPerGroup + sub) * kLutFull);
        }
        const int64_t c0 = base + 125;
        int8_t xv[3] = {0, 0, 0};
        for (int j = 0; j < 3; ++j) {
            if (c0 + j < cols_left) xv[j] = x[c0 + j];
        }
        build_lut3(xv, luts + (g * kSubPerGroup + 25) * kLutFull);
    }
}

// Exact integer group sum S = sum_i code_i * q_i for one row/group,
// from its 26 trit bytes and the tile LUTs for that group.
inline int32_t group_sum_lut(const uint8_t* packed, const int16_t* luts) {
    int32_t s = 0;
    for (int sub = 0; sub < 25; ++sub) {
        s += luts[sub * kLutFull + packed[sub]];
    }
    s += luts[25 * kLutFull + packed[25]];
    return s;
}

}  // namespace

bool pack_for_lut(const Tensor& t, PackedTensor& out) {
    if (t.is_v6) return false;
    out.name = t.name;
    out.is_t2 = t.is_t2;
    out.rows = t.rows;
    out.cols = t.cols;
    out.cols_padded = t.cols_padded;
    out.groups = t.groups;
    const size_t n_bytes =
        static_cast<size_t>(t.rows * t.groups) * kTritBytesPerGroup;
    out.packed1.assign(n_bytes, 0);
    // pack_codes_trit packs a whole [rows * cols_padded] code array;
    // rows are group-aligned so the byte layout matches per-row
    // [groups * 26] exactly.
    pack_codes_trit(t.code1.data(),
                    static_cast<size_t>(t.rows * t.cols_padded),
                    out.packed1.data());
    if (t.is_t2) {
        out.packed2.assign(n_bytes, 0);
        pack_codes_trit(t.code2.data(),
                        static_cast<size_t>(t.rows * t.cols_padded),
                        out.packed2.data());
    } else {
        out.packed2.clear();
    }
    out.alpha1 = t.alpha1;
    out.alpha2 = t.alpha2;
    out.row_bias = t.row_bias;
    return true;
}

void matvec_int8_lut(const PackedTensor& t, const int8_t* q, float scale,
                     float* y, int64_t tile_cols) {
    const int64_t tile_groups = std::max<int64_t>(1, tile_cols / kGroupSize);
    std::vector<double> acc(static_cast<size_t>(t.rows), 0.0);
    std::vector<int16_t> luts(
        static_cast<size_t>(tile_groups * kSubPerGroup * kLutFull));
    std::vector<int32_t> sg(static_cast<size_t>(t.groups), 0);
    for (int64_t g = 0; g < t.groups; ++g) {
        const int64_t base = g * kGroupSize;
        const int64_t len = std::min<int64_t>(kGroupSize, t.cols - base);
        int32_t s = 0;
        for (int64_t j = 0; j < len; ++j) s += q[base + j];
        sg[static_cast<size_t>(g)] = s;
    }
    for (int64_t g0 = 0; g0 < t.groups; g0 += tile_groups) {
        const int64_t tg = std::min(tile_groups, t.groups - g0);
        build_tile_luts(q + g0 * kGroupSize, tg,
                        t.cols - g0 * kGroupSize, luts.data());
        for (int64_t o = 0; o < t.rows; ++o) {
            const uint8_t* p1 = t.packed1.data() +
                static_cast<size_t>((o * t.groups + g0) * kSubPerGroup);
            const uint8_t* p2 = t.is_t2
                ? t.packed2.data() +
                      static_cast<size_t>((o * t.groups + g0) * kSubPerGroup)
                : nullptr;
            const float* a1 = t.alpha1.data() + o * t.groups + g0;
            const float* a2 = t.is_t2 ? t.alpha2.data() + o * t.groups + g0
                                      : nullptr;
            const double beta = static_cast<double>(t.row_bias[o]);
            double a = acc[static_cast<size_t>(o)];
            for (int64_t g = 0; g < tg; ++g) {
                const int16_t* gl =
                    luts.data() + static_cast<size_t>(g * kSubPerGroup * kLutFull);
                const int32_t s1 = group_sum_lut(p1 + g * kSubPerGroup, gl);
                const double bsg =
                    beta * static_cast<double>(sg[static_cast<size_t>(g0 + g)]);
                if (!t.is_t2) {
                    a += static_cast<double>(a1[g]) * s1 + bsg;
                } else if (group_is_tied(a1[g], a2[g])) {
                    const int32_t s2 =
                        group_sum_lut(p2 + g * kSubPerGroup, gl);
                    a += static_cast<double>(a1[g]) / 3.0 *
                             static_cast<double>(3 * s1 + s2) +
                         bsg;
                } else {
                    const int32_t s2 =
                        group_sum_lut(p2 + g * kSubPerGroup, gl);
                    a += static_cast<double>(a1[g]) * s1 +
                         static_cast<double>(a2[g]) * s2 + bsg;
                }
            }
            acc[static_cast<size_t>(o)] = a;
        }
    }
    for (int64_t o = 0; o < t.rows; ++o) {
        y[o] = static_cast<float>(static_cast<double>(scale) *
                                  acc[static_cast<size_t>(o)]);
    }
}

void matmat_int8_rows_lut(const PackedTensor& t, const int8_t* q,
                          const float* scales, int64_t n_tokens, float* y,
                          int64_t tile_cols) {
    const int64_t tile_groups = std::max<int64_t>(1, tile_cols / kGroupSize);
    std::vector<double> acc(static_cast<size_t>(n_tokens * t.rows), 0.0);
    // LUTs for all tokens in the tile: [tok][subgroup][243].
    std::vector<int16_t> luts(static_cast<size_t>(
        n_tokens * tile_groups * kSubPerGroup * kLutFull));
    std::vector<int32_t> sg(static_cast<size_t>(n_tokens * t.groups), 0);
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const int8_t* qt = q + tok * t.cols;
        for (int64_t g = 0; g < t.groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len = std::min<int64_t>(kGroupSize, t.cols - base);
            int32_t s = 0;
            for (int64_t j = 0; j < len; ++j) s += qt[base + j];
            sg[static_cast<size_t>(tok * t.groups + g)] = s;
        }
    }
    const size_t lut_stride =
        static_cast<size_t>(tile_groups * kSubPerGroup * kLutFull);
    for (int64_t g0 = 0; g0 < t.groups; g0 += tile_groups) {
        const int64_t tg = std::min(tile_groups, t.groups - g0);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            build_tile_luts(q + tok * t.cols + g0 * kGroupSize, tg,
                            t.cols - g0 * kGroupSize,
                            luts.data() + static_cast<size_t>(tok) * lut_stride);
        }
        for (int64_t o = 0; o < t.rows; ++o) {
            const uint8_t* p1 = t.packed1.data() +
                static_cast<size_t>((o * t.groups + g0) * kSubPerGroup);
            const uint8_t* p2 = t.is_t2
                ? t.packed2.data() +
                      static_cast<size_t>((o * t.groups + g0) * kSubPerGroup)
                : nullptr;
            const float* a1 = t.alpha1.data() + o * t.groups + g0;
            const float* a2 = t.is_t2 ? t.alpha2.data() + o * t.groups + g0
                                      : nullptr;
            const double beta = static_cast<double>(t.row_bias[o]);
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                const int16_t* tl =
                    luts.data() + static_cast<size_t>(tok) * lut_stride;
                double a = acc[static_cast<size_t>(tok * t.rows + o)];
                for (int64_t g = 0; g < tg; ++g) {
                    const int16_t* gl = tl + static_cast<size_t>(
                        g * kSubPerGroup * kLutFull);
                    const int32_t s1 =
                        group_sum_lut(p1 + g * kSubPerGroup, gl);
                    const double bsg = beta * static_cast<double>(
                        sg[static_cast<size_t>(tok * t.groups + g0 + g)]);
                    if (!t.is_t2) {
                        a += static_cast<double>(a1[g]) * s1 + bsg;
                    } else if (group_is_tied(a1[g], a2[g])) {
                        const int32_t s2 =
                            group_sum_lut(p2 + g * kSubPerGroup, gl);
                        a += static_cast<double>(a1[g]) / 3.0 *
                                 static_cast<double>(3 * s1 + s2) +
                             bsg;
                    } else {
                        const int32_t s2 =
                            group_sum_lut(p2 + g * kSubPerGroup, gl);
                        a += static_cast<double>(a1[g]) * s1 +
                             static_cast<double>(a2[g]) * s2 + bsg;
                    }
                }
                acc[static_cast<size_t>(tok * t.rows + o)] = a;
            }
        }
    }
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const double scale = static_cast<double>(scales[tok]);
        for (int64_t o = 0; o < t.rows; ++o) {
            y[tok * t.rows + o] = static_cast<float>(
                scale * acc[static_cast<size_t>(tok * t.rows + o)]);
        }
    }
}

}  // namespace sdt
