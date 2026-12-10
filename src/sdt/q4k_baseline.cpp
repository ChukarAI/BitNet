// Q4_K baseline: ggml quantizer/dequantizer ported from llama.cpp
// ggml/src/ggml-quants.c (MIT). Only the _ref quantizer path is used
// (the AVX2/SIMD quantize_row_q4_K is not ported: the benchmark is
// scalar on both sides by design).
#include "q4k_baseline.h"

#include <cassert>
#include <cmath>
#include <cstring>

namespace q4k {
namespace {

inline int qk_min(int a, int b) { return a < b ? a : b; }
inline int qk_max(int a, int b) { return a > b ? a : b; }

// fp16 <-> fp32 conversions (round-to-nearest-even on the way down).
uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp == 255) {  // inf / nan
        return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0));
    }
    if (exp == 0) {  // zero / subnormal fp32 -> signed zero
        return static_cast<uint16_t>(sign);
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow
    if (e <= 0) {  // subnormal fp16 (or zero)
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        uint32_t v = m >> shift;
        // Round to nearest even on the dropped bits.
        const uint32_t dropped = m & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (dropped > half || (dropped == half && (v & 1u))) ++v;
        return static_cast<uint16_t>(sign | v);
    }
    // Normal: round mantissa to 10 bits.
    uint32_t m = mant + 0x1000u + ((mant >> 13) & 1u);
    if (m & 0x800000u) {  // mantissa overflow -> bump exponent
        m = 0;
        if (e + 1 >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | ((e + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (e << 10) | (m >> 13));
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 0x1;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            float v = static_cast<float>(mant) / 1024.0f;
            v *= 6.103515625e-05f;  // 2^-14
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline int nearest_int(float fval) {
    assert(std::fabs(fval) <= 4194303.f);
    float val = fval + 12582912.f;
    int i = 0;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d,
                             uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Verbatim from ggml-quants.c: optimal (weighted least squares) scale
// search for one 32-weight group, nmax = 15 levels.
float make_qkx2_quants(int n, int nmax, const float* x,
                       const float* weights, uint8_t* L, float* the_min,
                       uint8_t* Laux, float rmin, float rdelta, int nstep,
                       bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min);
    float scale = 1 / iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * (x[i] - min));
        L[i] = static_cast<uint8_t>(qk_max(0, qk_min(nmax, l)));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? std::fabs(diff) : diff * diff;
        best_error += weights[i] * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * (x[i] - min));
            l = qk_max(0, qk_min(nmax, l));
            Laux[i] = static_cast<uint8_t>(l);
            float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? std::fabs(diff) : diff * diff;
                cur_error += weights[i] * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

}  // namespace

void quantize_row(const float* x, Block* y, int64_t k) {
    assert(k % kBlockWeights == 0);
    const int nb = static_cast<int>(k / kBlockWeights);

    uint8_t L[kBlockWeights];
    uint8_t Laux[32];
    float weights[32];
    float mins[kBlockWeights / 32];
    float scales[kBlockWeights / 32];

    for (int i = 0; i < nb; i++) {
        float max_scale = 0;
        float max_min = 0;
        for (int j = 0; j < kBlockWeights / 32; ++j) {
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l)
                sum_x2 += x[32 * j + l] * x[32 * j + l];
            float av_x = std::sqrt(sum_x2 / 32);
            for (int l = 0; l < 32; ++l)
                weights[l] = av_x + std::fabs(x[32 * j + l]);
            scales[j] = make_qkx2_quants(32, 15, x + 32 * j, weights,
                                         L + 32 * j, &mins[j], Laux, -1.f,
                                         0.1f, 20, false);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }

        float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
        float inv_min = max_min > 0 ? 63.f / max_min : 0.f;
        for (int j = 0; j < kBlockWeights / 32; ++j) {
            uint8_t ls = static_cast<uint8_t>(nearest_int(inv_scale * scales[j]));
            uint8_t lm = static_cast<uint8_t>(nearest_int(inv_min * mins[j]));
            ls = static_cast<uint8_t>(qk_min(63, ls));
            lm = static_cast<uint8_t>(qk_min(63, lm));
            if (j < 4) {
                y[i].scales[j] = ls;
                y[i].scales[j + 4] = lm;
            } else {
                y[i].scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                y[i].scales[j - 4] |= ((ls >> 4) << 6);
                y[i].scales[j - 0] |= ((lm >> 4) << 6);
            }
        }
        y[i].d = fp32_to_fp16(max_scale / 63.f);
        y[i].dmin = fp32_to_fp16(max_min / 63.f);

        uint8_t sc, m;
        for (int j = 0; j < kBlockWeights / 32; ++j) {
            get_scale_min_k4(j, y[i].scales, &sc, &m);
            const float d = fp16_to_fp32(y[i].d) * sc;
            if (!d) continue;
            const float dm = fp16_to_fp32(y[i].dmin) * m;
            for (int ii = 0; ii < 32; ++ii) {
                int l = nearest_int((x[32 * j + ii] + dm) / d);
                l = qk_max(0, qk_min(15, l));
                L[32 * j + ii] = static_cast<uint8_t>(l);
            }
        }

        uint8_t* q = y[i].qs;
        for (int j = 0; j < kBlockWeights; j += 64) {
            for (int l = 0; l < 32; ++l)
                q[l] = L[j + l] | (L[j + l + 32] << 4);
            q += 32;
        }

        x += kBlockWeights;
    }
}

void dequantize_row(const Block* x, float* y, int64_t k) {
    assert(k % kBlockWeights == 0);
    const int nb = static_cast<int>(k / kBlockWeights);

    for (int i = 0; i < nb; i++) {
        const uint8_t* q = x[i].qs;

        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);

        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < kBlockWeights; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

Layer Layer::quantize(const float* w, int64_t rows, int64_t cols) {
    assert(cols % kBlockWeights == 0);
    Layer l;
    l.rows = rows;
    l.cols = cols;
    l.blocks.resize(static_cast<size_t>(rows * cols / kBlockWeights));
    for (int64_t o = 0; o < rows; ++o) {
        quantize_row(w + o * cols,
                     l.blocks.data() + o * cols / kBlockWeights, cols);
    }
    return l;
}

void matvec(const Layer& l, const float* x, float* y) {
    std::vector<float> w(static_cast<size_t>(l.cols));
    const int64_t nb = l.cols / kBlockWeights;
    for (int64_t o = 0; o < l.rows; ++o) {
        dequantize_row(l.blocks.data() + o * nb, w.data(), l.cols);
        float acc = 0.0f;
        for (int64_t i = 0; i < l.cols; ++i) acc += x[i] * w[static_cast<size_t>(i)];
        y[o] = acc;
    }
}

void matmat_rows(const Layer& l, const float* x, int64_t n_tokens,
                 float* y) {
    std::vector<float> w(static_cast<size_t>(l.cols));
    const int64_t nb = l.cols / kBlockWeights;
    for (int64_t o = 0; o < l.rows; ++o) {
        dequantize_row(l.blocks.data() + o * nb, w.data(), l.cols);
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            const float* xt = x + tok * l.cols;
            float acc = 0.0f;
            for (int64_t i = 0; i < l.cols; ++i) {
                acc += xt[i] * w[static_cast<size_t>(i)];
            }
            y[tok * l.rows + o] = acc;
        }
    }
}

void dequantize_layer(const Layer& l, std::vector<float>& w_out) {
    w_out.assign(static_cast<size_t>(l.rows * l.cols), 0.0f);
    const int64_t nb = l.cols / kBlockWeights;
    for (int64_t o = 0; o < l.rows; ++o) {
        dequantize_row(l.blocks.data() + o * nb,
                       w_out.data() + o * l.cols, l.cols);
    }
}

}  // namespace q4k
