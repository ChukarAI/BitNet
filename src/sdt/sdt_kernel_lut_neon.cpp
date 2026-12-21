// SDT Stage 6 NEON add/subtract kernel. See sdt_kernel_lut_neon.h.
#include "sdt_kernel_lut_neon.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sdt {

#if defined(__ARM_NEON)

bool neon_addsub_available() { return true; }

namespace {

// Exact integer sum_i code_i * q_i over len columns (len <= 128).
int32_t group_sum_neon(const int8_t* codes, const int8_t* q, int64_t len) {
    const int8x16_t one = vdupq_n_s8(1);
    const int8x16_t minus_one = vdupq_n_s8(-1);
    const int8x16_t zero = vdupq_n_s8(0);
    int32x4_t acc = vdupq_n_s32(0);
    int64_t j = 0;
    for (; j + 16 <= len; j += 16) {
        const int8x16_t c = vld1q_s8(codes + j);
        const int8x16_t x = vld1q_s8(q + j);
        const uint8x16_t pos = vceqq_s8(c, one);
        const uint8x16_t neg = vceqq_s8(c, minus_one);
        int8x16_t t = vbslq_s8(pos, x, zero);
        t = vbslq_s8(neg, vnegq_s8(x), t);
        acc = vaddq_s32(acc, vpaddlq_s16(vpaddlq_s8(t)));
    }
    int32_t s = vaddvq_s32(acc);
    for (; j < len; ++j) {
        s += static_cast<int32_t>(codes[j]) * static_cast<int32_t>(q[j]);
    }
    return s;
}

}  // namespace

void matvec_int8_neon_addsub(const Tensor& t, const int8_t* q, float scale,
                             float* y) {
    for (int64_t o = 0; o < t.rows; ++o) {
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 =
            t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * t.groups;
        const float* a2 = t.is_t2 ? t.alpha2.data() + o * t.groups : nullptr;
        const double beta = static_cast<double>(t.row_bias[o]);
        double acc = 0.0;
        for (int64_t g = 0; g < t.groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len =
                base + kGroupSize <= t.cols ? kGroupSize : t.cols - base;
            int32_t sg = 0;
            for (int64_t j = 0; j < len; ++j) sg += q[base + j];
            const int32_t s1 = group_sum_neon(c1 + base, q + base, len);
            const double bsg = beta * static_cast<double>(sg);
            if (!t.is_t2) {
                acc += static_cast<double>(a1[g]) * s1 + bsg;
            } else if (group_is_tied(a1[g], a2[g])) {
                const int32_t s2 = group_sum_neon(c2 + base, q + base, len);
                acc += static_cast<double>(a1[g]) / 3.0 *
                           static_cast<double>(3 * s1 + s2) +
                       bsg;
            } else {
                const int32_t s2 = group_sum_neon(c2 + base, q + base, len);
                acc += static_cast<double>(a1[g]) * s1 +
                       static_cast<double>(a2[g]) * s2 + bsg;
            }
        }
        y[o] = static_cast<float>(static_cast<double>(scale) * acc);
    }
}

#else  // !__ARM_NEON

bool neon_addsub_available() { return false; }

void matvec_int8_neon_addsub(const Tensor& t, const int8_t* q, float scale,
                             float* y) {
    matmat_int8(t, q, &scale, 1, y);
}

#endif

}  // namespace sdt
