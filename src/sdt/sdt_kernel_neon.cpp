// SDT Stage-5 NEON kernel (ARM64, Vibe Local path). Same math and
// structure as the AVX2 kernel in sdt_kernel_avx2.cpp, mirrored to
// NEON intrinsics: float64x2_t accumulators (2 doubles per register),
// two independent accumulator sets per sum to hide the FMA latency,
// group sums in double, beta term from a per-group sum(x) precomputed
// once. Compiled only on ARM64 (__ARM_NEON); everywhere else this
// file provides stubs and dispatch falls back to scalar.
//
// NOTE: this path is compile-verified only (NDK aarch64 clang). It
// has NOT been executed on ARM hardware in this workspace; run the
// test_sdt SIMD tests on a real ARM64 device before trusting it in a
// release build. The algorithm is identical to the AVX2 path, which
// is tested to 1e-6 against the scalar kernel on x86_64.
#include "sdt_kernel_simd.h"

#include <cmath>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sdt {
namespace detail {

#if defined(__ARM_NEON)

namespace {

// Horizontal sum of two float64x2_t (4 doubles total).
inline double hsum2(float64x2_t a, float64x2_t b) {
    const float64x2_t s = vaddq_f64(a, b);
    return vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
}

// Convert the first 4 int8 codes to two float64x2_t (cols 0-1 / 2-3).
inline void codes_to_f64(const int8_t* c, float64x2_t& d0,
                         float64x2_t& d1) {
    const int8x8_t b = vld1_s8(c);  // loads 8, low 4 used
    const int16x8_t s16 = vmovl_s8(b);
    const int32x4_t s32 = vmovl_s16(vget_low_s16(s16));
    // No direct int32->float64 NEON intrinsic: widen to int64 first.
    d0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(s32)));
    d1 = vcvtq_f64_s64(vmovl_s32(vget_high_s32(s32)));
}

// Convert 4 floats to two float64x2_t.
inline void floats_to_f64(const float* x, float64x2_t& d0,
                          float64x2_t& d1) {
    const float32x4_t v = vld1q_f32(x);
    d0 = vcvt_f64_f32(vget_low_f32(v));
    d1 = vcvt_high_f64_f32(v);
}

// One 4-column block of a single code plane into accumulators a0/a1.
inline void dot4_1plane(const float* x, const int8_t* c,
                        float64x2_t& a0, float64x2_t& a1) {
    float64x2_t xd0, xd1, cd0, cd1;
    floats_to_f64(x, xd0, xd1);
    codes_to_f64(c, cd0, cd1);
    a0 = vfmaq_f64(a0, cd0, xd0);
    a1 = vfmaq_f64(a1, cd1, xd1);
}

// One 4-column block of the tied 9-level code L = 3*T1 + T2.
inline void dot4_tied(const float* x, const int8_t* c1, const int8_t* c2,
                      float64x2_t& a0, float64x2_t& a1) {
    float64x2_t xd0, xd1, ld0, ld1;
    floats_to_f64(x, xd0, xd1);
    const int8x8_t b1 = vld1_s8(c1);
    const int8x8_t b2 = vld1_s8(c2);
    const int8x8_t l =
        vadd_s8(vadd_s8(b1, b1), vadd_s8(b1, b2));  // 3*b1 + b2
    const int16x8_t s16 = vmovl_s8(l);
    const int32x4_t s32 = vmovl_s16(vget_low_s16(s16));
    // No direct int32->float64 NEON intrinsic: widen to int64 first.
    ld0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(s32)));
    ld1 = vcvtq_f64_s64(vmovl_s32(vget_high_s32(s32)));
    a0 = vfmaq_f64(a0, ld0, xd0);
    a1 = vfmaq_f64(a1, ld1, xd1);
}

double group_s1(const float* x, const int8_t* c1, int64_t len) {
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
    int64_t j = 0;
    const int64_t n4 = len & ~3LL;
    for (; j + 8 <= n4; j += 8) {
        dot4_1plane(x + j, c1 + j, a0, a1);
        dot4_1plane(x + j + 4, c1 + j + 4, b0, b1);
    }
    if (j < n4) {
        dot4_1plane(x + j, c1 + j, a0, a1);
        j += 4;
    }
    double s = hsum2(a0, a1) + hsum2(b0, b1);
    for (; j < len; ++j) {
        s += static_cast<double>(x[j]) * static_cast<double>(c1[j]);
    }
    return s;
}

void group_s1s2(const float* x, const int8_t* c1, const int8_t* c2,
                int64_t len, double& s1, double& s2) {
    float64x2_t a10 = vdupq_n_f64(0.0), a11 = vdupq_n_f64(0.0);
    float64x2_t b10 = vdupq_n_f64(0.0), b11 = vdupq_n_f64(0.0);
    float64x2_t a20 = vdupq_n_f64(0.0), a21 = vdupq_n_f64(0.0);
    float64x2_t b20 = vdupq_n_f64(0.0), b21 = vdupq_n_f64(0.0);
    int64_t j = 0;
    const int64_t n4 = len & ~3LL;
    for (; j + 8 <= n4; j += 8) {
        dot4_1plane(x + j, c1 + j, a10, a11);
        dot4_1plane(x + j, c2 + j, a20, a21);
        dot4_1plane(x + j + 4, c1 + j + 4, b10, b11);
        dot4_1plane(x + j + 4, c2 + j + 4, b20, b21);
    }
    if (j < n4) {
        dot4_1plane(x + j, c1 + j, a10, a11);
        dot4_1plane(x + j, c2 + j, a20, a21);
        j += 4;
    }
    s1 = hsum2(a10, a11) + hsum2(b10, b11);
    s2 = hsum2(a20, a21) + hsum2(b20, b21);
    for (; j < len; ++j) {
        s1 += static_cast<double>(x[j]) * static_cast<double>(c1[j]);
        s2 += static_cast<double>(x[j]) * static_cast<double>(c2[j]);
    }
}

double group_sL(const float* x, const int8_t* c1, const int8_t* c2,
                int64_t len) {
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
    int64_t j = 0;
    const int64_t n4 = len & ~3LL;
    for (; j + 8 <= n4; j += 8) {
        dot4_tied(x + j, c1 + j, c2 + j, a0, a1);
        dot4_tied(x + j + 4, c1 + j + 4, c2 + j + 4, b0, b1);
    }
    if (j < n4) {
        dot4_tied(x + j, c1 + j, c2 + j, a0, a1);
        j += 4;
    }
    double s = hsum2(a0, a1) + hsum2(b0, b1);
    for (; j < len; ++j) {
        const int L = 3 * static_cast<int>(c1[j]) +
                      static_cast<int>(c2[j]);
        s += static_cast<double>(x[j]) * static_cast<double>(L);
    }
    return s;
}

void group_sums_x(const float* x, int64_t cols, int64_t groups,
                  std::vector<double>& sg) {
    sg.assign(static_cast<size_t>(groups), 0.0);
    for (int64_t g = 0; g < groups; ++g) {
        const int64_t base = g * kGroupSize;
        const int64_t len = base + kGroupSize <= cols
                                ? kGroupSize
                                : cols - base;
        double s = 0.0;
        for (int64_t j = 0; j < len; ++j) {
            s += static_cast<double>(x[base + j]);
        }
        sg[static_cast<size_t>(g)] = s;
    }
}

}  // namespace

bool neon_available() { return true; }  // NEON is mandatory on ARMv8

void neon_matvec(const Tensor& t, const float* x, float* y) {
    std::vector<double> sg;
    group_sums_x(x, t.cols, t.groups, sg);
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        double acc = 0.0;
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 =
            t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * groups;
        const float* a2 =
            t.is_t2 ? t.alpha2.data() + o * groups : nullptr;
        const double beta = static_cast<double>(t.row_bias[o]);
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            const double sgv = sg[static_cast<size_t>(g)];
            if (!t.is_t2) {
                const double s1 = group_s1(x + base, c1 + base, len);
                acc += static_cast<double>(a1[g]) * s1 + beta * sgv;
            } else if (group_is_tied(a1[g], a2[g])) {
                const double sL = group_sL(x + base, c1 + base, c2 + base, len);
                acc += static_cast<double>(a1[g]) / 3.0 * sL + beta * sgv;
            } else {
                double s1 = 0.0, s2 = 0.0;
                group_s1s2(x + base, c1 + base, c2 + base, len, s1, s2);
                acc += static_cast<double>(a1[g]) * s1 +
                       static_cast<double>(a2[g]) * s2 + beta * sgv;
            }
        }
        y[o] = static_cast<float>(acc);
    }
}

void neon_matmat_rows(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y) {
    // Transpose x to [cols][npt]; npt is n_tokens rounded up to 2,
    // padded with zeros. Token blocks are 2 wide (float64x2_t).
    const int64_t npt = (n_tokens + 1) & ~1LL;
    std::vector<float> xt(
        static_cast<size_t>(t.cols * npt), 0.0f);
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        for (int64_t i = 0; i < t.cols; ++i) {
            xt[static_cast<size_t>(i * npt + tok)] =
                x[tok * t.cols + i];
        }
    }
    std::vector<double> sg(
        static_cast<size_t>(t.groups * npt), 0.0);
    for (int64_t g = 0; g < t.groups; ++g) {
        const int64_t base = g * kGroupSize;
        const int64_t len = base + kGroupSize <= t.cols
                                ? kGroupSize
                                : t.cols - base;
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            double s = 0.0;
            for (int64_t j = 0; j < len; ++j) {
                s += static_cast<double>(x[tok * t.cols + base + j]);
            }
            sg[static_cast<size_t>(g * npt + tok)] = s;
        }
    }

    std::vector<double> acc(
        static_cast<size_t>(n_tokens * t.rows), 0.0);
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 =
            t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * groups;
        const float* a2 =
            t.is_t2 ? t.alpha2.data() + o * groups : nullptr;
        const double beta = static_cast<double>(t.row_bias[o]);
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            const bool tied = t.is_t2 && group_is_tied(a1[g], a2[g]);
            for (int64_t tb = 0; tb < npt; tb += 2) {
                float64x2_t s1v = vdupq_n_f64(0.0);
                float64x2_t s2v = vdupq_n_f64(0.0);
                for (int64_t j = 0; j < len; ++j) {
                    const float* xtj = xt.data() + (base + j) * npt + tb;
                    const float32x2_t xv = vld1_f32(xtj);
                    const float64x2_t xd = vcvt_f64_f32(xv);
                    if (!t.is_t2) {
                        const float64x2_t cd =
                            vdupq_n_f64(static_cast<double>(c1[base + j]));
                        s1v = vfmaq_f64(s1v, cd, xd);
                    } else if (tied) {
                        const int L = 3 * static_cast<int>(c1[base + j]) +
                                      static_cast<int>(c2[base + j]);
                        const float64x2_t ld =
                            vdupq_n_f64(static_cast<double>(L));
                        s1v = vfmaq_f64(s1v, ld, xd);
                    } else {
                        const float64x2_t c1d = vdupq_n_f64(
                            static_cast<double>(c1[base + j]));
                        const float64x2_t c2d = vdupq_n_f64(
                            static_cast<double>(c2[base + j]));
                        s1v = vfmaq_f64(s1v, c1d, xd);
                        s2v = vfmaq_f64(s2v, c2d, xd);
                    }
                }
                double s1t[2], s2t[2];
                vst1q_f64(s1t, s1v);
                vst1q_f64(s2t, s2v);
                const double sc1 = tied
                    ? static_cast<double>(a1[g]) / 3.0
                    : static_cast<double>(a1[g]);
                for (int64_t k = 0; k < 2 && tb + k < n_tokens; ++k) {
                    const double sgv =
                        sg[static_cast<size_t>(g * npt + tb + k)];
                    double contrib = 0.0;
                    if (!t.is_t2 || tied) {
                        contrib = sc1 * s1t[k] + beta * sgv;
                    } else {
                        contrib = sc1 * s1t[k] +
                                  static_cast<double>(a2[g]) * s2t[k] +
                                  beta * sgv;
                    }
                    acc[static_cast<size_t>((tb + k) * rows + o)] += contrib;
                }
            }
        }
    }
    for (int64_t i = 0; i < n_tokens * rows; ++i) {
        y[i] = static_cast<float>(acc[static_cast<size_t>(i)]);
    }
}

#else  // not ARM/NEON: stubs, dispatch falls back to scalar

bool neon_available() { return false; }
void neon_matvec(const Tensor&, const float*, float*) {}
void neon_matmat_rows(const Tensor&, const float*, int64_t, float*) {}

#endif  // __ARM_NEON

}  // namespace detail
}  // namespace sdt
