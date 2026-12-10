// SDT Stage-5 AVX2 kernel (x86_64). Compiled with -mavx2 -mfma (see
// Makefile); the scalar files are compiled without it, so the scalar
// baseline stays a true scalar baseline.
//
// Design: the scalar kernel is latency-bound (one sequential double
// add chain per sum). The vector path breaks that chain two ways:
//   * 4 doubles per __m256d, FMA instead of mul+add;
//   * two independent accumulator sets per sum (even/odd 8-column
//     blocks), so the FMA latency (~4 cycles) is hidden.
// Group sums are double, exactly like the scalar kernel; only the
// summation order differs, so results must agree to ~1e-6.
// The beta term uses a per-group sum(x) precomputed once (scalar
// double loop, same order as the scalar kernel) instead of once per
// row -- it does not depend on the row.
#include "sdt_kernel_simd.h"

#include <cmath>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace sdt {
namespace detail {

#if defined(__AVX2__)

namespace {

// Horizontal sum of two __m256d (8 doubles total).
inline double hsum2(__m256d a, __m256d b) {
    const __m256d s = _mm256_add_pd(a, b);
    const __m128d lo = _mm256_castpd256_pd128(s);
    const __m128d hi = _mm256_extractf128_pd(s, 1);
    const __m128d t = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(t, _mm_shuffle_pd(t, t, 1)));
}

// One 8-column block of a single code plane into accumulators a0/a1
// (cols 0-3 / 4-7 of the block). Codes are int8 in {-1,0,1}.
inline void dot8_1plane(const float* x, const int8_t* c, __m256d& a0,
                        __m256d& a1) {
    const __m128 xf0 = _mm_loadu_ps(x);
    const __m128 xf1 = _mm_loadu_ps(x + 4);
    const __m256d xd0 = _mm256_cvtps_pd(xf0);
    const __m256d xd1 = _mm256_cvtps_pd(xf1);
    const __m128i b = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(c));
    const __m256d cd0 =
        _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(b));
    const __m256d cd1 = _mm256_cvtepi32_pd(
        _mm_cvtepi8_epi32(_mm_srli_si128(b, 4)));
    a0 = _mm256_fmadd_pd(cd0, xd0, a0);
    a1 = _mm256_fmadd_pd(cd1, xd1, a1);
}

// One 8-column block of the tied 9-level code L = 3*T1 + T2 in
// {-4..4} into accumulators a0/a1. The int8 adds cannot overflow:
// |3*c1 + c2| <= 4.
inline void dot8_tied(const float* x, const int8_t* c1, const int8_t* c2,
                      __m256d& a0, __m256d& a1) {
    const __m128 xf0 = _mm_loadu_ps(x);
    const __m128 xf1 = _mm_loadu_ps(x + 4);
    const __m256d xd0 = _mm256_cvtps_pd(xf0);
    const __m256d xd1 = _mm256_cvtps_pd(xf1);
    const __m128i b1 = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(c1));
    const __m128i b2 = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(c2));
    const __m128i l = _mm_add_epi8(
        _mm_add_epi8(b1, b1), _mm_add_epi8(b1, b2));
    const __m256d ld0 =
        _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(l));
    const __m256d ld1 = _mm256_cvtepi32_pd(
        _mm_cvtepi8_epi32(_mm_srli_si128(l, 4)));
    a0 = _mm256_fmadd_pd(ld0, xd0, a0);
    a1 = _mm256_fmadd_pd(ld1, xd1, a1);
}

// Group sums over len columns (len <= 128). Two accumulator sets
// (even/odd 8-column blocks) hide the FMA latency; the scalar tail
// covers len % 8.
double group_s1(const float* x, const int8_t* c1, int64_t len) {
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d b0 = _mm256_setzero_pd(), b1 = _mm256_setzero_pd();
    int64_t j = 0;
    const int64_t n8 = len & ~7LL;
    for (; j + 16 <= n8; j += 16) {
        dot8_1plane(x + j, c1 + j, a0, a1);
        dot8_1plane(x + j + 8, c1 + j + 8, b0, b1);
    }
    if (j < n8) {
        dot8_1plane(x + j, c1 + j, a0, a1);
        j += 8;
    }
    double s = hsum2(a0, a1) + hsum2(b0, b1);
    for (; j < len; ++j) {
        s += static_cast<double>(x[j]) * static_cast<double>(c1[j]);
    }
    return s;
}

void group_s1s2(const float* x, const int8_t* c1, const int8_t* c2,
                int64_t len, double& s1, double& s2) {
    __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
    __m256d b10 = _mm256_setzero_pd(), b11 = _mm256_setzero_pd();
    __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
    __m256d b20 = _mm256_setzero_pd(), b21 = _mm256_setzero_pd();
    int64_t j = 0;
    const int64_t n8 = len & ~7LL;
    for (; j + 16 <= n8; j += 16) {
        dot8_1plane(x + j, c1 + j, a10, a11);
        dot8_1plane(x + j, c2 + j, a20, a21);
        dot8_1plane(x + j + 8, c1 + j + 8, b10, b11);
        dot8_1plane(x + j + 8, c2 + j + 8, b20, b21);
    }
    if (j < n8) {
        dot8_1plane(x + j, c1 + j, a10, a11);
        dot8_1plane(x + j, c2 + j, a20, a21);
        j += 8;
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
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d b0 = _mm256_setzero_pd(), b1 = _mm256_setzero_pd();
    int64_t j = 0;
    const int64_t n8 = len & ~7LL;
    for (; j + 16 <= n8; j += 16) {
        dot8_tied(x + j, c1 + j, c2 + j, a0, a1);
        dot8_tied(x + j + 8, c1 + j + 8, c2 + j + 8, b0, b1);
    }
    if (j < n8) {
        dot8_tied(x + j, c1 + j, c2 + j, a0, a1);
        j += 8;
    }
    double s = hsum2(a0, a1) + hsum2(b0, b1);
    for (; j < len; ++j) {
        const int L = 3 * static_cast<int>(c1[j]) +
                      static_cast<int>(c2[j]);
        s += static_cast<double>(x[j]) * static_cast<double>(L);
    }
    return s;
}

// sum(x) per group, scalar double loop in the same order as the scalar
// kernel (bit-identical sg). Computed once per group, not once per row.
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

bool avx2_available() {
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("fma");
}

void avx2_matvec(const Tensor& t, const float* x, float* y) {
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

void avx2_matmat_rows(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y) {
    // Transpose x to [cols][npt] so the 8 tokens of one position are
    // contiguous; npt is n_tokens rounded up to 8, padded with zeros.
    const int64_t npt = (n_tokens + 7) & ~7LL;
    std::vector<float> xt(
        static_cast<size_t>(t.cols * npt), 0.0f);
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        for (int64_t i = 0; i < t.cols; ++i) {
            xt[static_cast<size_t>(i * npt + tok)] =
                x[tok * t.cols + i];
        }
    }
    // sum(x) per (group, token), scalar double loops.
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
            // Tokens in blocks of 8: one __m256d pair holds 8 tokens.
            for (int64_t tb = 0; tb < npt; tb += 8) {
                __m256d s10 = _mm256_setzero_pd();
                __m256d s11 = _mm256_setzero_pd();
                __m256d s20 = _mm256_setzero_pd();
                __m256d s21 = _mm256_setzero_pd();
                for (int64_t j = 0; j < len; ++j) {
                    const float* xtj = xt.data() + (base + j) * npt + tb;
                    const __m256d xd0 =
                        _mm256_cvtps_pd(_mm_loadu_ps(xtj));
                    const __m256d xd1 =
                        _mm256_cvtps_pd(_mm_loadu_ps(xtj + 4));
                    if (!t.is_t2) {
                        const __m256d cd =
                            _mm256_set1_pd(static_cast<double>(c1[base + j]));
                        s10 = _mm256_fmadd_pd(cd, xd0, s10);
                        s11 = _mm256_fmadd_pd(cd, xd1, s11);
                    } else if (tied) {
                        const int L = 3 * static_cast<int>(c1[base + j]) +
                                      static_cast<int>(c2[base + j]);
                        const __m256d ld = _mm256_set1_pd(static_cast<double>(L));
                        s10 = _mm256_fmadd_pd(ld, xd0, s10);
                        s11 = _mm256_fmadd_pd(ld, xd1, s11);
                    } else {
                        const __m256d c1d = _mm256_set1_pd(
                            static_cast<double>(c1[base + j]));
                        const __m256d c2d = _mm256_set1_pd(
                            static_cast<double>(c2[base + j]));
                        s10 = _mm256_fmadd_pd(c1d, xd0, s10);
                        s11 = _mm256_fmadd_pd(c1d, xd1, s11);
                        s20 = _mm256_fmadd_pd(c2d, xd0, s20);
                        s21 = _mm256_fmadd_pd(c2d, xd1, s21);
                    }
                }
                double s1t[8], s2t[8];
                _mm256_storeu_pd(s1t, s10);
                _mm256_storeu_pd(s1t + 4, s11);
                _mm256_storeu_pd(s2t, s20);
                _mm256_storeu_pd(s2t + 4, s21);
                const double sc1 = tied
                    ? static_cast<double>(a1[g]) / 3.0
                    : static_cast<double>(a1[g]);
                for (int64_t k = 0; k < 8 && tb + k < n_tokens; ++k) {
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

#else  // not compiled with AVX2: stubs, dispatch falls back to scalar

bool avx2_available() { return false; }
void avx2_matvec(const Tensor&, const float*, float*) {}
void avx2_matmat_rows(const Tensor&, const float*, int64_t, float*) {}

#endif  // __AVX2__

}  // namespace detail
}  // namespace sdt
