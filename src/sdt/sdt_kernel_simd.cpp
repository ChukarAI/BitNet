// SDT Stage-5 SIMD dispatch: pick the vector path for the running CPU,
// fall back to the scalar kernel otherwise. The scalar functions are
// the reference; the SIMD entry points must agree with them to ~1e-6.
#include "sdt_kernel_simd.h"

namespace sdt {

bool simd_available() {
#if defined(__x86_64__) || defined(_M_X64)
    return detail::avx2_available();
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return detail::neon_available();
#else
    return false;
#endif
}

void matvec_fp32_simd(const Tensor& t, const float* x, float* y) {
#if defined(__x86_64__) || defined(_M_X64)
    if (detail::avx2_available()) {
        detail::avx2_matvec(t, x, y);
        return;
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    if (detail::neon_available()) {
        detail::neon_matvec(t, x, y);
        return;
    }
#endif
    matvec_fp32(t, x, y);  // scalar fallback
}

void matmat_fp32_simd(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y) {
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        matvec_fp32_simd(t, x + tok * t.cols, y + tok * t.rows);
    }
}

void matmat_fp32_rows_simd(const Tensor& t, const float* x,
                           int64_t n_tokens, float* y) {
#if defined(__x86_64__) || defined(_M_X64)
    if (detail::avx2_available()) {
        detail::avx2_matmat_rows(t, x, n_tokens, y);
        return;
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    if (detail::neon_available()) {
        detail::neon_matmat_rows(t, x, n_tokens, y);
        return;
    }
#endif
    matmat_fp32_rows(t, x, n_tokens, y);  // scalar fallback
}

}  // namespace sdt
