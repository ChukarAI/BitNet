// SDT Stage-5 SIMD kernel: AVX2 (x86_64) and NEON (ARM64) vectorization
// of the Stage-2 fused kernel, with the scalar kernel as fallback.
//
// Same math as sdt::matvec_fp32 / matmat_fp32_rows (double accumulation
// inside the group sums, same per-group tie dispatch), so the SIMD
// results must agree with the scalar kernel to ~1e-6. The scalar
// functions in sdt_kernel.h are unchanged and remain the reference.
//
// Dispatch: matvec_fp32_simd() etc. use the vector path only when the
// running CPU supports it (AVX2+FMA on x86_64, NEON on ARM64); otherwise
// they call the scalar kernel. simd_available() reports which path a
// call would take. The AVX2 file is compiled with -mavx2 -mfma (see
// Makefile); the scalar files are compiled WITHOUT it, so the scalar
// baseline in the benchmark is a true scalar baseline, not
// auto-vectorized code.
#pragma once

#include <cstdint>

#include "sdt_kernel.h"

namespace sdt {

// True when the running CPU can execute the vector path (AVX2+FMA on
// x86_64, NEON on ARM64). False everywhere else (scalar fallback).
bool simd_available();

// Decode (1 token): same result as matvec_fp32, vectorized when
// available, scalar fallback otherwise.
void matvec_fp32_simd(const Tensor& t, const float* x, float* y);

// Prefill, token-outer: matvec_fp32_simd per token. y is
// [n_tokens * rows], token-major.
void matmat_fp32_simd(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y);

// Prefill, rows-outer: same math and loop order as matmat_fp32_rows
// (weights read once per row for all tokens), vectorized over the
// tokens. y is [n_tokens * rows], token-major.
void matmat_fp32_rows_simd(const Tensor& t, const float* x,
                           int64_t n_tokens, float* y);

namespace detail {
// Arch implementations. Each returns false when the arch path is not
// compiled in (or, for AVX2, not supported at runtime); the dispatch
// layer then falls back to scalar. Declared here so the dispatch file
// can call them without pulling in arch headers.
bool avx2_available();
void avx2_matvec(const Tensor& t, const float* x, float* y);
void avx2_matmat_rows(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y);
bool neon_available();
void neon_matvec(const Tensor& t, const float* x, float* y);
void neon_matmat_rows(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y);
}  // namespace detail

}  // namespace sdt
