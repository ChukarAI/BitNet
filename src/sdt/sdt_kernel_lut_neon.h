// SDT Stage 6: NEON add/subtract kernel (int8 activations, ternary
// codes, no multiply, no unpack-to-float).
//
// This is the NEON-native form of the LUT idea: per 16 columns the
// code signs select +q / 0 / -q by mask blend, then pairwise widening
// adds accumulate exact integer group sums. It consumes UNPACKED
// int8 codes (1 byte/weight), so its weight traffic is ~4.9x the
// trit-packed LUT kernel (sdt_kernel_lut.h, 0.203 bytes/weight).
// Decode on the phone is bandwidth-bound, so the packed LUT kernel
// is the bandwidth path; this kernel is the compute-side reference
// and a fallback where unpacked codes are already resident. Which
// one wins on the Phone 2a is a measurement, not an assumption:
// the layout freeze gate (README) still needs that number.
//
// Status: compile-verified with the NDK aarch64 clang only, NOT run
// on ARM hardware. Run the test_sdt LUT/NEON checks on a real
// ARM64 device before trusting it in a release build.
#pragma once

#include <cstdint>

#include "sdt_kernel.h"

namespace sdt {

// True when compiled for ARM64 with NEON (mandatory on ARMv8).
bool neon_addsub_available();

// Decode one token: y[o] = scale * (sum_g a1*S1 + a2*S2 + beta*sg),
// exact integer S1/S2, same math/order as the scalar int8 kernel.
// Falls back to the scalar int8 path when NEON is unavailable.
void matvec_int8_neon_addsub(const Tensor& t, const int8_t* q, float scale,
                             float* y);

}  // namespace sdt
