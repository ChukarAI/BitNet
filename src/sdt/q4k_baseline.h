// Q4_K_M baseline for the Stage-2 benchmark: the real ggml Q4_K
// quantizer + dequantizer, ported verbatim from llama.cpp
// (ggml/src/ggml-quants.c, MIT License, Copyright (c) llama.cpp
// contributors), plus a plain scalar matmul on top of it.
//
// This is a BASELINE, not engine code: it exists only so the SDT
// kernel can be timed against the same weights in the same format
// llama.cpp uses for Q4_K_M. The matmul is scalar and single-threaded,
// exactly like the SDT kernel it is compared against — it is NOT
// llama.cpp's SIMD kernel, so the comparison says "SDT scalar kernel
// vs Q4_K scalar kernel on this machine", not "SDT vs llama.cpp".
// Do not quote it as a production speed claim.
#pragma once

#include <cstdint>
#include <vector>

namespace q4k {

// Q4_K block: 256 weights, 144 bytes = 4.5 bits/weight.
struct Block {
    uint16_t d;      // super-block scale for quantized scales
    uint16_t dmin;   // super-block scale for quantized mins
    uint8_t scales[12];  // scales and mins, quantized with 6 bits
    uint8_t qs[128];     // 4-bit quants
};

inline constexpr int kBlockWeights = 256;

// Quantize one row of `n` fp32 weights (n % 256 == 0) into blocks.
void quantize_row(const float* x, Block* y, int64_t n);
// Dequantize one row of blocks back to `n` fp32 weights.
void dequantize_row(const Block* x, float* y, int64_t n);

// One linear layer stored as Q4_K blocks: rows x cols weights,
// cols % 256 == 0, blocks laid out row-major (cols/256 blocks per row).
struct Layer {
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<Block> blocks;  // [rows * cols / 256]

    static Layer quantize(const float* w, int64_t rows, int64_t cols);
};

// Scalar matvec: y[o] = sum_i x[i] * dequant(w[o, i]).
void matvec(const Layer& l, const float* x, float* y);
// Scalar rows-outer matmat (prefill): weights dequantized once per
// row for all tokens. y is [n_tokens * rows], token-major.
void matmat_rows(const Layer& l, const float* x, int64_t n_tokens,
                 float* y);

// Reference: dequantize the whole layer to fp32 [rows * cols].
void dequantize_layer(const Layer& l, std::vector<float>& w_out);

}  // namespace q4k
