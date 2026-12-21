// SDT Stage-1/2 kernel + format constants (Stage 6 adds vocab6).
// Plain C++17, standard library only. No ggml dependency: the ggml type
// registration is Stage 3/4 work; Stage 1/2 prove the math and the file
// format (see SDT_FORMAT.md).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sdt {

inline constexpr uint32_t kFormatVersion = 2;  // v2: trit packing (v1: 2-bit)
inline constexpr uint32_t kFormatVersionV1 = 1;
inline constexpr uint32_t kFormatVersionV3 = 3;  // v3: v2 + vocab6 type
inline constexpr uint32_t kGroupSize = 128;
inline constexpr uint32_t kTypeT1 = 1000;  // experimental, private range
inline constexpr uint32_t kTypeT2 = 1001;  // experimental, private range
inline constexpr uint32_t kTypeV6 = 1002;  // vocab6 (Stage 6)
inline constexpr float kRatioMin = 0.25f;
inline constexpr float kRatioMax = 0.44f;
// A group is "tied" (uniform 9-level) when its stored ratio is this
// close to 1/3. fp16 storage of a tied ratio deviates by at most ~1e-3
// in absolute terms; the nearest free ratio a quantizer could emit and
// still be distinguishable is 0.33 (0.0033 away), so 0.0015 separates
// the two. The 9-level path then uses scale a1/3 instead of the stored
// a2: the approximation error per weight is at most a1 * 0.0015.
inline constexpr float kTieTol = 0.0015f;

inline bool group_is_tied(float a1, float a2) {
    if (a1 <= 0.0f) return false;
    const float r = a2 / a1 - (1.0f / 3.0f);
    return r >= -kTieTol && r <= kTieTol;
}

// One linear layer, unpacked in memory. Codes are int8 in {-1, 0, 1};
// scales/bias are fp32 converted from the fp16 values stored on disk.
// Vocab6 tensors (Stage 6, embedding / lm_head): is_v6, code1 holds
// symmetric 6-bit codes in [-31, 31], alpha1 holds the per-group
// scales, code2/alpha2/row_bias are empty. Math per group:
// w[o,i] = alpha1[o,g] * code[o,i]  (no row bias).
struct Tensor {
    std::string name;
    bool is_t2 = false;
    bool is_v6 = false;
    int64_t rows = 0;         // O: output features
    int64_t cols = 0;         // I: input features (unpadded)
    int64_t cols_padded = 0;  // I rounded up to a multiple of 128
    int64_t groups = 0;       // cols_padded / 128
    std::vector<int8_t> code1;  // [rows * cols_padded]
    std::vector<int8_t> code2;  // T2 only, same shape
    std::vector<float> alpha1;  // [rows * groups]
    std::vector<float> alpha2;  // T2 only, [rows * groups]
    std::vector<float> row_bias;  // [rows]
};

struct Model {
    std::string model_name;
    std::string granularity;
    std::string source;
    float t2_ratio = 0.0f;
    float body_bpw = 0.0f;
    std::vector<Tensor> tensors;

    const Tensor* find(const std::string& name) const;
};

// --- codecs ---------------------------------------------------------------
// 2-bit packing (format v1): ternary t in {-1,0,1} maps to p = t + 1 in
// {0,1,2}; code j goes to byte j>>2 at shift 2*(j&3). Packed value 3 is
// invalid.
void pack_codes_bit2(const int8_t* codes, size_t n, uint8_t* out);
bool unpack_codes_bit2(const uint8_t* packed, size_t n, int8_t* out,
                       std::string& error);
// Trit packing (format v2): 5 ternary values per byte, base-3:
// byte = ((((p0*3+p1)*3+p2)*3+p3)*3+p4), p = t + 1 in {0,1,2}.
// 128 codes -> 26 bytes (25 full groups of 5 + 1 partial group of 3).
// A full-group byte must be <= 242 (3^5 - 1); a partial-group byte
// (3 codes) must be <= 26 (3^3 - 1). Anything larger is invalid.
inline constexpr size_t kTritBytesPerGroup = 26;
void pack_codes_trit(const int8_t* codes, size_t n, uint8_t* out);
bool unpack_codes_trit(const uint8_t* packed, size_t n, int8_t* out,
                       std::string& error);

// Backwards-compatible aliases (Stage 1 names = 2-bit packing).
inline void pack_codes(const int8_t* codes, size_t n, uint8_t* out) {
    pack_codes_bit2(codes, n, out);
}
inline bool unpack_codes(const uint8_t* packed, size_t n, int8_t* out,
                         std::string& error) {
    return unpack_codes_bit2(packed, n, out, error);
}

// Vocab6 packing (format v3): symmetric 6-bit codes in [-31, 31],
// stored as 6-bit two's complement, LSB-first continuous bit stream.
// 128 codes -> 96 bytes exactly, so group boundaries stay byte-aligned.
// Code -32 (bit pattern 0b100000) is invalid; the loader rejects it.
// Quantizer contract (research pipeline, fake_quant_vocab):
//   scale[o,g] = absmax(w[o,g]) / 31
//   code = clamp(round(w / scale), -31, 31),  w_hat = code * scale.
inline constexpr size_t kV6BytesPerGroup = 96;
inline constexpr int32_t kV6Levels = 31;
void pack_codes_v6(const int8_t* codes, size_t n, uint8_t* out);
bool unpack_codes_v6(const uint8_t* packed, size_t n, int8_t* out,
                     std::string& error);

// --- kernel: single-pass (Stage 2, default) -------------------------------
// One traversal of x per (row, group); per-group dispatch:
//   * T1 layer:            acc += a1 * sum(x*T1) + beta * sum(x)
//   * T2 layer, free group: acc += a1 * sum(x*T1) + a2 * sum(x*T2)
//                            + beta * sum(x)      (two accumulators)
//   * T2 layer, tied group (a2/a1 == 1/3): the pair (T1,T2) is one
//     uniform 9-level code L = 3*T1 + T2 in {-4..+4}:
//     acc += (a1/3) * sum(x*L) + beta * sum(x)   (one accumulator)
// Accumulation is double internally; the result is stored as float.
// The Stage-1 two-pass kernel is kept as `*_twopass` for reference /
// tests: it must agree with the single-pass kernel to ~1e-6.
void matvec_fp32(const Tensor& t, const float* x, float* y);
void matmat_fp32(const Tensor& t, const float* x, int64_t n_tokens, float* y);
void matvec_fp32_twopass(const Tensor& t, const float* x, float* y);
void matmat_fp32_twopass(const Tensor& t, const float* x, int64_t n_tokens,
                         float* y);

// INT8 activations, per-token absmax/127, exactly as Python
// QuantizedLinearWrapper._quant_act_int8_per_token (torch.round =
// half away from zero, matching std::round here).
// Returns the per-token scale; q holds clamp(round(x/scale), -127, 127).
float quant_act_int8_per_token(const float* x, int64_t n, int8_t* q);
// Same single-pass structure on int8 activations:
// y = scale * (a1*sum(q*T1) + a2*sum(q*T2) + beta*sum(q)).
// The two-pass INT8 reference is kept for tests.
void matmat_int8(const Tensor& t, const int8_t* q, const float* scales,
                 int64_t n_tokens, float* y);
void matmat_int8_twopass(const Tensor& t, const int8_t* q, const float* scales,
                         int64_t n_tokens, float* y);
// Rows-outer matmat (prefill): same math as the token-outer versions,
// weights read once per row for all tokens. y is [n_tokens * rows],
// token-major.
void matmat_fp32_rows(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y);
void matmat_fp32_twopass_rows(const Tensor& t, const float* x,
                              int64_t n_tokens, float* y);
void matmat_int8_rows(const Tensor& t, const int8_t* q, const float* scales,
                      int64_t n_tokens, float* y);
void matmat_int8_twopass_rows(const Tensor& t, const int8_t* q,
                              const float* scales, int64_t n_tokens,
                              float* y);

// Reference: dequantize one layer to fp32 [rows * cols_padded],
// w[o,i] = a1*T1 + a2*T2 + beta. Used by tests only.
void dequantize(const Tensor& t, std::vector<float>& w_out);

}  // namespace sdt
