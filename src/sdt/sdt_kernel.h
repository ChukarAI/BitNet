// SDT Stage-1 kernel + format constants.
// Plain C++17, standard library only. No ggml dependency: the ggml type
// registration is Stage 3/4 work; Stage 1 proves the math and the file
// format (see SDT_FORMAT.md).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sdt {

inline constexpr uint32_t kFormatVersion = 1;
inline constexpr uint32_t kGroupSize = 128;
inline constexpr uint32_t kTypeT1 = 1000;  // experimental, private range
inline constexpr uint32_t kTypeT2 = 1001;  // experimental, private range
inline constexpr float kRatioMin = 0.25f;
inline constexpr float kRatioMax = 0.44f;

// One linear layer, unpacked in memory. Codes are int8 in {-1, 0, 1};
// scales/bias are fp32 converted from the fp16 values stored on disk.
struct Tensor {
    std::string name;
    bool is_t2 = false;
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

// --- codec: 2 bits per ternary code, 4 codes per byte --------------------
// Ternary t in {-1,0,1} maps to p = t + 1 in {0,1,2}. Code j of a group
// goes to byte j>>2 at shift 2*(j&3). Packed value 3 is invalid.
void pack_codes(const int8_t* codes, size_t n, uint8_t* out);
bool unpack_codes(const uint8_t* packed, size_t n, int8_t* out,
                  std::string& error);

// --- kernel: literal two-pass matmul (design note 3.1) -------------------
// Pass 1: y = a1 * (x . T1) + beta * sum(x), per group.
// Pass 2 (T2 layers only): y += a2 * (x . T2), per group.
// Accumulation is double internally; the result is stored as float.
// Fusing the passes is Stage 2, not Stage 1.
void matvec_fp32(const Tensor& t, const float* x, float* y);
void matmat_fp32(const Tensor& t, const float* x, int64_t n_tokens, float* y);

// INT8 activations, per-token absmax/127, exactly as Python
// QuantizedLinearWrapper._quant_act_int8_per_token (torch.round =
// half away from zero, matching std::round here).
// Returns the per-token scale; q holds clamp(round(x/scale), -127, 127).
float quant_act_int8_per_token(const float* x, int64_t n, int8_t* q);
// Same two passes, but on int8 activations: y = scale * (a1*sum(q*T1)
// + a2*sum(q*T2) + beta*sum(q)).
void matmat_int8(const Tensor& t, const int8_t* q, const float* scales,
                 int64_t n_tokens, float* y);

// Reference: dequantize one layer to fp32 [rows * cols_padded],
// w[o,i] = a1*T1 + a2*T2 + beta. Used by tests only.
void dequantize(const Tensor& t, std::vector<float>& w_out);

}  // namespace sdt
