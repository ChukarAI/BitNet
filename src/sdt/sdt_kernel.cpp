#include "sdt_kernel.h"

#include <cmath>
#include <cstring>

namespace sdt {

const Tensor* Model::find(const std::string& name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

void pack_codes(const int8_t* codes, size_t n, uint8_t* out) {
    // Caller guarantees n % 4 == 0 (group size 128).
    for (size_t i = 0; i < n; i += 4) {
        uint8_t b = 0;
        for (int k = 0; k < 4; ++k) {
            const int p = static_cast<int>(codes[i + k]) + 1;  // {-1,0,1}->{0,1,2}
            b |= static_cast<uint8_t>(p << (2 * k));
        }
        out[i / 4] = b;
    }
}

bool unpack_codes(const uint8_t* packed, size_t n, int8_t* out,
                  std::string& error) {
    for (size_t i = 0; i < n; i += 4) {
        const uint8_t b = packed[i / 4];
        for (int k = 0; k < 4; ++k) {
            const int p = (b >> (2 * k)) & 0x3;
            if (p == 3) {
                error = "invalid packed ternary value 3";
                return false;
            }
            out[i + k] = static_cast<int8_t>(p - 1);
        }
    }
    return true;
}

namespace {

// Pass 1 over one token: y[o] = sum_g (a1 * sum(x*T1) + beta * sum(x)).
void pass1_fp32(const Tensor& t, const float* x, double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        double acc = 0.0;
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const float* a1 = t.alpha1.data() + o * groups;
        const double beta = static_cast<double>(t.row_bias[o]);
        for (int64_t g = 0; g < groups; ++g) {
            double s1 = 0.0;
            double sg = 0.0;
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            for (int64_t j = 0; j < len; ++j) {
                const double xv = static_cast<double>(x[base + j]);
                sg += xv;
                s1 += xv * static_cast<double>(c1[base + j]);
            }
            acc += static_cast<double>(a1[g]) * s1 + beta * sg;
        }
        y_acc[o] = acc;
    }
}

// Pass 2 over one token (T2 only): y[o] += sum_g a2 * sum(x*T2).
void pass2_fp32(const Tensor& t, const float* x, double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        double acc = y_acc[o];
        const int8_t* c2 = t.code2.data() + o * t.cols_padded;
        const float* a2 = t.alpha2.data() + o * groups;
        for (int64_t g = 0; g < groups; ++g) {
            double s2 = 0.0;
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            for (int64_t j = 0; j < len; ++j) {
                s2 += static_cast<double>(x[base + j]) *
                      static_cast<double>(c2[base + j]);
            }
            acc += static_cast<double>(a2[g]) * s2;
        }
        y_acc[o] = acc;
    }
}

void pass1_int8(const Tensor& t, const int8_t* q, double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        double acc = 0.0;
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const float* a1 = t.alpha1.data() + o * groups;
        const double beta = static_cast<double>(t.row_bias[o]);
        for (int64_t g = 0; g < groups; ++g) {
            double s1 = 0.0;
            double sg = 0.0;
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            for (int64_t j = 0; j < len; ++j) {
                const double qv = static_cast<double>(q[base + j]);
                sg += qv;
                s1 += qv * static_cast<double>(c1[base + j]);
            }
            acc += static_cast<double>(a1[g]) * s1 + beta * sg;
        }
        y_acc[o] = acc;
    }
}

void pass2_int8(const Tensor& t, const int8_t* q, double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        double acc = y_acc[o];
        const int8_t* c2 = t.code2.data() + o * t.cols_padded;
        const float* a2 = t.alpha2.data() + o * groups;
        for (int64_t g = 0; g < groups; ++g) {
            double s2 = 0.0;
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            for (int64_t j = 0; j < len; ++j) {
                s2 += static_cast<double>(q[base + j]) *
                      static_cast<double>(c2[base + j]);
            }
            acc += static_cast<double>(a2[g]) * s2;
        }
        y_acc[o] = acc;
    }
}

}  // namespace

void matvec_fp32(const Tensor& t, const float* x, float* y) {
    std::vector<double> acc(static_cast<size_t>(t.rows), 0.0);
    pass1_fp32(t, x, acc.data());
    if (t.is_t2) {
        pass2_fp32(t, x, acc.data());
    }
    for (int64_t o = 0; o < t.rows; ++o) {
        y[o] = static_cast<float>(acc[static_cast<size_t>(o)]);
    }
}

void matmat_fp32(const Tensor& t, const float* x, int64_t n_tokens,
                 float* y) {
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        matvec_fp32(t, x + tok * t.cols, y + tok * t.rows);
    }
}

float quant_act_int8_per_token(const float* x, int64_t n, int8_t* q) {
    float absmax = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > absmax) absmax = a;
    }
    float scale = absmax / 127.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    for (int64_t i = 0; i < n; ++i) {
        float v = std::round(x[i] / scale);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        q[i] = static_cast<int8_t>(v);
    }
    return scale;
}

void matmat_int8(const Tensor& t, const int8_t* q, const float* scales,
                 int64_t n_tokens, float* y) {
    std::vector<double> acc(static_cast<size_t>(t.rows), 0.0);
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const int8_t* qt = q + tok * t.cols;
        pass1_int8(t, qt, acc.data());
        if (t.is_t2) {
            pass2_int8(t, qt, acc.data());
        }
        const double scale = static_cast<double>(scales[tok]);
        for (int64_t o = 0; o < t.rows; ++o) {
            y[tok * t.rows + o] =
                static_cast<float>(scale * acc[static_cast<size_t>(o)]);
        }
    }
}

void dequantize(const Tensor& t, std::vector<float>& w_out) {
    w_out.assign(static_cast<size_t>(t.rows * t.cols_padded), 0.0f);
    for (int64_t o = 0; o < t.rows; ++o) {
        for (int64_t g = 0; g < t.groups; ++g) {
            const float a1 = t.alpha1[static_cast<size_t>(o * t.groups + g)];
            const float a2 =
                t.is_t2 ? t.alpha2[static_cast<size_t>(o * t.groups + g)]
                        : 0.0f;
            const float beta = t.row_bias[static_cast<size_t>(o)];
            for (int64_t j = 0; j < kGroupSize; ++j) {
                const int64_t i = g * kGroupSize + j;
                const size_t idx =
                    static_cast<size_t>(o * t.cols_padded + i);
                float w = a1 * static_cast<float>(
                                   t.code1[idx]) +
                          beta;
                if (t.is_t2) {
                    w += a2 * static_cast<float>(t.code2[idx]);
                }
                w_out[idx] = w;
            }
        }
    }
}

}  // namespace sdt
