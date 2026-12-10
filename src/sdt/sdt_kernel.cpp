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

// --- 2-bit codec (format v1) ---------------------------------------------
void pack_codes_bit2(const int8_t* codes, size_t n, uint8_t* out) {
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

bool unpack_codes_bit2(const uint8_t* packed, size_t n, int8_t* out,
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

// --- trit codec (format v2) ----------------------------------------------
// n must be a multiple of the group size (128): each 128-code block
// becomes 26 bytes (25 full 5-code groups + 1 partial 3-code group).
void pack_codes_trit(const int8_t* codes, size_t n, uint8_t* out) {
    size_t o = 0;
    for (size_t base = 0; base < n; base += kGroupSize) {
        for (int g = 0; g < 25; ++g) {
            int b = 0;
            for (int k = 0; k < 5; ++k) {
                b = b * 3 + (static_cast<int>(codes[base + g * 5 + k]) + 1);
            }
            out[o++] = static_cast<uint8_t>(b);
        }
        int b = 0;
        for (int k = 0; k < 3; ++k) {
            b = b * 3 + (static_cast<int>(codes[base + 125 + k]) + 1);
        }
        out[o++] = static_cast<uint8_t>(b);
    }
}

bool unpack_codes_trit(const uint8_t* packed, size_t n, int8_t* out,
                       std::string& error) {
    size_t in = 0;
    for (size_t base = 0; base < n; base += kGroupSize) {
        for (int g = 0; g < 25; ++g) {
            const int b = packed[in++];
            if (b > 242) {
                error = "invalid trit-packed byte > 242";
                return false;
            }
            int v = b;
            for (int k = 4; k >= 0; --k) {
                out[base + g * 5 + k] = static_cast<int8_t>((v % 3) - 1);
                v /= 3;
            }
        }
        const int b = packed[in++];
        if (b > 26) {
            error = "invalid trit-packed partial byte > 26";
            return false;
        }
        int v = b;
        for (int k = 2; k >= 0; --k) {
            out[base + 125 + k] = static_cast<int8_t>((v % 3) - 1);
            v /= 3;
        }
    }
    return true;
}

namespace {

// --- Stage-1 two-pass reference (kept for tests) -------------------------
// Pass 1 over one token: y[o] = sum_g (a1 * sum(x*T1) + beta * sum(x)).
template <typename T>
void pass1(const Tensor& t, const T* x, double* y_acc) {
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
template <typename T>
void pass2(const Tensor& t, const T* x, double* y_acc) {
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

// --- Stage-2 fused single pass -------------------------------------------
// One traversal of x per (row, group). Per-group dispatch:
//   T1:          acc += a1*s1 + beta*sg
//   T2 free:     acc += a1*s1 + a2*s2 + beta*sg   (two accumulators)
//   T2 tied:     acc += (a1/3)*sL + beta*sg, L = 3*T1 + T2 (one accumulator)
template <typename T>
void fused(const Tensor& t, const T* x, double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        double acc = 0.0;
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 = t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * groups;
        const float* a2 = t.is_t2 ? t.alpha2.data() + o * groups : nullptr;
        const double beta = static_cast<double>(t.row_bias[o]);
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            double sg = 0.0;
            if (!t.is_t2) {
                double s1 = 0.0;
                for (int64_t j = 0; j < len; ++j) {
                    const double xv = static_cast<double>(x[base + j]);
                    sg += xv;
                    s1 += xv * static_cast<double>(c1[base + j]);
                }
                acc += static_cast<double>(a1[g]) * s1 + beta * sg;
            } else if (group_is_tied(a1[g], a2[g])) {
                double sL = 0.0;
                for (int64_t j = 0; j < len; ++j) {
                    const double xv = static_cast<double>(x[base + j]);
                    sg += xv;
                    const int L = 3 * static_cast<int>(c1[base + j]) +
                                  static_cast<int>(c2[base + j]);
                    sL += xv * static_cast<double>(L);
                }
                acc += static_cast<double>(a1[g]) / 3.0 * sL + beta * sg;
            } else {
                double s1 = 0.0;
                double s2 = 0.0;
                for (int64_t j = 0; j < len; ++j) {
                    const double xv = static_cast<double>(x[base + j]);
                    sg += xv;
                    s1 += xv * static_cast<double>(c1[base + j]);
                    s2 += xv * static_cast<double>(c2[base + j]);
                }
                acc += static_cast<double>(a1[g]) * s1 +
                       static_cast<double>(a2[g]) * s2 + beta * sg;
            }
        }
        y_acc[o] = acc;
    }
}

// --- Rows-outer matmat (prefill): weights are read once per row for all
// tokens. Same math and per-group dispatch as fused(); loop order is
// row -> group -> token -> column, so the codes stay hot in L1 while
// every token's dot product for the row is accumulated. y_acc is
// [n_tokens * rows], token-major, and must be zeroed by the caller.
template <typename T>
void fused_rows(const Tensor& t, const T* x, int64_t n_tokens,
                double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 = t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * groups;
        const float* a2 = t.is_t2 ? t.alpha2.data() + o * groups : nullptr;
        const double beta = static_cast<double>(t.row_bias[o]);
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            const bool tied = t.is_t2 && group_is_tied(a1[g], a2[g]);
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                const T* xt = x + tok * cols + base;
                double sg = 0.0;
                double contrib = 0.0;
                if (!t.is_t2) {
                    double s1 = 0.0;
                    for (int64_t j = 0; j < len; ++j) {
                        const double xv = static_cast<double>(xt[j]);
                        sg += xv;
                        s1 += xv * static_cast<double>(c1[base + j]);
                    }
                    contrib = static_cast<double>(a1[g]) * s1 + beta * sg;
                } else if (tied) {
                    double sL = 0.0;
                    for (int64_t j = 0; j < len; ++j) {
                        const double xv = static_cast<double>(xt[j]);
                        sg += xv;
                        const int L = 3 * static_cast<int>(c1[base + j]) +
                                      static_cast<int>(c2[base + j]);
                        sL += xv * static_cast<double>(L);
                    }
                    contrib =
                        static_cast<double>(a1[g]) / 3.0 * sL + beta * sg;
                } else {
                    double s1 = 0.0;
                    double s2 = 0.0;
                    for (int64_t j = 0; j < len; ++j) {
                        const double xv = static_cast<double>(xt[j]);
                        sg += xv;
                        s1 += xv * static_cast<double>(c1[base + j]);
                        s2 += xv * static_cast<double>(c2[base + j]);
                    }
                    contrib = static_cast<double>(a1[g]) * s1 +
                              static_cast<double>(a2[g]) * s2 + beta * sg;
                }
                y_acc[static_cast<size_t>(tok * rows + o)] += contrib;
            }
        }
    }
}

// Two-pass rows-outer (reference for the fusion gain on prefill).
template <typename T>
void pass1_rows(const Tensor& t, const T* x, int64_t n_tokens,
                double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const float* a1 = t.alpha1.data() + o * groups;
        const double beta = static_cast<double>(t.row_bias[o]);
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                const T* xt = x + tok * cols + base;
                double s1 = 0.0;
                double sg = 0.0;
                for (int64_t j = 0; j < len; ++j) {
                    const double xv = static_cast<double>(xt[j]);
                    sg += xv;
                    s1 += xv * static_cast<double>(c1[base + j]);
                }
                y_acc[static_cast<size_t>(tok * rows + o)] +=
                    static_cast<double>(a1[g]) * s1 + beta * sg;
            }
        }
    }
}

template <typename T>
void pass2_rows(const Tensor& t, const T* x, int64_t n_tokens,
                double* y_acc) {
    const int64_t rows = t.rows;
    const int64_t cols = t.cols;
    const int64_t groups = t.groups;
    for (int64_t o = 0; o < rows; ++o) {
        const int8_t* c2 = t.code2.data() + o * t.cols_padded;
        const float* a2 = t.alpha2.data() + o * groups;
        for (int64_t g = 0; g < groups; ++g) {
            const int64_t base = g * kGroupSize;
            const int64_t len = base + kGroupSize <= cols
                                    ? kGroupSize
                                    : cols - base;
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                const T* xt = x + tok * cols + base;
                double s2 = 0.0;
                for (int64_t j = 0; j < len; ++j) {
                    s2 += static_cast<double>(xt[j]) *
                          static_cast<double>(c2[base + j]);
                }
                y_acc[static_cast<size_t>(tok * rows + o)] +=
                    static_cast<double>(a2[g]) * s2;
            }
        }
    }
}

}  // namespace

void matvec_fp32(const Tensor& t, const float* x, float* y) {
    std::vector<double> acc(static_cast<size_t>(t.rows), 0.0);
    fused(t, x, acc.data());
    for (int64_t o = 0; o < t.rows; ++o) {
        y[o] = static_cast<float>(acc[static_cast<size_t>(o)]);
    }
}

void matvec_fp32_twopass(const Tensor& t, const float* x, float* y) {
    std::vector<double> acc(static_cast<size_t>(t.rows), 0.0);
    pass1(t, x, acc.data());
    if (t.is_t2) {
        pass2(t, x, acc.data());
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

void matmat_fp32_twopass(const Tensor& t, const float* x, int64_t n_tokens,
                         float* y) {
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        matvec_fp32_twopass(t, x + tok * t.cols, y + tok * t.rows);
    }
}

// Rows-outer matmat (prefill): same math as the token-outer versions,
// weights read once per row for all tokens. y is [n_tokens * rows],
// token-major.
void matmat_fp32_rows(const Tensor& t, const float* x, int64_t n_tokens,
                      float* y) {
    std::vector<double> acc(static_cast<size_t>(n_tokens * t.rows), 0.0);
    fused_rows(t, x, n_tokens, acc.data());
    for (int64_t i = 0; i < n_tokens * t.rows; ++i) {
        y[i] = static_cast<float>(acc[static_cast<size_t>(i)]);
    }
}

void matmat_fp32_twopass_rows(const Tensor& t, const float* x,
                              int64_t n_tokens, float* y) {
    std::vector<double> acc(static_cast<size_t>(n_tokens * t.rows), 0.0);
    pass1_rows(t, x, n_tokens, acc.data());
    if (t.is_t2) {
        pass2_rows(t, x, n_tokens, acc.data());
    }
    for (int64_t i = 0; i < n_tokens * t.rows; ++i) {
        y[i] = static_cast<float>(acc[static_cast<size_t>(i)]);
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
        fused(t, qt, acc.data());
        const double scale = static_cast<double>(scales[tok]);
        for (int64_t o = 0; o < t.rows; ++o) {
            y[tok * t.rows + o] =
                static_cast<float>(scale * acc[static_cast<size_t>(o)]);
        }
    }
}

void matmat_int8_twopass(const Tensor& t, const int8_t* q, const float* scales,
                         int64_t n_tokens, float* y) {
    std::vector<double> acc(static_cast<size_t>(t.rows), 0.0);
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const int8_t* qt = q + tok * t.cols;
        pass1(t, qt, acc.data());
        if (t.is_t2) {
            pass2(t, qt, acc.data());
        }
        const double scale = static_cast<double>(scales[tok]);
        for (int64_t o = 0; o < t.rows; ++o) {
            y[tok * t.rows + o] =
                static_cast<float>(scale * acc[static_cast<size_t>(o)]);
        }
    }
}

void matmat_int8_rows(const Tensor& t, const int8_t* q, const float* scales,
                      int64_t n_tokens, float* y) {
    std::vector<double> acc(static_cast<size_t>(n_tokens * t.rows), 0.0);
    fused_rows(t, q, n_tokens, acc.data());
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const double scale = static_cast<double>(scales[tok]);
        for (int64_t o = 0; o < t.rows; ++o) {
            y[tok * t.rows + o] = static_cast<float>(
                scale * acc[static_cast<size_t>(tok * t.rows + o)]);
        }
    }
}

void matmat_int8_twopass_rows(const Tensor& t, const int8_t* q,
                              const float* scales, int64_t n_tokens,
                              float* y) {
    std::vector<double> acc(static_cast<size_t>(n_tokens * t.rows), 0.0);
    pass1_rows(t, q, n_tokens, acc.data());
    if (t.is_t2) {
        pass2_rows(t, q, n_tokens, acc.data());
    }
    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const double scale = static_cast<double>(scales[tok]);
        for (int64_t o = 0; o < t.rows; ++o) {
            y[tok * t.rows + o] = static_cast<float>(
                scale * acc[static_cast<size_t>(tok * t.rows + o)]);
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
