// Stage-2 benchmark, extended in Stage 3 with the float-acc prefill
// experiment, in Stage 5 with SIMD configs, and in Stage 6 with
// full-coverage (100% T2, the current operating point) LUT configs:
// SDT kernel vs scalar Q4_K_M on Qwen3-1.7B shapes.
//
// What it measures (single thread, same machine):
//   * decode: one full-model forward, 1 token (all 196 linears)
//   * prefill: one full-model forward, 8 tokens (rows-outer kernels)
//   * per-layer times are measured, then summed x28 layers: layers run
//     sequentially, so the sum IS the full-model forward time.
//   * tok/s = 1 / decode_seconds, and 8 / prefill_seconds.
//   * the INT8 configs include activation quantization time (quantize
//     runs inside the timed loop, into pre-allocated scratch).
//   * simd configs use the Stage-5 AVX2/NEON kernel (matvec for
//     decode, rows-outer for prefill, plus a token-outer prefill
//     variant); scalar configs use the scalar kernel compiled
//     WITHOUT -mavx2, so the scalar baseline is a true scalar
//     baseline, not auto-vectorized code.
//
// What it does NOT claim:
//   * the Q4_K baseline is a plain scalar matmul over ggml's real Q4_K
//     quantizer/dequantizer. It is NOT llama.cpp's SIMD kernel.
//   * the SDT kernel accumulates in double; the Q4_K baseline in float.
//     That asymmetry favors Q4_K and is stated in the report; a
//     float-accumulation SDT variant is included as a bench-only
//     experiment to quantify it on decode AND prefill (it is NOT the
//     shipped kernel).
//   * no attention, embeddings, norms, or sampling are included:
//     this is linear-layer time only, identical on both sides.
//
// Usage: bench_sdt [--json]   (prints a table, then JSON on stdout)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "q4k_baseline.h"
#include "sdt_kernel.h"
#include "sdt_kernel_lut.h"
#include "sdt_kernel_simd.h"

using namespace sdt;

namespace {

// Qwen3-1.7B (HF config): 28 layers, hidden 2048, intermediate 6144,
// 16 q heads x 128, 8 kv heads x 128.
struct LayerSpec {
    const char* name;
    int64_t rows;  // O
    int64_t cols;  // I
    bool mlp;      // gate/up/down are the T2 candidates (75% of params)
};

const LayerSpec kLayers[] = {
    {"q_proj", 2048, 2048, false},
    {"k_proj", 1024, 2048, false},
    {"v_proj", 1024, 2048, false},
    {"o_proj", 2048, 2048, false},
    {"gate_proj", 6144, 2048, true},
    {"up_proj", 6144, 2048, true},
    {"down_proj", 2048, 6144, true},
};
const int kNumLayers = 28;
const int kPrefillTokens = 8;

std::mt19937_64 g_rng(1234);

// Fast xorshift64* for code generation: 1.4B codes per tensor set is
// too slow through std::uniform_int_distribution.
uint64_t g_xs = 0x9E3779B97F4A7C15ull;
inline uint64_t xs_next() {
    uint64_t x = g_xs;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_xs = x;
    return x * 0x2545F4914F6CDD1Dull;
}

float urand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

Tensor make_sdt_tensor(const LayerSpec& s, bool is_t2, float ratio,
                       bool tied) {
    Tensor t;
    t.name = s.name;
    t.is_t2 = is_t2;
    t.rows = s.rows;
    t.cols = s.cols;
    t.groups = (s.cols + 127) / 128;
    t.cols_padded = t.groups * 128;
    const size_t n = static_cast<size_t>(s.rows * t.cols_padded);
    t.code1.assign(n, 0);
    t.code2.assign(n, 0);
    for (size_t idx = 0; idx < n; ++idx) {
        t.code1[idx] = static_cast<int8_t>(xs_next() % 3) - 1;
        if (is_t2) t.code2[idx] = static_cast<int8_t>(xs_next() % 3) - 1;
    }
    t.alpha1.assign(static_cast<size_t>(s.rows * t.groups), 0.0f);
    t.alpha2.assign(static_cast<size_t>(s.rows * t.groups), 0.0f);
    t.row_bias.assign(static_cast<size_t>(s.rows), 0.0f);
    for (int64_t o = 0; o < s.rows; ++o) {
        t.row_bias[static_cast<size_t>(o)] = urand(-0.05f, 0.05f);
        for (int64_t g = 0; g < t.groups; ++g) {
            const size_t idx = static_cast<size_t>(o * t.groups + g);
            const float a1 = urand(0.005f, 0.05f);
            t.alpha1[idx] = a1;
            if (is_t2) {
                t.alpha2[idx] = tied ? a1 / 3.0f : a1 * ratio;
            }
        }
    }
    return t;
}

std::vector<float> make_fp32_weights(int64_t rows, int64_t cols) {
    std::vector<float> w(static_cast<size_t>(rows * cols));
    std::normal_distribution<float> d(0.0f, 0.02f);
    for (auto& v : w) v = d(g_rng);
    return w;
}

double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::fmax(m, std::fabs(static_cast<double>(a[i]) -
                                  static_cast<double>(b[i])));
    }
    return m;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Bench-only experiment: the fused single-pass loop with FLOAT
// accumulation instead of double. NOT the shipped kernel; it isolates
// the cost of double accumulation.
void matvec_fp32_floatacc(const Tensor& t, const float* x, float* y) {
    for (int64_t o = 0; o < t.rows; ++o) {
        float acc = 0.0f;
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 = t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * t.groups;
        const float* a2 = t.is_t2 ? t.alpha2.data() + o * t.groups : nullptr;
        const float beta = t.row_bias[static_cast<size_t>(o)];
        for (int64_t g = 0; g < t.groups; ++g) {
            const int64_t base = g * 128;
            const int64_t len = base + 128 <= t.cols ? 128 : t.cols - base;
            float sg = 0.0f;
            if (!t.is_t2) {
                float s1 = 0.0f;
                for (int64_t j = 0; j < len; ++j) {
                    sg += x[base + j];
                    s1 += x[base + j] * static_cast<float>(c1[base + j]);
                }
                acc += a1[g] * s1 + beta * sg;
            } else if (group_is_tied(a1[g], a2[g])) {
                float sL = 0.0f;
                for (int64_t j = 0; j < len; ++j) {
                    sg += x[base + j];
                    const int L = 3 * static_cast<int>(c1[base + j]) +
                                  static_cast<int>(c2[base + j]);
                    sL += x[base + j] * static_cast<float>(L);
                }
                acc += a1[g] / 3.0f * sL + beta * sg;
            } else {
                float s1 = 0.0f;
                float s2 = 0.0f;
                for (int64_t j = 0; j < len; ++j) {
                    sg += x[base + j];
                    s1 += x[base + j] * static_cast<float>(c1[base + j]);
                    s2 += x[base + j] * static_cast<float>(c2[base + j]);
                }
                acc += a1[g] * s1 + a2[g] * s2 + beta * sg;
            }
        }
        y[o] = acc;
    }
}

// Bench-only float-accumulation rows-outer variant (Stage 3): the exact
// mirror of the shipped matmat_fp32_rows (same loop order row -> group ->
// token -> column, same per-group dispatch), but every accumulator is
// float. It isolates the cost of double accumulation on prefill: if this
// is no faster than the shipped double rows kernel, double accumulation
// is not the prefill bottleneck. NOT shipped: it is only less precise.
void matmat_fp32_rows_floatacc(const Tensor& t, const float* x,
                              int64_t n_tokens, float* y) {
    std::vector<float> acc(static_cast<size_t>(n_tokens * t.rows), 0.0f);
    for (int64_t o = 0; o < t.rows; ++o) {
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 = t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * t.groups;
        const float* a2 = t.is_t2 ? t.alpha2.data() + o * t.groups : nullptr;
        const float beta = t.row_bias[static_cast<size_t>(o)];
        for (int64_t g = 0; g < t.groups; ++g) {
            const int64_t base = g * 128;
            const int64_t len =
                base + 128 <= t.cols ? 128 : t.cols - base;
            const bool tied = t.is_t2 && group_is_tied(a1[g], a2[g]);
            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                const float* xt = x + tok * t.cols + base;
                float sg = 0.0f;
                float contrib = 0.0f;
                if (!t.is_t2) {
                    float s1 = 0.0f;
                    for (int64_t j = 0; j < len; ++j) {
                        const float xv = xt[j];
                        sg += xv;
                        s1 += xv * static_cast<float>(c1[base + j]);
                    }
                    contrib = a1[g] * s1 + beta * sg;
                } else if (tied) {
                    float sL = 0.0f;
                    for (int64_t j = 0; j < len; ++j) {
                        const float xv = xt[j];
                        sg += xv;
                        const int L = 3 * static_cast<int>(c1[base + j]) +
                                      static_cast<int>(c2[base + j]);
                        sL += xv * static_cast<float>(L);
                    }
                    contrib = a1[g] / 3.0f * sL + beta * sg;
                } else {
                    float s1 = 0.0f;
                    float s2 = 0.0f;
                    for (int64_t j = 0; j < len; ++j) {
                        const float xv = xt[j];
                        sg += xv;
                        s1 += xv * static_cast<float>(c1[base + j]);
                        s2 += xv * static_cast<float>(c2[base + j]);
                    }
                    contrib = a1[g] * s1 + a2[g] * s2 + beta * sg;
                }
                acc[static_cast<size_t>(tok * t.rows + o)] += contrib;
            }
        }
    }
    for (int64_t i = 0; i < n_tokens * t.rows; ++i) {
        y[i] = acc[static_cast<size_t>(i)];
    }
}

struct Result {
    std::string name;
    double decode_ms = 0;   // full model, 1 token
    double prefill_ms = 0;  // full model, 64 tokens
    double decode_toks = 0;
    double prefill_toks = 0;
};

template <typename F>
double time_ms(F&& fn, int reps) {
    fn();  // warmup (cold caches, first-touch pages)
    std::vector<double> ts;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        ts.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median(ts);
}

std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            const size_t p = line.find(':');
            if (p != std::string::npos) return line.substr(p + 2);
        }
    }
    return "unknown";
}

}  // namespace

int main(int argc, char** argv) {
    const bool json_only = argc > 1 && std::strcmp(argv[1], "--json") == 0;

    // --- correctness pre-checks (fail loudly, never time a wrong kernel)
    {
        Tensor t = make_sdt_tensor(kLayers[4], true, 0.33f, false);
        std::vector<float> w;
        dequantize(t, w);
        std::vector<float> x(static_cast<size_t>(t.cols));
        for (auto& v : x) v = urand(-2.0f, 2.0f);
        std::vector<float> y(static_cast<size_t>(t.rows), 0.0f);
        std::vector<float> ref(static_cast<size_t>(t.rows), 0.0f);
        matvec_fp32(t, x.data(), y.data());
        for (int64_t o = 0; o < t.rows; ++o) {
            double acc = 0.0;
            for (int64_t i = 0; i < t.cols; ++i) {
                acc += static_cast<double>(x[static_cast<size_t>(i)]) *
                       static_cast<double>(
                           w[static_cast<size_t>(o * t.cols_padded + i)]);
            }
            ref[static_cast<size_t>(o)] = static_cast<float>(acc);
        }
        if (max_abs_err(y, ref) > 1e-4) {
            std::fprintf(stderr, "SDT pre-check FAILED (err %.3g)\n",
                         max_abs_err(y, ref));
            return 1;
        }
        std::vector<float> yr(static_cast<size_t>(t.rows), 0.0f);
        matvec_fp32_floatacc(t, x.data(), yr.data());
        if (max_abs_err(yr, ref) > 1e-3) {
            std::fprintf(stderr, "float-acc pre-check FAILED (err %.3g)\n",
                         max_abs_err(yr, ref));
            return 1;
        }
        // Stage-5 SIMD pre-checks: SIMD matvec vs the FP32 reference
        // and vs the scalar kernel; SIMD rows vs scalar rows.
        {
            std::vector<float> ys(static_cast<size_t>(t.rows), 0.0f);
            matvec_fp32_simd(t, x.data(), ys.data());
            if (max_abs_err(ys, ref) > 1e-4) {
                std::fprintf(stderr, "SIMD pre-check FAILED (err %.3g)\n",
                             max_abs_err(ys, ref));
                return 1;
            }
            std::vector<float> yd(static_cast<size_t>(t.rows), 0.0f);
            matvec_fp32(t, x.data(), yd.data());
            if (max_abs_err(ys, yd) > 1e-6) {
                std::fprintf(stderr,
                             "SIMD vs scalar pre-check FAILED (err %.3g)\n",
                             max_abs_err(ys, yd));
                return 1;
            }
            std::vector<float> xp2(static_cast<size_t>(4 * t.cols));
            for (auto& v : xp2) v = urand(-2.0f, 2.0f);
            std::vector<float> ysr(static_cast<size_t>(4 * t.rows), 0.0f);
            std::vector<float> ydr(static_cast<size_t>(4 * t.rows), 0.0f);
            matmat_fp32_rows_simd(t, xp2.data(), 4, ysr.data());
            matmat_fp32_rows(t, xp2.data(), 4, ydr.data());
            if (max_abs_err(ysr, ydr) > 1e-6) {
                std::fprintf(stderr,
                             "SIMD rows pre-check FAILED (err %.3g)\n",
                             max_abs_err(ysr, ydr));
                return 1;
            }
            std::vector<float> yst(static_cast<size_t>(4 * t.rows), 0.0f);
            std::vector<float> ydt(static_cast<size_t>(4 * t.rows), 0.0f);
            matmat_fp32_simd(t, xp2.data(), 4, yst.data());
            matmat_fp32(t, xp2.data(), 4, ydt.data());
            if (max_abs_err(yst, ydt) > 1e-6) {
                std::fprintf(stderr,
                             "SIMD token-outer pre-check FAILED (err %.3g)\n",
                             max_abs_err(yst, ydt));
                return 1;
            }
        }
        // Stage-6 LUT pre-check: exact vs scalar int8 fused.
        {
            PackedTensor pt;
            if (!pack_for_lut(t, pt)) {
                std::fprintf(stderr, "LUT pack pre-check FAILED\n");
                return 1;
            }
            std::vector<int8_t> q(static_cast<size_t>(t.cols));
            const float scale =
                quant_act_int8_per_token(x.data(), t.cols, q.data());
            std::vector<float> y_ref(static_cast<size_t>(t.rows), 0.0f);
            std::vector<float> y_lut(static_cast<size_t>(t.rows), 0.0f);
            matmat_int8(t, q.data(), &scale, 1, y_ref.data());
            matvec_int8_lut(pt, q.data(), scale, y_lut.data());
            if (max_abs_err(y_lut, y_ref) != 0.0) {
                std::fprintf(stderr,
                             "LUT vs scalar int8 pre-check FAILED (err %.3g)\n",
                             max_abs_err(y_lut, y_ref));
                return 1;
            }
        }
        // float-acc rows (prefill) vs the shipped double rows kernel
        {
            std::vector<float> xp2(static_cast<size_t>(4 * t.cols));
            for (auto& v : xp2) v = urand(-2.0f, 2.0f);
            std::vector<float> yd(static_cast<size_t>(4 * t.rows), 0.0f);
            std::vector<float> yf(static_cast<size_t>(4 * t.rows), 0.0f);
            matmat_fp32_rows(t, xp2.data(), 4, yd.data());
            matmat_fp32_rows_floatacc(t, xp2.data(), 4, yf.data());
            if (max_abs_err(yf, yd) > 1e-3) {
                std::fprintf(stderr,
                             "float-acc rows pre-check FAILED (err %.3g)\n",
                             max_abs_err(yf, yd));
                return 1;
            }
        }
        const std::vector<float> wf = make_fp32_weights(64, 2048);
        q4k::Layer q = q4k::Layer::quantize(wf.data(), 64, 2048);
        std::vector<float> wq;
        q4k::dequantize_layer(q, wq);
        std::vector<float> xq(2048);
        for (auto& v : xq) v = urand(-2.0f, 2.0f);
        std::vector<float> yq(64, 0.0f), refr(64, 0.0f);
        q4k::matvec(q, xq.data(), yq.data());
        for (int o = 0; o < 64; ++o) {
            double acc = 0.0;
            for (int i = 0; i < 2048; ++i) {
                acc += static_cast<double>(xq[i]) *
                       static_cast<double>(wq[static_cast<size_t>(o * 2048 + i)]);
            }
            refr[o] = static_cast<float>(acc);
        }
        if (max_abs_err(yq, refr) > 1e-4) {
            std::fprintf(stderr, "Q4_K pre-check FAILED (err %.3g)\n",
                         max_abs_err(yq, refr));
            return 1;
        }
        if (!json_only) {
            std::printf("pre-checks: SDT ok, float-acc ok, SIMD ok, LUT ok, Q4_K ok\n");
            std::fflush(stdout);
        }
    }

    // --- build the models (one set of tensors per config) ---------------
    struct Config {
        const char* name;
        // Which of the 7 shapes are T2 (by mlp flag / explicit set).
        // t2_mode: 0 = none, 1 = mlp only (75%), 2 = gate+down (50%),
        // 3 = all linears (100%, Stage-6 operating point).
        int t2_mode;
        bool tied;
        bool twopass;  // two-pass kernel instead of fused
        bool int8;     // INT8 activations
        bool floatacc; // bench-only float accumulation experiment
        bool simd;     // Stage-5 SIMD kernel (AVX2/NEON, scalar fallback)
        bool simd_tokenout;  // SIMD prefill via token-outer matvec
                             // (instead of rows-outer); decode unaffected
        bool lut;      // Stage-6 LUT kernel (int8, trit-packed)
    };
    const Config kConfigs[] = {
        {"sdt-75%-twopass-fp32", 1, false, true, false, false, false, false, false},
        {"sdt-75%-fused-fp32", 1, false, false, false, false, false, false, false},
        {"sdt-75%-tied-fp32", 1, true, false, false, false, false, false, false},
        {"sdt-50%-fused-fp32", 2, false, false, false, false, false, false, false},
        {"sdt-0%-fused-fp32", 0, false, false, false, false, false, false, false},
        {"sdt-75%-twopass-int8", 1, false, true, true, false, false, false, false},
        {"sdt-75%-fused-int8", 1, false, false, true, false, false, false, false},
        {"sdt-75%-tied-int8", 1, true, false, true, false, false, false, false},
        {"sdt-75%-fused-fp32-floatacc", 1, false, false, false, true, false, false, false},
        {"sdt-75%-tied-fp32-floatacc", 1, true, false, false, true, false, false, false},
        {"sdt-75%-simd-fp32", 1, false, false, false, false, true, false, false},
        {"sdt-75%-tied-simd-fp32", 1, true, false, false, false, true, false, false},
        {"sdt-50%-simd-fp32", 2, false, false, false, false, true, false, false},
        {"sdt-0%-simd-fp32", 0, false, false, false, false, true, false, false},
        {"sdt-75%-simd-tokenout-fp32", 1, false, false, false, false, true, true, false},
        {"sdt-100%-fused-int8", 3, false, false, true, false, false, false, false},
        {"sdt-100%-lut-int8", 3, false, false, true, false, false, false, true},
        {"sdt-100%-tied-lut-int8", 3, true, false, true, false, false, false, true},
        {"sdt-100%-simd-fp32", 3, false, false, false, false, true, false, false},
        {"q4k-fp32", -1, false, false, false, false, false, false, false},
    };

    // Tensor sets are shared across configs with the same
    // (t2_mode, tied): building 1.4B codes per config is too slow.
    std::map<std::pair<int, bool>, std::vector<Tensor>> sdt_cache;
    std::map<std::pair<int, bool>, std::vector<PackedTensor>> lut_cache;
    std::vector<q4k::Layer> q4k_layers;
    bool q4k_built = false;

    std::vector<Result> results;
    for (const Config& cfg : kConfigs) {
        const std::vector<Tensor>* sdt_layers = nullptr;
        if (cfg.t2_mode >= 0) {
            const auto key = std::make_pair(cfg.t2_mode, cfg.tied);
            auto it = sdt_cache.find(key);
            if (it == sdt_cache.end()) {
                std::vector<Tensor> built;
                for (const LayerSpec& s : kLayers) {
                    bool is_t2 = false;
                    if (cfg.t2_mode == 3) is_t2 = true;
                    if (cfg.t2_mode == 1) is_t2 = s.mlp;
                    if (cfg.t2_mode == 2) {
                        is_t2 = std::strcmp(s.name, "gate_proj") == 0 ||
                                std::strcmp(s.name, "down_proj") == 0;
                    }
                    built.push_back(make_sdt_tensor(s, is_t2, 0.33f, cfg.tied));
                }
                it = sdt_cache.emplace(key, std::move(built)).first;
            }
            sdt_layers = &it->second;
            if (cfg.lut && lut_cache.find(key) == lut_cache.end()) {
                std::vector<PackedTensor> packed;
                for (const Tensor& t : it->second) {
                    PackedTensor pt;
                    if (!pack_for_lut(t, pt)) {
                        std::fprintf(stderr, "pack_for_lut failed\n");
                        return 1;
                    }
                    packed.push_back(std::move(pt));
                }
                lut_cache.emplace(key, std::move(packed));
            }
        } else if (!q4k_built) {
            for (const LayerSpec& s : kLayers) {
                const std::vector<float> w =
                    make_fp32_weights(s.rows, s.cols);
                q4k_layers.push_back(
                    q4k::Layer::quantize(w.data(), s.rows, s.cols));
            }
            q4k_built = true;
        }
        // Activations: decode x (1 token per shape), prefill x (8).
        // INT8 scratch is allocated here but quantized inside the timed
        // loop, so its cost is part of the INT8 configs.
        std::vector<std::vector<float>> xs_dec, xs_pre;
        std::vector<std::vector<int8_t>> qs_dec, qs_pre;
        std::vector<std::vector<float>> sc_dec, sc_pre;
        for (const LayerSpec& s : kLayers) {
            std::vector<float> xd(static_cast<size_t>(s.cols));
            for (auto& v : xd) v = urand(-2.0f, 2.0f);
            xs_dec.push_back(xd);
            std::vector<float> xp(static_cast<size_t>(kPrefillTokens * s.cols));
            for (auto& v : xp) v = urand(-2.0f, 2.0f);
            xs_pre.push_back(xp);
            if (cfg.int8) {
                qs_dec.emplace_back(static_cast<size_t>(s.cols));
                sc_dec.emplace_back(1);
                qs_pre.emplace_back(
                    static_cast<size_t>(kPrefillTokens * s.cols));
                sc_pre.emplace_back(kPrefillTokens);
            }
        }

        auto run_decode = [&]() {
            for (size_t li = 0; li < 7; ++li) {
                const LayerSpec& s = kLayers[li];
                std::vector<float> y(static_cast<size_t>(s.rows), 0.0f);
                if (cfg.t2_mode >= 0) {
                    const Tensor& t = (*sdt_layers)[li];
                    if (cfg.floatacc) {
                        matvec_fp32_floatacc(t, xs_dec[li].data(), y.data());
                    } else if (cfg.simd) {
                        matvec_fp32_simd(t, xs_dec[li].data(), y.data());
                    } else if (cfg.int8) {
                        sc_dec[li][0] = quant_act_int8_per_token(
                            xs_dec[li].data(), s.cols, qs_dec[li].data());
                        if (cfg.lut) {
                            const auto& packed =
                                lut_cache.at({cfg.t2_mode, cfg.tied});
                            matvec_int8_lut(packed[li], qs_dec[li].data(),
                                            sc_dec[li][0], y.data());
                        } else {
                            matmat_int8(t, qs_dec[li].data(),
                                        sc_dec[li].data(), 1, y.data());
                        }
                    } else if (cfg.twopass) {
                        matvec_fp32_twopass(t, xs_dec[li].data(), y.data());
                    } else {
                        matvec_fp32(t, xs_dec[li].data(), y.data());
                    }
                } else {
                    q4k::matvec(q4k_layers[li], xs_dec[li].data(), y.data());
                }
                // Keep the result alive (avoid DCE on the whole loop).
                volatile float sink = y[0];
                (void)sink;
            }
        };
        auto run_prefill = [&]() {
            for (size_t li = 0; li < 7; ++li) {
                const LayerSpec& s = kLayers[li];
                std::vector<float> y(
                    static_cast<size_t>(kPrefillTokens * s.rows), 0.0f);
                if (cfg.t2_mode >= 0) {
                    const Tensor& t = (*sdt_layers)[li];
                    if (cfg.floatacc) {
                        matmat_fp32_rows_floatacc(t, xs_pre[li].data(),
                                                  kPrefillTokens, y.data());
                    } else if (cfg.simd) {
                        if (cfg.simd_tokenout) {
                            matmat_fp32_simd(t, xs_pre[li].data(),
                                             kPrefillTokens, y.data());
                        } else {
                            matmat_fp32_rows_simd(t, xs_pre[li].data(),
                                                 kPrefillTokens, y.data());
                        }
                    } else if (cfg.int8) {
                        for (int tok = 0; tok < kPrefillTokens; ++tok) {
                            sc_pre[li][tok] = quant_act_int8_per_token(
                                xs_pre[li].data() + tok * s.cols, s.cols,
                                qs_pre[li].data() + tok * s.cols);
                        }
                        if (cfg.lut) {
                            const auto& packed =
                                lut_cache.at({cfg.t2_mode, cfg.tied});
                            matmat_int8_rows_lut(
                                packed[li], qs_pre[li].data(),
                                sc_pre[li].data(), kPrefillTokens, y.data());
                        } else if (cfg.twopass) {
                            matmat_int8_twopass_rows(
                                t, qs_pre[li].data(), sc_pre[li].data(),
                                kPrefillTokens, y.data());
                        } else {
                            matmat_int8_rows(t, qs_pre[li].data(),
                                            sc_pre[li].data(), kPrefillTokens,
                                            y.data());
                        }
                    } else if (cfg.twopass) {
                        matmat_fp32_twopass_rows(t, xs_pre[li].data(),
                                                 kPrefillTokens, y.data());
                    } else {
                        matmat_fp32_rows(t, xs_pre[li].data(),
                                         kPrefillTokens, y.data());
                    }
                } else {
                    q4k::matmat_rows(q4k_layers[li], xs_pre[li].data(),
                                     kPrefillTokens, y.data());
                }
                volatile float sink = y[0];
                (void)sink;
            }
        };

        Result r;
        r.name = cfg.name;
        const double dec_one = time_ms(run_decode, 7);
        // Prefill uses 5 reps (not 2): a median of 2 is fragile on a
        // shared VM -- Stage 3 showed one slow rep can move a prefill
        // number by ~20% (the free-floatacc 0.35 tok/s outlier).
        const double pre_one = time_ms(run_prefill, 5);
        // One "layer block" = the 7 shapes; a full model has 28 blocks.
        r.decode_ms = dec_one * kNumLayers;
        r.prefill_ms = pre_one * kNumLayers;
        r.decode_toks = 1000.0 / r.decode_ms;
        r.prefill_toks = r.prefill_ms > 0
                             ? kPrefillTokens / (r.prefill_ms / 1000.0)
                             : 0.0;
        results.push_back(r);
        if (!json_only) {
            std::printf("%-32s decode %8.1f ms  %6.2f tok/s | prefill %8.1f ms  %6.2f tok/s\n",
                        r.name.c_str(), r.decode_ms, r.decode_toks,
                        r.prefill_ms, r.prefill_toks);
            std::fflush(stdout);
        }
    }

    if (!json_only) {
        std::printf("\nmachine: %s\nthreads: %d (benchmark uses 1)\n",
                    cpu_model().c_str(),
                    (int)std::thread::hardware_concurrency());
        std::printf("simd_available: %d\n", (int)simd_available());
        std::printf("build: %s, -O2, single-threaded; scalar configs are "
                    "scalar (no SIMD), simd configs use AVX2/NEON\n",
                    __VERSION__);
        std::printf("model: Qwen3-1.7B shapes, 28 layers x 7 linears, "
                    "prefill 8 tokens (summed per-layer times)\n");
    }
    std::printf("{\n  \"machine\": \"%s\",\n  \"threads\": 1,\n",
                cpu_model().c_str());
    std::printf("  \"simd_available\": %d,\n", (int)simd_available());
    std::printf("  \"compiler\": \"%s\",\n  \"model\": \"Qwen3-1.7B shapes, "
               "28 layers, prefill 8 tokens\",\n  \"results\": [\n",
               __VERSION__);
    for (size_t i = 0; i < results.size(); ++i) {
        const Result& r = results[i];
        std::printf(
            "    {\"name\": \"%s\", \"decode_ms\": %.1f, "
            "\"decode_tok_s\": %.2f, \"prefill_ms\": %.1f, "
            "\"prefill_tok_s\": %.2f}%s\n",
            r.name.c_str(), r.decode_ms, r.decode_toks, r.prefill_ms,
            r.prefill_toks, i + 1 < results.size() ? "," : "");
    }
    std::printf("  ]\n}\n");
    return 0;
}
