// Stage-6 focused benchmark: full-coverage (100% T2) operating point,
// LUT vs scalar int8 vs SIMD fp32 vs scalar Q4_K, INTERLEAVED rounds
// with rotating config order (Stage-4 lesson: sequential config blocks
// on a shared VM measure machine state, not kernels). Median of
// rounds per config. Same shapes/method as bench_sdt.cpp: Qwen3-1.7B
// 7 linears x 28 layers, decode 1 token, prefill 8 tokens,
// single thread, activation quantization inside the timed loop for
// int8 configs. Q4_K baseline is scalar, NOT llama.cpp SIMD Q4_K_M.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "q4k_baseline.h"
#include "sdt_kernel.h"
#include "sdt_kernel_lut.h"
#include "sdt_kernel_simd.h"

using namespace sdt;

namespace {

struct LayerSpec {
    const char* name;
    int64_t rows, cols;
};
const LayerSpec kLayers[] = {
    {"q_proj", 2048, 2048}, {"k_proj", 1024, 2048},
    {"v_proj", 1024, 2048}, {"o_proj", 2048, 2048},
    {"gate_proj", 6144, 2048}, {"up_proj", 6144, 2048},
    {"down_proj", 2048, 6144},
};
const int kNumLayers = 28;
const int kPrefillTokens = 8;

uint64_t g_xs = 0x9E3779B97F4A7C15ull;
inline uint64_t xs_next() {
    uint64_t x = g_xs;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_xs = x;
    return x * 0x2545F4914F6CDD1Dull;
}
std::mt19937_64 g_rng(1234);
float urand(float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(g_rng);
}

Tensor make_tensor(const LayerSpec& s, bool tied) {
    Tensor t;
    t.name = s.name;
    t.is_t2 = true;
    t.rows = s.rows;
    t.cols = s.cols;
    t.groups = (s.cols + 127) / 128;
    t.cols_padded = t.groups * 128;
    const size_t n = static_cast<size_t>(s.rows * t.cols_padded);
    t.code1.assign(n, 0);
    t.code2.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        t.code1[i] = static_cast<int8_t>(xs_next() % 3) - 1;
        t.code2[i] = static_cast<int8_t>(xs_next() % 3) - 1;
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
            t.alpha2[idx] = tied ? a1 / 3.0f : a1 * 0.33f;
        }
    }
    return t;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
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

int main() {
    // Build tensors: free-ratio 100% T2, tied 100% T2, Q4_K.
    std::vector<Tensor> free_layers, tied_layers;
    std::vector<PackedTensor> free_packed, tied_packed;
    std::vector<q4k::Layer> q4k_layers;
    for (const LayerSpec& s : kLayers) {
        free_layers.push_back(make_tensor(s, false));
        tied_layers.push_back(make_tensor(s, true));
        PackedTensor pf, pt;
        if (!pack_for_lut(free_layers.back(), pf) ||
            !pack_for_lut(tied_layers.back(), pt)) {
            std::fprintf(stderr, "pack_for_lut failed\n");
            return 1;
        }
        free_packed.push_back(std::move(pf));
        tied_packed.push_back(std::move(pt));
        std::vector<float> w(static_cast<size_t>(s.rows * s.cols));
        std::normal_distribution<float> d(0.0f, 0.02f);
        for (auto& v : w) v = d(g_rng);
        q4k_layers.push_back(q4k::Layer::quantize(w.data(), s.rows, s.cols));
    }
    // Activations per shape.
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
        qs_dec.emplace_back(static_cast<size_t>(s.cols));
        sc_dec.emplace_back(1);
        qs_pre.emplace_back(static_cast<size_t>(kPrefillTokens * s.cols));
        sc_pre.emplace_back(kPrefillTokens);
    }

    // Correctness pre-check: LUT exact vs scalar int8 on gate shape.
    {
        const Tensor& t = free_layers[4];
        std::vector<int8_t> q(static_cast<size_t>(t.cols));
        const float scale =
            quant_act_int8_per_token(xs_dec[4].data(), t.cols, q.data());
        std::vector<float> a(static_cast<size_t>(t.rows));
        std::vector<float> b(static_cast<size_t>(t.rows));
        matmat_int8(t, q.data(), &scale, 1, a.data());
        matvec_int8_lut(free_packed[4], q.data(), scale, b.data());
        double err = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            err = std::fmax(err, std::fabs((double)a[i] - (double)b[i]));
        }
        if (err != 0.0) {
            std::fprintf(stderr, "LUT pre-check FAILED err %.3g\n", err);
            return 1;
        }
        std::printf("pre-check: LUT exact vs scalar int8 ok\n");
    }

    struct Config {
        const char* name;
        int kind;  // 0 scalar int8, 1 lut free, 2 lut tied, 3 simd, 4 q4k
    };
    const Config kConfigs[] = {
        {"sdt-100%-fused-int8", 0},
        {"sdt-100%-lut-int8", 1},
        {"sdt-100%-tied-lut-int8", 2},
        {"sdt-100%-simd-fp32", 3},
        {"q4k-fp32-scalar", 4},
    };
    const int kNumConfigs = 5;

    auto run_decode = [&](int kind) {
        for (size_t li = 0; li < 7; ++li) {
            const LayerSpec& s = kLayers[li];
            std::vector<float> y(static_cast<size_t>(s.rows), 0.0f);
            if (kind == 4) {
                q4k::matvec(q4k_layers[li], xs_dec[li].data(), y.data());
            } else if (kind == 3) {
                matvec_fp32_simd(free_layers[li], xs_dec[li].data(), y.data());
            } else {
                sc_dec[li][0] = quant_act_int8_per_token(
                    xs_dec[li].data(), s.cols, qs_dec[li].data());
                if (kind == 0) {
                    matmat_int8(free_layers[li], qs_dec[li].data(),
                                sc_dec[li].data(), 1, y.data());
                } else if (kind == 1) {
                    matvec_int8_lut(free_packed[li], qs_dec[li].data(),
                                    sc_dec[li][0], y.data());
                } else {
                    matvec_int8_lut(tied_packed[li], qs_dec[li].data(),
                                    sc_dec[li][0], y.data());
                }
            }
            volatile float sink = y[0];
            (void)sink;
        }
    };
    auto run_prefill = [&](int kind) {
        for (size_t li = 0; li < 7; ++li) {
            const LayerSpec& s = kLayers[li];
            std::vector<float> y(
                static_cast<size_t>(kPrefillTokens * s.rows), 0.0f);
            if (kind == 4) {
                q4k::matmat_rows(q4k_layers[li], xs_pre[li].data(),
                                 kPrefillTokens, y.data());
            } else if (kind == 3) {
                matmat_fp32_rows_simd(free_layers[li], xs_pre[li].data(),
                                      kPrefillTokens, y.data());
            } else {
                for (int tok = 0; tok < kPrefillTokens; ++tok) {
                    sc_pre[li][tok] = quant_act_int8_per_token(
                        xs_pre[li].data() + tok * s.cols, s.cols,
                        qs_pre[li].data() + tok * s.cols);
                }
                if (kind == 0) {
                    matmat_int8_rows(free_layers[li], qs_pre[li].data(),
                                     sc_pre[li].data(), kPrefillTokens,
                                     y.data());
                } else if (kind == 1) {
                    matmat_int8_rows_lut(free_packed[li], qs_pre[li].data(),
                                         sc_pre[li].data(), kPrefillTokens,
                                         y.data());
                } else {
                    matmat_int8_rows_lut(tied_packed[li], qs_pre[li].data(),
                                         sc_pre[li].data(), kPrefillTokens,
                                         y.data());
                }
            }
            volatile float sink = y[0];
            (void)sink;
        }
    };

    // Interleaved rounds, rotating order; warmup round first.
    const int kDecodeRounds = 9;
    const int kPrefillRounds = 5;
    std::vector<std::vector<double>> dec_ms(kNumConfigs), pre_ms(kNumConfigs);
    for (int round = -1; round < kDecodeRounds; ++round) {
        for (int k = 0; k < kNumConfigs; ++k) {
            const int ci = (k + round + kNumConfigs) % kNumConfigs;
            const auto t0 = std::chrono::steady_clock::now();
            run_decode(kConfigs[ci].kind);
            const auto t1 = std::chrono::steady_clock::now();
            if (round >= 0) {
                dec_ms[ci].push_back(
                    std::chrono::duration<double, std::milli>(t1 - t0)
                        .count());
            }
        }
    }
    for (int round = -1; round < kPrefillRounds; ++round) {
        for (int k = 0; k < kNumConfigs; ++k) {
            const int ci = (k + round + kNumConfigs) % kNumConfigs;
            const auto t0 = std::chrono::steady_clock::now();
            run_prefill(kConfigs[ci].kind);
            const auto t1 = std::chrono::steady_clock::now();
            if (round >= 0) {
                pre_ms[ci].push_back(
                    std::chrono::duration<double, std::milli>(t1 - t0)
                        .count());
            }
        }
    }

    std::printf("\nmachine: %s, 1 thread, interleaved rounds "
                "(decode %d, prefill %d), median\n",
                cpu_model().c_str(), kDecodeRounds, kPrefillRounds);
    for (int ci = 0; ci < kNumConfigs; ++ci) {
        const double dec = median(dec_ms[ci]) * kNumLayers;
        const double pre = median(pre_ms[ci]) * kNumLayers;
        std::printf("%-26s decode %8.1f ms %6.2f tok/s | prefill %8.1f ms "
                    "%6.2f tok/s\n",
                    kConfigs[ci].name, dec, 1000.0 / dec, pre,
                    kPrefillTokens / (pre / 1000.0));
    }
    std::printf("{\n  \"machine\": \"%s\",\n  \"threads\": 1,\n"
                "  \"method\": \"interleaved rounds, rotating order, median; "
                "Qwen3-1.7B shapes x28, prefill 8 tokens\",\n"
                "  \"results\": [\n",
                cpu_model().c_str());
    for (int ci = 0; ci < kNumConfigs; ++ci) {
        const double dec = median(dec_ms[ci]) * kNumLayers;
        const double pre = median(pre_ms[ci]) * kNumLayers;
        std::printf("    {\"name\": \"%s\", \"decode_ms\": %.1f, "
                    "\"decode_tok_s\": %.2f, \"prefill_ms\": %.1f, "
                    "\"prefill_tok_s\": %.2f}%s\n",
                    kConfigs[ci].name, dec, 1000.0 / dec, pre,
                    kPrefillTokens / (pre / 1000.0),
                    ci + 1 < kNumConfigs ? "," : "");
    }
    std::printf("  ]\n}\n");
    return 0;
}
