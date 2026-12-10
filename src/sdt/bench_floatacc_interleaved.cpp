// Stage-4 re-measurement of the Stage-3 float-acc prefill anomaly.
//
// Stage 3's full bench reported free float-acc prefill at 0.35 tok/s,
// BELOW fused double at 0.43 tok/s, while isolated interleaved
// single-layer tests (micro_rows.cpp) showed float at 95-96% of double
// for the free path. The full bench runs configs SEQUENTIALLY, so a
// slow stretch of machine time during the float-acc config's window
// could fake the gap.
//
// This program re-runs the same four prefill configs at FULL-BENCH
// scale (all 7 Qwen3-1.7B linear shapes, 8 tokens, x28 layer blocks)
// but INTERLEAVED round by round: each round times free-double,
// free-float, tied-double and tied-float back to back, rotating the
// order each round, so load drift hits every config equally. Median
// of 15 rounds is reported. If free-float is still slower here, the
// gap is real; if it lands at ~95% of double like the isolated tests,
// the Stage-3 number was a bench-order / machine-state artifact.
//
// Build: g++ -O2 -std=c++17 bench_floatacc_interleaved.cpp
//        q4k_baseline.cpp sdt_kernel.cpp sdt_gguf.cpp -o build/bench_floatacc_interleaved
// Run: ./build/bench_floatacc_interleaved
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "q4k_baseline.h"
#include "sdt_kernel.h"

using namespace sdt;

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Local copy of the bench-only float-acc rows kernel (same code as in
// bench_sdt.cpp; kept here so this test links without the bench).
void rows_floatacc(const Tensor& t, const float* x, int64_t n_tokens,
                   float* y) {
    std::vector<float> acc(static_cast<size_t>(n_tokens * t.rows), 0.0f);
    for (int64_t o = 0; o < t.rows; ++o) {
        const int8_t* c1 = t.code1.data() + o * t.cols_padded;
        const int8_t* c2 = t.is_t2 ? t.code2.data() + o * t.cols_padded : nullptr;
        const float* a1 = t.alpha1.data() + o * t.groups;
        const float* a2 = t.is_t2 ? t.alpha2.data() + o * t.groups : nullptr;
        const float beta = t.row_bias[static_cast<size_t>(o)];
        for (int64_t g = 0; g < t.groups; ++g) {
            const int64_t base = g * 128;
            const int64_t len = base + 128 <= t.cols ? 128 : t.cols - base;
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

struct Shape {
    const char* name;
    int64_t rows, cols;
    bool mlp;
};

const Shape kShapes[] = {
    {"q_proj", 2048, 2048, false},
    {"k_proj", 1024, 2048, false},
    {"v_proj", 1024, 2048, false},
    {"o_proj", 2048, 2048, false},
    {"gate_proj", 6144, 2048, true},
    {"up_proj", 6144, 2048, true},
    {"down_proj", 2048, 6144, true},
};
const int kNumLayers = 28;
const int kTokens = 8;
const int kRounds = 15;

uint64_t g_xs = 0x9E3779B97F4A7C15ull;
uint64_t xs_next() {
    uint64_t x = g_xs;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_xs = x;
    return x * 0x2545F4914F6CDD1Dull;
}

Tensor make_tensor(const Shape& s, bool is_t2, float ratio, bool tied,
                   std::mt19937_64& rng) {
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
    std::uniform_real_distribution<float> ua(0.005f, 0.05f);
    std::uniform_real_distribution<float> ub(-0.05f, 0.05f);
    t.alpha1.assign(static_cast<size_t>(s.rows * t.groups), 0.0f);
    t.alpha2.assign(static_cast<size_t>(s.rows * t.groups), 0.0f);
    t.row_bias.assign(static_cast<size_t>(s.rows), 0.0f);
    for (int64_t o = 0; o < s.rows; ++o) {
        t.row_bias[static_cast<size_t>(o)] = ub(rng);
        for (int64_t g = 0; g < t.groups; ++g) {
            const size_t idx = static_cast<size_t>(o * t.groups + g);
            const float a1 = ua(rng);
            t.alpha1[idx] = a1;
            if (is_t2) t.alpha2[idx] = tied ? a1 / 3.0f : a1 * ratio;
        }
    }
    return t;
}

double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::fmax(m, std::fabs(static_cast<double>(a[i]) -
                                  static_cast<double>(b[i])));
    }
    return m;
}

}  // namespace

int main() {
    std::mt19937_64 rng(1234);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    // Tensor sets: free 75% T2 (ratio 0.33) and tied 75% T2.
    std::vector<Tensor> free_tensors, tied_tensors;
    std::vector<q4k::Layer> q4k_layers;
    std::vector<std::vector<float>> xs;
    for (const Shape& s : kShapes) {
        const bool is_t2 = s.mlp;
        free_tensors.push_back(make_tensor(s, is_t2, 0.33f, false, rng));
        tied_tensors.push_back(make_tensor(s, is_t2, 0.33f, true, rng));
        std::vector<float> w(static_cast<size_t>(s.rows * s.cols));
        std::normal_distribution<float> d(0.0f, 0.02f);
        for (auto& v : w) v = d(rng);
        q4k_layers.push_back(q4k::Layer::quantize(w.data(), s.rows, s.cols));
        std::vector<float> x(static_cast<size_t>(kTokens * s.cols));
        for (auto& v : x) v = u(rng);
        xs.push_back(std::move(x));
    }

    // Correctness pre-check: float-acc vs double rows within 1e-3.
    {
        const Tensor& t = free_tensors[4];  // gate
        std::vector<float> yd(static_cast<size_t>(kTokens * t.rows), 0.0f);
        std::vector<float> yf(static_cast<size_t>(kTokens * t.rows), 0.0f);
        matmat_fp32_rows(t, xs[4].data(), kTokens, yd.data());
        rows_floatacc(t, xs[4].data(), kTokens, yf.data());
        const double err = max_abs_err(yf, yd);
        std::printf("pre-check float-acc vs double rows: max err %.3g %s\n",
                    err, err < 1e-3 ? "OK" : "FAIL");
        if (err >= 1e-3) return 1;
    }

    // One prefill pass over all 7 shapes (one layer block).
    auto run_prefill = [&](const std::vector<Tensor>& tensors, bool floatacc) {
        for (size_t li = 0; li < 7; ++li) {
            const Shape& s = kShapes[li];
            std::vector<float> y(static_cast<size_t>(kTokens * s.rows), 0.0f);
            if (floatacc) {
                rows_floatacc(tensors[li], xs[li].data(), kTokens, y.data());
            } else {
                matmat_fp32_rows(tensors[li], xs[li].data(), kTokens, y.data());
            }
            volatile float sink = y[0];
            (void)sink;
        }
    };
    auto run_q4k = [&]() {
        for (size_t li = 0; li < 7; ++li) {
            const Shape& s = kShapes[li];
            std::vector<float> y(static_cast<size_t>(kTokens * s.rows), 0.0f);
            q4k::matmat_rows(q4k_layers[li], xs[li].data(), kTokens, y.data());
            volatile float sink = y[0];
            (void)sink;
        }
    };

    // Interleaved rounds, rotating order each round (0..3 shift).
    std::vector<double> t_free_d, t_free_f, t_tied_d, t_tied_f, t_q4k;
    for (int r = 0; r < kRounds; ++r) {
        // Order: (free_d, free_f, tied_d, tied_f, q4k) rotated by r.
        for (int step = 0; step < 5; ++step) {
            const int which = (step + r) % 5;
            const double t0 = now_ms();
            switch (which) {
                case 0: run_prefill(free_tensors, false); break;
                case 1: run_prefill(free_tensors, true); break;
                case 2: run_prefill(tied_tensors, false); break;
                case 3: run_prefill(tied_tensors, true); break;
                case 4: run_q4k(); break;
            }
            const double t1 = now_ms();
            switch (which) {
                case 0: t_free_d.push_back(t1 - t0); break;
                case 1: t_free_f.push_back(t1 - t0); break;
                case 2: t_tied_d.push_back(t1 - t0); break;
                case 3: t_tied_f.push_back(t1 - t0); break;
                case 4: t_q4k.push_back(t1 - t0); break;
            }
        }
        std::printf("round %2d done\n", r + 1);
        std::fflush(stdout);
    }

    auto report = [&](const char* name, const std::vector<double>& v) {
        const double med = median(v);
        double mean = 0.0, mn = 1e18;
        for (double d : v) {
            mean += d;
            mn = std::fmin(mn, d);
        }
        mean /= static_cast<double>(v.size());
        // Full model: one block x 28 layers, 8 tokens.
        const double full_ms = med * kNumLayers;
        const double toks = 8000.0 / full_ms;
        std::printf("%-22s median %8.1f ms/block  mean %8.1f  best %8.1f  "
                    "full-model %8.1f ms  %5.2f tok/s\n",
                    name, med, mean, mn, full_ms, toks);
    };
    std::printf("\nPrefill, 8 tokens, one layer block, %d interleaved rounds "
                "(median):\n",
                kRounds);
    report("free-double", t_free_d);
    report("free-float", t_free_f);
    report("tied-double", t_tied_d);
    report("tied-float", t_tied_f);
    report("q4k-fp32", t_q4k);
    std::printf("\nRatios (median): free float/double %.3f, tied float/double "
                "%.3f, q4k/free-double %.3f\n",
                median(t_free_f) / median(t_free_d),
                median(t_tied_f) / median(t_tied_d),
                median(t_q4k) / median(t_free_d));
    return 0;
}
