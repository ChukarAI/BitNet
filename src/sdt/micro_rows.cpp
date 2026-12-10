// Interleaved single-layer test for the Stage-3 prefill puzzle.
// Calls the REAL shipped matmat_fp32_rows (double) and a local copy of
// the bench-only matmat_fp32_rows_floatacc (float) on the gate layer
// (6144x2048, 8 tokens), alternating A-B-A-B to cancel thermal drift,
// best-of-20. If free-float is still slower here, the cause is in the
// functions; if the gap vanishes, it was a bench-order / machine-state
// artifact.
#include <chrono>
#include <cstdio>
#include <random>
#include "sdt_kernel.h"

using namespace sdt;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Local copy of the bench-only float-acc rows kernel (same code as in
// bench_sdt.cpp; kept here so this micro-test links without the bench).
static void rows_floatacc(const Tensor& t, const float* x, int64_t n_tokens,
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

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    // All 7 Qwen3-1.7B linear shapes (rows, cols), 8 tokens each.
    const int64_t kShapes[7][2] = {{2048, 2048}, {1024, 2048}, {1024, 2048},
                                   {2048, 2048}, {6144, 2048}, {6144, 2048},
                                   {2048, 6144}};
    const char* kNames[7] = {"q", "k", "v", "o", "gate", "up", "down"};
    const int64_t tok = 8;
    for (int si = 0; si < 7; ++si) {
        const int64_t rows = kShapes[si][0], cols = kShapes[si][1];
        const int64_t groups = cols / 128;
        Tensor tf, tt;
        for (Tensor* t : {&tf, &tt}) {
            t->rows = rows;
            t->cols = cols;
            t->cols_padded = cols;
            t->groups = groups;
            t->is_t2 = true;
            t->code1.assign(rows * cols, 0);
            t->code2.assign(rows * cols, 0);
            t->alpha1.assign(rows * groups, 0.03f);
            t->alpha2.assign(rows * groups, 0.0099f);  // free ratio 0.33
            t->row_bias.assign(rows, 0.005f);
            for (auto& v : t->code1) v = (rng() % 3) - 1;
            for (auto& v : t->code2) v = (rng() % 3) - 1;
        }
        for (auto& v : tt.alpha2) v = 0.01f;  // tied ratio 1/3
        std::vector<float> x(tok * cols), y(tok * rows);
        for (auto& v : x) v = u(rng);

        double bd_free = 1e18, bf_free = 1e18, bd_tied = 1e18, bf_tied = 1e18;
        for (int i = 0; i < 20; ++i) {
            double t0 = now_ms();
            matmat_fp32_rows(tf, x.data(), tok, y.data());
            double t1 = now_ms();
            rows_floatacc(tf, x.data(), tok, y.data());
            double t2 = now_ms();
            matmat_fp32_rows(tt, x.data(), tok, y.data());
            double t3 = now_ms();
            rows_floatacc(tt, x.data(), tok, y.data());
            double t4 = now_ms();
            if (t1 - t0 < bd_free) bd_free = t1 - t0;
            if (t2 - t1 < bf_free) bf_free = t2 - t1;
            if (t3 - t2 < bd_tied) bd_tied = t3 - t2;
            if (t4 - t3 < bf_tied) bf_tied = t4 - t3;
        }
        printf("%-5s %4lldx%-4lld 8tok best-of-20 (ms): free-double %7.2f  "
               "free-float %7.2f (%3.0f%%)  tied-double %7.2f  tied-float "
               "%7.2f (%3.0f%%)\n",
               kNames[si], (long long)rows, (long long)cols, bd_free, bf_free,
               100 * bf_free / bd_free, bd_tied, bf_tied,
               100 * bf_tied / bd_tied);
        fflush(stdout);
    }
    return 0;
}
