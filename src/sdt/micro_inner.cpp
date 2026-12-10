// Micro-benchmark for the Stage-3 prefill puzzle: why is the float-acc
// FREE path slower than double on prefill (0.35 vs 0.43 tok/s) while the
// float-acc TIED path is faster (0.52 vs 0.49)?
//
// Times ONLY the inner loop body (one row, one group, 128 weights, 8
// tokens), all four variants, on identical data, 2000 reps. If the
// pattern reproduces here, the cause is the inner loop itself; if all
// four are equal, the cause is outside it (cache / acc writes / etc.).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

template <typename F>
double time_ms(F&& fn, int reps) {
    fn();
    double best = 1e18;
    for (int i = 0; i < reps; ++i) {
        double t0 = now_ms();
        fn();
        double t1 = now_ms();
        if (t1 - t0 < best) best = t1 - t0;
    }
    return best;
}

int main() {
    const int G = 128, TOK = 8;
    std::vector<float> x(TOK * G);
    std::vector<int8_t> c1(G), c2(G);
    srand(12345);
    for (auto& v : x) v = (rand() % 4000 - 2000) / 1000.0f;
    for (auto& v : c1) v = (rand() % 3) - 1;
    for (auto& v : c2) v = (rand() % 3) - 1;
    const float a1 = 0.03f, a2 = 0.01f, beta = 0.005f;

    // free, double
    double t_free_d = time_ms([&] {
        volatile double sink = 0;
        for (int tok = 0; tok < TOK; ++tok) {
            double sg = 0, s1 = 0, s2 = 0;
            const float* xt = x.data() + tok * G;
            for (int j = 0; j < G; ++j) {
                double xv = xt[j];
                sg += xv;
                s1 += xv * (double)c1[j];
                s2 += xv * (double)c2[j];
            }
            sink += (double)a1 * s1 + (double)a2 * s2 + (double)beta * sg;
        }
        (void)sink;
    }, 2000);
    // free, float
    double t_free_f = time_ms([&] {
        volatile float sink = 0;
        for (int tok = 0; tok < TOK; ++tok) {
            float sg = 0, s1 = 0, s2 = 0;
            const float* xt = x.data() + tok * G;
            for (int j = 0; j < G; ++j) {
                float xv = xt[j];
                sg += xv;
                s1 += xv * (float)c1[j];
                s2 += xv * (float)c2[j];
            }
            sink += a1 * s1 + a2 * s2 + beta * sg;
        }
        (void)sink;
    }, 2000);
    // tied, double
    double t_tied_d = time_ms([&] {
        volatile double sink = 0;
        for (int tok = 0; tok < TOK; ++tok) {
            double sg = 0, sL = 0;
            const float* xt = x.data() + tok * G;
            for (int j = 0; j < G; ++j) {
                double xv = xt[j];
                sg += xv;
                int L = 3 * (int)c1[j] + (int)c2[j];
                sL += xv * (double)L;
            }
            sink += (double)a1 / 3.0 * sL + (double)beta * sg;
        }
        (void)sink;
    }, 2000);
    // tied, float
    double t_tied_f = time_ms([&] {
        volatile float sink = 0;
        for (int tok = 0; tok < TOK; ++tok) {
            float sg = 0, sL = 0;
            const float* xt = x.data() + tok * G;
            for (int j = 0; j < G; ++j) {
                float xv = xt[j];
                sg += xv;
                int L = 3 * (int)c1[j] + (int)c2[j];
                sL += xv * (float)L;
            }
            sink += a1 / 3.0f * sL + beta * sg;
        }
        (void)sink;
    }, 2000);
    // Q4_K-like: 1 float FMA per weight, weights already float (dequant
    // amortized) -- the reference shape for "one multiply per weight".
    std::vector<float> wf(G);
    for (auto& v : wf) v = (rand() % 2000 - 1000) / 50000.0f;
    double t_q4k = time_ms([&] {
        volatile float sink = 0;
        for (int tok = 0; tok < TOK; ++tok) {
            float s = 0;
            const float* xt = x.data() + tok * G;
            for (int j = 0; j < G; ++j) s += xt[j] * wf[j];
            sink += s;
        }
        (void)sink;
    }, 2000);
    printf("inner loop, 128 weights x 8 tokens, best of 2000 (us):\n");
    printf("  free  double: %8.2f\n", t_free_d * 1000);
    printf("  free  float : %8.2f  (%.0f%% of double)\n", t_free_f * 1000,
           100 * t_free_f / t_free_d);
    printf("  tied  double: %8.2f\n", t_tied_d * 1000);
    printf("  tied  float : %8.2f  (%.0f%% of double)\n", t_tied_f * 1000,
           100 * t_tied_f / t_tied_d);
    printf("  q4k-like    : %8.2f  (%.0f%% of free-double)\n", t_q4k * 1000,
           100 * t_q4k / t_free_d);
    return 0;
}
