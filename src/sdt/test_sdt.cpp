// Stage-1 unit tests for the SDT kernel (no files involved).
// Every test compares the two-pass kernel against a plain FP32
// dequantized matmul. Run: make test   (builds ./build/test_sdt)
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "sdt_kernel.h"

using namespace sdt;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

static double max_abs_err(const std::vector<float>& a,
                          const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::fmax(m, std::fabs(static_cast<double>(a[i]) -
                                  static_cast<double>(b[i])));
    }
    return m;
}

static std::mt19937_64 g_rng(42);

static float urand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

// Reference matvec from dequantized weights (double accumulation).
static void ref_matvec(const Tensor& t, const float* x, float* y) {
    std::vector<float> w;
    dequantize(t, w);
    for (int64_t o = 0; o < t.rows; ++o) {
        double acc = 0.0;
        for (int64_t i = 0; i < t.cols; ++i) {
            acc += static_cast<double>(x[i]) *
                   static_cast<double>(w[static_cast<size_t>(o * t.cols_padded + i)]);
        }
        y[o] = static_cast<float>(acc);
    }
}

static Tensor make_tensor(int64_t rows, int64_t cols, bool is_t2,
                          float ratio) {
    Tensor t;
    t.name = "test";
    t.is_t2 = is_t2;
    t.rows = rows;
    t.cols = cols;
    t.groups = (cols + 127) / 128;
    t.cols_padded = t.groups * 128;
    const size_t n = static_cast<size_t>(rows * t.cols_padded);
    t.code1.assign(n, 0);
    t.code2.assign(n, 0);
    std::uniform_int_distribution<int> code(-1, 1);
    for (int64_t o = 0; o < rows; ++o) {
        for (int64_t i = 0; i < cols; ++i) {
            const size_t idx = static_cast<size_t>(o * t.cols_padded + i);
            t.code1[idx] = static_cast<int8_t>(code(g_rng));
            if (is_t2) t.code2[idx] = static_cast<int8_t>(code(g_rng));
        }
    }
    t.alpha1.assign(static_cast<size_t>(rows * t.groups), 0.0f);
    t.alpha2.assign(static_cast<size_t>(rows * t.groups), 0.0f);
    t.row_bias.assign(static_cast<size_t>(rows), 0.0f);
    for (int64_t o = 0; o < rows; ++o) {
        t.row_bias[static_cast<size_t>(o)] = urand(-0.05f, 0.05f);
        for (int64_t g = 0; g < t.groups; ++g) {
            const size_t idx = static_cast<size_t>(o * t.groups + g);
            const float a1 = urand(0.005f, 0.05f);
            t.alpha1[idx] = a1;
            if (is_t2) t.alpha2[idx] = a1 * ratio;
        }
    }
    return t;
}

static std::vector<float> rand_x(int64_t n) {
    std::vector<float> x(static_cast<size_t>(n));
    for (auto& v : x) v = urand(-2.0f, 2.0f);
    return x;
}

static void test_pack_unpack() {
    // All 9 (t1, t2) combos round-trip through the 2-bit packing.
    std::vector<int8_t> codes;
    for (int t1 = -1; t1 <= 1; ++t1) {
        for (int t2 = -1; t2 <= 1; ++t2) {
            codes.push_back(static_cast<int8_t>(t1));
            codes.push_back(static_cast<int8_t>(t2));
        }
    }
    while (codes.size() % 4 != 0) codes.push_back(0);
    std::vector<uint8_t> packed(codes.size() / 4, 0);
    pack_codes(codes.data(), codes.size(), packed.data());
    std::vector<int8_t> back(codes.size(), 0);
    std::string err;
    CHECK(unpack_codes(packed.data(), codes.size(), back.data(), err),
          "unpack failed: %s", err.c_str());
    CHECK(back == codes, "pack/unpack round-trip mismatch");

    // Random codes round-trip.
    std::vector<int8_t> rnd(128 * 4);
    std::uniform_int_distribution<int> code(-1, 1);
    for (auto& v : rnd) v = static_cast<int8_t>(code(g_rng));
    std::vector<uint8_t> p2(rnd.size() / 4, 0);
    pack_codes(rnd.data(), rnd.size(), p2.data());
    std::vector<int8_t> b2(rnd.size(), 0);
    CHECK(unpack_codes(p2.data(), rnd.size(), b2.data(), err),
          "random unpack failed");
    CHECK(b2 == rnd, "random pack/unpack mismatch");

    // Packed value 3 is invalid and must be rejected.
    std::vector<uint8_t> bad = p2;
    bad[0] |= 0x03;
    CHECK(!unpack_codes(bad.data(), rnd.size(), b2.data(), err),
          "packed value 3 was accepted");
}

static void test_random_vs_fp32() {
    const std::vector<std::pair<int64_t, int64_t>> shapes = {
        {1, 1}, {2, 127}, {37, 100}, {64, 128}, {128, 384}, {16, 256},
    };
    const std::vector<float> ratios = {0.25f, 1.0f / 3.0f, 0.44f};
    for (const auto& [rows, cols] : shapes) {
        for (bool is_t2 : {false, true}) {
            for (float ratio : ratios) {
                if (!is_t2 && ratio != ratios[0]) continue;
                Tensor t = make_tensor(rows, cols, is_t2, ratio);
                const std::vector<float> x = rand_x(cols);
                std::vector<float> y(static_cast<size_t>(rows), 0.0f);
                std::vector<float> ref(static_cast<size_t>(rows), 0.0f);
                matvec_fp32(t, x.data(), y.data());
                ref_matvec(t, x.data(), ref.data());
                const double err = max_abs_err(y, ref);
                double scale = 0.0;
                for (float v : ref) scale = std::fmax(scale, std::fabs((double)v));
                CHECK(err < 1e-4 * (1.0 + scale),
                      "random vs fp32 O=%lld I=%lld t2=%d ratio=%.3f err=%.3g",
                      (long long)rows, (long long)cols, (int)is_t2, ratio, err);
            }
        }
    }
    std::printf("  random-vs-fp32: shapes x kinds x ratios done\n");
}

static void test_nine_combos() {
    // One group, one row, x = all ones: y = 128*(a1*t1 + a2*t2 + beta).
    // Enumerate all 9 (t1, t2) pairs as the constant codes of the group.
    for (int t1 = -1; t1 <= 1; ++t1) {
        for (int t2 = -1; t2 <= 1; ++t2) {
            Tensor t;
            t.name = "nine";
            t.is_t2 = true;
            t.rows = 1;
            t.cols = 128;
            t.groups = 1;
            t.cols_padded = 128;
            t.code1.assign(128, static_cast<int8_t>(t1));
            t.code2.assign(128, static_cast<int8_t>(t2));
            t.alpha1 = {0.02f};
            t.alpha2 = {0.02f / 3.0f};
            t.row_bias = {0.01f};
            std::vector<float> x(128, 1.0f);
            float y = 0.0f;
            matvec_fp32(t, x.data(), &y);
            const double expect =
                128.0 * (0.02 * t1 + (0.02 / 3.0) * t2 + 0.01);
            CHECK(std::fabs(static_cast<double>(y) - expect) < 1e-5,
                  "9-combo t1=%d t2=%d got %.6f want %.6f", t1, t2, (double)y,
                  expect);
        }
    }
}

static void test_beta_term() {
    // Codes all zero: y[o] = beta[o] * sum(x), exactly.
    Tensor t;
    t.name = "beta";
    t.is_t2 = true;
    t.rows = 3;
    t.cols = 200;
    t.groups = 2;
    t.cols_padded = 256;
    t.code1.assign(3 * 256, 0);
    t.code2.assign(3 * 256, 0);
    t.alpha1.assign(3 * 2, 0.03f);
    t.alpha2.assign(3 * 2, 0.01f);
    t.row_bias = {0.5f, -0.25f, 0.0f};
    const std::vector<float> x = rand_x(200);
    double sx = 0.0;
    for (float v : x) sx += v;
    std::vector<float> y(3, 0.0f);
    matvec_fp32(t, x.data(), y.data());
    for (int o = 0; o < 3; ++o) {
        CHECK(std::fabs(static_cast<double>(y[o]) -
                        t.row_bias[o] * sx) < 1e-4,
              "beta-only row %d got %.6f want %.6f", o, (double)y[o],
              (double)(t.row_bias[o] * sx));
    }
}

static void test_dead_column() {
    // Column 5 is dead: codes 0, so its stored weight is beta (the
    // reconstruct_from_codes semantics). With x[5] = 0 the kernel must
    // match a reference that zeroes the column entirely; with x[5] = 7
    // it must match the beta-weight reference and NOT the zeroed one.
    Tensor t = make_tensor(2, 128, true, 1.0f / 3.0f);
    for (int64_t o = 0; o < 2; ++o) {
        t.code1[static_cast<size_t>(o * 128 + 5)] = 0;
        t.code2[static_cast<size_t>(o * 128 + 5)] = 0;
    }
    t.row_bias = {0.04f, -0.03f};
    std::vector<float> x = rand_x(128);
    x[5] = 0.0f;
    std::vector<float> y(2, 0.0f), ref(2, 0.0f);
    matvec_fp32(t, x.data(), y.data());
    ref_matvec(t, x.data(), ref.data());
    CHECK(max_abs_err(y, ref) < 1e-5,
          "dead col, x=0: kernel vs dequant ref err %.3g",
          max_abs_err(y, ref));

    x[5] = 7.0f;
    matvec_fp32(t, x.data(), y.data());
    ref_matvec(t, x.data(), ref.data());
    CHECK(max_abs_err(y, ref) < 1e-5,
          "dead col, x=7: kernel vs dequant ref err %.3g",
          max_abs_err(y, ref));
    // Zeroed-Q reference: subtract beta*x[5] from the dequant ref.
    std::vector<float> zeroed = ref;
    for (int o = 0; o < 2; ++o) zeroed[o] -= t.row_bias[o] * 7.0f;
    CHECK(max_abs_err(y, zeroed) > 0.1,
          "dead col: kernel wrongly matched zeroed-Q reference");
}

static void test_ratio_sweep() {
    const std::vector<float> ratios = {0.25f, 0.28f, 0.30f, 1.0f / 3.0f,
                                       0.36f, 0.40f, 0.44f};
    for (float ratio : ratios) {
        Tensor t = make_tensor(32, 384, true, ratio);
        const std::vector<float> x = rand_x(384);
        std::vector<float> y(32, 0.0f), ref(32, 0.0f);
        matvec_fp32(t, x.data(), y.data());
        ref_matvec(t, x.data(), ref.data());
        const double err = max_abs_err(y, ref);
        CHECK(err < 1e-4, "ratio sweep %.2f err %.3g", (double)ratio, err);
    }
}

static void test_matmat_and_int8() {
    Tensor t = make_tensor(48, 300, true, 1.0f / 3.0f);
    const int64_t ntok = 5;
    std::vector<float> x(static_cast<size_t>(ntok * 300));
    for (auto& v : x) v = urand(-2.0f, 2.0f);
    std::vector<float> y(static_cast<size_t>(ntok * 48), 0.0f);
    matmat_fp32(t, x.data(), ntok, y.data());
    for (int64_t tok = 0; tok < ntok; ++tok) {
        std::vector<float> y1(48, 0.0f), ref(48, 0.0f);
        matvec_fp32(t, x.data() + tok * 300, y1.data());
        ref_matvec(t, x.data() + tok * 300, ref.data());
        CHECK(max_abs_err(y1, ref) < 1e-4, "matmat token %lld vs ref",
              (long long)tok);
        for (int o = 0; o < 48; ++o) {
            CHECK(std::fabs(static_cast<double>(y[tok * 48 + o]) -
                            static_cast<double>(y1[o])) < 1e-6,
                  "matmat vs matvec token %lld row %d", (long long)tok, o);
        }
    }

    // Activation quantizer: known values (torch.round = half away from 0).
    {
        const float xv[4] = {0.0f, 1.27f, -2.54f, 0.635f};
        int8_t q[4] = {0, 0, 0, 0};
        const float scale = quant_act_int8_per_token(xv, 4, q);
        CHECK(std::fabs(scale - 2.54f / 127.0f) < 1e-7,
              "act scale got %.8f want %.8f", (double)scale,
              (double)(2.54f / 127.0f));
        CHECK(q[0] == 0 && q[1] == 64 && q[2] == -127 && q[3] == 32,
              "act quant got [%d %d %d %d] want [0 64 -127 32]", (int)q[0],
              (int)q[1], (int)q[2], (int)q[3]);
    }
    // INT8 path vs FP32 path on the quantized activations.
    {
        std::vector<int8_t> q(static_cast<size_t>(ntok * 300));
        std::vector<float> scales(static_cast<size_t>(ntok));
        for (int64_t tok = 0; tok < ntok; ++tok) {
            scales[static_cast<size_t>(tok)] = quant_act_int8_per_token(
                x.data() + tok * 300, 300, q.data() + tok * 300);
        }
        std::vector<float> y8(static_cast<size_t>(ntok * 48), 0.0f);
        matmat_int8(t, q.data(), scales.data(), ntok, y8.data());
        for (int64_t tok = 0; tok < ntok; ++tok) {
            std::vector<float> xq(300);
            for (int i = 0; i < 300; ++i) {
                xq[i] = static_cast<float>(q[tok * 300 + i]) *
                        scales[static_cast<size_t>(tok)];
            }
            std::vector<float> ref(48, 0.0f);
            ref_matvec(t, xq.data(), ref.data());
            double err = 0.0;
            for (int o = 0; o < 48; ++o) {
                err = std::fmax(err, std::fabs(static_cast<double>(y8[tok * 48 + o]) -
                                               static_cast<double>(ref[o])));
            }
            CHECK(err < 1e-4, "int8 path token %lld err %.3g", (long long)tok,
                  err);
        }
    }
}

int main() {
    test_pack_unpack();
    std::printf("  pack/unpack ok\n");
    test_random_vs_fp32();
    std::printf("  random-vs-fp32 ok\n");
    test_nine_combos();
    std::printf("  nine-combos ok\n");
    test_beta_term();
    std::printf("  beta-term ok\n");
    test_dead_column();
    std::printf("  dead-column ok\n");
    test_ratio_sweep();
    std::printf("  ratio-sweep ok\n");
    test_matmat_and_int8();
    std::printf("  matmat+int8 ok\n");
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
