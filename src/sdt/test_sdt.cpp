// Stage-1/2 unit tests for the SDT kernel (no files involved).
// Stage 1: every test compares the two-pass kernel against a plain FP32
// dequantized matmul. Stage 2: the fused single-pass kernel must agree
// with the two-pass reference to ~1e-6, and the 9-level path must agree
// with an exactly-tied tensor to ~1e-6.
// Run: make test   (builds ./build/test_sdt)
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "sdt_kernel.h"
#include "sdt_kernel_simd.h"
#include "sdt_kernel_lut.h"
#include "sdt_kernel_lut_neon.h"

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

static void test_trit_codec() {
    // All 9 (t1, t2) combos round-trip through the trit packing.
    std::vector<int8_t> codes;
    for (int t1 = -1; t1 <= 1; ++t1) {
        for (int t2 = -1; t2 <= 1; ++t2) {
            codes.push_back(static_cast<int8_t>(t1));
            codes.push_back(static_cast<int8_t>(t2));
        }
    }
    while (codes.size() % 128 != 0) codes.push_back(0);
    std::vector<uint8_t> packed(codes.size() / 128 * 26, 0);
    pack_codes_trit(codes.data(), codes.size(), packed.data());
    std::vector<int8_t> back(codes.size(), 0);
    std::string err;
    CHECK(unpack_codes_trit(packed.data(), codes.size(), back.data(), err),
          "trit unpack failed: %s", err.c_str());
    CHECK(back == codes, "trit pack/unpack round-trip mismatch");

    // Random codes round-trip (4 groups of 128).
    std::vector<int8_t> rnd(128 * 4);
    std::uniform_int_distribution<int> code(-1, 1);
    for (auto& v : rnd) v = static_cast<int8_t>(code(g_rng));
    std::vector<uint8_t> p2(4 * 26, 0);
    pack_codes_trit(rnd.data(), rnd.size(), p2.data());
    std::vector<int8_t> b2(rnd.size(), 0);
    CHECK(unpack_codes_trit(p2.data(), rnd.size(), b2.data(), err),
          "random trit unpack failed");
    CHECK(b2 == rnd, "random trit pack/unpack mismatch");

    // Every single-code value in every position of a 5-code group.
    for (int pos = 0; pos < 5; ++pos) {
        for (int v = -1; v <= 1; ++v) {
            std::vector<int8_t> one(128, 0);
            one[pos] = static_cast<int8_t>(v);
            std::vector<uint8_t> pp(26, 0);
            pack_codes_trit(one.data(), 128, pp.data());
            std::vector<int8_t> bb(128, 0);
            CHECK(unpack_codes_trit(pp.data(), 128, bb.data(), err),
                  "single-code trit unpack failed");
            CHECK(bb == one, "single-code trit mismatch pos=%d v=%d", pos, v);
        }
    }

    // Invalid bytes are rejected: 0xFF in a full group (> 242),
    // 27 in the partial group (> 26).
    std::vector<uint8_t> bad = p2;
    bad[0] = 0xFF;
    CHECK(!unpack_codes_trit(bad.data(), rnd.size(), b2.data(), err),
          "trit byte 0xFF was accepted");
    bad = p2;
    bad[25] = 27;  // partial group of the first 128 codes
    CHECK(!unpack_codes_trit(bad.data(), rnd.size(), b2.data(), err),
          "trit partial byte 27 was accepted");
    bad = p2;
    bad[25] = 26;  // max valid partial value must be accepted
    CHECK(unpack_codes_trit(bad.data(), rnd.size(), b2.data(), err),
          "trit partial byte 26 was rejected: %s", err.c_str());
}

static void test_singlepass_vs_twopass() {
    // The fused kernel must agree with the two-pass reference to ~1e-6
    // on every shape/ratio, including the near-tie ratio 0.33 (which
    // must NOT take the 9-level path: |0.33 - 1/3| = 0.0033 > kTieTol).
    const std::vector<std::pair<int64_t, int64_t>> shapes = {
        {1, 1}, {2, 127}, {37, 100}, {64, 128}, {128, 384}, {16, 256},
    };
    const std::vector<float> ratios = {0.25f, 0.33f, 1.0f / 3.0f, 0.44f};
    for (const auto& [rows, cols] : shapes) {
        for (bool is_t2 : {false, true}) {
            for (float ratio : ratios) {
                if (!is_t2 && ratio != ratios[0]) continue;
                Tensor t = make_tensor(rows, cols, is_t2, ratio);
                const std::vector<float> x = rand_x(cols);
                std::vector<float> y(static_cast<size_t>(rows), 0.0f);
                std::vector<float> y2(static_cast<size_t>(rows), 0.0f);
                matvec_fp32(t, x.data(), y.data());
                matvec_fp32_twopass(t, x.data(), y2.data());
                const double err = max_abs_err(y, y2);
                CHECK(err < 1e-6,
                      "single vs two-pass O=%lld I=%lld t2=%d ratio=%.4f "
                      "err=%.3g",
                      (long long)rows, (long long)cols, (int)is_t2, ratio,
                      err);
            }
        }
    }

    // INT8 path: fused vs two-pass, same tolerance.
    Tensor t = make_tensor(48, 300, true, 1.0f / 3.0f);
    const int64_t ntok = 4;
    std::vector<float> x(static_cast<size_t>(ntok * 300));
    for (auto& v : x) v = urand(-2.0f, 2.0f);
    std::vector<int8_t> q(static_cast<size_t>(ntok * 300));
    std::vector<float> scales(static_cast<size_t>(ntok));
    for (int64_t tok = 0; tok < ntok; ++tok) {
        scales[static_cast<size_t>(tok)] = quant_act_int8_per_token(
            x.data() + tok * 300, 300, q.data() + tok * 300);
    }
    std::vector<float> y8(static_cast<size_t>(ntok * 48), 0.0f);
    std::vector<float> y8b(static_cast<size_t>(ntok * 48), 0.0f);
    matmat_int8(t, q.data(), scales.data(), ntok, y8.data());
    matmat_int8_twopass(t, q.data(), scales.data(), ntok, y8b.data());
    CHECK(max_abs_err(y8, y8b) < 1e-6, "int8 single vs two-pass err %.3g",
          max_abs_err(y8, y8b));

    // matmat (fused) vs matmat (two-pass) on fp32.
    std::vector<float> yf(static_cast<size_t>(ntok * 48), 0.0f);
    std::vector<float> yf2(static_cast<size_t>(ntok * 48), 0.0f);
    matmat_fp32(t, x.data(), ntok, yf.data());
    matmat_fp32_twopass(t, x.data(), ntok, yf2.data());
    CHECK(max_abs_err(yf, yf2) < 1e-6, "matmat single vs two-pass err %.3g",
          max_abs_err(yf, yf2));
}

static void test_nine_level_exact() {
    // Exactly-tied tensor (a2 = a1/3 in fp32): the 9-level path must
    // match both the two-pass kernel and the dequantized reference.
    Tensor t = make_tensor(64, 384, true, 1.0f / 3.0f);
    const std::vector<float> x = rand_x(384);
    std::vector<float> y(64, 0.0f), y2(64, 0.0f), ref(64, 0.0f);
    matvec_fp32(t, x.data(), y.data());
    matvec_fp32_twopass(t, x.data(), y2.data());
    ref_matvec(t, x.data(), ref.data());
    CHECK(max_abs_err(y, y2) < 1e-6, "9-level vs two-pass err %.3g",
          max_abs_err(y, y2));
    CHECK(max_abs_err(y, ref) < 1e-6, "9-level vs fp32 ref err %.3g",
          max_abs_err(y, ref));

    // The 9-combo test with an exactly-tied tensor: y must equal the
    // single-accumulator formula (a1/3) * sum(x*L) + beta*sum(x).
    for (int t1 = -1; t1 <= 1; ++t1) {
        for (int t2 = -1; t2 <= 1; ++t2) {
            Tensor u;
            u.name = "nine9";
            u.is_t2 = true;
            u.rows = 1;
            u.cols = 128;
            u.groups = 1;
            u.cols_padded = 128;
            u.code1.assign(128, static_cast<int8_t>(t1));
            u.code2.assign(128, static_cast<int8_t>(t2));
            u.alpha1 = {0.02f};
            u.alpha2 = {0.02f / 3.0f};
            u.row_bias = {0.01f};
            std::vector<float> xx(128, 1.0f);
            float yy = 0.0f;
            matvec_fp32(u, xx.data(), &yy);
            const int L = 3 * t1 + t2;
            const double expect = 128.0 * ((0.02 / 3.0) * L + 0.01);
            CHECK(std::fabs(static_cast<double>(yy) - expect) < 1e-5,
                  "9-level combo t1=%d t2=%d L=%d got %.6f want %.6f", t1,
                  t2, L, (double)yy, expect);
        }
    }
}

static void test_mixed_tie_dispatch() {
    // 4 groups: groups 0 and 2 tied (ratio 1/3), groups 1 and 3 free
    // (ratio 0.40). The kernel dispatches per group and must still
    // match the reference.
    Tensor t = make_tensor(16, 512, true, 0.40f);
    for (int64_t o = 0; o < 16; ++o) {
        for (int64_t g : {0, 2}) {
            const size_t idx = static_cast<size_t>(o * t.groups + g);
            t.alpha2[idx] = t.alpha1[idx] / 3.0f;
        }
    }
    CHECK(group_is_tied(t.alpha1[0], t.alpha2[0]),
          "tied group 0 not detected");
    CHECK(!group_is_tied(t.alpha1[1], t.alpha2[1]),
          "free group 1 wrongly detected as tied");
    CHECK(group_is_tied(t.alpha1[2], t.alpha2[2]),
          "tied group 2 not detected");
    CHECK(!group_is_tied(t.alpha1[3], t.alpha2[3]),
          "free group 3 wrongly detected as tied");
    const std::vector<float> x = rand_x(512);
    std::vector<float> y(16, 0.0f), ref(16, 0.0f), y2(16, 0.0f);
    matvec_fp32(t, x.data(), y.data());
    ref_matvec(t, x.data(), ref.data());
    matvec_fp32_twopass(t, x.data(), y2.data());
    CHECK(max_abs_err(y, ref) < 1e-6, "mixed dispatch vs ref err %.3g",
          max_abs_err(y, ref));
    CHECK(max_abs_err(y, y2) < 1e-6, "mixed dispatch vs two-pass err %.3g",
          max_abs_err(y, y2));
}

static void test_tie_boundary() {
    // group_is_tied: exact 1/3 -> true; 0.33 -> false (0.0033 away);
    // 0.33467 -> true (0.00133 away); 0.335 -> false (0.00167 away).
    CHECK(group_is_tied(0.03f, 0.01f), "exact 1/3 not tied");
    CHECK(!group_is_tied(0.03f, 0.0099f), "ratio 0.33 wrongly tied");
    CHECK(group_is_tied(0.03f, 0.01004f), "ratio 0.33467 not tied");
    CHECK(!group_is_tied(0.03f, 0.01005f), "ratio 0.335 wrongly tied");
    CHECK(!group_is_tied(0.0f, 0.0f), "a1==0 must not be tied");
    CHECK(!group_is_tied(0.03f, 0.0f), "a2==0 must not be tied");
}

static void test_rows_matmat() {
    // Rows-outer matmat must match the token-outer versions exactly
    // (same math, different loop order), fp32 and int8, fused and
    // two-pass.
    Tensor t = make_tensor(48, 300, true, 0.40f);
    const int64_t ntok = 4;
    std::vector<float> x(static_cast<size_t>(ntok * 300));
    for (auto& v : x) v = urand(-2.0f, 2.0f);
    std::vector<float> yr(static_cast<size_t>(ntok * 48), 0.0f);
    std::vector<float> yt(static_cast<size_t>(ntok * 48), 0.0f);
    matmat_fp32_rows(t, x.data(), ntok, yr.data());
    matmat_fp32(t, x.data(), ntok, yt.data());
    CHECK(max_abs_err(yr, yt) < 1e-6, "fp32 rows vs token-outer err %.3g",
          max_abs_err(yr, yt));
    matmat_fp32_twopass_rows(t, x.data(), ntok, yr.data());
    matmat_fp32_twopass(t, x.data(), ntok, yt.data());
    CHECK(max_abs_err(yr, yt) < 1e-6,
          "fp32 two-pass rows vs token-outer err %.3g", max_abs_err(yr, yt));

    std::vector<int8_t> q(static_cast<size_t>(ntok * 300));
    std::vector<float> scales(static_cast<size_t>(ntok));
    for (int64_t tok = 0; tok < ntok; ++tok) {
        scales[static_cast<size_t>(tok)] = quant_act_int8_per_token(
            x.data() + tok * 300, 300, q.data() + tok * 300);
    }
    matmat_int8_rows(t, q.data(), scales.data(), ntok, yr.data());
    matmat_int8(t, q.data(), scales.data(), ntok, yt.data());
    CHECK(max_abs_err(yr, yt) < 1e-6, "int8 rows vs token-outer err %.3g",
          max_abs_err(yr, yt));
    matmat_int8_twopass_rows(t, q.data(), scales.data(), ntok, yr.data());
    matmat_int8_twopass(t, q.data(), scales.data(), ntok, yt.data());
    CHECK(max_abs_err(yr, yt) < 1e-6,
          "int8 two-pass rows vs token-outer err %.3g", max_abs_err(yr, yt));
}

static void test_simd() {
    // Stage 5: the SIMD kernel must agree with the scalar kernel to
    // 1e-6 (same math, different summation order) and with the FP32
    // dequantized reference. Shapes include non-multiples of 128
    // (partial last group) and tiny shapes (scalar tail only).
    std::printf("  simd_available: %d\n", (int)simd_available());
#if defined(__x86_64__)
    // The dev/bench machine has AVX2; the vector path must actually
    // be the one under test here, not the scalar fallback.
    CHECK(detail::avx2_available(),
          "AVX2 expected on this x86_64 machine but not detected");
#endif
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
                std::vector<float> ys(static_cast<size_t>(rows), 0.0f);
                std::vector<float> ref(static_cast<size_t>(rows), 0.0f);
                matvec_fp32_simd(t, x.data(), y.data());
                matvec_fp32(t, x.data(), ys.data());
                ref_matvec(t, x.data(), ref.data());
                CHECK(max_abs_err(y, ys) < 1e-6,
                      "simd matvec vs scalar O=%lld I=%lld t2=%d "
                      "ratio=%.3f err=%.3g",
                      (long long)rows, (long long)cols, (int)is_t2, ratio,
                      max_abs_err(y, ys));
                double scale = 0.0;
                for (float v : ref)
                    scale = std::fmax(scale, std::fabs((double)v));
                CHECK(max_abs_err(y, ref) < 1e-4 * (1.0 + scale),
                      "simd matvec vs fp32 O=%lld I=%lld t2=%d ratio=%.3f "
                      "err=%.3g",
                      (long long)rows, (long long)cols, (int)is_t2, ratio,
                      max_abs_err(y, ref));
            }
        }
    }
    // Rows-outer SIMD (prefill) vs scalar rows-outer, and token-outer
    // SIMD vs scalar token-outer. Token counts include 3 (not a
    // multiple of the 8-token SIMD block) and 8.
    for (int64_t ntok : {1, 3, 4, 8}) {
        Tensor t = make_tensor(48, 300, true, 0.40f);
        std::vector<float> x(static_cast<size_t>(ntok * 300));
        for (auto& v : x) v = urand(-2.0f, 2.0f);
        std::vector<float> yr(static_cast<size_t>(ntok * 48), 0.0f);
        std::vector<float> ys(static_cast<size_t>(ntok * 48), 0.0f);
        matmat_fp32_rows_simd(t, x.data(), ntok, yr.data());
        matmat_fp32_rows(t, x.data(), ntok, ys.data());
        CHECK(max_abs_err(yr, ys) < 1e-6,
              "simd rows vs scalar rows ntok=%lld err=%.3g",
              (long long)ntok, max_abs_err(yr, ys));
        matmat_fp32_simd(t, x.data(), ntok, yr.data());
        matmat_fp32(t, x.data(), ntok, ys.data());
        CHECK(max_abs_err(yr, ys) < 1e-6,
              "simd token-outer vs scalar ntok=%lld err=%.3g",
              (long long)ntok, max_abs_err(yr, ys));
    }
}

static Tensor make_v6_tensor(int64_t rows, int64_t cols) {
    Tensor t;
    t.name = "test-v6";
    t.is_v6 = true;
    t.rows = rows;
    t.cols = cols;
    t.groups = (cols + 127) / 128;
    t.cols_padded = t.groups * 128;
    const size_t n = static_cast<size_t>(rows * t.cols_padded);
    t.code1.assign(n, 0);
    std::uniform_int_distribution<int> code(-31, 31);
    for (int64_t o = 0; o < rows; ++o) {
        for (int64_t i = 0; i < cols; ++i) {
            t.code1[static_cast<size_t>(o * t.cols_padded + i)] =
                static_cast<int8_t>(code(g_rng));
        }
    }
    t.alpha1.assign(static_cast<size_t>(rows * t.groups), 0.0f);
    for (auto& a : t.alpha1) a = urand(0.0005f, 0.005f);
    return t;
}

static void test_vocab6() {
    // Codec round-trip incl. extremes; -32 pattern rejected.
    {
        std::vector<int8_t> codes(384);
        std::uniform_int_distribution<int> d(-31, 31);
        for (auto& c : codes) c = static_cast<int8_t>(d(g_rng));
        codes[0] = -31;
        codes[1] = 31;
        codes[2] = 0;
        std::vector<uint8_t> packed(3 * kV6BytesPerGroup);
        pack_codes_v6(codes.data(), codes.size(), packed.data());
        std::vector<int8_t> back(codes.size());
        std::string err;
        CHECK(unpack_codes_v6(packed.data(), codes.size(), back.data(), err),
              "v6 unpack failed: %s", err.c_str());
        CHECK(back == codes, "v6 pack/unpack round-trip mismatch");
        // Force first code to the invalid -32 pattern (0b100000).
        std::vector<uint8_t> bad = packed;
        bad[0] = static_cast<uint8_t>((bad[0] & 0xC0) | 0x20);
        CHECK(!unpack_codes_v6(bad.data(), codes.size(), back.data(), err),
              "v6 unpack accepted -32 code");
    }
    // Kernel vs dequantized reference (fp32 + int8 + rows).
    for (auto [rows, cols] : {std::pair<int64_t, int64_t>{37, 100},
                              {64, 128}, {128, 384}, {257, 256}}) {
        Tensor t = make_v6_tensor(rows, cols);
        auto x = rand_x(cols);
        std::vector<float> y(static_cast<size_t>(rows));
        std::vector<float> ref(static_cast<size_t>(rows));
        matvec_fp32(t, x.data(), y.data());
        ref_matvec(t, x.data(), ref.data());
        const double err = max_abs_err(y, ref);
        CHECK(err < 1e-4, "v6 matvec %lldx%lld err %.3g",
              (long long)rows, (long long)cols, err);
        // int8 path vs fp32 path on quantized activations.
        std::vector<int8_t> q(static_cast<size_t>(cols));
        const float scale = quant_act_int8_per_token(x.data(), cols, q.data());
        std::vector<float> y8(static_cast<size_t>(rows));
        matmat_int8(t, q.data(), &scale, 1, y8.data());
        std::vector<float> xq(static_cast<size_t>(cols));
        for (int64_t i = 0; i < cols; ++i) {
            xq[static_cast<size_t>(i)] =
                scale * static_cast<float>(q[static_cast<size_t>(i)]);
        }
        std::vector<float> yq(static_cast<size_t>(rows));
        matvec_fp32(t, xq.data(), yq.data());
        const double err8 = max_abs_err(y8, yq);
        CHECK(err8 < 1e-4, "v6 int8 %lldx%lld err %.3g",
              (long long)rows, (long long)cols, err8);
        // Rows-outer vs token-outer.
        const int64_t ntok = 3;
        std::vector<float> xs(static_cast<size_t>(ntok * cols));
        for (auto& v : xs) v = urand(-2.0f, 2.0f);
        std::vector<float> yr(static_cast<size_t>(ntok * rows));
        std::vector<float> yt(static_cast<size_t>(ntok * rows));
        matmat_fp32_rows(t, xs.data(), ntok, yr.data());
        matmat_fp32(t, xs.data(), ntok, yt.data());
        const double errr = max_abs_err(yr, yt);
        CHECK(errr < 1e-5, "v6 rows %lldx%lld err %.3g",
              (long long)rows, (long long)cols, errr);
    }
}

static void test_lut() {
    // LUT kernel vs scalar int8 fused: group sums are exact integers
    // and accumulation order matches, so results must be bit-identical.
    struct Shape { int64_t rows, cols; bool t2; float ratio; };
    const Shape shapes[] = {
        {37, 100, true, 0.38f},   // partial group
        {64, 128, false, 0.0f},   // T1
        {128, 384, true, 1.0f / 3.0f},  // tied
        {48, 300, true, 0.40f},   // partial + free
        {256, 2048, true, 0.33f}, // decode-like width
    };
    for (const auto& sh : shapes) {
        Tensor t = make_tensor(sh.rows, sh.cols, sh.t2, sh.ratio);
        PackedTensor pt;
        CHECK(pack_for_lut(t, pt), "pack_for_lut failed");
        auto x = rand_x(sh.cols);
        std::vector<int8_t> q(static_cast<size_t>(sh.cols));
        const float scale =
            quant_act_int8_per_token(x.data(), sh.cols, q.data());
        std::vector<float> y_ref(static_cast<size_t>(sh.rows));
        std::vector<float> y_lut(static_cast<size_t>(sh.rows));
        matmat_int8(t, q.data(), &scale, 1, y_ref.data());
        for (int64_t tile : {128, 256, 512, 4096}) {
            matvec_int8_lut(pt, q.data(), scale, y_lut.data(), tile);
            const double err = max_abs_err(y_lut, y_ref);
            CHECK(err == 0.0,
                  "lut decode %lldx%lld tile %lld err %.3g (want exact)",
                  (long long)sh.rows, (long long)sh.cols,
                  (long long)tile, err);
        }
        // Prefill rows-outer, 8 tokens.
        const int64_t ntok = 8;
        std::vector<int8_t> qs(static_cast<size_t>(ntok * sh.cols));
        std::vector<float> scales(static_cast<size_t>(ntok));
        for (int64_t tok = 0; tok < ntok; ++tok) {
            auto xt = rand_x(sh.cols);
            scales[static_cast<size_t>(tok)] = quant_act_int8_per_token(
                xt.data(), sh.cols, qs.data() + tok * sh.cols);
        }
        std::vector<float> yr_ref(static_cast<size_t>(ntok * sh.rows));
        std::vector<float> yr_lut(static_cast<size_t>(ntok * sh.rows));
        matmat_int8_rows(t, qs.data(), scales.data(), ntok, yr_ref.data());
        matmat_int8_rows_lut(pt, qs.data(), scales.data(), ntok,
                             yr_lut.data());
        const double err = max_abs_err(yr_lut, yr_ref);
        CHECK(err == 0.0, "lut prefill %lldx%lld err %.3g (want exact)",
              (long long)sh.rows, (long long)sh.cols, err);
        // NEON add/subtract (scalar fallback off-ARM): exact too.
        std::vector<float> y_neon(static_cast<size_t>(sh.rows));
        matvec_int8_neon_addsub(t, q.data(), scale, y_neon.data());
        const double errn = max_abs_err(y_neon, y_ref);
        CHECK(errn == 0.0, "neon addsub %lldx%lld err %.3g (want exact)",
              (long long)sh.rows, (long long)sh.cols, errn);
    }
    // pack_for_lut rejects vocab6.
    Tensor v6 = make_v6_tensor(16, 128);
    PackedTensor pt;
    CHECK(!pack_for_lut(v6, pt), "pack_for_lut accepted vocab6");
    std::printf("  neon_addsub_available: %d\n",
                neon_addsub_available() ? 1 : 0);
}

int main() {
    test_pack_unpack();
    std::printf("  pack/unpack ok\n");
    test_trit_codec();
    std::printf("  trit codec ok\n");
    test_random_vs_fp32();
    std::printf("  random-vs-fp32 ok\n");
    test_singlepass_vs_twopass();
    std::printf("  single-vs-two-pass ok\n");
    test_nine_level_exact();
    std::printf("  nine-level exact ok\n");
    test_mixed_tie_dispatch();
    std::printf("  mixed tie dispatch ok\n");
    test_tie_boundary();
    std::printf("  tie boundary ok\n");
    test_rows_matmat();
    std::printf("  rows matmat ok\n");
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
    test_simd();
    std::printf("  simd ok\n");
    test_vocab6();
    std::printf("  vocab6 ok\n");
    test_lut();
    std::printf("  lut ok\n");
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
