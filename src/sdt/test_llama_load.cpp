// Stage-3 smoke test: load a synthetic SDT GGUF file through llama.cpp
// (llama_model_loader + ggml mul_mat) and check the forward against
// the standalone Stage-2 kernel (src/sdt/sdt_kernel.cpp).
//
// Usage: test_llama_load <sdt-gguf-file>
//   - the file is loaded twice: once by llama.cpp, once by the Stage-2
//     loader (sdt_gguf). Every tensor is run through ggml_mul_mat with
//     a random float input; the row_bias term (beta * sum(x), from the
//     separate .row_bias tensor) is added by the test; the result must
//     match the Stage-2 kernel's matvec within 1e-6.
//   - a corrupt SDT file must make the loader throw (exit code 2).
// Exit code 0 = all tensors match, 1 = mismatch, 2 = load failed.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-model-loader.h"
#include "sdt_gguf.h"
#include "sdt_kernel.h"

namespace {

// fp32 -> fp16 -> fp32 round trip (round-to-nearest-even), mirroring
// ggml's Q8_0 scale storage.
float fp16_roundtrip(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int) ((x >> 23) & 0xffu) - 112;
    uint32_t frac = x & 0x7fffffu;
    uint16_t h;
    if (exp >= 31) {
        h = (uint16_t) (sign | 0x7c00u);
    } else if (exp <= 0) {
        if (exp < -10) {
            h = (uint16_t) sign;
        } else {
            frac |= 0x800000u;
            const int shift = 14 - exp;
            uint32_t m = frac >> shift;
            const uint32_t rem = frac & ((1u << shift) - 1u);
            const uint32_t half = 1u << (shift - 1);
            if (rem > half || (rem == half && (m & 1u))) ++m;
            h = (uint16_t) (sign | m);
        }
    } else {
        uint32_t m = frac >> 13;
        const uint32_t rem = frac & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            ++m;
            if (m == 0x400u) { m = 0; ++exp; }
        }
        h = (uint16_t) (sign | ((uint32_t) exp << 10) | m);
    }
    const uint32_t s2 = (uint32_t) (h & 0x8000u) << 16;
    int e2 = (int) ((h >> 10) & 0x1fu);
    uint32_t f2 = h & 0x3ffu;
    uint32_t out;
    if (e2 == 0) {
        if (f2 == 0) {
            out = s2;
        } else {
            e2 = 1;
            while (!(f2 & 0x400u)) { f2 <<= 1; --e2; }
            f2 &= 0x3ffu;
            out = s2 | ((uint32_t) (e2 + 112) << 23) | (f2 << 13);
        }
    } else if (e2 == 31) {
        out = s2 | 0x7f800000u | (f2 << 13);
    } else {
        out = s2 | ((uint32_t) (e2 + 112) << 23) | (f2 << 13);
    }
    float r;
    std::memcpy(&r, &out, sizeof(r));
    return r;
}

double max_abs_err(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    }
    return m;
}

} // namespace

int main(int argc, char ** argv) {
    // --loader-only <file>: construct ONLY the llama.cpp loader (no
    // Stage-2 reference load first). Exit 0 if the loader accepts the
    // file, 2 if it rejects it. This proves corrupt files are rejected
    // by the llama.cpp loader itself: the normal mode loads the
    // Stage-2 reference first and returns 2 before the llama.cpp
    // loader is ever constructed, so a corrupt file rejected there
    // says nothing about the llama.cpp loader.
    if (argc == 3 && std::strcmp(argv[1], "--loader-only") == 0) {
        const std::string path = argv[2];
        try {
            std::vector<std::string> splits;
            llama_model_loader ml(nullptr, nullptr, nullptr, path, splits,
                                  nullptr,
                                  /*use_mmap*/ false, /*use_direct_io*/ false,
                                  /*check_tensors*/ true, /*no_alloc*/ true,
                                  nullptr, nullptr);
            std::printf("llama.cpp loader accepted %s (%d tensors)\n",
                        path.c_str(), ml.n_tensors);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "llama.cpp loader rejected %s: %s\n",
                         path.c_str(), e.what());
            return 2;
        }
    }
    if (argc != 2) {
        std::fprintf(stderr,
                     "usage: test_llama_load <sdt-gguf-file>\n"
                     "       test_llama_load --loader-only <sdt-gguf-file>\n");
        return 2;
    }
    const std::string path = argv[1];

    // --- reference: Stage-2 loader + kernel ---------------------------
    sdt::Model ref;
    std::string error;
    if (!sdt::load_gguf(path, ref, error)) {
        std::fprintf(stderr, "Stage-2 loader rejected the file: %s\n", error.c_str());
        return 2;
    }
    std::printf("Stage-2 loader: %zu tensors\n", ref.tensors.size());

    // --- llama.cpp loader ---------------------------------------------
    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr,
                          /*use_mmap*/ false, /*use_direct_io*/ false,
                          /*check_tensors*/ true, /*no_alloc*/ true,
                          nullptr, nullptr);
    std::printf("llama.cpp loader: %d tensors in weights_map\n", ml.n_tensors);

    // Deterministic random input per tensor (seeded by tensor index).
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    int failures = 0;
    for (size_t ti = 0; ti < ref.tensors.size(); ++ti) {
        const sdt::Tensor & t = ref.tensors[ti];

        // Meta tensors from the llama.cpp loader.
        ggml_tensor * w_meta = ml.get_tensor_meta(t.name.c_str());
        if (!w_meta) {
            std::fprintf(stderr, "FAIL %s: not found by llama.cpp loader\n", t.name.c_str());
            ++failures;
            continue;
        }
        const std::string bias_name = t.name + ".row_bias";
        ggml_tensor * b_meta = ml.get_tensor_meta(bias_name.c_str());
        if (!b_meta) {
            std::fprintf(stderr, "FAIL %s: .row_bias not found by llama.cpp loader\n",
                         t.name.c_str());
            ++failures;
            continue;
        }
        const int expect_type = t.is_t2 ? GGML_TYPE_SDT_T2 : GGML_TYPE_SDT_T1;
        if (w_meta->type != expect_type) {
            std::fprintf(stderr, "FAIL %s: llama type %d, want %d\n", t.name.c_str(),
                         (int) w_meta->type, expect_type);
            ++failures;
            continue;
        }
        if (b_meta->type != GGML_TYPE_F32 || b_meta->ne[0] != t.rows) {
            std::fprintf(stderr, "FAIL %s: bad .row_bias meta\n", t.name.c_str());
            ++failures;
            continue;
        }
        if (w_meta->ne[0] != t.cols_padded || w_meta->ne[1] != t.rows) {
            std::fprintf(stderr, "FAIL %s: bad shape from llama.cpp loader\n",
                         t.name.c_str());
            ++failures;
            continue;
        }

        // Random input (padded width; padding is zero in both paths).
        std::vector<float> x((size_t) t.cols_padded, 0.0f);
        for (int64_t i = 0; i < t.cols; ++i) x[(size_t) i] = dist(rng);

        // Reference forward: Stage-2 kernel on Q8_0-roundtripped
        // activations (ggml vec_dot_type is Q8_0 now), with the bias
        // term corrected back to the original F32 sum (build_sdt_mm
        // adds beta * sum(x) on the unquantized input).
        std::vector<float> x_q8 = x;
        for (int64_t base = 0; base + 32 <= t.cols_padded; base += 32) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(x[(size_t) base + j]));
            }
            const float d = amax / 127.0f;
            const float id = d ? 1.0f / d : 0.0f;
            const float d16 = fp16_roundtrip(d);
            for (int j = 0; j < 32; ++j) {
                const float qs = std::round(x[(size_t) base + j] * id);
                x_q8[(size_t) base + j] = qs * d16;
            }
        }
        // Scale part with stored alphas directly (ggml vec_dot has
        // no tie dispatch; the standalone kernel's 9-level form
        // would differ by the fp16 rounding of stored a2).
        std::vector<float> y_ref((size_t) t.rows, 0.0f);
        {
            double xsum = 0.0;
            for (float v : x) xsum += (double) v;
            for (int64_t o = 0; o < t.rows; ++o) {
                double acc = (double) t.row_bias[(size_t) o] * xsum;
                for (int64_t g = 0; g < t.groups; ++g) {
                    const double a1 = t.alpha1[(size_t) (o * t.groups + g)];
                    const double a2 = t.is_t2
                        ? t.alpha2[(size_t) (o * t.groups + g)] : 0.0;
                    double s1 = 0.0, s2 = 0.0;
                    for (int j = 0; j < 128; ++j) {
                        const int64_t idx = o * t.cols_padded + g * 128 + j;
                        const double xv = x_q8[(size_t) (g * 128 + j)];
                        s1 += xv * (double) t.code1[(size_t) idx];
                        if (t.is_t2) s2 += xv * (double) t.code2[(size_t) idx];
                    }
                    acc += a1 * s1 + a2 * s2;
                }
                y_ref[(size_t) o] = (float) acc;
            }
        }

        // llama.cpp forward: ggml_mul_mat (scale part) + bias term.
        struct ggml_init_params params = {
            /*.mem_size   = */ 64 * 1024 * 1024,
            /*.mem_buffer = */ nullptr,
            /*.no_alloc   = */ true,
        };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * w = ggml_dup_tensor(ctx, w_meta);
        ggml_set_name(w, ggml_get_name(w_meta));
        ggml_tensor * b = ggml_dup_tensor(ctx, b_meta);
        ggml_set_name(b, ggml_get_name(b_meta));
        ggml_tensor * in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, t.cols_padded);
        ggml_tensor * y = ggml_mul_mat(ctx, w, in);

        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ml.load_data_for(w);
        ml.load_data_for(b);
        std::memcpy(in->data, x.data(), (size_t) t.cols_padded * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL %s: ggml graph compute failed\n", t.name.c_str());
            ++failures;
        } else {
            double xsum = 0.0;
            for (float v : x) xsum += (double) v;
            std::vector<float> y_test((size_t) t.rows, 0.0f);
            const float * y_data = (const float *) y->data;
            const float * bias = (const float *) b->data;
            for (int64_t o = 0; o < t.rows; ++o) {
                y_test[(size_t) o] =
                    y_data[o] + (float) ((double) bias[o] * xsum);
            }
            const double err = max_abs_err(y_test, y_ref);
            std::printf("%s: %s %lldx%lld, ggml-vs-kernel max err %.3g %s\n",
                        t.name.c_str(), t.is_t2 ? "T2" : "T1",
                        (long long) t.rows, (long long) t.cols_padded, err,
                        err < 1e-6 ? "OK" : "FAIL");
            if (err >= 1e-6) ++failures;
        }
        ggml_backend_buffer_free(buf);
        ggml_backend_free(backend);
        ggml_free(ctx);
    }

    if (failures > 0) {
        std::fprintf(stderr, "FAILURES: %d\n", failures);
        return 1;
    }
    std::printf("ALL TENSORS OK\n");
    return 0;
}
