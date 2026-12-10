// GGUF fixture checker: loads an SDT GGUF file and compares the kernel
// against expected outputs computed independently (by the Python test
// script, from the stored fp16 values).
//
// Usage: sdt_check --gguf model.gguf --vectors fixture.txt
//
// fixture.txt format (whitespace separated):
//   TENSOR <name> <ntok>
//   <ntok * I floats: x, token-major>
//   <ntok * O floats: expected y, fp32 path>
//   <ntok * O floats: expected y, int8 path>
// ... repeated per tensor.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "sdt_gguf.h"
#include "sdt_kernel.h"

using namespace sdt;

static double max_abs_err(const std::vector<float>& a,
                          const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::fmax(m, std::fabs(static_cast<double>(a[i]) -
                                  static_cast<double>(b[i])));
    }
    return m;
}

int main(int argc, char** argv) {
    std::string gguf_path, vectors_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--gguf") == 0) gguf_path = argv[i + 1];
        if (std::strcmp(argv[i], "--vectors") == 0) vectors_path = argv[i + 1];
    }
    if (gguf_path.empty() || vectors_path.empty()) {
        std::fprintf(stderr, "usage: sdt_check --gguf F --vectors V\n");
        return 2;
    }
    Model model;
    std::string error;
    if (!load_gguf(gguf_path, model, error)) {
        std::fprintf(stderr, "load failed: %s\n", error.c_str());
        return 1;
    }
    std::printf("loaded %s: %zu tensors, t2_ratio=%.3f body_bpw=%.3f\n",
                model.model_name.c_str(), model.tensors.size(),
                (double)model.t2_ratio, (double)model.body_bpw);

    std::ifstream in(vectors_path);
    if (!in) {
        std::fprintf(stderr, "cannot open vectors file\n");
        return 2;
    }
    int failures = 0;
    std::string tag, name;
    while (in >> tag) {
        if (tag != "TENSOR") {
            std::fprintf(stderr, "bad vectors file: want TENSOR, got %s\n",
                         tag.c_str());
            return 2;
        }
        int64_t ntok = 0;
        in >> name >> ntok;
        const Tensor* t = model.find(name);
        if (!t) {
            std::fprintf(stderr, "tensor %s not in model\n", name.c_str());
            return 1;
        }
        const size_t nx = static_cast<size_t>(ntok * t->cols);
        const size_t ny = static_cast<size_t>(ntok * t->rows);
        std::vector<float> x(nx), exp32(ny), exp8(ny);
        for (auto& v : x) in >> v;
        for (auto& v : exp32) in >> v;
        for (auto& v : exp8) in >> v;
        if (in.fail()) {
            std::fprintf(stderr, "truncated vectors for %s\n", name.c_str());
            return 2;
        }
        std::vector<float> y32(ny, 0.0f);
        matmat_fp32(*t, x.data(), ntok, y32.data());
        const double e32 = max_abs_err(y32, exp32);
        std::vector<int8_t> q(nx);
        std::vector<float> scales(static_cast<size_t>(ntok));
        for (int64_t tok = 0; tok < ntok; ++tok) {
            scales[static_cast<size_t>(tok)] = quant_act_int8_per_token(
                x.data() + tok * t->cols, t->cols, q.data() + tok * t->cols);
        }
        std::vector<float> y8(ny, 0.0f);
        matmat_int8(*t, q.data(), scales.data(), ntok, y8.data());
        const double e8 = max_abs_err(y8, exp8);
        // 1e-3, not 5e-4: a tied group runs the 9-level path, which uses
        // scale a1/3 instead of the stored a2; the two differ by the
        // fp16 tie error (bounded by kTieTol = 0.0015 on the ratio).
        // Exactness of the 9-level math itself is covered by the C++
        // unit tests at 1e-6 with an exactly-tied in-memory tensor.
        const bool ok = e32 < 1e-3 && e8 < 1e-3;
        std::printf("%s: fp32 max_err=%.3g int8 max_err=%.3g %s\n",
                    name.c_str(), e32, e8, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }
    std::printf("%s\n", failures == 0 ? "ALL FIXTURES PASS" : "FIXTURES FAILED");
    return failures == 0 ? 0 : 1;
}
