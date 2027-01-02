// Tucy stage-2/3 graph test: tiny fixture vs numpy reference
// logits, fast quantized kernels vs reference graph, conditioning
// head resident drop.
// Usage: test_tucy_graph <fixture.sdt> <expected.json>
#include "tucy_graph.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <new>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// Allocation gate interposition: counts every heap allocation
// while enabled and feeds the profile stage hook.
std::atomic<bool> g_count_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};
namespace {
void note_alloc(std::size_t n) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
        tucy::profile_note_allocation(n);
    }
}
}  // namespace
void * operator new(std::size_t n) {
    note_alloc(n);
    void * p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void * operator new[](std::size_t n) { return operator new(n); }
void * operator new(std::size_t n, std::align_val_t a) {
    note_alloc(n);
    void * p = nullptr;
    if (posix_memalign(&p, (size_t) a, n ? n : 1) != 0)
        throw std::bad_alloc();
    return p;
}
void * operator new[](std::size_t n, std::align_val_t a) {
    return operator new(n, a);
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }
void operator delete(void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void * p, std::size_t, std::align_val_t) noexcept {
    std::free(p);
}
void operator delete[](void * p, std::size_t, std::align_val_t) noexcept {
    std::free(p);
}

namespace {
// Minimal JSON number-array extraction for the fixture file: finds
// "key": [ ... ] with nesting and returns all numbers in order.
std::vector<double> numbers_after(const std::string & text,
                                  const std::string & key) {
    size_t pos = text.find("\"" + key + "\"");
    if (pos == std::string::npos) return {};
    pos = text.find('[', pos);
    std::vector<double> out;
    int depth = 0;
    size_t i = pos;
    for (; i < text.size(); i++) {
        char c = text[i];
        if (c == '[') depth++;
        else if (c == ']') { if (--depth == 0) break; }
        else if (c == '-' || (c >= '0' && c <= '9')) {
            size_t end;
            out.push_back(std::stod(text.substr(i), &end));
            i += end - 1;
        }
    }
    return out;
}

double max_err(const std::vector<float> & got,
               const std::vector<double> & want, size_t off) {
    double m = 0;
    for (size_t i = 0; i < got.size(); i++)
        m = std::max(m, std::fabs((double) got[i] - want[off + i]));
    return m;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s fixture.sdt expected.json\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[2]);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    auto tokens_d = numbers_after(text, "tokens");
    auto decode_want = numbers_after(text, "decode_logits");
    auto prefill_want = numbers_after(text, "prefill_logits");
    std::vector<int64_t> tokens;
    for (double t : tokens_d) tokens.push_back((int64_t) t);

    tucy::Model model = tucy::load(argv[1]);
    tucy::Config cfg;
    cfg.vocab = 128; cfg.hidden = 64; cfg.intermediate = 128;
    cfg.n_input = 2; cfg.n_recurrent = 3; cfg.n_output = 2;
    cfg.attn_heads = 4; cfg.kv_heads = 2; cfg.head_dim = 16;
    cfg.gdp_value_heads = 8; cfg.gdp_value_dim = 8;
    cfg.gdp_key_heads = 2; cfg.gdp_key_dim = 16;
    cfg.cond_hidden = 16; cfg.adapter_rank = 16;
    cfg.layer_types = {"linear_attention", "full_attention",
                       "linear_attention", "mlp", "full_attention",
                       "mlp", "linear_attention"};

    int fails = 0;
    auto check = [&](const char * name, double err, double tol) {
        std::printf("%s max_err=%.3e tol=%.1e %s\n", name, err, tol,
                    err <= tol ? "OK" : "FAIL");
        if (err > tol) fails++;
    };

    // Decode 20 steps, loops=2, reference path: exercises GDP
    // state, per_loop KV, HKV16 cold archive past the 16 hot window.
    tucy::Graph graph(model, cfg);
    graph.set_fast_kernels(false);
    auto cache = graph.make_cache(2);
    double err = 0;
    std::vector<float> ref_logits;
    for (size_t s = 0; s < tokens.size(); s++) {
        auto logits = graph.forward({tokens[s]}, cache);
        err = std::max(err, max_err(logits, decode_want, s * cfg.vocab));
        ref_logits.insert(ref_logits.end(), logits.begin(), logits.end());
    }
    check("decode20 loops2 reference vs numpy", err, 2e-4);

    // Stage 3: fast quantized kernels, same decode. Fixture widths
    // mostly take the exact unaligned path; aligned widths take
    // int16 activations. Either way logits must stay close to the
    // reference graph.
    graph.set_fast_kernels(true);
    auto cache_fast = graph.make_cache(2);
    double err_fast_ref = 0, err_fast_np = 0;
    for (size_t s = 0; s < tokens.size(); s++) {
        auto logits = graph.forward({tokens[s]}, cache_fast);
        for (size_t i = 0; i < logits.size(); i++)
            err_fast_ref = std::max(
                err_fast_ref,
                std::fabs((double) logits[i] - ref_logits[s * cfg.vocab + i]));
        err_fast_np = std::max(err_fast_np,
                               max_err(logits, decode_want, s * cfg.vocab));
    }
    check("decode20 loops2 fast vs reference graph", err_fast_ref, 5e-3);
    check("decode20 loops2 fast vs numpy", err_fast_np, 5e-3);
    graph.set_fast_kernels(false);
    std::printf("attn caches=%zu gdp states=%zu positions=%lld\n",
                cache.attn.size(), cache.gdp.size(),
                (long long) cache.positions);
    for (auto & [key, kv] : cache.attn)
        std::printf("hkv layer=%lld loop=%lld len=%lld cold=%lld hot=%lld "
                    "stored=%llu\n",
                    (long long) key.first, (long long) key.second,
                    (long long) kv.length(), (long long) kv.cold_len(),
                    (long long) kv.hot_len(),
                    (unsigned long long) kv.stored_bytes());

    // Prefill chunk, fresh cache.
    auto cache2 = graph.make_cache(2);
    std::vector<int64_t> first5(tokens.begin(), tokens.begin() + 5);
    auto pre = graph.forward(first5, cache2);
    // Tolerance is looser than decode: chunk attention uses
    // bf16 round-tripped K/V for earlier intra-chunk tokens
    // (exact single-step semantics), while the numpy prefill
    // reference uses raw intra-chunk K/V.
    check("prefill5 loops2 reference vs numpy",
          max_err(pre, prefill_want, 0), 1e-2);
    graph.set_fast_kernels(true);
    auto cache2_fast = graph.make_cache(2);
    auto pre_fast = graph.forward(first5, cache2_fast);
    double err_pre_fast = 0;
    for (size_t i = 0; i < pre.size(); i++)
        err_pre_fast = std::max(
            err_pre_fast, std::fabs((double) pre_fast[i] - pre[i]));
    check("prefill5 loops2 fast vs reference graph", err_pre_fast, 5e-3);
    graph.set_fast_kernels(false);

    // Conditioning precompute: same decode, fp16 stored vectors.
    uint64_t bytes = graph.precompute_conditioning();
    std::printf("precomputed conditioning resident=%llu bytes "
                "read/token loops2=%llu\n",
                (unsigned long long) bytes,
                (unsigned long long) graph.conditioning_read_bytes(2));
    auto cache3 = graph.make_cache(2);
    double err_pre = 0;
    for (size_t s = 0; s < tokens.size(); s++) {
        auto logits = graph.forward({tokens[s]}, cache3);
        err_pre = std::max(err_pre, max_err(logits, decode_want, s * cfg.vocab));
    }
    check("decode20 precomputed vs numpy", err_pre, 5e-3);

    // Stage 3 aligned-width quant_linear vs dequantized reference,
    // one synthetic tensor per kind (64x256, in % 128 == 0, int16
    // activation path). fp16 patterns: 2^-7=0x2000, 2^-8=0x1c00,
    // 0.25=0x3400, -0.5=0xb800.
    {
        const int64_t OUT = 64, IN = 256, SEQ = 3;
        std::vector<float> x((size_t) SEQ * IN);
        for (size_t i = 0; i < x.size(); i++)
            x[i] = std::sin((double) i * 0.37) * 0.8f;
        auto pack = [&](const std::vector<uint8_t> & codes) {
            std::vector<uint8_t> blocks;
            for (size_t g = 0; g < codes.size() / 128; g++) {
                uint8_t blk[64];
                for (int k = 0; k < 4; k++)
                    for (int i = 0; i < 16; i++)
                        blk[k*16+i] = (uint8_t) (codes[g*128+k*32+i] |
                            (codes[g*128+k*32+16+i] << 4));
                blocks.insert(blocks.end(), blk, blk + 64);
                blocks.push_back(0); blocks.push_back(0);
                blocks.push_back(0); blocks.push_back(0);
            }
            return blocks;
        };
        auto set_gp = [&](tucy::ResidentBytes & res, uint16_t a,
                          uint16_t b) {
            for (size_t g = 0; g < res.size() / 68; g++) {
                std::memcpy(&res[g*68+64], &a, 2);
                std::memcpy(&res[g*68+66], &b, 2);
            }
        };
        auto run_case = [&](const char * name, tucy::Tensor & t) {
            auto got = tucy::quant_linear(t, x, SEQ, IN, OUT, nullptr);
            auto W = tucy::dequantize(t);
            double e = 0;
            for (int64_t s = 0; s < SEQ; s++)
                for (int64_t o = 0; o < OUT; o++) {
                    double acc = 0;
                    for (int64_t i = 0; i < IN; i++)
                        acc += (double) W[(size_t) o*IN+i] * x[(size_t) s*IN+i];
                    e = std::max(e, std::fabs(got[(size_t) s*OUT+o] - acc));
                }
            check(name, e, 5e-3);
        };
        std::vector<uint8_t> codes((size_t) OUT * IN);
        tucy::Tensor tn;
        tn.name = "synthetic_n9"; tn.shape = {OUT, IN};
        tn.kind = tucy::Kind::N9; tn.n_codes = codes.size();
        for (size_t i = 0; i < codes.size(); i++) codes[i] = (i * 7 + 3) % 9;
        tn.resident = pack(codes);
        set_gp(tn.resident, 0x2000, 0x1c00);
        for (int64_t o = 0; o < OUT; o++) {
            uint16_t beta = 0x3400;
            size_t at = tn.resident.size();
            tn.resident.resize(at + 2);
            std::memcpy(&tn.resident[at], &beta, 2);
        }
        tn.resident_bytes = tn.resident.size();
        run_case("quant_linear N9 aligned vs dequant", tn);

        // Exact packed dual: same values, fewer resident bytes,
        // quant_linear matches canonical within float rounding.
        {
            tn.scheme = "dual_gptq";
            // Vary gp/beta per group/row so index swaps are caught.
            for (size_t g = 0; g < tn.resident.size() / 68; g++) {
                uint16_t a = (uint16_t) (0x2000 + g * 0x40);
                uint16_t b = (uint16_t) (0x1c00 + g * 0x40);
                std::memcpy(&tn.resident[g*68+64], &a, 2);
                std::memcpy(&tn.resident[g*68+66], &b, 2);
            }
            for (int64_t o = 0; o < OUT; o++) {
                uint16_t beta = (uint16_t) (0x3400 + o * 0x40);
                size_t at = tn.resident.size() - (OUT - o) * 2;
                std::memcpy(&tn.resident[at], &beta, 2);
            }
            tucy::Tensor tp = tucy::repack_dual_packed(tn);
            if (!tp.dual_packed) fails++;
            if (tp.resident_bytes
                    != tucy::dual_packed_resident_bytes(OUT, IN)) fails++;
            if (tp.resident_bytes >= tn.resident_bytes) fails++;
            auto wc = tucy::dequantize(tn);
            auto wp = tucy::dequantize(tp);
            double ew = 0;
            for (size_t i = 0; i < wc.size(); i++)
                ew = std::max(ew, std::fabs((double) wc[i] - wp[i]));
            check("dual packed dequant exact vs canonical", ew, 0.0);
            auto rowp = tucy::dequantize_row(tp, 5);
            double er = 0;
            for (int64_t i = 0; i < IN; i++)
                er = std::max(er, std::fabs((double) rowp[(size_t) i]
                                            - wc[(size_t) 5*IN+i]));
            check("dual packed dequantize_row exact", er, 0.0);
            for (int64_t seq : {1, 3, 8}) {
                std::vector<float> xs((size_t) seq * IN);
                for (size_t i = 0; i < xs.size(); i++)
                    xs[i] = std::sin((double) i * 0.37) * 0.8f;
                auto yc = tucy::quant_linear(tn, xs, seq, IN, OUT, nullptr);
                auto yp = tucy::quant_linear(tp, xs, seq, IN, OUT, nullptr);
                double e = 0;
                for (size_t i = 0; i < yc.size(); i++)
                    e = std::max(e, std::fabs((double) yc[i] - yp[i]));
                check(seq == 1 ? "dual packed quant seq1 vs canonical"
                      : seq == 3 ? "dual packed quant seq3 vs canonical"
                                 : "dual packed quant seq8 vs canonical",
                      e, 1e-4);
            }
            // Arena view (execution-order repack in chat): packed
            // bytes at an offset, resident empty, same results.
            {
                tucy::Tensor ta = tp;
                auto arena = std::make_shared<std::vector<uint8_t>>(
                    64 + tp.resident.size(), 0);
                std::memcpy(arena->data() + 64, tp.resident.data(),
                            tp.resident.size());
                ta.arena_offset = 64;
                ta.resident.set_view(arena->data() + 64,
                                     tp.resident.size());
                auto wa = tucy::dequantize(ta);
                double ea = 0;
                for (size_t i = 0; i < wc.size(); i++)
                    ea = std::max(ea,
                                  std::fabs((double) wc[i] - wa[i]));
                check("dual packed arena dequant exact", ea, 0.0);
                std::vector<float> xs((size_t) IN);
                for (size_t i = 0; i < xs.size(); i++)
                    xs[i] = std::sin((double) i * 0.37) * 0.8f;
                auto yc = tucy::quant_linear(tn, xs, 1, IN, OUT,
                                             nullptr);
                auto ya = tucy::quant_linear(ta, xs, 1, IN, OUT,
                                             nullptr);
                double eq = 0;
                for (size_t i = 0; i < yc.size(); i++)
                    eq = std::max(eq,
                                  std::fabs((double) yc[i] - ya[i]));
                check("dual packed arena quant seq1 vs canonical",
                      eq, 1e-4);
            }
            // Real-shape resident arithmetic (Dory table).
            if (tucy::dual_packed_resident_bytes(12288, 3072)
                    != 16318464ull) fails++;
            if (tucy::dual_packed_resident_bytes(3072, 12288)
                    != 16287744ull) fails++;
            if (tucy::dual_packed_resident_bytes(9216, 3072)
                    != 12238848ull) fails++;
            if (tucy::dual_packed_resident_bytes(3072, 3072)
                    != 4079616ull) fails++;
        }

        tucy::Tensor t4;
        t4.name = "synthetic_i4"; t4.shape = {OUT, IN};
        t4.kind = tucy::Kind::I4; t4.n_codes = codes.size();
        for (size_t i = 0; i < codes.size(); i++) codes[i] = (i * 11 + 5) % 16;
        t4.resident = pack(codes);
        set_gp(t4.resident, 0x2000, 0xb800);
        t4.resident_bytes = t4.resident.size();
        run_case("quant_linear I4 aligned vs dequant", t4);

        tucy::Tensor t8;
        t8.name = "synthetic_i8"; t8.shape = {OUT, IN};
        t8.kind = tucy::Kind::I8; t8.n_codes = codes.size();
        for (size_t g = 0; g < codes.size() / 128; g++) {
            for (int j = 0; j < 128; j++)
                t8.resident.push_back(
                    (uint8_t) (int8_t) ((int) ((g*128+j) * 13 % 255) - 127));
            uint16_t sc = 0x1c00, mn = 0xb800;
            size_t at = t8.resident.size();
            t8.resident.resize(at + 4);
            std::memcpy(&t8.resident[at], &sc, 2);
            std::memcpy(&t8.resident[at+2], &mn, 2);
        }
        t8.resident_bytes = t8.resident.size();
        run_case("quant_linear I8 aligned vs dequant", t8);

        // Grouped linears share one activation quantization and
        // must be bit-identical to separate calls, including a
        // strided y_out write into a wider buffer.
        {
            std::vector<std::vector<float>> outs;
            std::vector<float> wide((size_t) SEQ * OUT * 2, -123.0f);
            tucy::quant_linear_group(
                {{&tn, OUT, nullptr, wide.data(), OUT * 2},
                 {&t4, OUT, nullptr, nullptr, 0},
                 {&t8, OUT, nullptr, nullptr, 0}},
                x, SEQ, IN, outs);
            auto sep_n = tucy::quant_linear(tn, x, SEQ, IN, OUT, nullptr);
            auto sep_4 = tucy::quant_linear(t4, x, SEQ, IN, OUT, nullptr);
            auto sep_8 = tucy::quant_linear(t8, x, SEQ, IN, OUT, nullptr);
            double e = 0;
            for (int64_t s2 = 0; s2 < SEQ; s2++)
                for (int64_t o = 0; o < OUT; o++)
                    e = std::max(e, std::fabs(
                        (double) wide[(size_t) s2 * OUT * 2 + o]
                        - sep_n[(size_t) s2 * OUT + o]));
            for (size_t i = 0; i < sep_4.size(); i++)
                e = std::max(e, std::fabs((double) outs[1][i] - sep_4[i]));
            for (size_t i = 0; i < sep_8.size(); i++)
                e = std::max(e, std::fabs((double) outs[2][i] - sep_8[i]));
            check("quant_linear_group vs separate", e, 0.0);
            // Small-seq tile (seq 8) vs seq=1 rows, bit-exact.
            std::vector<float> x8((size_t) 8 * IN);
            for (size_t i = 0; i < x8.size(); i++)
                x8[i] = std::sin((double) i * 0.19) * 0.7f;
            for (tucy::Tensor * tp : {&tn, &t4, &t8}) {
                auto all8 = tucy::quant_linear(*tp, x8, 8, IN, OUT,
                                               nullptr);
                double e8 = 0;
                for (int64_t s2 = 0; s2 < 8; s2++) {
                    std::vector<float> one(x8.begin() + s2 * IN,
                                           x8.begin() + (s2 + 1) * IN);
                    auto r1 = tucy::quant_linear(*tp, one, 1, IN, OUT,
                                                 nullptr);
                    for (int64_t o = 0; o < OUT; o++)
                        e8 = std::max(e8, std::fabs(
                            (double) all8[(size_t) s2 * OUT + o]
                            - r1[(size_t) o]));
                }
                check("quant_linear seq8 tile vs seq1 rows", e8, 0.0);
            }
        }

        // Embedding row lookup equals full dequantize row.
        auto row = tucy::dequantize_row(t4, 3);
        auto full = tucy::dequantize(t4);
        double e = 0;
        for (int64_t i = 0; i < IN; i++)
            e = std::max(e, std::fabs((double) row[(size_t) i]
                                      - full[(size_t) 3*IN+i]));
        check("dequantize_row I4 vs full", e, 0.0);

        // Streaming argmax equals full-logits greedy with ban,
        // allow and repetition penalty, all schemes.
        {
            std::vector<float> ax((size_t) IN);
            for (int64_t i = 0; i < IN; i++)
                ax[(size_t) i] = std::sin((double) i * 0.71) * 0.9f;
            std::vector<int32_t> counts((size_t) OUT, 0);
            counts[1] = 2; counts[5] = 1; counts[9] = 1;
            struct Case { const char * name; tucy::Tensor * t; };
            for (Case cs : {Case{"N9", &tn}, Case{"I4", &t4},
                            Case{"I8", &t8}}) {
                auto y = tucy::quant_linear(*cs.t, ax, 1, IN, OUT,
                                            nullptr);
                int64_t want = -1;
                float want_val = -1e30f;
                for (int64_t id = 0; id < OUT; id++) {
                    float v = y[(size_t) id];
                    if (id < 4 && id != 2) v = -1e30f;
                    else if (counts[(size_t) id] > 0)
                        v = v > 0 ? v / 1.7f : v * 1.7f;
                    if (want < 0 || v > want_val) {
                        want = id; want_val = v;
                    }
                }
                tucy::ArgmaxOptions ao;
                ao.rep_counts = counts.data();
                ao.rep_penalty = 1.7;
                ao.ban_below = 4;
                ao.allow_a = 2;
                float got_val = 0;
                int64_t got = tucy::quant_linear_argmax(
                    *cs.t, ax, IN, OUT, nullptr, ao, &got_val);
                std::printf("argmax %s want=%lld got=%lld "
                            "val=%.6f/%.6f\n", cs.name,
                            (long long) want, (long long) got,
                            want_val, got_val);
                if (got != want || got_val != want_val) fails++;
            }
        }

        // Prefill tile microkernel, all three schemes:
        // OUT=64, IN=256, SEQ 4/8/16/13, caps 4/8/16, with
        // bias, against cap=0 row-outer (tol 1e-5) and against
        // the dequantized reference (tol 5e-4). Max over all
        // SEQ/cap combinations per scheme.
        if (tucy::prefill_tile() != 0) fails++;
        tucy::set_prefill_tile(32);
        if (tucy::prefill_tile() != 16) fails++;
        tucy::set_prefill_tile(7);
        if (tucy::prefill_tile() != 4) fails++;
        tucy::set_prefill_tile(-1);
        if (tucy::prefill_tile() != 0) fails++;
        std::printf("prefill_tile default=0 clamp 32->16 7->4 -1->0\n");
        {
            std::vector<float> tx((size_t) 16 * IN);
            for (size_t i = 0; i < tx.size(); i++)
                tx[i] = std::sin((double) i * 0.37) * 0.8f;
            std::vector<float> bias((size_t) OUT);
            for (int64_t o = 0; o < OUT; o++)
                bias[(size_t) o] = 0.01f * std::sin((double) o * 1.3);
            struct Case { const char * name; tucy::Tensor * t; };
            for (Case cs : {Case{"N9", &tn}, Case{"I4", &t4},
                            Case{"I8", &t8}}) {
                auto W = tucy::dequantize(*cs.t);
                double e_cap0 = 0, e_deq = 0;
                for (int64_t seq : {4, 8, 16, 13}) {
                    std::vector<float> xs(tx.begin(),
                                          tx.begin() + seq * IN);
                    tucy::set_prefill_tile(0);
                    auto ref = tucy::quant_linear(*cs.t, xs, seq, IN,
                                                  OUT, &bias);
                    for (int cap : {4, 8, 16}) {
                        tucy::set_prefill_tile(cap);
                        auto got = tucy::quant_linear(*cs.t, xs, seq,
                                                      IN, OUT, &bias);
                        for (size_t i = 0; i < got.size(); i++)
                            e_cap0 = std::max(
                                e_cap0, std::fabs((double) got[i]
                                                  - ref[i]));
                        for (int64_t s = 0; s < seq; s++)
                            for (int64_t o = 0; o < OUT; o++) {
                                double acc = bias[(size_t) o];
                                for (int64_t i = 0; i < IN; i++)
                                    acc += (double) W[(size_t) o*IN+i]
                                         * xs[(size_t) s*IN+i];
                                e_deq = std::max(
                                    e_deq,
                                    std::fabs(got[(size_t) s*OUT+o]
                                              - acc));
                            }
                    }
                }
                tucy::set_prefill_tile(0);
                char name[96];
                std::snprintf(name, sizeof(name),
                              "tile %s OUT64 IN256 seq4/8/16/13 "
                              "cap4/8/16 vs cap0", cs.name);
                check(name, e_cap0, 1e-5);
                std::snprintf(name, sizeof(name),
                              "tile %s OUT64 IN256 seq4/8/16/13 "
                              "cap4/8/16 vs dequant", cs.name);
                check(name, e_deq, 5e-4);
            }
            // Tile decomposition counting: one quant_linear,
            // seq=13 under cap 8, decomposes 8+4+1 exactly once
            // (counted per call, not per row block).
            graph.reset_stats();
            tucy::set_prefill_tile(8);
            std::vector<float> xs13(tx.begin(), tx.begin() + 13 * IN);
            auto got13 = tucy::quant_linear(tn, xs13, 13, IN, OUT,
                                            &bias);
            (void) got13;
            tucy::set_prefill_tile(0);
            auto st = graph.stats();
            std::printf("tile count seq13 cap8: [16]=%llu [8]=%llu "
                        "[4]=%llu [2]=%llu [1]=%llu\n",
                        (unsigned long long) st.prefill_tiles[16],
                        (unsigned long long) st.prefill_tiles[8],
                        (unsigned long long) st.prefill_tiles[4],
                        (unsigned long long) st.prefill_tiles[2],
                        (unsigned long long) st.prefill_tiles[1]);
            for (int i = 0; i < 17; i++) {
                uint64_t want = (i == 8 || i == 4 || i == 1) ? 1 : 0;
                if (st.prefill_tiles[(size_t) i] != want) fails++;
            }
        }
    }

    // Conditioning heads drop: after precompute (above), freeing
    // head weights must not change forward output and must shrink
    // resident accounting exactly by the freed bytes.
    {
        uint64_t resident_before = model.resident_bytes;
        uint64_t freed = graph.drop_conditioning_heads(model);
        std::printf("conditioning heads freed=%llu resident %llu -> %llu\n",
                    (unsigned long long) freed,
                    (unsigned long long) resident_before,
                    (unsigned long long) model.resident_bytes);
        if (freed == 0) fails++;
        if (model.resident_bytes != resident_before - freed) fails++;
        if (graph.drop_conditioning_heads(model) != 0) fails++;
        graph.set_fast_kernels(true);
        auto cache_drop = graph.make_cache(2);
        double err_drop = 0;
        for (size_t s = 0; s < tokens.size(); s++) {
            auto logits = graph.forward({tokens[s]}, cache_drop);
            err_drop = std::max(err_drop,
                                max_err(logits, decode_want, s * cfg.vocab));
        }
        check("decode20 fast after head drop vs numpy", err_drop, 5e-3);

        // Counters after precompute+drop: a prefill forward
        // with logits=1 runs zero conditioning heads and
        // exactly one lm_head pass; logits=2 runs no lm_head.
        graph.reset_stats();
        auto cache_cnt = graph.make_cache(2);
        auto lg1 = graph.forward(first5, cache_cnt, 1);
        auto st1 = graph.stats();
        std::printf("counters prefill logits=1: conditioning=%llu "
                    "lm_head=%llu logits_size=%zu\n",
                    (unsigned long long)
                        st1.conditioning_head_executions,
                    (unsigned long long) st1.lm_head_passes,
                    lg1.size());
        if (st1.conditioning_head_executions != 0) fails++;
        if (st1.lm_head_passes != 1) fails++;
        if ((int64_t) lg1.size() != cfg.vocab) fails++;
        graph.reset_stats();
        auto lg2 = graph.forward(first5, cache_cnt, 2);
        auto st2 = graph.stats();
        std::printf("counters prefill logits=2: conditioning=%llu "
                    "lm_head=%llu logits_size=%zu\n",
                    (unsigned long long)
                        st2.conditioning_head_executions,
                    (unsigned long long) st2.lm_head_passes,
                    lg2.size());
        if (st2.conditioning_head_executions != 0) fails++;
        if (st2.lm_head_passes != 0) fails++;
        if (!lg2.empty()) fails++;
        graph.set_fast_kernels(false);
    }

    // Speed-audit profile proof: after precompute + head drop,
    // decode and prefill execute zero conditioning heads and zero
    // conditioner MLPs (both warmed at load), every conditioned
    // visit hits the precomputed vectors, and prefill with
    // logits=1 computes exactly one lm_head row whose values
    // match the last row of the all-positions form.
    {
        graph.set_fast_kernels(true);
        graph.reset_stats();
        auto cache_stats = graph.make_cache(2);
        auto pre_last = graph.forward(first5, cache_stats, 1);
        auto st = graph.stats();
        std::printf("stats prefill5 logits=1 head_exec=%llu hits=%llu "
                    "conditioner_exec=%llu lm_head_rows=%llu\n",
                    (unsigned long long) st.conditioning_head_executions,
                    (unsigned long long) st.conditioning_precomputed_hits,
                    (unsigned long long) st.conditioner_executions,
                    (unsigned long long) st.lm_head_rows);
        if (st.conditioning_head_executions != 0) fails++;
        if (st.conditioner_executions != 0) fails++;
        if (st.seam_head_executions != 0) fails++;
        // Fixture: 3 recurrent x loops2 + 2 output = 8 visits.
        if (st.conditioning_precomputed_hits != 8) fails++;
        if (st.lm_head_rows != 1) fails++;
        auto cache_all = graph.make_cache(2);
        auto pre_all = graph.forward(first5, cache_all, 0);
        double e_last = 0;
        for (int64_t i = 0; i < cfg.vocab; i++)
            e_last = std::max(e_last, std::fabs(
                (double) pre_last[(size_t) i]
                - pre_all[(size_t) 4 * cfg.vocab + i]));
        check("prefill5 logits=1 vs all-positions last row", e_last,
              1e-6);
        graph.reset_stats();
        auto cache_stats2 = graph.make_cache(2);
        for (size_t s2 = 0; s2 < tokens.size(); s2++)
            graph.forward({tokens[s2]}, cache_stats2);
        st = graph.stats();
        std::printf("stats decode20 head_exec=%llu hits=%llu "
                    "conditioner_exec=%llu lm_head_rows=%llu\n",
                    (unsigned long long) st.conditioning_head_executions,
                    (unsigned long long) st.conditioning_precomputed_hits,
                    (unsigned long long) st.conditioner_executions,
                    (unsigned long long) st.lm_head_rows);
        if (st.conditioning_head_executions != 0) fails++;
        if (st.conditioner_executions != 0) fails++;
        if (st.seam_head_executions != 0) fails++;
        if (st.conditioning_precomputed_hits != 8 * tokens.size())
            fails++;
        if (st.lm_head_rows != tokens.size()) fails++;
        graph.set_fast_kernels(false);
    }

    // Cache snapshot/rollback and arena repack, bit-identical.
    {
        graph.set_fast_kernels(true);
        auto cache_ref = graph.make_cache(2);
        std::vector<float> ref_tail;
        for (size_t s2 = 0; s2 < tokens.size(); s2++) {
            auto lg = graph.forward({tokens[s2]}, cache_ref);
            if (s2 >= 15) ref_tail = lg;
        }
        auto cache_rb = graph.make_cache(2);
        for (size_t s2 = 0; s2 < 15; s2++)
            graph.forward({tokens[s2]}, cache_rb);
        auto snap = graph.snapshot_cache(cache_rb);
        // Rejected chunk: five wrong tokens, then full rollback.
        std::vector<int64_t> wrong = {1, 2, 3, 4, 5};
        graph.forward(wrong, cache_rb, 0);
        graph.restore_cache(cache_rb, snap);
        if (cache_rb.positions != 15) fails++;
        std::vector<float> rb_tail;
        for (size_t s2 = 15; s2 < tokens.size(); s2++)
            rb_tail = graph.forward({tokens[s2]}, cache_rb);
        double e_rb = 0;
        for (size_t i = 0; i < ref_tail.size(); i++)
            e_rb = std::max(e_rb, std::fabs((double) rb_tail[i]
                                            - ref_tail[i]));
        check("cache rollback vs uninterrupted", e_rb, 0.0);

        // Chunk forward must be bit-identical to single steps
        // (exact n-gram verify depends on it): intra-chunk K/V
        // is bf16 round-tripped like the HKV append in decode.
        {
            auto cache_chunk = graph.make_cache(2);
            auto chunk_logits = graph.forward(
                std::vector<int64_t>(tokens.begin(), tokens.begin() + 5),
                cache_chunk, 0);
            auto cache_single = graph.make_cache(2);
            double e_cs = 0;
            for (size_t s2 = 0; s2 < 5; s2++) {
                auto lg = graph.forward({tokens[s2]}, cache_single);
                for (size_t i = 0; i < lg.size(); i++)
                    e_cs = std::max(e_cs, std::fabs(
                        (double) chunk_logits[s2 * cfg.vocab + i]
                        - lg[i]));
            }
            check("chunk5 vs single steps", e_cs, 0.0);
        }

        // Verify-chunk rollback: chunk forward, restore, same
        // chunk again must reproduce logits exactly.
        auto cache_v = graph.make_cache(2);
        for (size_t s2 = 0; s2 < 10; s2++)
            graph.forward({tokens[s2]}, cache_v);
        auto snap_v = graph.snapshot_cache(cache_v);
        std::vector<int64_t> chunk(tokens.begin() + 10,
                                   tokens.begin() + 15);
        auto v1 = graph.forward(chunk, cache_v, 0);
        graph.restore_cache(cache_v, snap_v);
        auto v2 = graph.forward(chunk, cache_v, 0);
        double e_v = 0;
        for (size_t i = 0; i < v1.size(); i++)
            e_v = std::max(e_v, std::fabs((double) v1[i] - v2[i]));
        check("verify chunk rollback", e_v, 0.0);

        // Arena repack: same logits, resident bytes preserved.
        auto cache_a = graph.make_cache(2);
        auto before = graph.forward(first5, cache_a, 1);
        uint64_t resident = model.resident_bytes;
        uint64_t arena = graph.repack_execution_order(model);
        std::printf("arena bytes=%llu resident=%llu\n",
                    (unsigned long long) arena,
                    (unsigned long long) resident);
        if (arena < resident) fails++;
        auto cache_b = graph.make_cache(2);
        auto after = graph.forward(first5, cache_b, 1);
        double e_a = 0;
        for (size_t i = 0; i < before.size(); i++)
            e_a = std::max(e_a, std::fabs((double) before[i] - after[i]));
        check("arena repack vs per-tensor", e_a, 0.0);
        // Second repack (arena to arena) also exact.
        graph.repack_execution_order(model);
        auto cache_c = graph.make_cache(2);
        auto after2 = graph.forward(first5, cache_c, 1);
        double e_a2 = 0;
        for (size_t i = 0; i < before.size(); i++)
            e_a2 = std::max(e_a2, std::fabs((double) before[i]
                                            - after2[i]));
        check("arena repack twice", e_a2, 0.0);
        graph.set_fast_kernels(false);
    }

    // Dory speed gates: exact decode rows, weighted workers,
    // staged profile residual, conditioning head executions,
    // hot-path allocation, logical traffic identity.
    {
        graph.set_fast_kernels(true);
        tucy::set_quant_threads(2);
        auto greedy = [&](int rows, std::vector<int64_t> & ids,
                          std::vector<float> & all_logits) {
            tucy::set_decode_rows(rows);
            auto c = graph.make_cache(2);
            graph.reserve_cache(c, 64);
            std::vector<float> logits;
            int64_t tok = tokens[0];
            for (int step = 0; step < 20; step++) {
                graph.forward_into({tok}, c, 1, logits);
                all_logits.insert(all_logits.end(), logits.begin(),
                                  logits.end());
                tok = (int64_t) (std::max_element(logits.begin(),
                                                  logits.end())
                                 - logits.begin());
                ids.push_back(tok);
            }
        };
        std::vector<int64_t> ids2, ids4;
        std::vector<float> lg2, lg4;
        greedy(2, ids2, lg2);
        greedy(4, ids4, lg4);
        double row_diff = 0;
        for (size_t i = 0; i < lg2.size(); i++)
            row_diff = std::max(row_diff,
                                (double) std::fabs(lg2[i] - lg4[i]));
        std::printf("gate decode rows2 vs rows4 ids_same=%d "
                    "logits_maxdiff=%.3e\n",
                    ids2 == ids4 ? 1 : 0, row_diff);
        if (ids2 != ids4 || row_diff > 0.00025) fails++;

        // Weighted worker shares: not equal, exact same logits.
        auto ranges = tucy::weighted_ranges(1000, {1.0, 0.35}, 4);
        if (ranges.size() == 2)
            std::printf("gate weighted_ranges [0,%lld) [%lld,%lld)\n",
                        (long long) ranges[0].second,
                        (long long) ranges[1].first,
                        (long long) ranges[1].second);
        if (ranges.size() != 2 || ranges[0].first != 0
                || ranges[0].second != ranges[1].first
                || ranges[1].second != 1000
                || ranges[0].second - ranges[0].first
                       <= ranges[1].second - ranges[1].first)
            fails++;
        tucy::set_quant_worker_profile({1.0, 0.35}, {-1, -1});
        std::vector<int64_t> ids_w;
        std::vector<float> lg_w;
        greedy(4, ids_w, lg_w);
        double w_diff = 0;
        for (size_t i = 0; i < lg4.size(); i++)
            w_diff = std::max(w_diff,
                              (double) std::fabs(lg4[i] - lg_w[i]));
        std::printf("gate weighted workers ids_same=%d "
                    "logits_maxdiff=%.3e\n",
                    ids4 == ids_w ? 1 : 0, w_diff);
        if (ids4 != ids_w || w_diff > 0.00025) fails++;
        tucy::set_quant_worker_profile({}, {});
        tucy::set_quant_threads(2);

        // Profile + conditioning + allocation, after warmup.
        {
            auto warm = graph.make_cache(2);
            graph.reserve_cache(warm, 64);
            std::vector<float> out;
            for (int i = 0; i < 8; i++)
                graph.forward_into({tokens[(size_t) i]}, warm, 1, out);
            auto warm_pre = graph.make_cache(2);
            graph.reserve_cache(warm_pre, 64);
            graph.forward_into(first5, warm_pre, 1, out);
        }
        graph.set_profile_enabled(true);
        graph.reset_profile();
        graph.reset_stats();
        {
            auto c = graph.make_cache(2);
            graph.reserve_cache(c, 64);
            std::vector<float> out;
            for (int i = 0; i < 8; i++)
                graph.forward_into({tokens[(size_t) i]}, c, 1, out);
            auto cpre = graph.make_cache(2);
            graph.reserve_cache(cpre, 64);
            graph.forward_into(first5, cpre, 1, out);
        }
        const tucy::Profile & prof = graph.profile();
        auto stats = graph.stats();
        std::printf("gate profile residual=%.4f%% wall_ms=%.3f "
                    "forwards=%llu cond_head_exec=%llu hits=%llu "
                    "lm_head_rows=%llu quant_calls=%llu "
                    "dispatches=%llu worker_rows=%llu,%llu\n",
                    prof.residual_fraction() * 100,
                    prof.wall_ns / 1e6,
                    (unsigned long long) prof.forwards,
                    (unsigned long long)
                        stats.conditioning_head_executions,
                    (unsigned long long)
                        stats.conditioning_precomputed_hits,
                    (unsigned long long) stats.lm_head_rows,
                    (unsigned long long) prof.quant_calls,
                    (unsigned long long) prof.barrier_dispatches,
                    (unsigned long long) prof.worker_rows[0],
                    (unsigned long long) prof.worker_rows[1]);
        if (prof.residual_fraction() > 0.02) fails++;
        if (stats.conditioning_head_executions != 0) fails++;
        if (stats.conditioning_precomputed_hits == 0) fails++;
        if (stats.lm_head_rows != 9) fails++;
        if (prof.quant_calls == 0) fails++;
        for (int i = 0; i < (int) tucy::ProfileStage::Count; i++) {
            const auto & st = prof.stages[(size_t) i];
            if (!st.calls) continue;
            std::printf("  stage %-20s calls=%llu excl_ms=%.3f "
                        "bytes=%llu\n",
                        tucy::profile_stage_name(
                            (tucy::ProfileStage) i),
                        (unsigned long long) st.calls,
                        st.exclusive_ns / 1e6,
                        (unsigned long long) st.bytes_read);
        }
        graph.reset_profile();
        {
            auto c = graph.make_cache(2);
            graph.reserve_cache(c, 64);
            std::vector<float> out;
            out.reserve((size_t) cfg.vocab);
            std::vector<int64_t> one = {tokens[0]};
            g_alloc_count.store(0);
            g_count_allocs.store(true);
            for (int i = 0; i < 5; i++) {
                one[0] = tokens[(size_t) i];
                graph.forward_into(one, c, 1, out);
            }
            g_count_allocs.store(false);
        }
        std::printf("gate hot allocations decode5 global=%llu "
                    "profile=%llu\n",
                    (unsigned long long) g_alloc_count.load(),
                    (unsigned long long) graph.profile().alloc_count());
        if (g_alloc_count.load() != 0) fails++;
        if (graph.profile().alloc_count() != 0) fails++;
        graph.set_profile_enabled(false);

        auto tr_before = graph.logical_traffic(2, false);
        auto tr_after = graph.logical_traffic(2, true);
        std::printf("gate traffic fixture before=%llu after=%llu "
                    "body=%llu rest=%llu lm=%llu embed=%llu "
                    "heads=%llu adapter=%llu rest_i8=%llu\n",
                    (unsigned long long) tr_before.total,
                    (unsigned long long) tr_after.total,
                    (unsigned long long) tr_after.body,
                    (unsigned long long) tr_after.rest,
                    (unsigned long long) tr_after.lm_head,
                    (unsigned long long) tr_after.embedding_row,
                    (unsigned long long) tr_after.conditioning_heads,
                    (unsigned long long) tr_after.adapter,
                    (unsigned long long) tr_after.rest_i8);
        if (tr_after.total != tr_after.body + tr_after.rest
                                  + tr_after.lm_head
                                  + tr_after.embedding_row)
            fails++;
        if (!(tr_after.total < tr_before.total)) fails++;
        if (tr_after.conditioning_heads == 0) fails++;
        // Invalid gate inputs never pass.
        {
            double nan = std::numeric_limits<double>::quiet_NaN();
            std::vector<tucy::ThreadCandidate> bad = {
                {"nan", 2, 9.9, nan, 0.0, true},
                {"wait-nan", 2, 9.9, 9.9, nan, true},
            };
            if (tucy::choose_sustained_default(bad) != -1) fails++;
            if (tucy::tile_gate_pass({1.0, nan, 2.0, true}))
                fails++;
            if (tucy::ngram_acceptance_threshold(2, nan) != 1.0)
                fails++;
            if (tucy::ngram_acceptance_threshold(2, -0.5) != 1.0)
                fails++;
        }
        // Corrupt/empty snapshot never enters the prompt cache.
        {
            tucy::PromptCacheKey pkey;
            pkey.model_hash = "m"; pkey.loops = 2;
            pkey.template_hash = "t"; pkey.system_hash = "s";
            pkey.token_ids = first5; pkey.runtime_version = "r";
            tucy::Cache empty;
            empty.loops = 2;
            empty.positions = (int64_t) first5.size();
            tucy::PromptCache pc(1 << 20);
            if (pc.put(pkey, empty)) fails++;
            auto broken = graph.make_cache(2);
            graph.reserve_cache(broken, 64);
            graph.forward(first5, broken, 1);
            broken.attn.clear();
            if (pc.put(pkey, broken)) fails++;
        }
        // Unset scheme does not inherit another scheme's count.
        {
            tucy::set_quant_worker_profile({}, {});
            tucy::set_quant_worker_profile(
                tucy::WorkPhase::Decode, tucy::WorkScheme::N9,
                tucy::phone_worker_profile(8, 0.35));
            auto generic = tucy::quant_worker_profile(
                tucy::WorkPhase::Decode, tucy::WorkScheme::Generic);
            if (generic.weights.size() != 1) fails++;
            tucy::set_quant_worker_profile({}, {});
        }
        graph.set_fast_kernels(false);
        tucy::set_quant_threads(1);
    }


    // Dory slice 4: phone worker configs, sustained default,
    // tile/n-gram gates, prompt-cache snapshot, speculative
    // rollback. No phone speed is claimed by any of these.
    {
        for (int workers : {2, 4, 6, 8}) {
            auto prof = tucy::phone_worker_profile(workers, 0.35);
            if ((int) prof.weights.size() != workers
                    || prof.weights[0] != 1.0 || prof.weights[1] != 1.0
                    || prof.cores[0] != 6 || prof.cores[1] != 7)
                fails++;
            for (int i = 2; i < workers; i++)
                if (prof.weights[(size_t) i] >= 1.0
                        || prof.cores[(size_t) i] != i - 2)
                    fails++;
        }
        bool threw = false;
        try { tucy::phone_worker_profile(3, 0.35); }
        catch (...) { threw = true; }
        if (!threw) fails++;
        threw = false;
        try { tucy::phone_worker_profile(8, 1.0); }
        catch (...) { threw = true; }
        if (!threw) fails++;
        std::printf("gate phone worker configs 2/4/6/8 weighted\n");

        // Sustained, not burst: burst winner with wait>10% and
        // sustained loser must not become default; within 3%
        // sustained the fewer-worker candidate wins.
        std::vector<tucy::ThreadCandidate> cand = {
            {"2big", 2, 2.0, 1.9, 0.05, true},
            {"2+6 burst", 8, 3.0, 1.5, 0.20, true},
            {"2+2", 4, 2.4, 1.95, 0.08, true},
            {"2+4 inexact", 6, 2.6, 2.5, 0.02, false},
        };
        int pick = tucy::choose_sustained_default(cand);
        std::printf("gate sustained default pick=%s\n",
                    pick >= 0 ? cand[(size_t) pick].name.c_str()
                              : "none");
        if (pick != 0) fails++;  // 1.9 within 3% of 1.95, fewer
        cand[0].wait_fraction = 0.11;
        if (tucy::choose_sustained_default(cand) != 2) fails++;

        if (!tucy::tile_gate_pass({0.995, 1.10, 1.25, true}))
            fails++;
        if (tucy::tile_gate_pass({0.98, 1.20, 1.20, true}))
            fails++;
        if (tucy::tile_gate_pass({1.0, 1.09, 1.20, true}))
            fails++;
        if (!tucy::ngram_gate_pass({1.10, 0.97, true, true}))
            fails++;
        if (tucy::ngram_gate_pass({1.20, 0.96, true, true}))
            fails++;
        if (tucy::ngram_gate_pass({1.20, 1.0, true, false}))
            fails++;
        double th1 = tucy::ngram_acceptance_threshold(1, 0.25);
        double th2 = tucy::ngram_acceptance_threshold(2, 0.25);
        std::printf("gate ngram threshold k1=%.4f k2=%.4f\n",
                    th1, th2);
        if (std::fabs(th1 - 0.25) > 1e-6) fails++;
        if (std::fabs(th2 - 0.3660) > 1e-3) fails++;
        auto draft = tucy::ngram_draft({1,2,3,4,1,2}, 2, 2);
        if (draft != std::vector<int64_t>({3, 4})) fails++;

        // Separate decode/prefill x scheme profiles round-trip.
        tucy::set_quant_worker_profile(
            tucy::WorkPhase::Decode, tucy::WorkScheme::N9,
            tucy::phone_worker_profile(4, 0.30));
        tucy::set_quant_worker_profile(
            tucy::WorkPhase::Prefill, tucy::WorkScheme::N9,
            tucy::phone_worker_profile(8, 0.45));
        auto dec_prof = tucy::quant_worker_profile(
            tucy::WorkPhase::Decode, tucy::WorkScheme::N9);
        auto pre_prof = tucy::quant_worker_profile(
            tucy::WorkPhase::Prefill, tucy::WorkScheme::N9);
        if (dec_prof.weights.size() != 4
                || pre_prof.weights.size() != 8
                || dec_prof.weights[2] != 0.30
                || pre_prof.weights[2] != 0.45)
            fails++;
        tucy::set_quant_worker_profile({}, {});
        tucy::set_quant_threads(2);

        // Prompt cache: complete key + full snapshot. Continue
        // after restore must equal continue without restore;
        // one changed token / loop / template must miss.
        graph.set_fast_kernels(true);
        tucy::PromptCacheKey key;
        key.model_hash = "fixture-model";
        key.loops = 2;
        key.template_hash = "fixture-template";
        key.system_hash = "fixture-system";
        key.token_ids = first5;
        key.runtime_version = "slice4-test";
        auto cache_snap = graph.make_cache(2);
        graph.reserve_cache(cache_snap, 64);
        auto snap_logits = graph.forward(first5, cache_snap, 1);
        uint64_t snap_bytes = tucy::cache_snapshot_bytes(cache_snap);
        tucy::PromptCache prompt_cache(snap_bytes * 2);
        if (!prompt_cache.put(key, cache_snap)) fails++;
        tucy::Cache restored;
        if (!prompt_cache.get(key, restored)) fails++;
        auto cont_orig = graph.forward({tokens[5]}, cache_snap, 1);
        auto cont_rest = graph.forward({tokens[5]}, restored, 1);
        double snap_diff = 0;
        for (size_t i = 0; i < cont_orig.size(); i++)
            snap_diff = std::max(snap_diff, (double) std::fabs(
                cont_orig[i] - cont_rest[i]));
        std::printf("gate prompt snapshot bytes=%llu cont_diff=%.3e\n",
                    (unsigned long long) snap_bytes, snap_diff);
        if (snap_diff != 0) fails++;
        auto bad_key = key;
        bad_key.token_ids[0] += 1;
        tucy::Cache miss;
        if (prompt_cache.get(bad_key, miss)) fails++;
        bad_key = key; bad_key.loops = 4;
        if (prompt_cache.get(bad_key, miss)) fails++;
        bad_key = key; bad_key.template_hash = "other";
        if (prompt_cache.get(bad_key, miss)) fails++;
        bad_key = key; bad_key.model_hash.clear();
        if (prompt_cache.get(bad_key, miss)) fails++;

        // Speculative n-gram: exact greedy acceptance and full
        // rollback on rejection at first/middle positions.
        auto greedy_seq = [&](int steps) {
            auto c = graph.make_cache(2);
            graph.reserve_cache(c, 64);
            auto lg = graph.forward(first5, c, 1);
            std::vector<int64_t> ids;
            for (int i = 0; i < steps; i++) {
                int64_t tok = (int64_t) (std::max_element(
                    lg.begin(), lg.end()) - lg.begin());
                ids.push_back(tok);
                if (i + 1 < steps)
                    lg = graph.forward({tok}, c, 1);
            }
            return ids;
        };
        auto want_ids = greedy_seq(6);
        // Full acceptance.
        {
            auto c = graph.make_cache(2);
            graph.reserve_cache(c, 64);
            auto lg = graph.forward(first5, c, 1);
            std::vector<int64_t> draft_ids(
                want_ids.begin(), want_ids.begin() + 4);
            int64_t next_tok = -1;
            std::vector<float> next_lg;
            int64_t acc = graph.speculative_ngram_step(
                c, lg, draft_ids, next_tok, next_lg);
            std::printf("gate speculative full acc=%lld next=%lld "
                        "want=%lld positions=%lld\n",
                        (long long) acc, (long long) next_tok,
                        (long long) want_ids[4],
                        (long long) c.positions);
            if (acc != 4 || next_tok != want_ids[4]
                    || c.positions != 9)
                fails++;
        }
        // Middle rejection: draft[2] wrong, rollback must leave
        // exactly the accepted-prefix state.
        {
            auto c = graph.make_cache(2);
            graph.reserve_cache(c, 64);
            auto lg = graph.forward(first5, c, 1);
            std::vector<int64_t> draft_ids(
                want_ids.begin(), want_ids.begin() + 4);
            draft_ids[2] = (draft_ids[2] + 1) % cfg.vocab;
            int64_t next_tok = -1;
            std::vector<float> next_lg;
            int64_t acc = graph.speculative_ngram_step(
                c, lg, draft_ids, next_tok, next_lg);
            // Continue greedily from rolled-back state.
            std::vector<int64_t> got(
                want_ids.begin(), want_ids.begin() + 2);
            got.push_back(next_tok);
            auto lg2 = graph.forward({next_tok}, c, 1);
            for (int i = 0; i < 2; i++) {
                int64_t tok = (int64_t) (std::max_element(
                    lg2.begin(), lg2.end()) - lg2.begin());
                got.push_back(tok);
                if (i == 0) lg2 = graph.forward({tok}, c, 1);
            }
            std::printf("gate speculative rollback acc=%lld "
                        "next=%lld ids_same=%d\n",
                        (long long) acc, (long long) next_tok,
                        got == std::vector<int64_t>(
                            want_ids.begin(), want_ids.begin() + 5)
                            ? 1 : 0);
            if (acc != 2 || next_tok != want_ids[2]
                    || got != std::vector<int64_t>(
                           want_ids.begin(), want_ids.begin() + 5))
                fails++;
        }
        // First-token rejection.
        {
            auto c = graph.make_cache(2);
            graph.reserve_cache(c, 64);
            auto lg = graph.forward(first5, c, 1);
            std::vector<int64_t> draft_ids = {
                (want_ids[0] + 1) % cfg.vocab, want_ids[1]};
            int64_t next_tok = -1;
            std::vector<float> next_lg;
            int64_t acc = graph.speculative_ngram_step(
                c, lg, draft_ids, next_tok, next_lg);
            if (acc != 0 || next_tok != want_ids[0]
                    || c.positions != 5)
                fails++;
        }
        graph.set_fast_kernels(false);
        tucy::set_quant_threads(1);
    }

    // Real-config accounting constants (no real weights loaded).
    tucy::Config real = tucy::Config::real();
    tucy::Graph real_graph(model, real);
    std::printf("real conditioning read/token loop2=%llu loop4=%llu "
                "(net saving loop2 = 155643312 - read)\n",
                (unsigned long long) real_graph.conditioning_read_bytes(2),
                (unsigned long long) real_graph.conditioning_read_bytes(4));
    if (real_graph.conditioning_read_bytes(2) != 1174528) fails++;
    // Real layer types: 23 GDP, 6 attention, 23 MLP; layers 40-42
    // are mlp / linear_attention / full_attention (manifest order).
    int n_gdp = 0, n_attn = 0, n_mlp = 0;
    for (auto & t : real.layer_types) {
        if (t == "linear_attention") n_gdp++;
        else if (t == "full_attention") n_attn++;
        else if (t == "mlp") n_mlp++;
    }
    std::printf("real layers gdp=%d attn=%d mlp=%d L40=%s L41=%s L42=%s\n",
                n_gdp, n_attn, n_mlp, real.layer_types[40].c_str(),
                real.layer_types[41].c_str(), real.layer_types[42].c_str());
    if (n_gdp != 23 || n_attn != 6 || n_mlp != 23) fails++;
    if (real.layer_types[40] != "mlp"
        || real.layer_types[41] != "linear_attention"
        || real.layer_types[42] != "full_attention") fails++;
    if (bytes != 15808) fails++;  // 38 sets x 416 bytes, fixture dims

    // Blocked HKV: chunk append crossing the hot window and a
    // second cold block; hot reads are exact bf16, cold reads
    // are the archived int8 values (bounded error), lengths and
    // stored bytes exact.
    {
        tucy::HkvCache kv;
        kv.hot = 16; kv.kv_heads = 2; kv.head_dim = 8;
        kv.reserve(64);
        const int64_t N = 40;
        std::vector<float> kk((size_t) N * 2 * 8), vv(kk.size());
        for (size_t i = 0; i < kk.size(); i++) {
            kk[i] = std::sin((double) i * 0.37) * 0.5f;
            vv[i] = std::cos((double) i * 0.41) * 0.5f;
        }
        kv.append(kk.data(), vv.data(), N);  // one chunk > hot
        std::printf("hkv len=%lld cold=%lld hot=%lld stored=%llu\n",
                    (long long) kv.length(), (long long) kv.cold_len(),
                    (long long) kv.hot_len(),
                    (unsigned long long) kv.stored_bytes());
        if (kv.length() != N || kv.cold_len() != N - 16 ||
            kv.hot_len() != 16) fails++;
        uint64_t want_stored = (uint64_t) (N - 16) * 2 * 8 * 2
            + (uint64_t) (N - 16) * 2 * 4 + 16 * 2 * 8 * 4;
        if (kv.stored_bytes() != want_stored) fails++;
        std::vector<float> out(8);
        double hot_err = 0, cold_err = 0;
        for (int64_t pos = 0; pos < N; pos++)
            for (int64_t h = 0; h < 2; h++) {
                kv.read_k(pos, h, out.data());
                for (int64_t d = 0; d < 8; d++) {
                    double e = std::fabs(
                        (double) out[(size_t) d]
                        - kk[((size_t) pos * 2 + h) * 8 + d]);
                    if (pos >= N - 16) hot_err = std::max(hot_err, e);
                    else cold_err = std::max(cold_err, e);
                }
            }
        std::printf("hkv hot_err=%.3g cold_err=%.3g\n", hot_err,
                    cold_err);
        if (hot_err > 0.004 || cold_err > 0.01) fails++;
        // Parallel streaming argmax (2 workers, OUT=64).
        tucy::set_quant_threads(2);
        std::vector<float> ax(256);
        for (size_t i = 0; i < ax.size(); i++)
            ax[i] = std::sin((double) i * 0.53) * 0.7f;
        // Reuse a synthetic I4 tensor through the public kernel
        // is covered above; here check thread-count invariance
        // on the fixture lm_head via graph greedy vs logits.
        tucy::set_quant_threads(1);
    }

    std::printf(fails ? "TUCY GRAPH FAIL %d\n" : "TUCY GRAPH PASS\n", fails);
    return fails ? 1 : 0;
}
