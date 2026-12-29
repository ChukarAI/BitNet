// Tucy stage-2 graph test: tiny fixture vs numpy reference logits.
// Usage: test_tucy_graph <fixture.sdt> <expected.json>
#include "tucy_graph.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

    // Decode 20 steps, loops=2: exercises GDP state, per_loop KV,
    // HKV16 cold archive past the 16 hot window.
    tucy::Graph graph(model, cfg);
    auto cache = graph.make_cache(2);
    double err = 0;
    std::vector<float> last_direct;
    for (size_t s = 0; s < tokens.size(); s++) {
        auto logits = graph.forward({tokens[s]}, cache);
        err = std::max(err, max_err(logits, decode_want, s * cfg.vocab));
        last_direct = logits;
    }
    check("decode20 loops2 vs numpy", err, 2e-4);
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
    check("prefill5 loops2 vs numpy", max_err(pre, prefill_want, 0), 2e-4);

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

    std::printf(fails ? "TUCY GRAPH FAIL %d\n" : "TUCY GRAPH PASS\n", fails);
    return fails ? 1 : 0;
}
