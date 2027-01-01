// Tucy final-file phone test runner.
//
// Loads the exact tucy_next_final_rans.sdt package file, then runs
// one fixed English chat prompt at loop1, loop2 and loop4 with
// greedy decoding and the package repetition penalty (1.05).
// Prefill and decode are timed separately; load/transcode and
// conditioning precompute are reported apart from both. Output is
// one JSON object per line so the app can show each loop as it
// finishes. No draft/speculative path exists here.
#include "tucy_graph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// Exact tokenizer ids for:
// System: You are Tucy version A, created by ChukarAI. You speak
// English only and always answer in English.\nUser: Explain how a
// bicycle works.\nAssistant:
const std::vector<int64_t> kPrompt = {
    6775, 1058, 3213, 1584, 70739, 1121, 4991, 1349, 1044, 6254,
    1536, 1827, 2699, 1277, 33613, 1046, 3213, 12940, 7846, 2342,
    1321, 5282, 4832, 1294, 7846, 1626, 4019, 1058, 129575, 2606,
    1261, 71896, 6113, 1626, 102897, 1058,
};

int64_t argmax_rep(const std::vector<float> & logits,
                   const std::vector<int64_t> & generated) {
    std::set<int64_t> seen(generated.begin(), generated.end());
    int64_t best = 0;
    float best_v = -1e30f;
    for (int64_t i = 0; i < (int64_t) logits.size(); i++) {
        float v = logits[(size_t) i];
        if (seen.count(i)) v = v > 0 ? v / 1.05f : v * 1.05f;
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    return best;
}

std::string ids_json(const std::vector<int64_t> & ids) {
    std::string out = "[";
    for (size_t i = 0; i < ids.size(); i++) {
        if (i) out += ",";
        out += std::to_string(ids[i]);
    }
    return out + "]";
}

bool pin_big_cores() {
#if defined(__linux__)
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (online < 8) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(6, &set);
    CPU_SET(7, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    return false;
#endif
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s model.sdt [max_new=32] [threads=2]\n",
                     argv[0]);
        return 2;
    }
    const char * path = argv[1];
    int max_new = argc > 2 ? std::atoi(argv[2]) : 32;
    int threads = argc > 3 ? std::atoi(argv[3]) : 2;
    max_new = std::max(1, std::min(max_new, 128));
    threads = std::max(1, std::min(threads, 8));
    tucy::set_quant_threads(threads);
    bool pinned = threads == 2 && pin_big_cores();

    try {
        auto t0 = Clock::now();
        tucy::Model model = tucy::load(path);
        auto t1 = Clock::now();
        uint64_t resident_before = model.resident_bytes;
        tucy::Graph graph(model, tucy::Config::real());
        graph.set_fast_kernels(true);
        uint64_t precomp = graph.precompute_conditioning();
        uint64_t freed = graph.drop_conditioning_heads(model);
        auto t2 = Clock::now();
        std::printf(
            "{\"event\":\"loaded\",\"load_secs\":%.3f,"
            "\"precompute_secs\":%.3f,\"resident_bytes\":%llu,"
            "\"resident_before_drop\":%llu,\"precompute_bytes\":%llu,"
            "\"conditioning_freed_bytes\":%llu,\"threads\":%d,"
            "\"pinned_cores_6_7\":%s,\"prompt_tokens\":%zu}\n",
            secs(t0, t1), secs(t1, t2),
            (unsigned long long) model.resident_bytes,
            (unsigned long long) resident_before,
            (unsigned long long) precomp,
            (unsigned long long) freed, threads,
            pinned ? "true" : "false", kPrompt.size());
        std::fflush(stdout);

        for (int64_t loops : {1, 2, 4}) {
            auto cache = graph.make_cache(loops);
            graph.reset_stats();
            auto p0 = Clock::now();
            // Prefill needs only the last position's logits
            // (logits=1): one lm_head row, not seq rows.
            std::vector<float> last = graph.forward(kPrompt, cache, 1);
            auto p1 = Clock::now();
            std::vector<int64_t> generated;
            int64_t next = argmax_rep(last, generated);
            const char * stop = "max_new";
            if (next == 11 || next == 13) {
                stop = "stop_token";
            } else {
                generated.push_back(next);
            }
            auto d0 = Clock::now();
            while ((int) generated.size() < max_new &&
                   std::strcmp(stop, "max_new") == 0) {
                std::vector<float> step =
                    graph.forward({generated.back()}, cache);
                next = argmax_rep(step, generated);
                if (next == 11 || next == 13) {
                    stop = "stop_token";
                    break;
                }
                generated.push_back(next);
            }
            auto d1 = Clock::now();
            int64_t decode_tokens =
                generated.empty() ? 0 : (int64_t) generated.size() - 1;
            double prefill_secs = secs(p0, p1);
            double decode_secs = secs(d0, d1);
            std::printf(
                "{\"event\":\"result\",\"loops\":%lld,"
                "\"prefill_tokens\":%zu,\"prefill_secs\":%.3f,"
                "\"prefill_tok_s\":%.3f,\"decode_tokens\":%lld,"
                "\"decode_secs\":%.3f,\"decode_tok_s\":%.3f,"
                "\"generated_tokens\":%zu,\"stop\":\"%s\","
                "\"conditioning_head_executions\":%llu,"
                "\"conditioning_precomputed_hits\":%llu,"
                "\"conditioner_executions\":%llu,"
                "\"seam_head_executions\":%llu,"
                "\"lm_head_rows\":%llu,"
                "\"output_ids\":%s}\n",
                (long long) loops, kPrompt.size(), prefill_secs,
                prefill_secs > 0 ? kPrompt.size() / prefill_secs : 0.0,
                (long long) decode_tokens, decode_secs,
                decode_secs > 0 && decode_tokens > 0
                    ? decode_tokens / decode_secs : 0.0,
                generated.size(), stop,
                (unsigned long long)
                    graph.stats().conditioning_head_executions,
                (unsigned long long)
                    graph.stats().conditioning_precomputed_hits,
                (unsigned long long) graph.stats().conditioner_executions,
                (unsigned long long) graph.stats().seam_head_executions,
                (unsigned long long) graph.stats().lm_head_rows,
                ids_json(generated).c_str());
            std::fflush(stdout);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "tucy phone test failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
