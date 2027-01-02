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
#include <new>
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
    thread_local std::vector<char> seen;
    if (seen.size() < logits.size()) seen.assign(logits.size(), 0);
    for (int64_t id : generated)
        if (id >= 0 && id < (int64_t) logits.size())
            seen[(size_t) id] = 1;
    int64_t best = 0;
    float best_v = -1e30f;
    for (int64_t i = 0; i < (int64_t) logits.size(); i++) {
        float v = logits[(size_t) i];
        if (seen[(size_t) i]) v = v > 0 ? v / 1.05f : v * 1.05f;
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    for (int64_t id : generated)
        if (id >= 0 && id < (int64_t) logits.size())
            seen[(size_t) id] = 0;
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

// Big-first pinning (A715 6,7 then A510 5..0): decode default
// 2 threads; threads=4/6/8 is the controlled beyond-2 test.
bool pin_cores(int n) {
#if defined(__linux__)
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (online != 8 || n < 1 || n > 8) return false;
    static const int order[8] = {6, 7, 5, 4, 3, 2, 1, 0};
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < n; i++) CPU_SET(order[i], &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void) n;
    return false;
#endif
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
                     "usage: %s model.sdt [max_new=32] [decode_threads=2] "
                     "[prefill_threads=decode] [little_weight=0.35] "
                     "[prefill_little_weight=little]\n",
                     argv[0]);
        return 2;
    }
    const char * path = argv[1];
    int max_new = argc > 2 ? std::atoi(argv[2]) : 32;
    int threads = argc > 3 ? std::atoi(argv[3]) : 2;
    int prefill_threads = argc > 4 ? std::atoi(argv[4]) : threads;
    double little_weight = argc > 5 ? std::atof(argv[5]) : 0.35;
    double prefill_little_weight =
        argc > 6 ? std::atof(argv[6]) : little_weight;
    max_new = std::max(1, std::min(max_new, 128));
    threads = std::max(1, std::min(threads, 8));
    prefill_threads = std::max(1, std::min(prefill_threads, 8));
    if (!(little_weight > 0 && little_weight < 1)
            || !(prefill_little_weight > 0
                 && prefill_little_weight < 1)) {
        std::fprintf(stderr, "little weight must be in (0,1)\n");
        return 2;
    }
    bool pinned = false;
    {
        // Separate decode/prefill profiles per scheme, weighted
        // big+little shares, hard affinity, never equal split.
        // Audit configurations: 2, 4, 6, 8 workers.
        const tucy::WorkScheme schemes[4] = {
            tucy::WorkScheme::N9, tucy::WorkScheme::I4,
            tucy::WorkScheme::I8, tucy::WorkScheme::Generic};
        auto apply = [&](tucy::WorkPhase phase, int workers,
                         double lw) {
            for (auto sc : schemes) {
                tucy::WorkerProfile profile;
#if defined(__linux__)
                if (sysconf(_SC_NPROCESSORS_ONLN) == 8
                        && (workers == 2 || workers == 4
                            || workers == 6 || workers == 8))
                    profile = tucy::phone_worker_profile(workers, lw);
                else
#endif
                {
                    // Non-audit counts on an 8-core phone still
                    // never split equally.
#if defined(__linux__)
                    if (sysconf(_SC_NPROCESSORS_ONLN) == 8
                            && workers > 2) {
                        for (int i = 0; i < workers; i++) {
                            profile.weights.push_back(
                                i < 2 ? 1.0 : lw);
                            profile.cores.push_back(
                                i < 2 ? 6 + i : i - 2);
                        }
                    } else
#endif
                    {
                        profile.weights.assign(
                            (size_t) workers, 1.0);
                        profile.cores.assign(
                            (size_t) workers, -1);
                    }
                }
                tucy::set_quant_worker_profile(phase, sc, profile);
            }
        };
        apply(tucy::WorkPhase::Decode, threads, little_weight);
        apply(tucy::WorkPhase::Prefill, prefill_threads,
              prefill_little_weight);
        pinned = pin_cores(2);
    }

    try {
        auto t0 = Clock::now();
        tucy::Model model = tucy::load(path);
        auto t1 = Clock::now();
        uint64_t resident_before = model.resident_bytes;
        tucy::Graph graph(model, tucy::Config::real());
        graph.set_fast_kernels(true);
        uint64_t precomp = graph.precompute_conditioning();
        uint64_t freed = graph.drop_conditioning_heads(model);
        uint64_t arena = 0;
        try {
            arena = graph.repack_execution_order(model);
        } catch (const std::bad_alloc &) {
            std::fprintf(stderr, "arena repack skipped (memory)\n");
        }
        auto t2 = Clock::now();
        std::printf(
            "{\"event\":\"loaded\",\"load_secs\":%.3f,"
            "\"precompute_secs\":%.3f,\"resident_bytes\":%llu,"
            "\"resident_before_drop\":%llu,\"precompute_bytes\":%llu,"
            "\"conditioning_freed_bytes\":%llu,\"threads\":%d,"
            "\"prefill_threads\":%d,\"little_weight\":%.3f,"
            "\"prefill_little_weight\":%.3f,"
            "\"pinned_big_first\":%s,\"arena_bytes\":%llu,"
            "\"prompt_tokens\":%zu}\n",
            secs(t0, t1), secs(t1, t2),
            (unsigned long long) model.resident_bytes,
            (unsigned long long) resident_before,
            (unsigned long long) precomp,
            (unsigned long long) freed, threads, prefill_threads,
            little_weight, prefill_little_weight,
            pinned ? "true" : "false",
            (unsigned long long) arena, kPrompt.size());
        std::fflush(stdout);

        std::vector<float> last, step;
        std::vector<int64_t> one{0};
        for (int64_t loops : {1, 2, 4}) {
            auto cache = graph.make_cache(loops);
            graph.reserve_cache(cache, (int64_t) kPrompt.size()
                                           + max_new + 1);
            graph.reset_stats();
            tucy::reset_quant_stats();
            tucy::reset_work_steal_stats();
            graph.set_profile_enabled(true);
            graph.reset_profile();
            auto p0 = Clock::now();
            // Prefill needs only the last position's logits
            // (logits=1): one lm_head row, not seq rows.
            graph.forward_into(kPrompt, cache, 1, last);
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
                one[0] = generated.back();
                graph.forward_into(one, cache, 1, step);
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
                "\"layer_ns\":%llu,\"gdp_ns\":%llu,\"attn_ns\":%llu,"
                "\"mlp_ns\":%llu,\"cond_ns\":%llu,\"embed_ns\":%llu,"
                "\"forward_calls\":%llu,\"forward_tokens\":%llu,"
                "\"quant_calls\":%llu,\"quant_bytes\":%llu,"
                "\"quant_ns\":%llu,\"quantize_ns\":%llu,"
                "\"quant_decode_calls\":%llu,"
                "\"quant_prefill_calls\":%llu,"
                "\"wait_fraction\":%.4f,\"steal_count\":%llu,"
                "\"steal_bytes\":%llu,\"affinity_failures\":%llu,"
                "\"worker_cores_actual\":[%d,%d,%d,%d,%d,%d,%d,%d],"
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
                (unsigned long long) graph.stats().layer_ns,
                (unsigned long long) graph.stats().gdp_ns,
                (unsigned long long) graph.stats().attn_ns,
                (unsigned long long) graph.stats().mlp_ns,
                (unsigned long long) graph.stats().cond_ns,
                (unsigned long long) graph.stats().embed_ns,
                (unsigned long long) graph.stats().forward_calls,
                (unsigned long long) graph.stats().forward_tokens,
                (unsigned long long) tucy::quant_stats().calls,
                (unsigned long long) tucy::quant_stats().bytes,
                (unsigned long long) tucy::quant_stats().ns,
                (unsigned long long) tucy::quant_stats().quantize_ns,
                (unsigned long long) tucy::quant_stats().decode_calls,
                (unsigned long long) tucy::quant_stats().prefill_calls,
                graph.profile().wait_fraction(),
                (unsigned long long) tucy::work_steal_stats().count,
                (unsigned long long) tucy::work_steal_stats().bytes,
                (unsigned long long)
                    tucy::work_steal_stats().affinity_failures,
                graph.profile().worker_core_actual[0],
                graph.profile().worker_core_actual[1],
                graph.profile().worker_core_actual[2],
                graph.profile().worker_core_actual[3],
                graph.profile().worker_core_actual[4],
                graph.profile().worker_core_actual[5],
                graph.profile().worker_core_actual[6],
                graph.profile().worker_core_actual[7],
                ids_json(generated).c_str());
            graph.set_profile_enabled(false);
            std::fflush(stdout);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "tucy phone test failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
