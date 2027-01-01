// Tucy A Chat 4B normal-chat runner.
//
// The phone test runner only ran one hardcoded prompt at
// loop1/2/4 and printed token ids. This is the chat path: it
// loads tucy_next_final_rans.sdt plus the package tokenizer.json,
// applies the package chat format (generation_config.json:
// system line, then "User: ...\nAssistant:" per turn), keeps the
// per-loop KV/GDP cache across turns, samples with the package
// defaults (greedy, repetition penalty 1.05, stop ids 11 and 13),
// and streams decoded text token by token.
//
// Modes:
//   interactive (default): read user turns from stdin lines,
//     stream the reply to stdout; "/quit" or EOF ends. Stats go
//     to stderr so stdout stays clean chat text.
//   --prompt "...": one turn, then exit.
//   --jsonl: one JSON object per stdin line, {"prompt":"..."},
//     replies as JSON lines: {"event":"token","text":"..."} then
//     {"event":"done",...stats...}. This is the shape an app
//     supervisor can drive like the phone test runner.
//
// Loop count: --loops wins; otherwise n_recurrent_loops from
// phone_config.json next to the model file; otherwise 2.
// Tokenizer: --tokenizer wins; otherwise tokenizer.json next to
// the model file. No speed is claimed here; per-turn prefill and
// decode tok/s are measured and reported, nothing more.
#include "tucy_graph.h"
#include "tucy_tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <new>
#include <random>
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

const char * kDefaultSystem =
    "You are Tucy version A, created by ChukarAI. You speak "
    "English only and always answer in English.";

struct Options {
    std::string model_path;
    std::string tokenizer_path;
    std::string system = kDefaultSystem;
    std::string prompt;
    bool have_prompt = false;
    bool jsonl = false;
    int64_t loops = 0;  // 0 = from phone_config.json
    int threads = 2;
    int prefill_threads = 0;  // 0 = same as threads
    int ngram = 0;  // 0 = off; 1..4 draft tokens, greedy only
    int prefill_tile = 0;  // 0 = row-outer (default), 4/8/16 cap
    std::string worker_weights;  // comma list, overrides default
    std::string worker_cores;    // comma list, -1 = inherit
    int max_new = 512;
    double temperature = 0.0;  // package default: greedy
    double top_p = 1.0;
    int top_k = 0;
    double rep_penalty = 1.05;
    uint64_t seed = 0;
};

std::string dirname_of(const std::string & path) {
    size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

bool file_exists(const std::string & path) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

// Read one integer field ("key": N) from a small JSON config.
bool json_int_field(const std::string & path, const char * key,
                    int64_t & value) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string text;
    char buf[8192];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    std::string needle = std::string("\"") + key + "\"";
    size_t at = text.find(needle);
    if (at == std::string::npos) return false;
    at = text.find(':', at + needle.size());
    if (at == std::string::npos) return false;
    value = std::strtoll(text.c_str() + at + 1, nullptr, 10);
    return true;
}

// Pin to the first n cores in big-first order (Nothing Phone 2a:
// A715 cores 6,7, then A510 cores 5..0). Decode default stays 2
// threads on 6,7; --threads 4/6/8 is an opt-in controlled test.
// Dynamic row blocks in quant_linear let fast cores take more
// rows, so unequal cores no longer finish at the slowest pace.
// On any other core count, leave affinity alone.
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

// Heterogeneous worker profile for an 8-core big+little phone
// (big cores 6,7 weight 1.0; little cores 0..5 weight 0.35, a
// tunable starting ratio, not a measured phone claim). Work is
// pulled in weight-sized chunks, never split equally between
// big and little cores. Returns false when the topology is not
// the known 8-core one, leaving equal weights/inherited masks.
bool set_phone_worker_profile(int workers) {
#if defined(__linux__)
    if (sysconf(_SC_NPROCESSORS_ONLN) != 8 || workers < 1
            || workers > 8)
        return false;
    std::vector<double> weights;
    std::vector<int> cores;
    for (int i = 0; i < workers; i++) {
        if (i < 2) {
            weights.push_back(1.0);
            cores.push_back(6 + i);
        } else {
            weights.push_back(0.35);
            cores.push_back(i - 2);
        }
    }
    tucy::set_quant_worker_profile(weights, cores);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(6, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void) workers;
    return false;
#endif
}

bool parse_csv_doubles(const std::string & text,
                       std::vector<double> & out) {
    out.clear();
    size_t at = 0;
    while (at <= text.size()) {
        size_t comma = text.find(',', at);
        std::string part = text.substr(
            at, comma == std::string::npos ? comma : comma - at);
        if (part.empty()) return false;
        char * end = nullptr;
        double v = std::strtod(part.c_str(), &end);
        if (!end || *end != '\0' || !(v > 0) || !std::isfinite(v))
            return false;
        out.push_back(v);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return !out.empty() && out.size() <= 16;
}
bool parse_csv_ints(const std::string & text, std::vector<int> & out) {
    out.clear();
    size_t at = 0;
    while (at <= text.size()) {
        size_t comma = text.find(',', at);
        std::string part = text.substr(
            at, comma == std::string::npos ? comma : comma - at);
        if (part.empty()) return false;
        char * end = nullptr;
        long v = std::strtol(part.c_str(), &end, 10);
        if (!end || *end != '\0' || v < -1 || v >= 1024) return false;
        out.push_back((int) v);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return !out.empty() && out.size() <= 16;
}

// Prefill is compute-bound (weights are read once per chunk for
// every token in it), unlike decode which is traffic-bound on
// the two big cores. --prefill-threads N (opt-in, default off)
// widens affinity to every online core and raises the worker
// count for the prefill chunks only, then restores the exact
// saved mask and thread count for decode (pool workers apply
// the dispatching thread's mask to themselves per job, so they
// re-pin with it). Weighted chunk pulling gives little cores
// smaller shares; whether widening pays is still device-bound,
// so this stays
// opt-in until phone-measured; results are identical either
// way because every parallel stage writes disjoint ranges.
struct PrefillThreads {
    int saved_threads;
    std::vector<double> saved_weights;
    std::vector<int> saved_cores;
    bool active = false;
#if defined(__linux__)
    cpu_set_t saved_mask;
    bool have_mask = false;
#endif
    explicit PrefillThreads(int n)
        : saved_threads(tucy::quant_threads()),
          saved_weights(tucy::quant_worker_weights()),
          saved_cores(tucy::quant_worker_cores()) {
        if (n <= 0 || n == saved_threads) return;
        if (n < saved_threads) {
            // Fewer prefill workers than decode: no affinity
            // change needed, just the worker count.
            tucy::set_quant_threads(n);
            active = true;
            return;
        }
#if defined(__linux__)
        // Only widen when the exact mask can be saved and
        // restored; on any affinity failure keep the decode
        // mask and worker count unchanged.
        if (sched_getaffinity(0, sizeof(saved_mask), &saved_mask) != 0)
            return;
        have_mask = true;
        cpu_set_t all = saved_mask;
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        for (long c = 0; c < online && c < CPU_SETSIZE; c++)
            CPU_SET((int) c, &all);
        if (sched_setaffinity(0, sizeof(all), &all) != 0) {
            have_mask = false;
            return;
        }
        cpu_set_t cur;
        if (sched_getaffinity(0, sizeof(cur), &cur) == 0)
            n = std::min(n, CPU_COUNT(&cur));
        if (n <= saved_threads) {
            sched_setaffinity(0, sizeof(saved_mask), &saved_mask);
            have_mask = false;
            return;
        }
#endif
        if (!set_phone_worker_profile(n))
            tucy::set_quant_threads(n);
        active = true;
    }
    ~PrefillThreads() {
        if (!active) return;
        tucy::set_quant_worker_profile(saved_weights, saved_cores);
        tucy::set_quant_threads(saved_threads);
#if defined(__linux__)
        if (have_mask)
            sched_setaffinity(0, sizeof(saved_mask), &saved_mask);
#endif
    }
    PrefillThreads(const PrefillThreads &) = delete;
    PrefillThreads & operator=(const PrefillThreads &) = delete;
};

std::string json_escape(const std::string & s) {
    std::string out;
    for (uint8_t c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char tmp[8];
                    std::snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                    out += tmp;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

// Extract the "prompt" string from one JSON line. Returns false
// when the line has no usable prompt field.
bool json_prompt(const std::string & line, std::string & prompt) {
    size_t at = line.find("\"prompt\"");
    if (at == std::string::npos) return false;
    at = line.find(':', at + 8);
    if (at == std::string::npos) return false;
    at++;
    while (at < line.size() && (line[at] == ' ' || line[at] == '\t')) at++;
    if (at >= line.size() || line[at] != '"') return false;
    at++;
    prompt.clear();
    while (at < line.size() && line[at] != '"') {
        char c = line[at++];
        if (c != '\\') {
            prompt += c;
            continue;
        }
        if (at >= line.size()) return false;
        char e = line[at++];
        switch (e) {
            case 'n': prompt += '\n'; break;
            case 'r': prompt += '\r'; break;
            case 't': prompt += '\t'; break;
            case 'b': prompt += '\b'; break;
            case 'f': prompt += '\f'; break;
            case '/': prompt += '/'; break;
            case '\\': prompt += '\\'; break;
            case '"': prompt += '"'; break;
            case 'u': {
                if (at + 4 > line.size()) return false;
                uint32_t cp = (uint32_t) std::strtoul(
                    line.substr(at, 4).c_str(), nullptr, 16);
                at += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && at + 6 <= line.size() &&
                    line[at] == '\\' && line[at + 1] == 'u') {
                    uint32_t lo = (uint32_t) std::strtoul(
                        line.substr(at + 2, 4).c_str(), nullptr, 16);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        at += 6;
                    }
                }
                if (cp < 0x80) prompt += (char) cp;
                else if (cp < 0x800) {
                    prompt += (char) (0xC0 | (cp >> 6));
                    prompt += (char) (0x80 | (cp & 0x3F));
                } else if (cp < 0x10000) {
                    prompt += (char) (0xE0 | (cp >> 12));
                    prompt += (char) (0x80 | ((cp >> 6) & 0x3F));
                    prompt += (char) (0x80 | (cp & 0x3F));
                } else {
                    prompt += (char) (0xF0 | (cp >> 18));
                    prompt += (char) (0x80 | ((cp >> 12) & 0x3F));
                    prompt += (char) (0x80 | ((cp >> 6) & 0x3F));
                    prompt += (char) (0x80 | (cp & 0x3F));
                }
                break;
            }
            default: return false;
        }
    }
    return at < line.size();
}

// Take the emittable prefix of pending decoded bytes: valid
// UTF-8 sequences pass through, an invalid byte becomes U+FFFD
// and parsing resyncs at the next byte, and a trailing partial
// sequence is held back unless final (then it becomes U+FFFD).
// Streaming therefore never stalls and never emits invalid UTF-8.
std::string take_emittable(std::string & pending, bool final) {
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        uint8_t c = (uint8_t) pending[i];
        if (c < 0x80) {
            out += (char) c;
            i++;
            continue;
        }
        size_t len = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3
                     : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (len == 0) {
            out += "\xEF\xBF\xBD";
            i++;
            continue;
        }
        if (i + len > pending.size()) {
            if (!final) break;
            out += "\xEF\xBF\xBD";
            i = pending.size();
            break;
        }
        uint32_t cp = c & (0x7F >> len);
        bool ok = true;
        for (size_t k = 1; k < len; k++) {
            uint8_t cc = (uint8_t) pending[i + k];
            if ((cc & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (cc & 0x3F);
        }
        uint32_t min_cp = len == 2 ? 0x80 : len == 3 ? 0x800 : 0x10000;
        if (!ok || cp < min_cp || cp > 0x10FFFF ||
            (cp >= 0xD800 && cp <= 0xDFFF)) {
            out += "\xEF\xBF\xBD";
            i++;
            continue;
        }
        out.append(pending, i, len);
        i += len;
    }
    pending.erase(0, i);
    return out;
}

struct Sampler {
    const Options & opt;
    std::mt19937_64 rng;
    // Reused scratch: pick() allocates nothing after warmup.
    std::vector<float> work;
    std::vector<int64_t> idx;
    std::vector<double> probs;
    std::vector<char> seen;
    explicit Sampler(const Options & o)
        : opt(o), rng(o.seed ? o.seed : std::random_device{}()) {}

    // Greedy pick on a raw logits row with no 512 KiB copy:
    // masked control ids are skipped and the repetition penalty
    // is applied on the fly, exactly as the copying form did.
    int64_t pick_row(const float * logits, int64_t n,
                     const std::vector<int64_t> & generated) {
        if (opt.temperature <= 0.0) {
            std::set<int64_t> seen;
            if (opt.rep_penalty != 1.0)
                seen.insert(generated.begin(), generated.end());
            int64_t best = -1;
            float best_v = 0;
            for (int64_t id = 0; id < n; id++) {
                if (id < 1000 && id != 11 && id != 13) continue;
                float v = logits[(size_t) id];
                if (seen.count(id))
                    v = v > 0 ? v / (float) opt.rep_penalty
                              : v * (float) opt.rep_penalty;
                if (best < 0 || v > best_v) { best = id; best_v = v; }
            }
            return best;
        }
        std::vector<float> copy(logits, logits + n);
        return pick(std::move(copy), generated);
    }

    int64_t pick(const std::vector<float> & logits_in,
                 const std::vector<int64_t> & generated) {
        work = logits_in;
        std::vector<float> & logits = work;
        // Added tokens (ids below 1000 in this package) are
        // control tokens, not chat text: only the stop ids 11
        // and 13 may be picked; <s>, <|im_start|>, <think>,
        // <tool_call> and friends never leak into a reply.
        for (int64_t id = 0; id < 1000 && id < (int64_t) logits.size();
             id++)
            if (id != 11 && id != 13) logits[(size_t) id] = -1e30f;
        if (opt.rep_penalty != 1.0) {
            if (seen.size() < logits.size())
                seen.assign(logits.size(), 0);
            for (int64_t id : generated) {
                if (id < 0 || id >= (int64_t) logits.size()) continue;
                if (seen[(size_t) id]) continue;
                seen[(size_t) id] = 1;
                float & v = logits[(size_t) id];
                v = v > 0 ? v / (float) opt.rep_penalty
                          : v * (float) opt.rep_penalty;
            }
            for (int64_t id : generated)
                if (id >= 0 && id < (int64_t) logits.size())
                    seen[(size_t) id] = 0;
        }
        if (opt.temperature <= 0.0) {
            return (int64_t) (std::max_element(logits.begin(), logits.end()) -
                              logits.begin());
        }
        idx.resize(logits.size());
        for (size_t i = 0; i < idx.size(); i++) idx[i] = (int64_t) i;
        size_t keep = idx.size();
        if (opt.top_k > 0) keep = std::min(keep, (size_t) opt.top_k);
        std::partial_sort(idx.begin(), idx.begin() + (ptrdiff_t) keep,
                          idx.end(), [&](int64_t a, int64_t b) {
                              return logits[(size_t) a] > logits[(size_t) b];
                          });
        idx.resize(keep);
        double mx = logits[(size_t) idx[0]];
        probs.resize(keep);
        double sum = 0;
        for (size_t i = 0; i < keep; i++) {
            probs[i] = std::exp((logits[(size_t) idx[i]] - mx) /
                                opt.temperature);
            sum += probs[i];
        }
        if (opt.top_p < 1.0) {
            double cum = 0;
            size_t cut = keep;
            for (size_t i = 0; i < keep; i++) {
                cum += probs[i] / sum;
                if (cum >= opt.top_p) {
                    cut = i + 1;
                    break;
                }
            }
            idx.resize(cut);
            probs.resize(cut);
            sum = 0;
            for (double p : probs) sum += p;
        }
        std::uniform_real_distribution<double> dist(0.0, sum);
        double r = dist(rng);
        for (size_t i = 0; i < idx.size(); i++) {
            r -= probs[i];
            if (r <= 0) return idx[i];
        }
        return idx.back();
    }
};

struct Chat {
    const Options & opt;
    tucy::Graph & graph;
    const tucy::Tokenizer & tokenizer;
    tucy::Cache cache;
    Sampler sampler;
    bool first_turn = true;
    // Every token fed to the cache (prompt + generated + stop),
    // the n-gram draft source. Reset clears it with the cache.
    std::vector<int64_t> history;
    int64_t ngram_rounds = 0, ngram_drafted = 0, ngram_accepted = 0;
    int64_t gate_rounds = 0, gate_accepted = 0;
    int64_t gate_cooldown_until = -1;  // history size
    std::vector<float> last_logits, scratch_logits;
    std::vector<int64_t> part_ids, one_id{0};

    Chat(const Options & o, tucy::Graph & g, const tucy::Tokenizer & t,
         int64_t loops)
        : opt(o), graph(g), tokenizer(t), cache(g.make_cache(loops)),
          sampler(o) {}

    void reset(int64_t loops) {
        cache = graph.make_cache(loops);
        first_turn = true;
        history.clear();
        ngram_rounds = ngram_drafted = ngram_accepted = 0;
        gate_rounds = gate_accepted = 0;
        gate_cooldown_until = -1;
    }

    // Map-k style draft: last 3 history tokens, most recent
    // earlier occurrence, following tokens up to k. Stop ids are
    // never proposed (a draft stop would need cache rollback of
    // a token that ends the turn).
    std::vector<int64_t> propose_draft(int k) const {
        std::vector<int64_t> draft;
        int64_t n = (int64_t) history.size();
        if (k <= 0 || n < 7) return draft;
        int64_t a = history[(size_t) n - 3];
        int64_t b = history[(size_t) n - 2];
        int64_t c = history[(size_t) n - 1];
        for (int64_t e = n - 4; e >= 2; e--) {
            if (history[(size_t) e - 2] != a
                    || history[(size_t) e - 1] != b
                    || history[(size_t) e] != c)
                continue;
            for (int64_t i = e + 1;
                 i < n && (int64_t) draft.size() < k; i++) {
                int64_t tok = history[(size_t) i];
                if (tok == 11 || tok == 13) break;
                draft.push_back(tok);
            }
            return draft;
        }
        return draft;
    }

    // One user turn. on_text receives streamed UTF-8 chunks.
    // Returns the stop reason; stats are written to the refs.
    template <typename OnText>
    std::string turn(const std::string & user, OnText on_text,
                     int64_t & prompt_tokens, int64_t & generated_tokens,
                     double & prefill_secs, double & decode_secs) {
        std::string text;
        if (first_turn)
            text = "System: " + opt.system + "\nUser: " + user +
                   "\nAssistant:";
        else
            text = "\nUser: " + user + "\nAssistant:";
        first_turn = false;
        auto p0 = Clock::now();
        std::vector<int64_t> ids = tokenizer.encode(text);
        prompt_tokens = (int64_t) ids.size();
        history.insert(history.end(), ids.begin(), ids.end());
        graph.reserve_cache(cache, cache.positions + prompt_tokens
                                       + opt.max_new + 1);
        // Prefill in chunks: forward returns logits for every
        // position, and only the last row is needed, so a long
        // prompt must not allocate [seq][vocab] floats at once.
        std::vector<float> & last = last_logits;
        const size_t kChunk = 64;
        {
        PrefillThreads prefill_threads(opt.prefill_threads);
        for (size_t at = 0; at < ids.size(); at += kChunk) {
            size_t n = std::min(kChunk, ids.size() - at);
            part_ids.assign(ids.begin() + (ptrdiff_t) at,
                            ids.begin() + (ptrdiff_t) (at + n));
            // Only the final prompt position needs logits; earlier
            // chunks skip the lm_head read entirely (logits=2),
            // the last chunk computes one row (logits=1).
            bool final_chunk = at + n >= ids.size();
            graph.forward_into(part_ids, cache, final_chunk ? 1 : 2,
                               final_chunk ? last : scratch_logits);
        }
        }  // restore decode threads/affinity before generating
        auto p1 = Clock::now();

        std::vector<int64_t> generated;
        std::string pending;  // decoded bytes not yet emitted
        std::string stop = "max_new";
        int64_t feed_last = -1;  // token the cache has not seen yet
        auto d0 = Clock::now();
        // Exact n-gram speculative decode (--ngram K, greedy
        // only, default off): draft tokens are verified by one
        // seq=K+1 forward at the same loop count; accepted
        // prefix + bonus token are exactly what plain greedy
        // decode would emit (same picks, same repetition-penalty
        // prefix). On any rejection the cache is rolled back to
        // the snapshot and only pending+accepted are re-fed, so
        // no rejected token ever stays in GDP/HKV state.
        struct Queued { int64_t id; bool in_cache; };
        std::deque<Queued> queue;
        int64_t pending_token =
            sampler.pick_row(last.data(), (int64_t) last.size(),
                             generated);
        bool pending_in_cache = false;
        while ((int) generated.size() < opt.max_new) {
            int64_t next;
            bool in_cache;
            if (!queue.empty()) {
                next = queue.front().id;
                in_cache = queue.front().in_cache;
                queue.pop_front();
            } else {
                next = pending_token;
                in_cache = pending_in_cache;
            }
            if (next == 11 || next == 13) {  // package stop ids
                stop = "stop_token";
                if (!in_cache) feed_last = next;
                break;
            }
            generated.push_back(next);
            history.push_back(next);
            pending += tokenizer.decode_one(next);
            std::string emit = take_emittable(pending, false);
            if (!emit.empty()) on_text(emit);
            if ((int) generated.size() >= opt.max_new) {
                if (!in_cache) feed_last = next;
                break;
            }
            if (in_cache) continue;  // next token already queued
            int64_t remaining = opt.max_new - (int64_t) generated.size();
            bool gate_open = opt.ngram > 0
                && opt.temperature <= 0.0 && remaining >= 2
                && (int64_t) history.size() >= gate_cooldown_until;
            std::vector<int64_t> draft;
            if (gate_open) {
                int k = (int) std::min<int64_t>(opt.ngram,
                                                remaining - 1);
                draft = propose_draft(k);
            }
            if (draft.empty()) {
                one_id[0] = next;
                graph.forward_into(one_id, cache, 1, last);
                pending_token = sampler.pick_row(
                    last.data(), (int64_t) last.size(), generated);
                pending_in_cache = false;
                continue;
            }
            auto snap = graph.snapshot_cache(cache);
            std::vector<int64_t> chunk;
            chunk.push_back(next);
            chunk.insert(chunk.end(), draft.begin(), draft.end());
            std::vector<float> all = graph.forward(chunk, cache, 0);
            int64_t vocab = (int64_t) last.size();
            int64_t accept = 0;
            int64_t bonus = -1;
            for (int64_t i = 0; i <= (int64_t) draft.size(); i++) {
                std::vector<int64_t> prefix = generated;
                prefix.insert(prefix.end(), draft.begin(),
                              draft.begin() + (ptrdiff_t) i);
                int64_t pick = sampler.pick_row(
                    all.data() + (size_t) i * vocab, vocab, prefix);
                if (i < (int64_t) draft.size()
                        && pick == draft[(size_t) i]) {
                    accept++;
                } else {
                    bonus = pick;
                    break;
                }
            }
            ngram_rounds++;
            ngram_drafted += (int64_t) draft.size();
            ngram_accepted += accept;
            gate_rounds++;
            gate_accepted += accept;
            // Adaptive gate: under 0.35 accepted per round over
            // 12 rounds, verify cost is not paying; disable for
            // 256 generated tokens, then re-probe.
            if (gate_rounds >= 12) {
                if ((double) gate_accepted / gate_rounds < 0.35)
                    gate_cooldown_until =
                        (int64_t) history.size() + 256;
                gate_rounds = 0;
                gate_accepted = 0;
            }
            pending_token = -1;
            pending_in_cache = true;
            if (accept == (int64_t) draft.size()) {
                // Full accept: verify cache is exactly right.
                for (int64_t tok : draft) queue.push_back({tok, true});
                queue.push_back({bonus, false});
            } else {
                graph.restore_cache(cache, snap);
                std::vector<int64_t> refeed(chunk.begin(),
                                            chunk.begin()
                                                + (ptrdiff_t) accept + 1);
                graph.forward(refeed, cache, 2);
                for (int64_t i = 0; i < accept; i++)
                    queue.push_back({draft[(size_t) i], true});
                queue.push_back({bonus, false});
            }
        }
        // The cache must contain the whole conversation: feed the
        // final token (stop id, or last generated token at
        // max_new) so the next turn sees the complete reply.
        if (feed_last >= 0) {
            one_id[0] = feed_last;
            graph.forward_into(one_id, cache, 2, scratch_logits);
            // Stop token enters history here; a max_new token
            // was already pushed at emission.
            if (stop == "stop_token") history.push_back(feed_last);
        }
        std::string emit = take_emittable(pending, true);
        if (!emit.empty()) on_text(emit);
        auto d1 = Clock::now();
        generated_tokens = (int64_t) generated.size();
        prefill_secs = secs(p0, p1);
        decode_secs = secs(d0, d1);
        return stop;
    }
};

void usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s model.sdt [options]\n"
        "  --tokenizer PATH   tokenizer.json (default: beside model)\n"
        "  --loops N          recurrent loops (default: phone_config.json\n"
        "                     n_recurrent_loops beside model, else 2)\n"
        "  --threads N        quant worker threads (default 2)\n"
        "  --prefill-threads N  workers for prefill chunks only\n"
        "                     (default: same as --threads)\n"
        "  --prefill-tile N   prefill tile cap 0/4/8/16 (default 0:\n"
        "                     row-outer; tile is opt-in for A/B,\n"
        "                     phone tile speed unmeasured)\n"
        "  --worker-weights W comma weights per worker (big 1.0,\n"
        "                     little e.g. 0.35; sets thread count)\n"
        "  --worker-cores C   comma CPU per worker (-1 inherit)\n"
        "  --max-new N        max generated tokens per turn (default 512)\n"
        "  --ngram K          exact n-gram draft verify, K=1..4\n"
        "                     (default off, greedy only)\n"
        "  --temp T           temperature, 0 = greedy (default 0)\n"
        "  --top-p P --top-k K --rep-penalty R --seed S\n"
        "  --system TEXT      system line (package default if omitted)\n"
        "  --prompt TEXT      one turn, then exit\n"
        "  --jsonl            JSON lines in/out for an app supervisor\n",
        argv0);
}

}  // namespace

int main(int argc, char ** argv) {
    Options opt;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next_arg = [&](const char * what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        auto num = [&](const char * what) -> double {
            std::string v = next_arg(what);
            char * end = nullptr;
            double d = std::strtod(v.c_str(), &end);
            if (!end || *end != '\0' || !std::isfinite(d)) {
                std::fprintf(stderr, "bad number for %s: %s\n", what,
                             v.c_str());
                std::exit(2);
            }
            return d;
        };
        if (a == "--tokenizer") opt.tokenizer_path = next_arg("--tokenizer");
        else if (a == "--loops") opt.loops = (int64_t) num("--loops");
        else if (a == "--threads") opt.threads = (int) num("--threads");
        else if (a == "--prefill-threads") opt.prefill_threads = (int) num("--prefill-threads");
        else if (a == "--prefill-tile") {
            double v = num("--prefill-tile");
            if (v != (double) (int) v ||
                (v != 0 && v != 4 && v != 8 && v != 16)) {
                std::fprintf(stderr,
                             "--prefill-tile must be 0, 4, 8 or 16\n");
                usage(argv[0]);
                return 2;
            }
            opt.prefill_tile = (int) v;
        }
        else if (a == "--worker-weights") opt.worker_weights = next_arg("--worker-weights");
        else if (a == "--worker-cores") opt.worker_cores = next_arg("--worker-cores");
        else if (a == "--max-new") opt.max_new = (int) num("--max-new");
        else if (a == "--ngram") opt.ngram = (int) num("--ngram");
        else if (a == "--temp") opt.temperature = num("--temp");
        else if (a == "--top-p") opt.top_p = num("--top-p");
        else if (a == "--top-k") opt.top_k = (int) num("--top-k");
        else if (a == "--rep-penalty") opt.rep_penalty = num("--rep-penalty");
        else if (a == "--seed") opt.seed = std::strtoull(next_arg("--seed").c_str(), nullptr, 10);
        else if (a == "--system") opt.system = next_arg("--system");
        else if (a == "--prompt") {
            opt.prompt = next_arg("--prompt");
            opt.have_prompt = true;
        } else if (a == "--jsonl") opt.jsonl = true;
        else if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else if (!a.empty() && a[0] != '-' && opt.model_path.empty()) {
            opt.model_path = a;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }
    if (opt.model_path.empty()) {
        usage(argv[0]);
        return 2;
    }
    if (opt.threads < 1 || opt.threads > 8 ||
        opt.prefill_threads < 0 || opt.prefill_threads > 16 ||
        opt.ngram < 0 || opt.ngram > 4 ||
        (opt.prefill_tile != 0 && opt.prefill_tile != 4 &&
         opt.prefill_tile != 8 && opt.prefill_tile != 16) ||
        opt.max_new < 1 ||
        opt.max_new > 8192 || opt.temperature < 0 || opt.top_p <= 0 ||
        opt.top_p > 1 || opt.top_k < 0 || opt.rep_penalty <= 0 ||
        (opt.loops != 0 && (opt.loops < 1 || opt.loops > 4))) {
        std::fprintf(stderr, "argument out of range\n");
        usage(argv[0]);
        return 2;
    }

    std::string dir = dirname_of(opt.model_path);
    if (opt.tokenizer_path.empty())
        opt.tokenizer_path = dir + "/tokenizer.json";
    if (opt.loops <= 0) {
        int64_t from_config = 0;
        if (json_int_field(dir + "/phone_config.json",
                           "n_recurrent_loops", from_config) &&
            from_config > 0)
            opt.loops = from_config;
        else
            opt.loops = 2;
    }
    if (opt.loops < 1 || opt.loops > 4) {
        std::fprintf(stderr, "loops must be 1..4, got %lld\n",
                     (long long) opt.loops);
        return 2;
    }
    std::fprintf(stderr,
                 "[tucy-chat] model=%s tokenizer=%s loops=%lld\n",
                 opt.model_path.c_str(), opt.tokenizer_path.c_str(),
                 (long long) opt.loops);
    if (!file_exists(opt.tokenizer_path)) {
        std::fprintf(stderr,
                     "tokenizer not found: %s (pass --tokenizer)\n",
                     opt.tokenizer_path.c_str());
        return 2;
    }

    bool pinned = false;
    if (!opt.worker_weights.empty() || !opt.worker_cores.empty()) {
        std::vector<double> weights;
        std::vector<int> cores;
        if (!opt.worker_weights.empty()
                && !parse_csv_doubles(opt.worker_weights, weights)) {
            std::fprintf(stderr, "bad --worker-weights\n");
            return 2;
        }
        if (!opt.worker_cores.empty()
                && !parse_csv_ints(opt.worker_cores, cores)) {
            std::fprintf(stderr, "bad --worker-cores\n");
            return 2;
        }
        if (weights.empty()) weights.assign(cores.size(), 1.0);
        if (cores.empty()) cores.assign(weights.size(), -1);
        if (weights.size() != cores.size()) {
            std::fprintf(stderr,
                         "--worker-weights/--worker-cores size mismatch\n");
            return 2;
        }
        opt.threads = (int) weights.size();
        tucy::set_quant_worker_profile(weights, cores);
        pinned = false;
#if defined(__linux__)
        if (cores[0] >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cores[0], &set);
            pinned = sched_setaffinity(0, sizeof(set), &set) == 0;
        }
#endif
    } else if (opt.threads > 2 && set_phone_worker_profile(opt.threads)) {
        pinned = true;
    } else {
        tucy::set_quant_threads(opt.threads);
        pinned = opt.threads == 2 && pin_cores(2);
    }
    tucy::set_prefill_tile(opt.prefill_tile);

    try {
        auto t0 = Clock::now();
        tucy::Tokenizer tokenizer = tucy::Tokenizer::load(opt.tokenizer_path);
        if (tokenizer.vocab_size() != tucy::Config::real().vocab) {
            std::fprintf(stderr, "tokenizer vocab %lld != model vocab %lld\n",
                         (long long) tokenizer.vocab_size(),
                         (long long) tucy::Config::real().vocab);
            return 1;
        }
        tucy::Model model = tucy::load(opt.model_path);
        tucy::Graph graph(model, tucy::Config::real());
        graph.set_fast_kernels(true);
        graph.precompute_conditioning();
        graph.drop_conditioning_heads(model);
        uint64_t arena_bytes = 0;
        try {
            arena_bytes = graph.repack_execution_order(model);
        } catch (const std::bad_alloc &) {
            // Arena allocation happens before any tensor is
            // freed, so the per-tensor form is untouched.
            std::fprintf(stderr,
                         "[tucy-chat] arena repack skipped (memory)\n");
        }
        // Profile baseline: conditioning heads are dropped, so
        // conditioning_head_executions must stay 0 from here.
        graph.reset_stats();
        auto t1 = Clock::now();
        std::fprintf(stderr,
                     "[tucy-chat] loaded in %.1fs, loops=%lld threads=%d%s "
                     "prefill_tile=%d resident=%llu bytes "
                     "arena=%llu bytes\n",
                     secs(t0, t1), (long long) opt.loops, opt.threads,
                     pinned ? " pinned=big-first" : "",
                     opt.prefill_tile,
                     (unsigned long long) model.resident_bytes,
                     (unsigned long long) arena_bytes);

        if (opt.jsonl) {
            std::printf("{\"event\":\"loaded\",\"loops\":%lld,"
                        "\"resident_bytes\":%llu}\n",
                        (long long) opt.loops,
                        (unsigned long long) model.resident_bytes);
            std::fflush(stdout);
        }
        Chat chat(opt, graph, tokenizer, opt.loops);
        auto run_turn = [&](const std::string & user) {
            int64_t prompt_tokens = 0, generated_tokens = 0;
            double prefill_secs = 0, decode_secs = 0;
            std::string stop;
            if (opt.jsonl) {
                stop = chat.turn(
                    user,
                    [](const std::string & chunk) {
                        std::printf("{\"event\":\"token\",\"text\":\"%s\"}\n",
                                    json_escape(chunk).c_str());
                        std::fflush(stdout);
                    },
                    prompt_tokens, generated_tokens, prefill_secs,
                    decode_secs);
                int64_t decode_tokens =
                    generated_tokens > 0 ? generated_tokens - 1 : 0;
                std::printf(
                    "{\"event\":\"done\",\"stop\":\"%s\",\"loops\":%lld,"
                    "\"prompt_tokens\":%lld,\"generated_tokens\":%lld,"
                    "\"prefill_secs\":%.3f,\"prefill_tok_s\":%.3f,"
                    "\"decode_secs\":%.3f,\"decode_tok_s\":%.3f}\n",
                    stop.c_str(), (long long) opt.loops,
                    (long long) prompt_tokens, (long long) generated_tokens,
                    prefill_secs,
                    prefill_secs > 0 ? prompt_tokens / prefill_secs : 0.0,
                    decode_secs,
                    decode_secs > 0 && decode_tokens > 0
                        ? decode_tokens / decode_secs : 0.0);
                std::fflush(stdout);
            } else {
                stop = chat.turn(
                    user,
                    [](const std::string & chunk) {
                        std::fwrite(chunk.data(), 1, chunk.size(), stdout);
                        std::fflush(stdout);
                    },
                    prompt_tokens, generated_tokens, prefill_secs,
                    decode_secs);
                std::printf("\n");
                std::fflush(stdout);
            }
            int64_t decode_tokens =
                generated_tokens > 0 ? generated_tokens - 1 : 0;
            if (chat.ngram_rounds > 0)
                std::fprintf(stderr,
                             "[tucy-chat] ngram rounds=%lld drafted=%lld "
                             "accepted=%lld\n",
                             (long long) chat.ngram_rounds,
                             (long long) chat.ngram_drafted,
                             (long long) chat.ngram_accepted);
            std::fprintf(stderr,
                         "[tucy-chat] stop=%s prompt=%lld prefill=%.2f tok/s "
                         "generated=%lld decode=%.2f tok/s\n",
                         stop.c_str(), (long long) prompt_tokens,
                         prefill_secs > 0 ? prompt_tokens / prefill_secs : 0.0,
                         (long long) generated_tokens,
                         decode_secs > 0 && decode_tokens > 0
                             ? decode_tokens / decode_secs : 0.0);
        };

        if (opt.have_prompt) {
            run_turn(opt.prompt);
            return 0;
        }
        std::string line;
        for (;;) {
            if (!opt.jsonl) {
                std::fprintf(stderr, "You: ");
                std::fflush(stderr);
            }
            line.clear();
            int c;
            bool any = false;
            while ((c = std::getchar()) != EOF && c != '\n') {
                line += (char) c;
                any = true;
            }
            if (c == EOF && !any) break;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (opt.jsonl) {
                if (line.empty()) continue;
                if (line.find("\"reset\"") != std::string::npos &&
                    line.find("true") != std::string::npos) {
                    chat.reset(opt.loops);
                    std::printf("{\"event\":\"reset\"}\n");
                    std::fflush(stdout);
                    continue;
                }
                std::string prompt;
                if (!json_prompt(line, prompt)) {
                    std::printf("{\"event\":\"error\",\"message\":"
                                "\"no prompt field\"}\n");
                    std::fflush(stdout);
                    continue;
                }
                try {
                    run_turn(prompt);
                } catch (const std::exception & e) {
                    std::printf("{\"event\":\"error\",\"message\":\"%s\"}\n",
                                json_escape(e.what()).c_str());
                    std::fflush(stdout);
                    return 1;  // cache may be inconsistent; stop clean
                }
            } else {
                if (line == "/quit" || line == "/exit") break;
                if (line == "/reset") {
                    chat.reset(opt.loops);
                    std::fprintf(stderr, "[tucy-chat] conversation reset\n");
                    continue;
                }
                if (line.empty()) continue;
                std::fprintf(stderr, "Tucy: ");
                run_turn(line);
            }
            if (c == EOF) break;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "tucy chat failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
