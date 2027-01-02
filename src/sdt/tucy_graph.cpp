// Tucy reference graph implementation. See tucy_graph.h.
#include "tucy_graph.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <limits>
#include <mutex>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <map>
#include <ctime>

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define TUCY_NEON_DOT 1
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#endif

namespace tucy {
namespace {
std::atomic<int> g_quant_threads{0};
std::atomic<uint64_t> g_qs_calls{0}, g_qs_bytes{0}, g_qs_ns{0},
    g_qs_quantize_ns{0}, g_qs_decode{0}, g_qs_prefill{0};
uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<
        std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Prefill tile cap; default 0 (row-outer) on every
// architecture. See set_prefill_tile in tucy_graph.h for why
// the tile is opt-in only.
std::atomic<int> g_prefill_tile{0};
// Process-wide tile decomposition counts, indexed by tile
// token count. quant_linear is a free function, so the counts
// live here and each Graph reports a delta against its own
// baseline (documented in GraphStats).
std::atomic<uint64_t> g_prefill_tiles[17] = {};

std::array<uint64_t, 17> prefill_tiles_snapshot() {
    std::array<uint64_t, 17> out{};
    for (int i = 0; i < 17; i++)
        out[(size_t) i] =
            g_prefill_tiles[i].load(std::memory_order_relaxed);
    return out;
}
// Bumped when the worker profile or thread count changes so
// the pool can cache affinity mask + per-worker cores across
// dispatches instead of a sched_getaffinity syscall plus 16
// atomic loads on every one of the ~467 dispatches per decode
// token (see run_parallel).
std::atomic<int64_t> g_profile_gen{0};
}  // namespace

void set_quant_threads(int threads) {
    g_quant_threads.store(std::max(1, std::min(threads, 16)));
    g_profile_gen.fetch_add(1, std::memory_order_relaxed);
}
int quant_threads() {
    int n = g_quant_threads.load();
    if (n > 0) return n;
    const char * env = std::getenv("TUCY_THREADS");
    n = env ? std::atoi(env) : 1;
    return std::max(1, std::min(n, 16));
}

QuantStats quant_stats() {
    QuantStats q;
    q.calls = g_qs_calls.load(std::memory_order_relaxed);
    q.bytes = g_qs_bytes.load(std::memory_order_relaxed);
    q.ns = g_qs_ns.load(std::memory_order_relaxed);
    q.quantize_ns = g_qs_quantize_ns.load(std::memory_order_relaxed);
    q.decode_calls = g_qs_decode.load(std::memory_order_relaxed);
    q.prefill_calls = g_qs_prefill.load(std::memory_order_relaxed);
    return q;
}
void reset_quant_stats() {
    g_qs_calls = 0; g_qs_bytes = 0; g_qs_ns = 0;
    g_qs_quantize_ns = 0; g_qs_decode = 0; g_qs_prefill = 0;
}
namespace {
void qs_record(const Tensor & t, int64_t seq, int64_t out,
               uint64_t t0) {
    uint64_t groups = t.n_codes / 128;
    g_qs_calls.fetch_add(1, std::memory_order_relaxed);
    g_qs_bytes.fetch_add(
        t.dual_packed && t.shape.size() == 2
            ? dual_packed_resident_bytes(out, t.shape[1])
            : t.kind == Kind::I8 ? groups * 132
            : groups * 68
                  + (t.kind == Kind::N9 ? (uint64_t) out * 2 : 0),
        std::memory_order_relaxed);
    g_qs_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    if (seq == 1) g_qs_decode.fetch_add(1, std::memory_order_relaxed);
    else g_qs_prefill.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace
void set_prefill_tile(int tile) {
    // Clamp down to the largest allowed cap not above the
    // request, so the cap is never exceeded.
    int cap = tile >= 16 ? 16 : tile >= 8 ? 8 : tile >= 4 ? 4 : 0;
    g_prefill_tile.store(cap);
}
int prefill_tile() { return g_prefill_tile.load(); }

namespace {
// Separate worker profiles per phase x scheme (Dory slice 4):
// decode/prefill and N9/I4/I8/generic each keep their own
// measured-throughput weights and hard cores.
std::atomic<double> g_worker_weights[2][4][16];
std::atomic<int> g_worker_cores[2][4][16];
std::atomic<int> g_worker_sizes[2][4];
std::atomic<int> g_decode_rows{0};  // 0 = auto per kind/arch
std::atomic<uint64_t> g_steal_count{0}, g_steal_bytes{0};
std::atomic<uint64_t> g_affinity_failures{0};
thread_local WorkPhase g_work_phase = WorkPhase::Decode;
thread_local WorkScheme g_work_scheme = WorkScheme::Generic;
struct WorkerProfileInit {
    WorkerProfileInit() {
        for (int ph = 0; ph < 2; ph++)
            for (int sc = 0; sc < 4; sc++) {
                g_worker_sizes[ph][sc].store(0);
                for (int i = 0; i < 16; i++) {
                    g_worker_weights[ph][sc][i].store(1.0);
                    g_worker_cores[ph][sc][i].store(-1);
                }
            }
    }
} g_worker_profile_init;
inline double worker_weight(WorkPhase ph, WorkScheme sc, int w) {
    if (w < 0 || w >= 16) return 1.0;
    double v = g_worker_weights[(int) ph][(int) sc][w].load(
        std::memory_order_relaxed);
    return v > 0 && std::isfinite(v) ? v : 1.0;
}
std::atomic<bool> g_any_worker_profile{false};
inline int worker_count(WorkPhase ph, WorkScheme sc) {
    int n = g_worker_sizes[(int) ph][(int) sc].load(
        std::memory_order_relaxed);
    if (n > 0) return n;
    if (!g_any_worker_profile.load(std::memory_order_relaxed))
        return quant_threads();
    // A profile exists for some phase/scheme: an unset scheme
    // must not inherit another scheme's worker count. Fall back
    // to this phase's generic profile, else serial.
    int generic = g_worker_sizes[(int) ph]
                                [(int) WorkScheme::Generic]
                      .load(std::memory_order_relaxed);
    return generic > 0 ? generic : 1;
}
struct WorkSelection {
    WorkPhase phase, prev_phase;
    WorkScheme scheme, prev_scheme;
    WorkSelection(WorkPhase ph, WorkScheme sc)
        : phase(ph), prev_phase(g_work_phase), scheme(sc),
          prev_scheme(g_work_scheme) {
        g_work_phase = ph;
        g_work_scheme = sc;
    }
    ~WorkSelection() {
        g_work_phase = prev_phase;
        g_work_scheme = prev_scheme;
    }
};
}  // namespace

void set_quant_worker_profile(WorkPhase phase, WorkScheme scheme,
                              WorkerProfile profile) {
    int ph = (int) phase, sc = (int) scheme;
    size_t n = std::min<size_t>(profile.weights.size(), 16);
    for (int i = 0; i < 16; i++) {
        double w = i < (int) n ? profile.weights[(size_t) i] : 1.0;
        if (!(w > 0.0) || !std::isfinite(w)) w = 1.0;
        g_worker_weights[ph][sc][i].store(w, std::memory_order_relaxed);
        int c = i < (int) profile.cores.size()
              ? profile.cores[(size_t) i] : -1;
        if (c < -1 || c >= 1024) c = -1;  // CPU_SETSIZE bound
        g_worker_cores[ph][sc][i].store(c, std::memory_order_relaxed);
    }
    g_worker_sizes[ph][sc].store((int) n, std::memory_order_relaxed);
    bool any = false;
    for (int p2 = 0; p2 < 2 && !any; p2++)
        for (int s2 = 0; s2 < 4; s2++)
            if (g_worker_sizes[p2][s2].load(
                    std::memory_order_relaxed) > 0)
                any = true;
    g_any_worker_profile.store(any, std::memory_order_relaxed);
    g_profile_gen.fetch_add(1, std::memory_order_relaxed);
}
void set_quant_worker_profile(std::vector<double> weights,
                              std::vector<int> cores) {
    // Legacy form: one profile for every phase and scheme.
    if (!weights.empty())
        set_quant_threads((int) weights.size());
    for (int ph = 0; ph < 2; ph++)
        for (int sc = 0; sc < 4; sc++)
            set_quant_worker_profile((WorkPhase) ph, (WorkScheme) sc,
                                     {weights, cores});
    g_profile_gen.fetch_add(1, std::memory_order_relaxed);
}
WorkerProfile quant_worker_profile(WorkPhase phase, WorkScheme scheme) {
    WorkerProfile out;
    int n = worker_count(phase, scheme);
    for (int i = 0; i < n; i++) {
        out.weights.push_back(worker_weight(phase, scheme, i));
        out.cores.push_back(g_worker_cores[(int) phase][(int) scheme][i]
                                .load(std::memory_order_relaxed));
    }
    return out;
}
std::vector<double> quant_worker_weights() {
    return quant_worker_profile(WorkPhase::Decode,
                                WorkScheme::Generic).weights;
}
std::vector<int> quant_worker_cores() {
    return quant_worker_profile(WorkPhase::Decode,
                                WorkScheme::Generic).cores;
}
WorkerProfile phone_worker_profile(int workers, double little_weight,
                                   std::vector<int> big_cores,
                                   std::vector<int> little_cores) {
    if (workers != 2 && workers != 4 && workers != 6 && workers != 8)
        throw std::runtime_error(
            "tucy graph: phone workers must be 2, 4, 6 or 8");
    if (!(little_weight > 0.0) || !std::isfinite(little_weight)
            || little_weight >= 1.0)
        throw std::runtime_error(
            "tucy graph: little weight must be in (0,1), never equal");
    if ((int) big_cores.size() < 2
            || (int) little_cores.size() < workers - 2)
        throw std::runtime_error("tucy graph: phone cores missing");
    WorkerProfile out;
    for (int i = 0; i < workers; i++) {
        int core = i < 2 ? big_cores[(size_t) i]
                         : little_cores[(size_t) (i - 2)];
        if (core < 0 || core >= 1024
                || std::find(out.cores.begin(), out.cores.end(), core)
                       != out.cores.end())
            throw std::runtime_error(
                "tucy graph: phone cores must be explicit and distinct");
        out.cores.push_back(core);
        out.weights.push_back(i < 2 ? 1.0 : little_weight);
    }
    return out;
}
StealStats work_steal_stats() {
    return {g_steal_count.load(std::memory_order_relaxed),
            g_steal_bytes.load(std::memory_order_relaxed),
            g_affinity_failures.load(std::memory_order_relaxed)};
}
void reset_work_steal_stats() {
    g_steal_count.store(0, std::memory_order_relaxed);
    g_steal_bytes.store(0, std::memory_order_relaxed);
    g_affinity_failures.store(0, std::memory_order_relaxed);
}
int choose_sustained_default(
        const std::vector<ThreadCandidate> & candidates) {
    auto eligible = [](const ThreadCandidate & c) {
        return c.exact && c.workers >= 1
            && std::isfinite(c.sustained_tok_s)
            && c.sustained_tok_s > 0
            && std::isfinite(c.wait_fraction)
            && c.wait_fraction >= 0 && c.wait_fraction <= 0.10;
    };
    double best = 0;
    for (auto & c : candidates)
        if (eligible(c))
            best = std::max(best, c.sustained_tok_s);
    if (best <= 0) return -1;
    int pick = -1;
    for (int i = 0; i < (int) candidates.size(); i++) {
        auto & c = candidates[(size_t) i];
        if (!eligible(c) || c.sustained_tok_s < best * 0.97)
            continue;
        if (pick < 0
                || c.workers < candidates[(size_t) pick].workers
                || (c.workers == candidates[(size_t) pick].workers
                    && c.wait_fraction
                           < candidates[(size_t) pick].wait_fraction))
            pick = i;
    }
    return pick;
}
bool tile_gate_pass(const TileGate & g) {
    auto ratio = [](double v, double lo) {
        return std::isfinite(v) && v >= lo && v <= 100.0;
    };
    return g.exact && ratio(g.prompt128_ratio, 1.10)
        && ratio(g.prompt512_ratio, 1.10)
        && ratio(g.prompt32_ratio, 0.99);
}
bool ngram_gate_pass(const NgramGate & g) {
    auto ratio = [](double v, double lo) {
        return std::isfinite(v) && v >= lo && v <= 100.0;
    };
    return g.exact && g.rollback_verified
        && ratio(g.decode_ratio, 1.10)
        && ratio(g.worst_category_ratio, 0.97);
}
double ngram_acceptance_threshold(int k, double beta,
                                  double draft_cost) {
    // Unknown/invalid beta never reads as "free": threshold 1
    // means no acceptance rate can justify the draft.
    if (k < 1 || k > 16 || !std::isfinite(beta)
            || !std::isfinite(draft_cost) || beta < 0
            || draft_cost < 0)
        return 1.0;
    double cost = 1.0 + (beta + draft_cost) * k;
    if (cost <= 1.0) return 0.0;
    if (cost >= k + 1.0) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 80; it++) {
        double mid = 0.5 * (lo + hi), e = 0, p = 1;
        for (int i = 0; i <= k; i++) { e += p; p *= mid; }
        if (e < cost) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}
std::vector<int64_t> ngram_draft(
        const std::vector<int64_t> & history, int64_t context,
        int64_t k) {
    if (context < 1 || k < 1 || k > 16
            || (int64_t) history.size() < context + 1)
        return {};
    int64_t n = (int64_t) history.size();
    int64_t best_at = -1, best_len = 0;
    for (int64_t at = n - context - 1; at >= 0; at--) {
        bool match = true;
        for (int64_t i = 0; i < context; i++)
            if (history[(size_t) (at + i)]
                    != history[(size_t) (n - context + i)]) {
                match = false;
                break;
            }
        if (!match) continue;
        int64_t len = std::min(k, n - (at + context));
        if (len > best_len) {
            best_len = len;
            best_at = at;
            if (len == k) break;  // most recent full draft
        }
    }
    if (best_at < 0) return {};
    return std::vector<int64_t>(
        history.begin() + (best_at + context),
        history.begin() + (best_at + context + best_len));
}
void set_decode_rows(int rows) {
    g_decode_rows.store(rows <= 0 ? 0 : rows <= 2 ? 2 : 4,
                        std::memory_order_relaxed);
}
int decode_rows() {
    return g_decode_rows.load(std::memory_order_relaxed);
}
std::vector<std::pair<int64_t, int64_t>> weighted_ranges(
        int64_t n, const std::vector<double> & weights, int64_t grain) {
    std::vector<std::pair<int64_t, int64_t>> out;
    if (n <= 0 || weights.empty()) return out;
    if (grain < 1) grain = 1;
    double total = 0;
    for (double w : weights) total += (w > 0 && std::isfinite(w)) ? w : 1.0;
    int64_t begin = 0;
    double acc = 0;
    for (size_t i = 0; i < weights.size(); i++) {
        int64_t end;
        if (i + 1 == weights.size()) {
            end = n;
        } else {
            double w = (weights[i] > 0 && std::isfinite(weights[i]))
                     ? weights[i] : 1.0;
            acc += w;
            end = (int64_t) std::llround((double) n * acc / total);
            end = (end + grain / 2) / grain * grain;
            end = std::max(begin, std::min(n, end));
        }
        out.emplace_back(begin, end);
        begin = end;
    }
    return out;
}

const char * profile_stage_name(ProfileStage stage) {
    static const char * names[] = {
        "embedding", "norms", "conditioning_heads",
        "conditioning_apply", "adapter", "gdp_proj", "gdp_conv",
        "gdp_state", "gdp_out", "attention_qkv", "attention_kv",
        "attention_score", "mlp_gate_up", "mlp_act", "mlp_down",
        "seam", "residual", "quant_body", "quant_rest_i8",
        "quant_rest_i4", "activation_quant", "lm_head",
        "thread_wait", "other"};
    int i = (int) stage;
    return i >= 0 && i < (int) ProfileStage::Count ? names[i] : "?";
}

namespace {
// Low-overhead profile clock: rdtsc / cntvct where available,
// calibrated once when profiling is enabled. Scope cost is a
// few ns, which is what keeps profile overhead under the 1%
// gate on a ~900 ms decode token and on fixture forwards.
std::atomic<double> g_ns_per_tick{0.0};
inline uint64_t profile_ticks() {
#if defined(__x86_64__) || defined(__i386__)
    return __builtin_ia32_rdtsc();
#elif defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
#endif
}
void calibrate_profile_clock() {
    if (g_ns_per_tick.load(std::memory_order_relaxed) > 0) return;
#if defined(__aarch64__)
    uint64_t freq;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    if (freq) {
        g_ns_per_tick.store(1e9 / (double) freq,
                            std::memory_order_relaxed);
        return;
    }
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(__aarch64__)
    auto t0 = std::chrono::steady_clock::now();
    uint64_t a = profile_ticks();
    while (std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0).count() < 5) {
    }
    uint64_t b = profile_ticks();
    double ns = (double) std::chrono::duration_cast<
        std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
    if (b > a) g_ns_per_tick.store(ns / (double) (b - a),
                                   std::memory_order_relaxed);
#else
    g_ns_per_tick.store(1.0, std::memory_order_relaxed);
#endif
}
inline uint64_t ticks_to_ns(uint64_t ticks) {
    double f = g_ns_per_tick.load(std::memory_order_relaxed);
    return f > 0 ? (uint64_t) ((double) ticks * f) : ticks;
}

struct ProfileFrame {
    ProfileStage stage;
    uint64_t start_ticks;
    uint64_t child_ns;
};
thread_local Profile * g_active_profile = nullptr;
thread_local ProfileFrame g_profile_stack[40];
thread_local int g_profile_depth = 0;

struct ProfileScope {
    bool active = false;
    ProfileScope(ProfileStage stage) {
        if (!g_active_profile || g_profile_depth >= 40) return;
        active = true;
        g_profile_stack[g_profile_depth++] =
            {stage, profile_ticks(), 0};
        g_active_profile->stages[(size_t) stage].calls++;
    }
    void reset() {
        if (!active) return;
        active = false;
        uint64_t ns = ticks_to_ns(
            profile_ticks()
            - g_profile_stack[g_profile_depth - 1].start_ticks);
        ProfileFrame fr = g_profile_stack[--g_profile_depth];
        StageStats & st =
            g_active_profile->stages[(size_t) fr.stage];
        st.inclusive_ns += ns;
        st.exclusive_ns += ns > fr.child_ns ? ns - fr.child_ns : 0;
        if (g_profile_depth > 0)
            g_profile_stack[g_profile_depth - 1].child_ns += ns;
    }
    ~ProfileScope() { reset(); }
    ProfileScope(const ProfileScope &) = delete;
    ProfileScope & operator=(const ProfileScope &) = delete;
};
struct ProfileActivation {
    Profile * prof = nullptr;
    Profile * prev = nullptr;
    uint64_t start_ticks = 0;
    explicit ProfileActivation(Profile & p) {
        if (!p.enabled || g_active_profile) return;
        prof = &p;
        prev = g_active_profile;
        g_active_profile = prof;
        start_ticks = profile_ticks();
    }
    ~ProfileActivation() {
        if (!prof) return;
        prof->wall_ns += ticks_to_ns(profile_ticks() - start_ticks);
        prof->forwards++;
        g_active_profile = prev;
    }
    ProfileActivation(const ProfileActivation &) = delete;
    ProfileActivation & operator=(const ProfileActivation &) = delete;
};
inline void profile_add_bytes(ProfileStage stage, uint64_t bytes) {
    if (g_active_profile)
        g_active_profile->stages[(size_t) stage].bytes_read += bytes;
}
}  // namespace

void profile_note_allocation(uint64_t bytes) {
    if (!g_active_profile || g_profile_depth <= 0) return;
    StageStats & st = g_active_profile->stages[
        (size_t) g_profile_stack[g_profile_depth - 1].stage];
    st.alloc_count++;
    st.alloc_bytes += bytes;
}

namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tucy graph: " + msg);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if (((u >> 23) & 0xFF) == 0xFF && (u & 0x7FFFFF))
        return (uint16_t) ((u >> 16) | 0x40);
    return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
uint16_t f32_to_fp16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000;
    int exp = (int) ((u >> 23) & 0xFF) - 112;
    uint32_t frac = u & 0x7FFFFF;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00 | (frac ? 0x200 : 0));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        frac |= 0x800000;
        uint32_t shift = (uint32_t) (14 - exp);
        uint32_t half = 1u << (shift - 1);
        uint32_t lsb = (frac >> shift) & 1;
        frac = (frac + half - 1 + lsb) >> shift;
        return (uint16_t) (sign | frac);
    }
    frac += 0xFFF + ((frac >> 13) & 1);
    if (frac & 0x800000) { frac = 0; exp++; }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (frac >> 13));
}
float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    uint32_t u;
    if (exp == 31) u = sign | 0x7F800000 | (frac << 13);
    else if (exp == 0) {
        if (!frac) u = sign;
        else {
            exp = 1;
            while (!(frac & 0x400)) { frac <<= 1; exp--; }
            frac &= 0x3FF;
            u = sign | ((uint32_t) (exp + 112) << 23) | (frac << 13);
        }
    } else u = sign | ((uint32_t) (exp + 112) << 23) | (frac << 13);
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

// y[seq][out] = x[seq][in] @ W[out][in]^T (+ bias[out])
void linear_into(const std::vector<float> & x, int64_t seq,
                 int64_t in, const std::vector<float> & W,
                 int64_t out, const std::vector<float> * bias,
                 std::vector<float> & y) {
    if ((int64_t) W.size() != out * in) fail("linear weight size");
    y.resize((size_t) seq * out);
    for (int64_t s = 0; s < seq; s++)
        for (int64_t o = 0; o < out; o++) {
            const float * wrow = &W[(size_t) o * in];
            const float * xrow = &x[(size_t) s * in];
            double acc = bias ? (*bias)[(size_t) o] : 0.0;
            for (int64_t i = 0; i < in; i++) acc += (double) wrow[i] * xrow[i];
            y[(size_t) s * out + o] = (float) acc;
        }
}

// Exact single weight from resident blocks (flat index), for the
// unaligned-width fallback. No full dequantize.
float weight_at(const Tensor & t, uint64_t idx) {
    const uint8_t * r = t.data();
    uint64_t g = idx / 128;
    int j = (int) (idx % 128);
    auto gp = [&](const uint8_t * blk, int off) {
        uint16_t h;
        std::memcpy(&h, blk + off, 2);
        return fp16_to_f32(h);
    };
    auto nib = [&](const uint8_t * blk) {
        int k = j / 32, i = j % 32;
        uint8_t b = blk[k * 16 + (i % 16)];
        return (int) (i < 16 ? (b & 0xF) : (b >> 4));
    };
    if (t.kind == Kind::N9 && t.dual_packed) {
        int64_t cols = t.shape[1];
        uint64_t row = idx / (uint64_t) cols;
        int64_t jcol = (int64_t) (idx % (uint64_t) cols);
        thread_local std::vector<int8_t> t1, t2;
        t1.resize((size_t) cols); t2.resize((size_t) cols);
        dual_packed_decode_row(t, (int64_t) row, t1.data(), t2.data());
        uint64_t rb = (uint64_t) ((cols + 4) / 5);
        uint64_t groups = t.n_codes / 128;
        const uint8_t * gpd = r + 2 * (uint64_t) t.shape[0] * rb;
        uint16_t bh;
        std::memcpy(&bh, gpd + groups * 4 + row * 2, 2);
        return gp(gpd + g * 4, 0) * t1[(size_t) jcol]
             + gp(gpd + g * 4, 2) * t2[(size_t) jcol]
             + fp16_to_f32(bh);
    }
    if (t.kind == Kind::N9) {
        const uint8_t * blk = r + g * 68;
        int id = nib(blk);
        uint64_t groups = t.n_codes / 128;
        uint64_t row = idx / (uint64_t) t.shape[1];
        uint16_t bh;
        std::memcpy(&bh, r + groups * 68 + row * 2, 2);
        return gp(blk, 64) * (id / 3 - 1) + gp(blk, 66) * (id % 3 - 1)
             + fp16_to_f32(bh);
    }
    if (t.kind == Kind::I4) {
        const uint8_t * blk = r + g * 68;
        return gp(blk, 64) * (nib(blk) - 8) + gp(blk, 66);
    }
    const uint8_t * blk = r + g * 132;  // I8
    return gp(blk, 128) * (float) (int8_t) blk[j] + gp(blk, 130);
}

// Exact int16-activation dot, fast form. The activation q (per-32
// absmax, int16) is split exactly as
//   q = 256 * qa + qb,  qa = (q + 128) >> 8,  qb = (int8) q
// with qa, qb int8, so on NEON dot(code, q) is two sdot per 16
// codes and no sum(code) correction. That needs |q| <= 32511 so
// qa stays in int8 (q = 32767 would give qa = 128), so the NEON
// path quantizes with dy = absmax/32511 instead of /32767: the
// same int16 quantization class, 0.8% fewer levels, verified by
// the fixture max_err. The previous split (qb offset by 128)
// paid eight horizontal reductions plus scalar double correction
// terms per 128-weight group on every row. x86 keeps /32767 and
// the madd path, so x86 results are bit-identical to before.
// The previous form widened codes to int16 and used smlal with a
// stack roundtrip and a horizontal reduction per chunk: measured
// on the phone at 0.2 tok/s decode (loop2), far under the traffic
// ceiling. Integer dots here are exact; only the final dy * dot
// combine moves from double-per-chunk to float-vector-per-group,
// a rounding change at the 1e-7 relative level, checked by the
// fixture max_err. On x86 the same q runs through AVX2 madd when
// compiled with it; the scalar fallback uses table decode, never
// division, for the N9 pair index.

// Persistent worker pool: quant_linear is called 467 times per
// decode token (loop2), so dispatch latency is on the serial
// path. Workers spin briefly on an atomic generation counter
// (the next matrix follows within microseconds during decode)
// and park on a condition variable after that, so an idle pool
// does not burn a core. Dispatch is serialized so concurrent
// callers cannot interleave jobs; the job pointer is written
// before the release-store that bumps the generation, and a
// worker reads it only after the matching acquire-load, once
// its previous job is done. The job is a stack callable plus an
// invoker function pointer: no std::function, no allocation in
// the hot dispatch path.
struct QuantPool {
    std::mutex m;
    std::condition_variable cv_start, cv_done;
    void * job_ctx = nullptr;
    void (*job_invoke)(void *, int) = nullptr;
    std::atomic<int> parked{0};       // workers in cv_start wait
    std::atomic<bool> main_parked{false};
    std::atomic<int64_t> generation{0};
    std::atomic<int> done{0};
    std::atomic<int> active{0};  // workers in the current job
    WorkPhase job_phase = WorkPhase::Decode;
    WorkScheme job_scheme = WorkScheme::Generic;
    // Per-worker job timing / actual CPU for wait accounting.
    std::atomic<uint64_t> worker_start_ticks[16]{};
    std::atomic<uint64_t> worker_end_ticks[16]{};
    std::atomic<int> worker_core_actual[16]{};
    std::vector<std::thread> threads;
#if defined(__linux__)
    // Affinity for the current job, written before the
    // generation bump like the job. Per-worker cores from the
    // worker profile win; otherwise workers inherit the
    // dispatching thread's mask, so a prefill that widens
    // affinity to every core does not leave the decode worker
    // unpinned on a little core afterwards. Cached per worker
    // so the syscall only runs when the mask actually changes.
    cpu_set_t job_mask;
    bool have_job_mask = false;
    int job_cores[16];
    bool have_job_cores = false;
    int64_t cached_gen = -1;
    int cached_phase = -1;
    int cached_scheme = -1;
    uint64_t dispatch_count = 0;
#endif
    QuantPool() {
#if defined(__linux__)
        for (int i = 0; i < 16; i++) job_cores[i] = -1;
#endif
    }
    ~QuantPool() {
        {
            std::lock_guard<std::mutex> lk(m);
            generation.store(-1, std::memory_order_release);
        }
        cv_start.notify_all();
        for (auto & th : threads) th.join();
    }
    static void spin_pause() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        __asm__ volatile("yield");
#else
        std::this_thread::yield();
#endif
    }
    void ensure(int extra) {
        while ((int) threads.size() < extra) {
            int idx = (int) threads.size() + 1;  // worker slot
            threads.emplace_back([this, idx] {
                int64_t seen = 0;
                for (;;) {
                    int64_t gen = generation.load(std::memory_order_acquire);
                    if (gen < 0) return;
                    if (gen == seen || idx > active.load(std::memory_order_relaxed)) {
                        bool ready = false;
                        for (int spin = 0; spin < 6000; spin++) {
                            if ((spin & 63) == 63)
                                std::this_thread::yield();
                            else
                                spin_pause();
                            gen = generation.load(
                                std::memory_order_acquire);
                            if (gen < 0) return;
                            if (gen != seen && idx <= active.load(std::memory_order_relaxed)) {
                                ready = true;
                                break;
                            }
                        }
                        if (!ready) {
                            std::unique_lock<std::mutex> lk(m);
                            parked.fetch_add(1, std::memory_order_release);
                            cv_start.wait(lk, [&] {
                                int64_t g = generation.load(
                                    std::memory_order_acquire);
                                return g < 0
                                    || (g != seen && idx <= active.load(std::memory_order_relaxed));
                            });
                            parked.fetch_sub(1, std::memory_order_release);
                            gen = generation.load(
                                std::memory_order_acquire);
                            if (gen < 0) return;
                        }
                    }
                    seen = gen;
                    void * ctx = job_ctx;
                    void (*invoke)(void *, int) = job_invoke;
#if defined(__linux__)
                    {
                        thread_local cpu_set_t applied;
                        thread_local bool have_applied = false;
                        thread_local cpu_set_t initial;
                        thread_local bool have_initial = false;
                        if (!have_initial) {
                            have_initial = sched_getaffinity(
                                0, sizeof(initial), &initial) == 0;
                        }
                        cpu_set_t want;
                        bool have_want = false;
                        if (have_job_cores && idx < 16
                                && job_cores[idx] >= 0
                                && job_cores[idx] < CPU_SETSIZE) {
                            CPU_ZERO(&want);
                            CPU_SET(job_cores[idx], &want);
                            have_want = true;
                        } else if (have_job_cores) {
                            // Mixed profile, this worker inherit:
                            // restore its initial mask instead of
                            // keeping a previous hard pin or
                            // competing on the caller's cores.
                            if (have_initial) {
                                want = initial;
                                have_want = true;
                            }
                        } else if (have_job_mask) {
                            want = job_mask;
                            have_want = true;
                        } else if (have_initial) {
                            want = initial;
                            have_want = true;
                        }
                        if (have_want && (!have_applied
                                || !CPU_EQUAL(&applied, &want))) {
                            if (sched_setaffinity(0, sizeof(want),
                                                  &want) == 0) {
                                applied = want;
                                have_applied = true;
                            } else {
                                // Hard affinity failed: counted,
                                // never silently claimed pinned.
                                g_affinity_failures.fetch_add(
                                    1, std::memory_order_relaxed);
                                have_applied = false;
                            }
                        }
                        if (idx < 16)
                            worker_core_actual[idx].store(
                                sched_getcpu(),
                                std::memory_order_relaxed);
                    }
#endif
                    if (idx < 16)
                        worker_start_ticks[idx].store(
                            profile_ticks(), std::memory_order_relaxed);
                    invoke(ctx, idx);
                    // Notify only when the dispatcher actually
                    // parked; during decode it spin-waits and
                    // the futex is serial latency on every
                    // dispatch. The check must be under m: a
                    // lock-free read of main_parked is a Dekker
                    // race against the dispatcher's predicate
                    // check of done (store-load to different
                    // addresses is not ordered by release/
                    // acquire) and could lose the wakeup. Under
                    // m both orderings close: either the worker
                    // locks first and the dispatcher then sees
                    // done >= active in its predicate, or the
                    // dispatcher set main_parked first and the
                    // worker sees it and notifies.
                    if (idx < 16)
                        worker_end_ticks[idx].store(
                            profile_ticks(), std::memory_order_relaxed);
                    if (done.fetch_add(1, std::memory_order_acq_rel) + 1
                            >= active.load(std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(m);
                        if (main_parked.load(
                                std::memory_order_relaxed))
                            cv_done.notify_one();
                    }
                }
            });
        }
    }
};

template <typename Job>
void run_parallel(int workers, Job && job) {
    static QuantPool pool;
    static std::mutex dispatch_m;
    std::lock_guard<std::mutex> dispatch(dispatch_m);
    WorkPhase phase = g_work_phase;
    WorkScheme scheme = g_work_scheme;
    if (workers <= 1) { job(0); return; }
    if (g_active_profile) g_active_profile->barrier_dispatches++;
    pool.ensure(workers - 1);
    pool.job_ctx = &job;
    pool.job_invoke = [](void * ctx, int w) {
        (*static_cast<Job *>(ctx))(w);
    };
    pool.job_phase = phase;
    pool.job_scheme = scheme;
#if defined(__linux__)
    // Refresh the cached mask/cores when the worker profile
    // changed, when phase/scheme changes, and every 1024
    // dispatches as a backstop for external re-pinning; the
    // steady decode path then has no affinity syscall.
    int64_t gen = g_profile_gen.load(std::memory_order_relaxed);
    if (gen != pool.cached_gen
            || pool.cached_phase != (int) phase
            || pool.cached_scheme != (int) scheme
            || (pool.dispatch_count & 1023) == 0) {
        pool.cached_gen = gen;
        pool.cached_phase = (int) phase;
        pool.cached_scheme = (int) scheme;
        pool.have_job_mask = sched_getaffinity(
            0, sizeof(pool.job_mask), &pool.job_mask) == 0;
        pool.have_job_cores = false;
        for (int i = 0; i < 16; i++) {
            pool.job_cores[i] =
                g_worker_cores[(int) phase][(int) scheme][i].load(
                    std::memory_order_relaxed);
            if (pool.job_cores[i] >= 0) pool.have_job_cores = true;
        }
        pool.dispatch_count++;
    }
    // Hard-pin worker 0 (calling thread) for this job when the
    // profile names its core; restore the caller's mask after.
    cpu_set_t saved_mask;
    bool restore_mask = false;
    if (pool.have_job_cores && pool.job_cores[0] >= 0
            && pool.job_cores[0] < CPU_SETSIZE
            && sched_getaffinity(0, sizeof(saved_mask),
                                 &saved_mask) == 0) {
        cpu_set_t want;
        CPU_ZERO(&want);
        CPU_SET(pool.job_cores[0], &want);
        if (sched_setaffinity(0, sizeof(want), &want) == 0) {
            restore_mask = true;
        } else {
            g_affinity_failures.fetch_add(1,
                                          std::memory_order_relaxed);
        }
    }
    pool.worker_core_actual[0].store(sched_getcpu(),
                                     std::memory_order_relaxed);
#endif
    pool.active.store(workers - 1, std::memory_order_relaxed);
    pool.done.store(0, std::memory_order_relaxed);
    uint64_t dispatch_start = profile_ticks();
    {
        std::lock_guard<std::mutex> lk(pool.m);
        pool.generation.fetch_add(1, std::memory_order_release);
    }
    // Skip the futex when every worker is still spin-waiting
    // (the decode case). Safe: a worker that parks after this
    // read rechecks the generation in its wait predicate, and
    // a worker already blocked implies parked >= 1.
    if (pool.parked.load(std::memory_order_acquire) > 0)
        pool.cv_start.notify_all();
    std::exception_ptr main_err;
    uint64_t main_start = profile_ticks();
    try { job(0); } catch (...) { main_err = std::current_exception(); }
    uint64_t main_end = profile_ticks();
    // Main-thread wait for the workers is profiled as thread
    // wait (imbalance evidence), not hidden inside the stage.
    ProfileScope wait_scope(ProfileStage::ThreadWait);
    for (int spin = 0; spin < 6000; spin++) {
        if (pool.done.load(std::memory_order_acquire)
                >= pool.active.load(std::memory_order_relaxed))
            break;
        if ((spin & 63) == 63)
            std::this_thread::yield();
        else
            QuantPool::spin_pause();
    }
    if (pool.done.load(std::memory_order_acquire)
            < pool.active.load(std::memory_order_relaxed)) {
        std::unique_lock<std::mutex> lk(pool.m);
        pool.main_parked.store(true, std::memory_order_release);
        pool.cv_done.wait(lk, [&] {
            return pool.done.load(std::memory_order_acquire)
                >= pool.active.load(std::memory_order_relaxed);
        });
        pool.main_parked.store(false, std::memory_order_release);
    }
    wait_scope.reset();
    uint64_t dispatch_end = profile_ticks();
    if (g_active_profile) {
        uint64_t makespan_ns = ticks_to_ns(
            dispatch_end - dispatch_start);
        g_active_profile->dispatch_worker_ns
            += makespan_ns * (uint64_t) workers;
        uint64_t main_busy = ticks_to_ns(main_end - main_start);
        g_active_profile->worker_wait_ns[0] +=
            makespan_ns > main_busy ? makespan_ns - main_busy : 0;
        g_active_profile->worker_core_actual[0] =
            pool.worker_core_actual[0].load(
                std::memory_order_relaxed);
        for (int w = 1; w < workers && w < 16; w++) {
            uint64_t a = pool.worker_start_ticks[w].load(
                std::memory_order_relaxed);
            uint64_t b = pool.worker_end_ticks[w].load(
                std::memory_order_relaxed);
            uint64_t busy = b > a ? ticks_to_ns(b - a) : 0;
            g_active_profile->worker_wait_ns[(size_t) w] +=
                makespan_ns > busy ? makespan_ns - busy : 0;
            g_active_profile->worker_core_actual[(size_t) w] =
                pool.worker_core_actual[w].load(
                    std::memory_order_relaxed);
        }
        auto steal = work_steal_stats();
        g_active_profile->steal_count = steal.count;
        g_active_profile->steal_bytes = steal.bytes;
        g_active_profile->affinity_failures =
            steal.affinity_failures;
    }
    pool.job_ctx = nullptr;
    pool.job_invoke = nullptr;
#if defined(__linux__)
    if (restore_mask)
        sched_setaffinity(0, sizeof(saved_mask), &saved_mask);
#endif
    if (main_err) std::rethrow_exception(main_err);
}

// Split [0, n) over the quant worker pool by pulling chunks
// sized by worker weight: a big core pulls larger chunks and
// more of them, a little core smaller chunks, never an equal
// share. Ranges are disjoint by construction at every call
// site, and each element keeps its exact serial arithmetic and
// order, so results are bit-identical; only the thread that
// computes an element changes. Small n stays serial: dispatch
// is not free.
template <typename Fn>
void parallel_ranges_w(int64_t n, int64_t grain, Fn && fn) {
    WorkPhase phase = g_work_phase;
    WorkScheme scheme = g_work_scheme;
    int workers = worker_count(phase, scheme);
    if (workers <= 1 || n < grain * 2) { fn(0, 0, n); return; }
    workers = (int) std::min<int64_t>(workers, (n + grain - 1) / grain);
    if (workers <= 1) { fn(0, 0, n); return; }
    std::exception_ptr errors[16];
    // Large elementwise ranges (silu/sigmoid) split on a
    // multiple of 8 so slice boundaries keep the same
    // vector/scalar element split as the serial form and
    // results stay bit-identical at any worker count. The unit
    // is otherwise 1 (not grain) so a little core's chunk is
    // really smaller than a big core's, never floored equal.
    int64_t align = n >= 8192 ? 8 : 1;
    int64_t base = std::max<int64_t>(
        align, (n / (workers * 16) + align - 1) / align * align);
    std::atomic<int64_t> next{0};
    run_parallel(workers, [&](int w) {
        int64_t chunk = std::max<int64_t>(
            align, (int64_t) std::llround((double) base
                                          * worker_weight(phase,
                                                          scheme,
                                                          w)));
        chunk = (chunk + align - 1) / align * align;
        try {
            for (;;) {
                int64_t begin = next.fetch_add(
                    chunk, std::memory_order_relaxed);
                if (begin >= n) break;
                fn(w, begin, std::min(n, begin + chunk));
            }
        } catch (...) { errors[w] = std::current_exception(); }
    });
    for (int w = 0; w < workers; w++)
        if (errors[w]) std::rethrow_exception(errors[w]);
}

template <typename Fn>
void parallel_ranges(int64_t n, int64_t grain, Fn && fn) {
    parallel_ranges_w(n, grain,
                      [&](int, int64_t b, int64_t e) { fn(b, e); });
}

// float dot with vector accumulators (GDP state read/write,
// attention scores, rms norm). Replaces scalar double reduction
// chains; rounding differs from double at float precision only.
float dot_f32(const float * a, const float * b, int64_t n) {
#ifdef TUCY_NEON_DOT
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(
            _mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(
            _mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc0),
                             _mm256_extractf128_ps(acc0, 1));
    s128 = _mm_add_ps(s128, _mm_add_ps(_mm256_castps256_ps128(acc1),
                                       _mm256_extractf128_ps(acc1, 1)));
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    float s = _mm_cvtss_f32(s128);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

// Vector exp for silu/sigmoid elementwise paths (conv output and
// GDP gate: 34 visits x 14336 values per decode token, scalar
// expf measured ~11 ns/value on x86). Polynomial range-reduced
// exp, argument clamped to [-80, 80] where silu/sigmoid are
// already saturated at float precision; max relative error vs
// expf over [-30, 30] is measured in the round-2 harness
// (degree-6 polynomial, float rounding level), far under the
// int16 activation
// quantization noise. Scalar fallback keeps libm expf.
#if defined(TUCY_NEON_DOT) || (defined(__AVX2__) && defined(__FMA__))
inline float exp_poly_coeff(int i) {
    static const float c[7] = {1.0f, 1.0f, 0.5f, 1.0f / 6.0f,
                               1.0f / 24.0f, 1.0f / 120.0f,
                               1.0f / 720.0f};
    return c[i];
}
#endif
#ifdef TUCY_NEON_DOT
float32x4_t exp_f32x4(float32x4_t x) {
    float32x4_t xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(80.0f)),
                               vdupq_n_f32(-80.0f));
    // FMAX/FMIN return the non-NaN operand; keep NaN visible
    // instead of silently saturating sigmoid(NaN) to ~0.
    x = vbslq_f32(vceqq_f32(x, x), xc, x);
    // k = round(x / ln2), r = x - k*ln2_hi - k*ln2_lo
    float32x4_t k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, k, vdupq_n_f32(0.6931471824645996f));
    r = vfmsq_f32(r, k, vdupq_n_f32(-1.904654299957672e-09f));
    float32x4_t p = vdupq_n_f32(exp_poly_coeff(6));
    for (int i = 5; i >= 0; i--)
        p = vfmaq_f32(vdupq_n_f32(exp_poly_coeff(i)), p, r);
    // 2^k via exponent bits; k in [-116, 116] after the clamp.
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k),
                                         vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}
#elif defined(__AVX2__) && defined(__FMA__)
__m256 exp_ps256(__m256 x) {
    // Operand order keeps NaN: MINPS/MAXPS return the second
    // operand when either is NaN.
    x = _mm256_max_ps(_mm256_set1_ps(-80.0f),
                      _mm256_min_ps(_mm256_set1_ps(80.0f), x));
    __m256 k = _mm256_round_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.6931471824645996f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-1.904654299957672e-09f), r);
    __m256 p = _mm256_set1_ps(exp_poly_coeff(6));
    for (int i = 5; i >= 0; i--)
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(exp_poly_coeff(i)));
    __m256i e = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(k),
                         _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}
#endif

// In-place silu over n values: y = x / (1 + exp(-x)).
void silu_inplace(float * v, int64_t n) {
    int64_t i = 0;
#ifdef TUCY_NEON_DOT
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(v + i);
        float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f),
                                   exp_f32x4(vnegq_f32(x)));
        vst1q_f32(v + i, vdivq_f32(x, d));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        __m256 d = _mm256_add_ps(_mm256_set1_ps(1.0f),
                                 exp_ps256(_mm256_sub_ps(
                                     _mm256_setzero_ps(), x)));
        _mm256_storeu_ps(v + i, _mm256_div_ps(x, d));
    }
#endif
    for (; i < n; i++) v[i] = silu(v[i]);
}

// In-place sigmoid over n values: y = 1 / (1 + exp(-x)).
void sigmoid_inplace(float * v, int64_t n) {
    int64_t i = 0;
#ifdef TUCY_NEON_DOT
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(v + i);
        float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f),
                                   exp_f32x4(vnegq_f32(x)));
        vst1q_f32(v + i, vdivq_f32(vdupq_n_f32(1.0f), d));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        __m256 d = _mm256_add_ps(_mm256_set1_ps(1.0f),
                                 exp_ps256(_mm256_sub_ps(
                                     _mm256_setzero_ps(), x)));
        _mm256_storeu_ps(v + i, _mm256_div_ps(_mm256_set1_ps(1.0f), d));
    }
#endif
    for (; i < n; i++) v[i] = sigmoid(v[i]);
}

// In-place exp over n values (attention softmax).
void exp_inplace(float * v, int64_t n) {
    int64_t i = 0;
#ifdef TUCY_NEON_DOT
    for (; i + 4 <= n; i += 4)
        vst1q_f32(v + i, exp_f32x4(vld1q_f32(v + i)));
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(v + i, exp_ps256(_mm256_loadu_ps(v + i)));
#endif
    for (; i < n; i++) v[i] = std::exp(v[i]);
}

// Both fp16 group params (scale/min or a1/a2) in one hardware
// conversion where available; exact same values as two
// fp16_to_f32 calls. The 4-byte load matters: the params are
// the last 4 bytes of the block and the final block can end
// the resident buffer (an 8-byte load overreads it).
void read_gp2(const uint8_t * blk, int off, float & p0, float & p1) {
#ifdef TUCY_NEON_DOT
    uint32_t bits;
    std::memcpy(&bits, blk + off, 4);
    float32x4_t f = vcvt_f32_f16(
        vreinterpret_f16_u16(vcreate_u16(bits)));
    p0 = vgetq_lane_f32(f, 0);
    p1 = vgetq_lane_f32(f, 1);
#elif defined(__AVX2__) && defined(__F16C__)
    uint32_t bits;
    std::memcpy(&bits, blk + off, 4);
    __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128((int32_t) bits));
    p0 = _mm_cvtss_f32(f);
    p1 = _mm_cvtss_f32(_mm_shuffle_ps(f, f, 1));
#else
    uint16_t h0, h1;
    std::memcpy(&h0, blk + off, 2);
    std::memcpy(&h1, blk + off + 2, 2);
    p0 = fp16_to_f32(h0);
    p1 = fp16_to_f32(h1);
#endif
}

// ---- Prefill tile microkernel ----------------------------------
// Multi-token tile form of quant_linear (opt-in, cap via
// set_prefill_tile; default 0 keeps the row-outer form below).
// One instantiation computes ROWS output rows for TOKENS tokens:
// 4x8 main, 4x4 short/remainder, 2x16 test form, 4x2 / 4x1
// remainder, and 2-row / 1-row forms for leftover output rows.
// seq is decomposed greedily into 16/8/4/2/1 tiles under the
// cap, with no padding tokens anywhere.
//
// Loop order is group, then 32-wide chunk, then token, then
// row: the weight codes of one chunk are decoded once per tile
// and applied to every token in the tile, and each token's
// activation chunk is loaded once and shared by all ROWS rows.
// Activations are the existing int16 per-32 quantization with a
// separate scale per token, quantized once per matmul before
// dispatch; integer dots are exact. Accumulators are fp32
// acc[ROWS][TOKENS]; the epilogue is the same formula as the
// row-outer path (N9: dy * (a1*dot1 + a2*dot2) per chunk plus
// beta*sum(x) and bias at init; I4/I8: dy * (scale*dot +
// min*sum(q)) per chunk plus bias), only the accumulation
// order and width (fp32 here, double there) differ, which the
// fixture test bounds against cap=0 and against dequantize.
// seq == 1 never reaches this kernel.
struct TileCtx {
    const uint8_t * r;
    const uint8_t * beta_base;  // N9 fp16 beta per row, else null
    const float * dy;           // [seq][nchunk] activation scales
    const int32_t * sumq;       // [seq][nchunk]
    const double * sumx;        // [seq]
    const int8_t * qa;          // NEON split activations [seq][in]
    const int8_t * qb;
    const int16_t * q;          // AVX2/scalar activations [seq][in]
    const float * bias;         // [out] or nullptr
    float * y;                  // [seq][y_stride]
    int64_t in, out, nchunk, groups_per_row;
    int64_t y_stride;
};

alignas(16) const int8_t kT1Tab[16] =
    {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
alignas(16) const int8_t kT2Tab[16] =
    {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};

template <Kind KIND, int ROWS, int TOKENS>
void tile_kernel(const TileCtx & ctx, int64_t o, int64_t s0) {
    constexpr int64_t stride = KIND == Kind::I8 ? 132 : 68;
    constexpr int poff = KIND == Kind::I8 ? 128 : 64;
    float acc[ROWS][TOKENS];
    float beta[ROWS] = {};
    if constexpr (KIND == Kind::N9) {
        for (int r = 0; r < ROWS; r++) {
            uint16_t bh;
            std::memcpy(&bh, ctx.beta_base + (uint64_t) (o + r) * 2, 2);
            beta[r] = fp16_to_f32(bh);
        }
    }
    for (int r = 0; r < ROWS; r++)
        for (int t = 0; t < TOKENS; t++)
            acc[r][t] = (float) ((ctx.bias ? ctx.bias[o + r] : 0.0f)
                                 + (double) beta[r]
                                       * ctx.sumx[s0 + t]);
    float p0[ROWS] = {}, p1[ROWS] = {};
#ifdef TUCY_NEON_DOT
    const int8x16_t vt1 = vld1q_s8(kT1Tab);
    const int8x16_t vt2 = vld1q_s8(kT2Tab);
    const uint8x16_t vmask = vdupq_n_u8(0xF);
    const int8x16_t veight = vdupq_n_s8(8);
#elif defined(__AVX2__)
    const __m128i avt1 = _mm_load_si128((const __m128i *) kT1Tab);
    const __m128i avt2 = _mm_load_si128((const __m128i *) kT2Tab);
    const __m128i avmask = _mm_set1_epi8(0xF);
    const __m128i aveight = _mm_set1_epi8(8);
#endif
    for (int64_t g = 0; g < ctx.groups_per_row; g++) {
        const uint8_t * blk[ROWS];
        for (int r = 0; r < ROWS; r++) {
            blk[r] = ctx.r + ((uint64_t) (o + r) * ctx.groups_per_row
                              + (uint64_t) g) * (uint64_t) stride;
            __builtin_prefetch(blk[r] + stride * 24, 0, 0);
        }
        for (int c = 0; c < 4; c++) {
            int64_t chunk = g * 4 + c;
            if (c == 0)
                for (int r = 0; r < ROWS; r++)
                    read_gp2(blk[r], poff, p0[r], p1[r]);
            // Decode this 32-wide weight chunk once for the tile.
#ifdef TUCY_NEON_DOT
            int8x16_t ca[ROWS][2], cb[ROWS][2];
            for (int r = 0; r < ROWS; r++) {
                if constexpr (KIND == Kind::N9) {
                    uint8x16_t b = vld1q_u8(blk[r] + c * 16);
                    uint8x16_t lo = vandq_u8(b, vmask);
                    uint8x16_t hi = vshrq_n_u8(b, 4);
                    ca[r][0] = vqtbl1q_s8(vt1, lo);
                    cb[r][0] = vqtbl1q_s8(vt2, lo);
                    ca[r][1] = vqtbl1q_s8(vt1, hi);
                    cb[r][1] = vqtbl1q_s8(vt2, hi);
                } else if constexpr (KIND == Kind::I4) {
                    uint8x16_t b = vld1q_u8(blk[r] + c * 16);
                    ca[r][0] = vsubq_s8(vreinterpretq_s8_u8(
                                            vandq_u8(b, vmask)),
                                        veight);
                    ca[r][1] = vsubq_s8(vreinterpretq_s8_u8(
                                            vshrq_n_u8(b, 4)),
                                        veight);
                    cb[r][0] = cb[r][1] = ca[r][0];
                } else {
                    ca[r][0] = vld1q_s8((const int8_t *) blk[r]
                                        + c * 32);
                    ca[r][1] = vld1q_s8((const int8_t *) blk[r]
                                        + c * 32 + 16);
                    cb[r][0] = cb[r][1] = ca[r][0];
                }
            }
            for (int t = 0; t < TOKENS; t++) {
                // Activation chunk loaded once, shared by rows.
                const int8_t * qar = ctx.qa + (s0 + t) * ctx.in
                                   + chunk * 32;
                const int8_t * qbr = ctx.qb + (s0 + t) * ctx.in
                                   + chunk * 32;
                int8x16_t qa0 = vld1q_s8(qar);
                int8x16_t qa1 = vld1q_s8(qar + 16);
                int8x16_t qb0 = vld1q_s8(qbr);
                int8x16_t qb1 = vld1q_s8(qbr + 16);
                float d = ctx.dy[(s0 + t) * ctx.nchunk + chunk];
                auto dot32 = [&](int8x16_t c0, int8x16_t c1) {
                    int32x4_t da = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), c0, qa0), c1, qa1);
                    int32x4_t db = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), c0, qb0), c1, qb1);
                    return vaddvq_s32(vmlaq_n_s32(db, da, 256));
                };
                for (int r = 0; r < ROWS; r++) {
                    int32_t da = dot32(ca[r][0], ca[r][1]);
                    if constexpr (KIND == Kind::N9) {
                        int32_t db = dot32(cb[r][0], cb[r][1]);
                        acc[r][t] += d * (p0[r] * (float) da
                                          + p1[r] * (float) db);
                    } else {
                        acc[r][t] += d * (p0[r] * (float) da
                            + p1[r] * (float) ctx.sumq[
                                (s0 + t) * ctx.nchunk + chunk]);
                    }
                }
            }
#elif defined(__AVX2__)
            __m256i ca[ROWS], cb[ROWS];
            for (int r = 0; r < ROWS; r++) {
                if constexpr (KIND == Kind::N9) {
                    __m128i b = _mm_loadu_si128(
                        (const __m128i *) (blk[r] + c * 16));
                    __m128i lo = _mm_and_si128(b, avmask);
                    __m128i hi = _mm_and_si128(
                        _mm_srli_epi16(b, 4), avmask);
                    ca[r] = _mm256_set_m128i(
                        _mm_shuffle_epi8(avt1, hi),
                        _mm_shuffle_epi8(avt1, lo));
                    cb[r] = _mm256_set_m128i(
                        _mm_shuffle_epi8(avt2, hi),
                        _mm_shuffle_epi8(avt2, lo));
                } else if constexpr (KIND == Kind::I4) {
                    __m128i b = _mm_loadu_si128(
                        (const __m128i *) (blk[r] + c * 16));
                    __m128i lo = _mm_sub_epi8(
                        _mm_and_si128(b, avmask), aveight);
                    __m128i hi = _mm_sub_epi8(
                        _mm_and_si128(_mm_srli_epi16(b, 4), avmask),
                        aveight);
                    ca[r] = _mm256_set_m128i(hi, lo);
                    cb[r] = ca[r];
                } else {
                    ca[r] = _mm256_loadu_si256(
                        (const __m256i *) (blk[r] + c * 32));
                    cb[r] = ca[r];
                }
            }
            for (int t = 0; t < TOKENS; t++) {
                const int16_t * qr = ctx.q + (s0 + t) * ctx.in
                                   + chunk * 32;
                __m256i qlo = _mm256_loadu_si256(
                    (const __m256i *) qr);
                __m256i qhi = _mm256_loadu_si256(
                    (const __m256i *) (qr + 16));
                float d = ctx.dy[(s0 + t) * ctx.nchunk + chunk];
                auto dot32 = [&](__m256i code) {
                    __m256i lo = _mm256_madd_epi16(
                        _mm256_cvtepi8_epi16(
                            _mm256_castsi256_si128(code)), qlo);
                    __m256i hi = _mm256_madd_epi16(
                        _mm256_cvtepi8_epi16(
                            _mm256_extracti128_si256(code, 1)), qhi);
                    __m256i v = _mm256_add_epi32(lo, hi);
                    __m128i s128 = _mm_add_epi32(
                        _mm256_castsi256_si128(v),
                        _mm256_extracti128_si256(v, 1));
                    s128 = _mm_hadd_epi32(s128, s128);
                    s128 = _mm_hadd_epi32(s128, s128);
                    return _mm_cvtsi128_si32(s128);
                };
                for (int r = 0; r < ROWS; r++) {
                    int32_t da = dot32(ca[r]);
                    if constexpr (KIND == Kind::N9) {
                        int32_t db = dot32(cb[r]);
                        acc[r][t] += d * (p0[r] * (float) da
                                          + p1[r] * (float) db);
                    } else {
                        acc[r][t] += d * (p0[r] * (float) da
                            + p1[r] * (float) ctx.sumq[
                                (s0 + t) * ctx.nchunk + chunk]);
                    }
                }
            }
#else
            int8_t ca[ROWS][32], cb[ROWS][32];
            for (int r = 0; r < ROWS; r++) {
                if constexpr (KIND == Kind::N9) {
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[r][c * 16 + i];
                        ca[r][i]      = kT1Tab[b & 0xF];
                        cb[r][i]      = kT2Tab[b & 0xF];
                        ca[r][16 + i] = kT1Tab[b >> 4];
                        cb[r][16 + i] = kT2Tab[b >> 4];
                    }
                } else if constexpr (KIND == Kind::I4) {
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[r][c * 16 + i];
                        ca[r][i]      = (int8_t) ((b & 0xF) - 8);
                        ca[r][16 + i] = (int8_t) ((b >> 4) - 8);
                    }
                } else {
                    std::memcpy(ca[r], blk[r] + c * 32, 32);
                }
            }
            for (int t = 0; t < TOKENS; t++) {
                const int16_t * qr = ctx.q + (s0 + t) * ctx.in
                                   + chunk * 32;
                float d = ctx.dy[(s0 + t) * ctx.nchunk + chunk];
                for (int r = 0; r < ROWS; r++) {
                    int32_t da = 0;
                    for (int i = 0; i < 32; i++)
                        da += (int32_t) ca[r][i] * qr[i];
                    if constexpr (KIND == Kind::N9) {
                        int32_t db = 0;
                        for (int i = 0; i < 32; i++)
                            db += (int32_t) cb[r][i] * qr[i];
                        acc[r][t] += d * (p0[r] * (float) da
                                          + p1[r] * (float) db);
                    } else {
                        acc[r][t] += d * (p0[r] * (float) da
                            + p1[r] * (float) ctx.sumq[
                                (s0 + t) * ctx.nchunk + chunk]);
                    }
                }
            }
#endif
        }
    }
    for (int r = 0; r < ROWS; r++)
        for (int t = 0; t < TOKENS; t++)
            ctx.y[(s0 + t) * ctx.y_stride + o + r] = acc[r][t];
}

// All output rows in [o_begin, o_end) for one token tile:
// main form (4 rows, or 2 rows for the 16-token test tile),
// then leftover rows in the 2-row and 1-row forms.
template <Kind KIND, int TOKENS>
void tile_rows(const TileCtx & ctx, int64_t o_begin, int64_t o_end,
               int64_t s0) {
    constexpr int main_rows = TOKENS == 16 ? 2 : 4;
    int64_t o = o_begin;
    for (; o + main_rows <= o_end; o += main_rows)
        tile_kernel<KIND, main_rows, TOKENS>(ctx, o, s0);
    for (; o + 2 <= o_end; o += 2)
        tile_kernel<KIND, 2, TOKENS>(ctx, o, s0);
    if (o < o_end)
        tile_kernel<KIND, 1, TOKENS>(ctx, o, s0);
}

template <Kind KIND>
void tile_dispatch(
        const TileCtx & ctx, int64_t o_begin, int64_t o_end,
        const std::vector<std::pair<int64_t, int>> & tiles) {
    for (const auto & tile : tiles) {
        int64_t s0 = tile.first;
        switch (tile.second) {
            case 16: tile_rows<KIND, 16>(ctx, o_begin, o_end, s0); break;
            case 8:  tile_rows<KIND, 8>(ctx, o_begin, o_end, s0); break;
            case 4:  tile_rows<KIND, 4>(ctx, o_begin, o_end, s0); break;
            case 2:  tile_rows<KIND, 2>(ctx, o_begin, o_end, s0); break;
            default: tile_rows<KIND, 1>(ctx, o_begin, o_end, s0); break;
        }
    }
}

}  // namespace


// Quantized activations shared by one linear or a whole group of
// linears with the same input (quant_linear_group). QuantInput
// is the single buffer set; QuantScratch is its group-path name.
using QuantScratch = QuantInput;
template <ActXform XF>
static void quantize_input_into(QuantInput & qi,
                                const std::vector<float> & x,
                                int64_t seq, int64_t in,
                                const float * col_mul, bool need_sumx);

struct ArgmaxSink {
    const ArgmaxOptions * opt = nullptr;
    // One cache line per worker slot: adjacent slots written
    // per row false-share and cost more than the scan saved.
    struct alignas(64) Slot {
        int64_t id = -1;
        float val = -std::numeric_limits<float>::infinity();
        char pad[64 - 16];
    };
    Slot slots[16];
    explicit ArgmaxSink(const ArgmaxOptions * o) : opt(o) {}
    void consider(int worker, int64_t id, float v) {
        if (std::isnan(v))
            v = -std::numeric_limits<float>::infinity();
        if (id < opt->ban_below && id != opt->allow_a &&
            id != opt->allow_b)
            v = -1e30f;
        if (opt->rep_counts && opt->rep_penalty != 1.0 &&
            opt->rep_counts[id] > 0)
            v = v > 0 ? v / (float) opt->rep_penalty
                      : v * (float) opt->rep_penalty;
        Slot & slot = slots[worker & 15];
        if (slot.id < 0 || v > slot.val ||
            (v == slot.val && id < slot.id)) {
            slot.id = id;
            slot.val = v;
        }
    }
    int64_t merge(float * best_value) const {
        int64_t id = -1;
        float val = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < 16; i++) {
            if (slots[i].id < 0) continue;
            if (id < 0 || slots[i].val > val ||
                (slots[i].val == val && slots[i].id < id)) {
                id = slots[i].id;
                val = slots[i].val;
            }
        }
        if (best_value) *best_value = val;
        return id;
    }
};

template <ActXform XF>
static void quantize_scratch(const std::vector<float> & x, int64_t seq,
                             int64_t in, const float * col_mul,
                             QuantScratch & scratch, bool need_sumx) {
    quantize_input_into<XF>(scratch, x, seq, in, col_mul, need_sumx);
}

// Quantize an activation once so every projection sharing the
// same input (GDP v/k/q/a/b/z, attention q/k/v: six and three
// quantizations of the same h per layer visit before) reuses
// it, and batched projections share one dispatch. q values are
// identical to the per-call form. sumq_d = dy*sum(q) is
// precomputed so the NEON min-term correction is one scalar
// FMA per row-chunk instead of a double multiply chain.
template <ActXform XF>
static void quantize_input_into(QuantInput & qi,
                                const std::vector<float> & x,
                                int64_t seq, int64_t in,
                                const float * col_mul, bool need_sumx) {
    if constexpr (XF == ActXform::ColMul) if (!col_mul)
        fail("quantize ColMul without multipliers");
    if (seq <= 0 || in <= 0 || in % 32 != 0) fail("quantize dims");
    if ((int64_t) x.size() != seq * in) fail("quantize input size");
    ProfileScope ascope(ProfileStage::ActivationQuant);
    int64_t nchunk = in / 32;
    qi.dy.resize((size_t) seq * nchunk);
    qi.sumq.resize((size_t) seq * nchunk);
    qi.sumq_d.resize((size_t) seq * nchunk);
    qi.sumx.assign((size_t) seq, 0.0);
#ifdef TUCY_NEON_DOT
    qi.qa.resize((size_t) seq * in);
    qi.qb.resize((size_t) seq * in);
#else
    qi.q.resize((size_t) seq * in);
#endif
    std::vector<float> & dy = qi.dy;
    std::vector<int32_t> & sumq = qi.sumq;
    std::vector<double> & sumx = qi.sumx;
#ifdef TUCY_NEON_DOT
    std::vector<int8_t> & qa = qi.qa;
    std::vector<int8_t> & qb = qi.qb;
    const float qmax = 32511.0f;  // qa = (q+128)>>8 stays int8
#else
    std::vector<int16_t> & q = qi.q;
    const float qmax = 32767.0f;
#endif
    // Quantize tokens in parallel in prefill: this loop is
    // seq * in values on the serial path of every call (loop4
    // re-quantizes ~2.6M values per token across calls), while
    // the matmul below already uses every worker. Each token
    // writes only its own dy/sumq/sumx/qa/qb slice and the
    // arithmetic is unchanged, so q values are identical.
    auto xv_scalar = [&](float v, int64_t i) {
        if (XF == ActXform::Relu2) {
            v = std::max(v, 0.0f);
            return v * v;
        }
        if (XF == ActXform::ColMul) return v * col_mul[i];
        return v;
    };
#ifdef TUCY_NEON_DOT
    auto xv4 = [&](float32x4_t v, int64_t i) {
        if (XF == ActXform::Relu2) {
            // (v < 0) ? 0 : v keeps NaN, like std::max(v, 0);
            // vmaxq would return the numeric operand instead.
            v = vbslq_f32(vcltq_f32(v, vdupq_n_f32(0)),
                          vdupq_n_f32(0), v);
            return vmulq_f32(v, v);
        }
        if (XF == ActXform::ColMul)
            return vmulq_f32(v, vld1q_f32(col_mul + i));
        return v;
    };
#elif defined(__AVX2__)
    auto xv8 = [&](__m256 v, int64_t i) {
        if (XF == ActXform::Relu2) {
            // Operand order keeps NaN, like std::max(v, 0).
            v = _mm256_max_ps(_mm256_setzero_ps(), v);
            return _mm256_mul_ps(v, v);
        }
        if (XF == ActXform::ColMul)
            return _mm256_mul_ps(v, _mm256_loadu_ps(col_mul + i));
        return v;
    };
#endif
    auto quantize_tokens = [&](int64_t s_begin, int64_t s_end) {
    for (int64_t s = s_begin; s < s_end; s++) {
        const float * xr = &x[(size_t) s * in];
        // sumx feeds only the N9 beta term; I4/I8 (most of the
        // traffic) never read it, so the serial double loop
        // over `in` per call is skipped there. N9 keeps the
        // exact serial double sum, bit-identical.
        if (need_sumx)
            for (int64_t i = 0; i < in; i++)
                sumx[(size_t) s] += xv_scalar(xr[i], i);
        for (int64_t c = 0; c < nchunk; c++) {
            const float * xc = xr + c * 32;
            float mx = 0;
#ifdef TUCY_NEON_DOT
            {
                float32x4_t m = vdupq_n_f32(0);
                for (int i = 0; i < 32; i += 4)
                    m = vmaxq_f32(m, vabsq_f32(
                        xv4(vld1q_f32(xc + i), c * 32 + i)));
                mx = vmaxvq_f32(m);
            }
#elif defined(__AVX2__)
            {
                __m256 m = _mm256_setzero_ps();
                const __m256 absmask = _mm256_castsi256_ps(
                    _mm256_set1_epi32(0x7FFFFFFF));
                for (int i = 0; i < 32; i += 8)
                    m = _mm256_max_ps(m, _mm256_and_ps(
                        xv8(_mm256_loadu_ps(xc + i), c * 32 + i),
                        absmask));
                __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m),
                                         _mm256_extractf128_ps(m, 1));
                m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
                m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
                mx = _mm_cvtss_f32(m128);
            }
#else
            for (int i = 0; i < 32; i++)
                mx = std::max(mx, std::fabs(xv_scalar(xc[i], c * 32 + i)));
#endif
            float d = mx / qmax;
            dy[(size_t) s * nchunk + c] = d;
            int32_t sq = 0;
            if (d == 0) {
#ifdef TUCY_NEON_DOT
                std::memset(&qa[(size_t) s * in + c * 32], 0, 32);
                std::memset(&qb[(size_t) s * in + c * 32], 0, 32);
#else
                std::memset(&q[(size_t) s * in + c * 32], 0,
                            32 * sizeof(int16_t));
#endif
            } else {
                float inv = 1.0f / d;
#ifdef TUCY_NEON_DOT
                int8_t * qar = &qa[(size_t) s * in + c * 32];
                int8_t * qbr = &qb[(size_t) s * in + c * 32];
                int32x4_t vsq = vdupq_n_s32(0);
                for (int i = 0; i < 32; i += 8) {
                    int32x4_t q0, q1;
                    float32x4_t v0 = vrndnq_f32(vmulq_n_f32(
                        xv4(vld1q_f32(xc + i), c * 32 + i), inv));
                    float32x4_t v1 = vrndnq_f32(vmulq_n_f32(
                        xv4(vld1q_f32(xc + i + 4), c * 32 + i + 4),
                        inv));
                    v0 = vmaxq_f32(vminq_f32(v0, vdupq_n_f32(qmax)),
                                   vdupq_n_f32(-qmax));
                    v1 = vmaxq_f32(vminq_f32(v1, vdupq_n_f32(qmax)),
                                   vdupq_n_f32(-qmax));
                    q0 = vcvtq_s32_f32(v0);
                    q1 = vcvtq_s32_f32(v1);
                    vsq = vaddq_s32(vsq, vaddq_s32(q0, q1));
                    int16x8_t qa16 = vcombine_s16(
                        vmovn_s32(vshrq_n_s32(
                            vaddq_s32(q0, vdupq_n_s32(128)), 8)),
                        vmovn_s32(vshrq_n_s32(
                            vaddq_s32(q1, vdupq_n_s32(128)), 8)));
                    int16x8_t qb16 = vcombine_s16(vmovn_s32(q0),
                                                  vmovn_s32(q1));
                    vst1_s8(qar + i, vmovn_s16(qa16));
                    vst1_s8(qbr + i, vmovn_s16(qb16));
                }
                sq = vaddvq_s32(vsq);
#elif defined(__AVX2__)
                int16_t * qr = &q[(size_t) s * in + c * 32];
                __m256i vsq = _mm256_setzero_si256();
                const __m256 vinv = _mm256_set1_ps(inv);
                const __m256 vmaxv = _mm256_set1_ps(qmax);
                const __m256 vminv = _mm256_set1_ps(-qmax);
                for (int i = 0; i < 32; i += 16) {
                    __m256i iv[2];
                    for (int h = 0; h < 2; h++) {
                        __m256 v = _mm256_round_ps(
                            _mm256_mul_ps(
                                xv8(_mm256_loadu_ps(xc + i + h * 8),
                                    c * 32 + i + h * 8), vinv),
                            _MM_FROUND_TO_NEAREST_INT
                                | _MM_FROUND_NO_EXC);
                        v = _mm256_max_ps(_mm256_min_ps(v, vmaxv), vminv);
                        iv[h] = _mm256_cvtps_epi32(v);
                        vsq = _mm256_add_epi32(vsq, iv[h]);
                    }
                    // packs_epi32 interleaves 128-bit lanes:
                    // [a0..3, b0..3, a4..7, b4..7]; permute to
                    // [a0..7, b0..7] before storing 16 int16.
                    __m256i pk = _mm256_packs_epi32(iv[0], iv[1]);
                    pk = _mm256_permute4x64_epi64(pk, 0xD8);
                    _mm256_storeu_si256((__m256i *) (qr + i), pk);
                }
                __m128i sq128 = _mm_add_epi32(
                    _mm256_castsi256_si128(vsq),
                    _mm256_extracti128_si256(vsq, 1));
                sq128 = _mm_hadd_epi32(sq128, sq128);
                sq128 = _mm_hadd_epi32(sq128, sq128);
                sq = _mm_cvtsi128_si32(sq128);
#else
                for (int i = 0; i < 32; i++) {
                    float v = std::nearbyint(
                        xv_scalar(xc[i], c * 32 + i) * inv);
                    v = std::max(-qmax, std::min(qmax, v));
                    int32_t qv = (int32_t) v;
                    sq += qv;
                    q[(size_t) s * in + c * 32 + i] = (int16_t) qv;
                }
#endif
            }
            sumq[(size_t) s * nchunk + c] = sq;
            qi.sumq_d[(size_t) s * nchunk + c] = d * (float) sq;
        }
    }
    };
    if (seq >= 4 && seq * in >= 32768)
        parallel_ranges(seq, 2, quantize_tokens);
    else
        quantize_tokens(0, seq);
    ascope.reset();
    qi.seq = seq;
    qi.in = in;
}

// Rows [o_begin, o_end) of one quantized matrix against a
// pre-quantized input. Writes yv[s * y_stride + o] for those
// rows. Shared by quant_linear_xform (group/tile caller),
// quant_linear_q and quant_linear_multi (single dispatch), so
// every path runs the same row kernel: decode1 at seq == 1,
// NEON small-seq tile at seq <= 8, row-outer decode-once
// otherwise. Per-row accumulation order is identical on all
// paths, so results are bit-identical between them.
static void quant_kernel_range(const Tensor & t, const QuantInput & qi,
                               int64_t /*out*/,
                               const std::vector<float> * bias,
                               float * yv, int64_t y_stride,
                               int64_t o_begin, int64_t o_end,
                               int worker = 0,
                               ArgmaxSink * sink = nullptr) {
    const int64_t seq = qi.seq, in = qi.in;
    const int64_t nchunk = in / 32;
    const std::vector<float> & dy = qi.dy;
    const std::vector<int32_t> & sumq = qi.sumq;
    const std::vector<double> & sumx = qi.sumx;
#ifdef TUCY_NEON_DOT
    const std::vector<int8_t> & qa = qi.qa;
    const std::vector<int8_t> & qb = qi.qb;
#else
    const std::vector<int16_t> & q = qi.q;
#endif
    float * yptr = yv;
    const int64_t ystride = y_stride;
    const uint8_t * r = t.data();
    int64_t groups_per_row = in / 128;
    [[maybe_unused]] auto gp = [&](const uint8_t * blk, int off) {
        uint16_t h;
        std::memcpy(&h, blk + off, 2);
        return fp16_to_f32(h);
    };
    // Both fp16 group params in one hardware conversion where
    // available (read_gp2 above); exact same values as gp().
    auto gp2 = [&](const uint8_t * blk, int off, float & p0, float & p1) {
        read_gp2(blk, off, p0, p1);
    };
#ifdef TUCY_NEON_DOT
    static const int8_t t1_tab[16] =
        {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
    static const int8_t t2_tab[16] =
        {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
    const int8x16_t vt1 = vld1q_s8(t1_tab);
    const int8x16_t vt2 = vld1q_s8(t2_tab);
    const uint8x16_t vmask = vdupq_n_u8(0xF);
    const int8x16_t veight = vdupq_n_s8(8);
#endif
    // Row outer, token inner: each weight block is decoded once and
    // reused for every token in the chunk (decode-once). Rows are
    // independent, partitioned over the worker pool; each worker
    // writes only its own output columns and accumulates a row in
    // registers, writing y once per row.
    auto run_rows = [&](int64_t o_begin, int64_t o_end, int worker) {
    thread_local std::vector<double> acc;
    acc.assign((size_t) seq, 0.0);
    // Per-token vector accumulators persist across groups (one
    // horizontal reduction per row-token, not per group); only
    // float accumulation order changes, integer dots stay
    // exact. Only while faccs fits L1 (seq <= 128); larger seq
    // keeps the per-group reduction.
    [[maybe_unused]] const bool persist_facc = seq <= 128;
    thread_local std::vector<double> corrs;
    corrs.assign(persist_facc ? (size_t) seq : 0, 0.0);
#ifdef TUCY_NEON_DOT
    thread_local std::vector<float32x4_t> faccs;
    faccs.assign(persist_facc ? (size_t) seq : 0, vdupq_n_f32(0));
#elif defined(__AVX2__)
    struct alignas(32) Facc256 { __m256 v; };
    thread_local std::vector<Facc256> faccs;
    faccs.assign(persist_facc ? (size_t) seq : 0,
                 Facc256{_mm256_setzero_ps()});
#endif
    for (int64_t o = o_begin; o < o_end; o++) {
        float beta = 0;
        if (t.kind == Kind::N9) {
            uint64_t groups = t.n_codes / 128;
            uint16_t bh;
            std::memcpy(&bh, r + groups * 68 + (uint64_t) o * 2, 2);
            beta = fp16_to_f32(bh);
        }
        for (int64_t s = 0; s < seq; s++)
            acc[(size_t) s] = (bias ? (*bias)[(size_t) o] : 0.0)
                            + (double) beta * sumx[(size_t) s];
#if defined(TUCY_NEON_DOT) || defined(__AVX2__)
        for (int64_t s = 0; persist_facc && s < seq; s++) {
            corrs[(size_t) s] = 0.0;
#ifdef TUCY_NEON_DOT
            faccs[(size_t) s] = vdupq_n_f32(0);
#else
            faccs[(size_t) s].v = _mm256_setzero_ps();
#endif
        }
#endif
        for (int64_t g = 0; g < groups_per_row; g++) {
            uint64_t flat_g = (uint64_t) o * groups_per_row + g;
            float p0 = 0, p1 = 0;
#ifdef TUCY_NEON_DOT
            int8x16_t ca[8], cb[8];
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 24, 0, 0);
                for (int k = 0; k < 4; k++) {
                    uint8x16_t b = vld1q_u8(blk + k * 16);
                    uint8x16_t lo = vandq_u8(b, vmask);
                    uint8x16_t hi = vshrq_n_u8(b, 4);
                    ca[k*2]   = vqtbl1q_s8(vt1, lo);
                    cb[k*2]   = vqtbl1q_s8(vt2, lo);
                    ca[k*2+1] = vqtbl1q_s8(vt1, hi);
                    cb[k*2+1] = vqtbl1q_s8(vt2, hi);
                }
                gp2(blk, 64, p0, p1);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 24, 0, 0);
                for (int k = 0; k < 4; k++) {
                    uint8x16_t b = vld1q_u8(blk + k * 16);
                    ca[k*2]   = vreinterpretq_s8_u8(vandq_u8(b, vmask));
                    ca[k*2+1] = vreinterpretq_s8_u8(vshrq_n_u8(b, 4));
                }
                gp2(blk, 64, p0, p1);
            } else {  // I8: codes already signed in resident
                const uint8_t * blk = r + flat_g * 132;
                __builtin_prefetch(blk + 132 * 24, 0, 0);
                for (int k = 0; k < 8; k++)
                    ca[k] = vld1q_s8((const int8_t *) blk + k * 16);
                gp2(blk, 128, p0, p1);
            }
            for (int64_t s = 0; s < seq; s++) {
                const int8_t * qar = &qa[(size_t) s * in + g * 128];
                const int8_t * qbr = &qb[(size_t) s * in + g * 128];
                float32x4_t facc = persist_facc
                    ? faccs[(size_t) s] : vdupq_n_f32(0);
                float corr = persist_facc
                    ? (float) corrs[(size_t) s] : 0;
                float p1adj = t.kind == Kind::I4
                    ? std::fma(-8.0f, p0, p1) : p1;
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) s * nchunk + chunk];
                    int32x4_t da = vdotq_s32(vdupq_n_s32(0),
                        ca[c*2], vld1q_s8(qar + c * 32));
                    da = vdotq_s32(da, ca[c*2+1],
                                   vld1q_s8(qar + c * 32 + 16));
                    int32x4_t db = vdotq_s32(vdupq_n_s32(0),
                        ca[c*2], vld1q_s8(qbr + c * 32));
                    db = vdotq_s32(db, ca[c*2+1],
                                   vld1q_s8(qbr + c * 32 + 16));
                    int32x4_t dot = vmlaq_n_s32(db, da, 256);
                    facc = vfmaq_n_f32(facc, vcvtq_f32_s32(dot), d * p0);
                    if (t.kind != Kind::N9)
                        corr = std::fma(p1adj,
                            qi.sumq_d[(size_t) s * nchunk + chunk], corr);
                    if (t.kind == Kind::N9) {
                        int32x4_t ea = vdotq_s32(vdupq_n_s32(0),
                            cb[c*2], vld1q_s8(qar + c * 32));
                        ea = vdotq_s32(ea, cb[c*2+1],
                                       vld1q_s8(qar + c * 32 + 16));
                        int32x4_t eb = vdotq_s32(vdupq_n_s32(0),
                            cb[c*2], vld1q_s8(qbr + c * 32));
                        eb = vdotq_s32(eb, cb[c*2+1],
                                       vld1q_s8(qbr + c * 32 + 16));
                        int32x4_t dot2 = vmlaq_n_s32(eb, ea, 256);
                        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(dot2),
                                           d * p1);
                    }
                }
                if (persist_facc) {
                    faccs[(size_t) s] = facc;
                    corrs[(size_t) s] = corr;
                } else {
                    acc[(size_t) s] += (double) vaddvq_f32(facc)
                                     + (double) corr;
                }
            }
#elif defined(__AVX2__)
            __m256i ca[4], cb[4];
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 24, 0, 0);
                alignas(16) static const int8_t t1_tab[16] =
                    {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
                alignas(16) static const int8_t t2_tab[16] =
                    {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
                __m128i vt1 = _mm_load_si128((const __m128i *) t1_tab);
                __m128i vt2 = _mm_load_si128((const __m128i *) t2_tab);
                __m128i vmask = _mm_set1_epi8(0xF);
                for (int k = 0; k < 4; k++) {
                    __m128i b = _mm_loadu_si128(
                        (const __m128i *) (blk + k * 16));
                    __m128i lo = _mm_and_si128(b, vmask);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), vmask);
                    ca[k] = _mm256_set_m128i(_mm_shuffle_epi8(vt1, hi),
                                             _mm_shuffle_epi8(vt1, lo));
                    cb[k] = _mm256_set_m128i(_mm_shuffle_epi8(vt2, hi),
                                             _mm_shuffle_epi8(vt2, lo));
                }
                gp2(blk, 64, p0, p1);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 24, 0, 0);
                __m128i vmask = _mm_set1_epi8(0xF);
                __m128i veight = _mm_set1_epi8(8);
                for (int k = 0; k < 4; k++) {
                    __m128i b = _mm_loadu_si128(
                        (const __m128i *) (blk + k * 16));
                    __m128i lo = _mm_sub_epi8(_mm_and_si128(b, vmask), veight);
                    __m128i hi = _mm_sub_epi8(
                        _mm_and_si128(_mm_srli_epi16(b, 4), vmask), veight);
                    ca[k] = _mm256_set_m128i(hi, lo);
                }
                gp2(blk, 64, p0, p1);
            } else {
                const uint8_t * blk = r + flat_g * 132;
                __builtin_prefetch(blk + 132 * 24, 0, 0);
                for (int k = 0; k < 4; k++)
                    ca[k] = _mm256_loadu_si256(
                        (const __m256i *) (blk + k * 32));
                gp2(blk, 128, p0, p1);
            }
            auto dot32 = [&](__m256i code, const int16_t * qr) {
                __m256i lo = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(code)),
                    _mm256_loadu_si256((const __m256i *) qr));
                __m256i hi = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(code, 1)),
                    _mm256_loadu_si256((const __m256i *) (qr + 16)));
                return _mm256_add_epi32(lo, hi);
            };
            for (int64_t s = 0; s < seq; s++) {
                const int16_t * qr = &q[(size_t) s * in + g * 128];
                __m256 facc = persist_facc
                    ? faccs[(size_t) s].v : _mm256_setzero_ps();
                double corr = persist_facc ? corrs[(size_t) s] : 0;
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) s * nchunk + chunk];
                    __m256 term = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(dot32(ca[c], qr + c * 32)),
                        _mm256_set1_ps(d * p0));
                    facc = _mm256_add_ps(facc, term);
                    if (t.kind == Kind::N9) {
                        __m256 term2 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(dot32(cb[c], qr + c * 32)),
                            _mm256_set1_ps(d * p1));
                        facc = _mm256_add_ps(facc, term2);
                    } else {
                        corr += (double) d * p1
                              * sumq[(size_t) s * nchunk + chunk];
                    }
                }
                if (persist_facc) {
                    faccs[(size_t) s].v = facc;
                    corrs[(size_t) s] = corr;
                } else {
                    __m128 s128 = _mm_add_ps(
                        _mm256_castps256_ps128(facc),
                        _mm256_extractf128_ps(facc, 1));
                    s128 = _mm_hadd_ps(s128, s128);
                    s128 = _mm_hadd_ps(s128, s128);
                    acc[(size_t) s] += (double) _mm_cvtss_f32(s128)
                                     + corr;
                }
            }
#else
            int8_t code_a[128], code_b[128];
            const int8_t * pa = code_a;
            const int8_t * pb = nullptr;
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + flat_g * 68;
                static const int8_t t1_tab[16] =
                    {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
                static const int8_t t2_tab[16] =
                    {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
                for (int k = 0; k < 4; k++)
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[k * 16 + i];
                        code_a[k*32 + i]      = t1_tab[b & 0xF];
                        code_b[k*32 + i]      = t2_tab[b & 0xF];
                        code_a[k*32 + 16 + i] = t1_tab[b >> 4];
                        code_b[k*32 + 16 + i] = t2_tab[b >> 4];
                    }
                pb = code_b;
                gp2(blk, 64, p0, p1);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + flat_g * 68;
                for (int k = 0; k < 4; k++)
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[k * 16 + i];
                        code_a[k*32 + i]      = (int8_t) ((b & 0xF) - 8);
                        code_a[k*32 + 16 + i] = (int8_t) ((b >> 4) - 8);
                    }
                gp2(blk, 64, p0, p1);
            } else {
                const uint8_t * blk = r + flat_g * 132;
                pa = (const int8_t *) blk;
                gp2(blk, 128, p0, p1);
            }
            for (int64_t s = 0; s < seq; s++) {
                const int16_t * qr = &q[(size_t) s * in + g * 128];
                double gacc = 0;
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) s * nchunk + chunk];
                    int32_t da = 0;
                    for (int i = 0; i < 32; i++)
                        da += (int32_t) pa[c*32+i] * qr[c*32+i];
                    if (pb) {
                        int32_t db = 0;
                        for (int i = 0; i < 32; i++)
                            db += (int32_t) pb[c*32+i] * qr[c*32+i];
                        gacc += (double) d * (p0 * da + p1 * db);
                    } else {
                        gacc += (double) d * (p0 * da
                               + p1 * sumq[(size_t) s * nchunk + chunk]);
                    }
                }
                acc[(size_t) s] += gacc;
            }
#endif
        }
#if defined(TUCY_NEON_DOT) || defined(__AVX2__)
        for (int64_t s = 0; persist_facc && s < seq; s++) {
#ifdef TUCY_NEON_DOT
            acc[(size_t) s] += (double) vaddvq_f32(faccs[(size_t) s])
                             + corrs[(size_t) s];
#else
            __m128 s128 = _mm_add_ps(
                _mm256_castps256_ps128(faccs[(size_t) s].v),
                _mm256_extractf128_ps(faccs[(size_t) s].v, 1));
            s128 = _mm_hadd_ps(s128, s128);
            s128 = _mm_hadd_ps(s128, s128);
            acc[(size_t) s] += (double) _mm_cvtss_f32(s128)
                             + corrs[(size_t) s];
#endif
        }
#endif
        for (int64_t s = 0; s < seq; s++)
            if (sink) sink->consider(worker, o, (float) acc[(size_t) s]);
            else yptr[(size_t) s * ystride + o] = (float) acc[(size_t) s];
    }
    };
    // Decode (seq == 1) four rows at a time, chunk by chunk: the
    // activation loads and dy are shared by both rows and code
    // registers stay small (the group-at-a-time form above holds
    // 16 code vectors for N9, leaving no room for a second row).
    // Per-row accumulation order is unchanged, so x86 results are
    // bit-identical to the single-row path.
#if defined(TUCY_NEON_DOT) || defined(__AVX2__)
    auto run_decode1 = [&](int64_t o_begin, int64_t o_end, int worker) {
        const int64_t stride = t.kind == Kind::I8 ? 132 : 68;
        const int64_t poff = t.kind == Kind::I8 ? 128 : 64;
#ifdef __AVX2__
        alignas(16) static const int8_t t1_tab[16] =
            {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
        alignas(16) static const int8_t t2_tab[16] =
            {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
        const __m128i avt1 = _mm_load_si128((const __m128i *) t1_tab);
        const __m128i avt2 = _mm_load_si128((const __m128i *) t2_tab);
        const __m128i avmask = _mm_set1_epi8(0xF);
        const __m128i aveight = _mm_set1_epi8(8);
#endif
        auto decode_row_block = [&](auto rows_ic, int64_t o) {
            constexpr int ROWS = decltype(rows_ic)::value;
            double accr[4];
            for (int row = 0; row < ROWS; row++) {
                float beta = 0;
                if (t.kind == Kind::N9) {
                    uint64_t groups = t.n_codes / 128;
                    uint16_t bh;
                    std::memcpy(&bh,
                                r + groups * 68 + (uint64_t) (o + row) * 2,
                                2);
                    beta = fp16_to_f32(bh);
                }
                accr[row] = (bias ? (*bias)[(size_t) (o + row)] : 0.0)
                          + (double) beta * sumx[0];
            }
#ifdef TUCY_NEON_DOT
            // facc/corr_f persist across groups, flush to double
            // every 8 groups: per-group horizontal reduction +
            // double correction was ~6 instr per 128 weights/row.
            // Integer dots exact; float combine rounding moves
            // at 1e-7 relative level typically (fixture checked).
            float32x4_t facc_p[4] = {vdupq_n_f32(0), vdupq_n_f32(0),
                                     vdupq_n_f32(0), vdupq_n_f32(0)};
            float corr_f[4] = {0, 0, 0, 0};
#else
            // facc/corr persist across groups: one horizontal
            // reduction per row instead of one per group.
            // Integer dots exact; float order only.
            __m256 facc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps()};
            double corr_p[4] = {0, 0, 0, 0};
#endif
            for (int64_t g = 0; g < groups_per_row; g++) {
                const uint8_t * blk[4];
                float p0[4], p1[4];
                [[maybe_unused]] double corr[4] = {0, 0, 0, 0};
                for (int row = 0; row < ROWS; row++) {
                    blk[row] = r + ((uint64_t) (o + row) * groups_per_row
                                    + g) * stride;
                    __builtin_prefetch(blk[row] + stride * 24, 0, 0);
                    gp2(blk[row], (int) poff, p0[row], p1[row]);
                }
#ifdef TUCY_NEON_DOT
                const int8_t * qar = &qa[(size_t) g * 128];
                const int8_t * qbr = &qb[(size_t) g * 128];
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) chunk];
                    int8x16_t qa0 = vld1q_s8(qar + c * 32);
                    int8x16_t qa1 = vld1q_s8(qar + c * 32 + 16);
                    int8x16_t qb0 = vld1q_s8(qbr + c * 32);
                    int8x16_t qb1 = vld1q_s8(qbr + c * 32 + 16);
                    for (int row = 0; row < ROWS; row++) {
                        int8x16_t ca0, ca1, cb0, cb1;
                        if (t.kind == Kind::N9) {
                            uint8x16_t b = vld1q_u8(blk[row] + c * 16);
                            uint8x16_t lo = vandq_u8(b, vmask);
                            uint8x16_t hi = vshrq_n_u8(b, 4);
                            ca0 = vqtbl1q_s8(vt1, lo);
                            cb0 = vqtbl1q_s8(vt2, lo);
                            ca1 = vqtbl1q_s8(vt1, hi);
                            cb1 = vqtbl1q_s8(vt2, hi);
                        } else if (t.kind == Kind::I4) {
                            // Unsigned nibbles 0..15 as int8:
                            // w = p0*code + (p1 - 8*p0) folds -8
                            // into min term, drops 2 subs/chunk.
                            uint8x16_t b = vld1q_u8(blk[row] + c * 16);
                            ca0 = vreinterpretq_s8_u8(vandq_u8(b, vmask));
                            ca1 = vreinterpretq_s8_u8(vshrq_n_u8(b, 4));
                            cb0 = cb1 = ca0;
                        } else {
                            ca0 = vld1q_s8((const int8_t *) blk[row]
                                           + c * 32);
                            ca1 = vld1q_s8((const int8_t *) blk[row]
                                           + c * 32 + 16);
                            cb0 = cb1 = ca0;
                        }
                        int32x4_t da = vdotq_s32(vdotq_s32(
                            vdupq_n_s32(0), ca0, qa0), ca1, qa1);
                        int32x4_t db = vdotq_s32(vdotq_s32(
                            vdupq_n_s32(0), ca0, qb0), ca1, qb1);
                        int32x4_t dot = vmlaq_n_s32(db, da, 256);
                        facc_p[row] = vfmaq_n_f32(
                            facc_p[row], vcvtq_f32_s32(dot), d * p0[row]);
                        if (t.kind == Kind::N9) {
                            int32x4_t ea = vdotq_s32(vdotq_s32(
                                vdupq_n_s32(0), cb0, qa0), cb1, qa1);
                            int32x4_t eb = vdotq_s32(vdotq_s32(
                                vdupq_n_s32(0), cb0, qb0), cb1, qb1);
                            int32x4_t dot2 = vmlaq_n_s32(eb, ea, 256);
                            facc_p[row] = vfmaq_n_f32(
                                facc_p[row], vcvtq_f32_s32(dot2),
                                d * p1[row]);
                        } else {
                            float p1adj = t.kind == Kind::I4
                                ? std::fma(-8.0f, p0[row], p1[row])
                                : p1[row];
                            corr_f[row] = std::fma(
                                p1adj, qi.sumq_d[(size_t) chunk],
                                corr_f[row]);
                        }
                    }
                }
                if ((g & 7) == 7 || g + 1 == groups_per_row)
                    for (int row = 0; row < ROWS; row++) {
                        accr[row] += (double) vaddvq_f32(facc_p[row])
                                   + (double) corr_f[row];
                        facc_p[row] = vdupq_n_f32(0);
                        corr_f[row] = 0;
                    }
#else  // AVX2
                const int16_t * qr = &q[(size_t) g * 128];
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) chunk];
                    __m256i qlo = _mm256_loadu_si256(
                        (const __m256i *) (qr + c * 32));
                    __m256i qhi = _mm256_loadu_si256(
                        (const __m256i *) (qr + c * 32 + 16));
                    auto dot32 = [&](__m256i code) {
                        __m256i lo = _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(
                                _mm256_castsi256_si128(code)), qlo);
                        __m256i hi = _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(
                                _mm256_extracti128_si256(code, 1)), qhi);
                        return _mm256_add_epi32(lo, hi);
                    };
                    for (int row = 0; row < ROWS; row++) {
                        __m256i ca, cb;
                        if (t.kind == Kind::N9) {
                            __m128i b = _mm_loadu_si128(
                                (const __m128i *) (blk[row] + c * 16));
                            __m128i lo = _mm_and_si128(b, avmask);
                            __m128i hi = _mm_and_si128(
                                _mm_srli_epi16(b, 4), avmask);
                            ca = _mm256_set_m128i(
                                _mm_shuffle_epi8(avt1, hi),
                                _mm_shuffle_epi8(avt1, lo));
                            cb = _mm256_set_m128i(
                                _mm_shuffle_epi8(avt2, hi),
                                _mm_shuffle_epi8(avt2, lo));
                        } else if (t.kind == Kind::I4) {
                            __m128i b = _mm_loadu_si128(
                                (const __m128i *) (blk[row] + c * 16));
                            __m128i lo = _mm_sub_epi8(
                                _mm_and_si128(b, avmask), aveight);
                            __m128i hi = _mm_sub_epi8(
                                _mm_and_si128(_mm_srli_epi16(b, 4),
                                              avmask),
                                aveight);
                            ca = _mm256_set_m128i(hi, lo);
                            cb = ca;
                        } else {
                            ca = _mm256_loadu_si256(
                                (const __m256i *) (blk[row] + c * 32));
                            cb = ca;
                        }
                        facc[row] = _mm256_add_ps(facc[row],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(dot32(ca)),
                                _mm256_set1_ps(d * p0[row])));
                        if (t.kind == Kind::N9) {
                            facc[row] = _mm256_add_ps(facc[row],
                                _mm256_mul_ps(
                                    _mm256_cvtepi32_ps(dot32(cb)),
                                    _mm256_set1_ps(d * p1[row])));
                        } else {
                            corr_p[row] += (double) d * p1[row]
                                         * sumq[(size_t) chunk];
                        }
                    }
                }
#endif
            }
#ifndef TUCY_NEON_DOT
            for (int row = 0; row < ROWS; row++) {
                __m128 s128 = _mm_add_ps(
                    _mm256_castps256_ps128(facc[row]),
                    _mm256_extractf128_ps(facc[row], 1));
                s128 = _mm_hadd_ps(s128, s128);
                s128 = _mm_hadd_ps(s128, s128);
                accr[row] += (double) _mm_cvtss_f32(s128)
                           + corr_p[row];
            }
#endif
            for (int row = 0; row < ROWS; row++) {
                if (sink)
                    sink->consider(worker, o + row, (float) accr[row]);
                else
                    yptr[(size_t) (o + row)] = (float) accr[row];
            }
        };
        int64_t o = o_begin;
        // Auto: four rows on NEON (sdot/tbl, 32 registers; the
        // phone target of the Dory design) and for I8 on AVX2.
        // AVX2 I4/dual four-row measured slower on x86
        // (interleaved A/B, lm_head -26% threads=1), so x86
        // keeps two rows there; set_decode_rows(4) forces it.
        int rows_target = decode_rows();
        if (rows_target == 0) {
#if defined(TUCY_NEON_DOT)
            rows_target = 4;
#else
            rows_target = t.kind == Kind::I8 ? 4 : 2;
#endif
        }
        if (rows_target >= 4) {
            // Four rows (I4/dual/I8) share activation loads and
            // dy; code decode per row is unchanged and per-row
            // accumulation order is identical to the two-row
            // form, so results are bit-identical.
            // set_decode_rows(2) restores the old form for
            // interleaved A/B gates.
            for (; o + 3 < o_end; o += 4)
                decode_row_block(std::integral_constant<int, 4>{}, o);
            if (o + 2 < o_end) {
                decode_row_block(std::integral_constant<int, 3>{}, o);
                o += 3;
            }
        }
        for (; o + 1 < o_end; o += 2)
            decode_row_block(std::integral_constant<int, 2>{}, o);
        if (o < o_end)
            decode_row_block(std::integral_constant<int, 1>{}, o);
    };
#endif
#if defined(TUCY_NEON_DOT) || defined(__AVX2__)
    // Small-seq tile (2..8 tokens: speculative verify and short
    // prefill): 2 rows x up to 4 tokens, chunk by chunk. Code
    // decode is shared by the token tile, activation loads are
    // shared by both rows, and each (row, token) keeps the exact
    // group/chunk accumulation order of run_rows, so results are
    // bit-identical. Large prefill keeps run_rows: tiled forms
    // measured slower at seq=32 on x86 (code decode repeats per
    // tile), while at seq<=8 the weight stream is read once per
    // tile either way and activation reuse is the win.
    auto run_small = [&](int64_t o_begin, int64_t o_end) {
        const int64_t stride = t.kind == Kind::I8 ? 132 : 68;
        const int64_t poff = t.kind == Kind::I8 ? 128 : 64;
#ifdef __AVX2__
        alignas(16) static const int8_t t1_tab[16] =
            {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
        alignas(16) static const int8_t t2_tab[16] =
            {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
        const __m128i avt1 = _mm_load_si128((const __m128i *) t1_tab);
        const __m128i avt2 = _mm_load_si128((const __m128i *) t2_tab);
        const __m128i avmask = _mm_set1_epi8(0xF);
        const __m128i aveight = _mm_set1_epi8(8);
#endif
        auto tile = [&](auto rows_ic, int64_t o, int64_t s0, int64_t tt) {
            constexpr int ROWS = decltype(rows_ic)::value;
            double accr[2][4];
            for (int row = 0; row < ROWS; row++) {
                float beta = 0;
                if (t.kind == Kind::N9) {
                    uint64_t groups = t.n_codes / 128;
                    uint16_t bh;
                    std::memcpy(&bh,
                                r + groups * 68 + (uint64_t) (o + row) * 2,
                                2);
                    beta = fp16_to_f32(bh);
                }
                for (int64_t tk = 0; tk < tt; tk++)
                    accr[row][tk] =
                        (bias ? (*bias)[(size_t) (o + row)] : 0.0)
                        + (double) beta * sumx[(size_t) (s0 + tk)];
            }
            for (int64_t g = 0; g < groups_per_row; g++) {
                const uint8_t * blk[2];
                float p0[2], p1[2];
                double corr[2][4] = {};
                for (int row = 0; row < ROWS; row++) {
                    blk[row] = r + ((uint64_t) (o + row) * groups_per_row
                                    + g) * stride;
                    __builtin_prefetch(blk[row] + stride * 8, 0, 0);
                    gp2(blk[row], (int) poff, p0[row], p1[row]);
                }
#ifdef TUCY_NEON_DOT
                float32x4_t facc[2][4];
                for (int row = 0; row < ROWS; row++)
                    for (int tk = 0; tk < 4; tk++)
                        facc[row][tk] = vdupq_n_f32(0);
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    int8x16_t ca0[2], ca1[2], cb0[2], cb1[2];
                    for (int row = 0; row < ROWS; row++) {
                        if (t.kind == Kind::N9) {
                            uint8x16_t b = vld1q_u8(blk[row] + c * 16);
                            uint8x16_t lo = vandq_u8(b, vmask);
                            uint8x16_t hi = vshrq_n_u8(b, 4);
                            ca0[row] = vqtbl1q_s8(vt1, lo);
                            cb0[row] = vqtbl1q_s8(vt2, lo);
                            ca1[row] = vqtbl1q_s8(vt1, hi);
                            cb1[row] = vqtbl1q_s8(vt2, hi);
                        } else if (t.kind == Kind::I4) {
                            uint8x16_t b = vld1q_u8(blk[row] + c * 16);
                            ca0[row] = vsubq_s8(vreinterpretq_s8_u8(
                                                    vandq_u8(b, vmask)),
                                                veight);
                            ca1[row] = vsubq_s8(vreinterpretq_s8_u8(
                                                    vshrq_n_u8(b, 4)),
                                                veight);
                            cb0[row] = cb1[row] = ca0[row];
                        } else {
                            ca0[row] = vld1q_s8((const int8_t *) blk[row]
                                                + c * 32);
                            ca1[row] = vld1q_s8((const int8_t *) blk[row]
                                                + c * 32 + 16);
                            cb0[row] = cb1[row] = ca0[row];
                        }
                    }
                    for (int64_t tk = 0; tk < tt; tk++) {
                        int64_t s = s0 + tk;
                        float d = dy[(size_t) s * nchunk + chunk];
                        const int8_t * qar = &qa[(size_t) s * in + g * 128];
                        const int8_t * qbr = &qb[(size_t) s * in + g * 128];
                        int8x16_t qa0 = vld1q_s8(qar + c * 32);
                        int8x16_t qa1 = vld1q_s8(qar + c * 32 + 16);
                        int8x16_t qb0 = vld1q_s8(qbr + c * 32);
                        int8x16_t qb1 = vld1q_s8(qbr + c * 32 + 16);
                        for (int row = 0; row < ROWS; row++) {
                            int32x4_t da = vdotq_s32(vdotq_s32(
                                vdupq_n_s32(0), ca0[row], qa0),
                                ca1[row], qa1);
                            int32x4_t db = vdotq_s32(vdotq_s32(
                                vdupq_n_s32(0), ca0[row], qb0),
                                ca1[row], qb1);
                            int32x4_t dot = vmlaq_n_s32(db, da, 256);
                            facc[row][tk] = vfmaq_n_f32(
                                facc[row][tk], vcvtq_f32_s32(dot),
                                d * p0[row]);
                            if (t.kind == Kind::N9) {
                                int32x4_t ea = vdotq_s32(vdotq_s32(
                                    vdupq_n_s32(0), cb0[row], qa0),
                                    cb1[row], qa1);
                                int32x4_t eb = vdotq_s32(vdotq_s32(
                                    vdupq_n_s32(0), cb0[row], qb0),
                                    cb1[row], qb1);
                                int32x4_t dot2 =
                                    vmlaq_n_s32(eb, ea, 256);
                                facc[row][tk] = vfmaq_n_f32(
                                    facc[row][tk],
                                    vcvtq_f32_s32(dot2), d * p1[row]);
                            } else {
                                corr[row][tk] += (double) d * p1[row]
                                    * sumq[(size_t) s * nchunk + chunk];
                            }
                        }
                    }
                }
                for (int row = 0; row < ROWS; row++)
                    for (int64_t tk = 0; tk < tt; tk++)
                        accr[row][tk] +=
                            (double) vaddvq_f32(facc[row][tk])
                            + corr[row][tk];
#else  // AVX2
                __m256 facc[2][4];
                for (int row = 0; row < ROWS; row++)
                    for (int tk = 0; tk < 4; tk++)
                        facc[row][tk] = _mm256_setzero_ps();
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    __m256i ca[2], cb[2];
                    for (int row = 0; row < ROWS; row++) {
                        if (t.kind == Kind::N9) {
                            __m128i b = _mm_loadu_si128(
                                (const __m128i *) (blk[row] + c * 16));
                            __m128i lo = _mm_and_si128(b, avmask);
                            __m128i hi = _mm_and_si128(
                                _mm_srli_epi16(b, 4), avmask);
                            ca[row] = _mm256_set_m128i(
                                _mm_shuffle_epi8(avt1, hi),
                                _mm_shuffle_epi8(avt1, lo));
                            cb[row] = _mm256_set_m128i(
                                _mm_shuffle_epi8(avt2, hi),
                                _mm_shuffle_epi8(avt2, lo));
                        } else if (t.kind == Kind::I4) {
                            __m128i b = _mm_loadu_si128(
                                (const __m128i *) (blk[row] + c * 16));
                            __m128i lo = _mm_sub_epi8(
                                _mm_and_si128(b, avmask), aveight);
                            __m128i hi = _mm_sub_epi8(
                                _mm_and_si128(
                                    _mm_srli_epi16(b, 4), avmask),
                                aveight);
                            ca[row] = _mm256_set_m128i(hi, lo);
                            cb[row] = ca[row];
                        } else {
                            ca[row] = _mm256_loadu_si256(
                                (const __m256i *) (blk[row] + c * 32));
                            cb[row] = ca[row];
                        }
                    }
                    for (int64_t tk = 0; tk < tt; tk++) {
                        int64_t s = s0 + tk;
                        float d = dy[(size_t) s * nchunk + chunk];
                        const int16_t * qr =
                            &q[(size_t) s * in + g * 128 + c * 32];
                        __m256i qlo = _mm256_loadu_si256(
                            (const __m256i *) qr);
                        __m256i qhi = _mm256_loadu_si256(
                            (const __m256i *) (qr + 16));
                        auto dot32 = [&](__m256i code) {
                            __m256i lo = _mm256_madd_epi16(
                                _mm256_cvtepi8_epi16(
                                    _mm256_castsi256_si128(code)), qlo);
                            __m256i hi = _mm256_madd_epi16(
                                _mm256_cvtepi8_epi16(
                                    _mm256_extracti128_si256(code, 1)),
                                qhi);
                            return _mm256_add_epi32(lo, hi);
                        };
                        for (int row = 0; row < ROWS; row++) {
                            facc[row][tk] = _mm256_add_ps(
                                facc[row][tk],
                                _mm256_mul_ps(
                                    _mm256_cvtepi32_ps(dot32(ca[row])),
                                    _mm256_set1_ps(d * p0[row])));
                            if (t.kind == Kind::N9) {
                                facc[row][tk] = _mm256_add_ps(
                                    facc[row][tk],
                                    _mm256_mul_ps(
                                        _mm256_cvtepi32_ps(
                                            dot32(cb[row])),
                                        _mm256_set1_ps(d * p1[row])));
                            } else {
                                corr[row][tk] += (double) d * p1[row]
                                    * sumq[(size_t) s * nchunk + chunk];
                            }
                        }
                    }
                }
                for (int row = 0; row < ROWS; row++)
                    for (int64_t tk = 0; tk < tt; tk++) {
                        __m128 s128 = _mm_add_ps(
                            _mm256_castps256_ps128(facc[row][tk]),
                            _mm256_extractf128_ps(facc[row][tk], 1));
                        s128 = _mm_hadd_ps(s128, s128);
                        s128 = _mm_hadd_ps(s128, s128);
                        accr[row][tk] += (double) _mm_cvtss_f32(s128)
                                       + corr[row][tk];
                    }
#endif
            }
            for (int row = 0; row < ROWS; row++)
                for (int64_t tk = 0; tk < tt; tk++)
                    yptr[(size_t) (s0 + tk) * ystride + o + row] =
                        (float) accr[row][tk];
        };
        // Row pair outer, token tiles inner: at seq 5..8 the
        // second token tile re-reads the row pair's weights
        // from cache instead of streaming the whole matrix
        // twice.
        int64_t o = o_begin;
        for (; o + 1 < o_end; o += 2)
            for (int64_t s0 = 0; s0 < seq; s0 += 4)
                tile(std::integral_constant<int, 2>{}, o, s0,
                     std::min<int64_t>(4, seq - s0));
        if (o < o_end)
            for (int64_t s0 = 0; s0 < seq; s0 += 4)
                tile(std::integral_constant<int, 1>{}, o, s0,
                     std::min<int64_t>(4, seq - s0));
    };
#endif
    (void) run_small;  // AVX2 path keeps run_rows (see below)
#if defined(TUCY_NEON_DOT) || defined(__AVX2__)
    if (seq == 1) { run_decode1(o_begin, o_end, worker); return; }
#ifdef TUCY_NEON_DOT
    // NEON tile only: on AVX2 the 2x4 tile measured slower
    // than run_rows at seq=8 (register pressure, 8 facc
    // vectors), so x86 keeps the row-outer form.
    if (seq <= 8) { run_small(o_begin, o_end); return; }
#endif
#endif
    run_rows(o_begin, o_end, worker);
}

template <ActXform XF>
static std::vector<float> quant_linear_xform(
                                const Tensor & t,
                                const std::vector<float> & x, int64_t seq,
                                int64_t in, int64_t out,
                                const std::vector<float> * bias,
                                const float * col_mul,
                                const QuantScratch * pre = nullptr,
                                float * y_out = nullptr,
                                int64_t y_stride = 0,
                                ArgmaxSink * sink = nullptr) {
    uint64_t qs_t0 = now_ns();
    // Profile stage by scheme/name: body int4/dual, rest I8
    // (adapter included), rest I4 (a/b proj), lm_head separate.
    // Grouped calls count each spec linear here; the shared
    // activation quantization is profiled once in
    // quantize_scratch under ActivationQuant.
    ProfileStage qstage = ProfileStage::QuantBody;
    if (t.kind == Kind::I8) qstage = ProfileStage::QuantRestI8;
    else if (t.scheme == "rest_int4") qstage = ProfileStage::QuantRestI4;
    ProfileScope qscope(qstage);
    WorkSelection selection(
        seq == 1 ? WorkPhase::Decode : WorkPhase::Prefill,
        t.kind == Kind::N9 ? WorkScheme::N9
        : t.kind == Kind::I4 ? WorkScheme::I4
                             : WorkScheme::I8);
    if (sink && seq != 1) fail("quant_linear argmax needs seq=1");
    if (g_active_profile) {
        g_active_profile->quant_calls++;
        // lm_head bytes stay attributed to the lm_head stage
        // (its scope wraps this call in forward); the time here
        // is quant_body exclusive under it.
        profile_add_bytes(t.name == "lm_head.weight"
                              ? ProfileStage::LmHead : qstage,
                          t.resident_bytes);
    }
    const int64_t ystride = y_stride > 0 ? y_stride : out;
    if constexpr (XF == ActXform::ColMul) if (!col_mul)
        fail("quant_linear ColMul without multipliers");
    if (t.kind != Kind::N9 && t.kind != Kind::I4 && t.kind != Kind::I8)
        fail("quant_linear on non-quantized tensor " + t.name);
    if (t.resident_empty()) fail("quant_linear on dropped tensor " + t.name);
    if (in <= 0 || out <= 0 || seq <= 0) fail("quant_linear dims");
    if ((uint64_t) in * (uint64_t) out != t.n_codes)
        fail("quant_linear shape for " + t.name);
    if (t.shape.size() != 2 || t.shape[0] != out || t.shape[1] != in)
        fail("quant_linear tensor shape for " + t.name);
    {
        uint64_t groups = t.n_codes / 128;
        uint64_t need = t.dual_packed
                      ? dual_packed_resident_bytes(out, in)
                      : t.kind == Kind::I8 ? groups * 132
                      : groups * 68 + (t.kind == Kind::N9
                                       ? (uint64_t) out * 2 : 0);
        if (t.n_codes % 128 != 0 || t.resident_size() < need)
            fail("quant_linear resident size for " + t.name);
    }
    if ((int64_t) x.size() != seq * in) fail("quant_linear input size");
    if (bias && (int64_t) bias->size() != out) fail("quant_linear bias size");
    if (y_stride < 0 || (y_out && y_stride > 0 && y_stride < out))
        fail("quant_linear y_stride");
    std::vector<float> y_storage;
    float * yptr = y_out;
    if (!yptr && !sink) {
        y_storage.resize((size_t) seq * out);
        yptr = y_storage.data();
    }

    if (in % 128 != 0) {
        // Exact fp32 code decode on the fly (fixture widths).
        for (int64_t s = 0; s < seq; s++)
            for (int64_t o = 0; o < out; o++) {
                double acc = bias ? (*bias)[(size_t) o] : 0.0;
                uint64_t base = (uint64_t) o * (uint64_t) in;
                const float * xr = &x[(size_t) s * in];
                for (int64_t i = 0; i < in; i++) {
                    float xv = xr[i];
                    if (XF == ActXform::Relu2) {
                        xv = std::max(xv, 0.0f); xv = xv * xv;
                    } else if (XF == ActXform::ColMul) {
                        xv = xv * col_mul[i];
                    }
                    acc += (double) weight_at(t, base + (uint64_t) i) * xv;
                }
                if (sink) sink->consider(0, o, (float) acc);
                else yptr[(size_t) s * ystride + o] = (float) acc;
            }
        qs_record(t, seq, out, qs_t0);
        return y_storage;
    }

    // int16 activations: per-32 absmax, dy and sum(q) hoisted once
    // per call and shared by every row. Rounding is 256x finer
    // than Q8_0, so logits stay at reference precision (fixture
    // max_err reported in the test), unlike an 8-bit activation.
    // 467 calls per decode token (loop2) re-quantize 1.56M
    // activation values on the serial path, so the quantizer is
    // vectorized (identical q values: round-to-nearest-even and
    // clamp are exact in both forms) and its buffers are
    // thread_local scratch instead of five allocations per call.
    // Scratch is per calling thread and quant_linear never nests,
    // so concurrent callers do not share it.
    int64_t nchunk = in / 32;
    thread_local QuantScratch owned_scratch;
    if (!pre) {
        uint64_t tq = now_ns();
        quantize_scratch<XF>(x, seq, in, col_mul, owned_scratch,
                             t.kind == Kind::N9);
        g_qs_quantize_ns.fetch_add(now_ns() - tq,
                                   std::memory_order_relaxed);
    }
    const QuantScratch & scratch = pre ? *pre : owned_scratch;
    const std::vector<float> & dy = scratch.dy;
    const std::vector<int32_t> & sumq = scratch.sumq;
    const std::vector<double> & sumx = scratch.sumx;
#ifdef TUCY_NEON_DOT
    const std::vector<int8_t> & qa = scratch.qa;
    const std::vector<int8_t> & qb = scratch.qb;
#else
    const std::vector<int16_t> & q = scratch.q;
#endif
    // Prefill tile path (opt-in via set_prefill_tile, default
    // 0 = row-outer below). Greedy decomposition of seq into
    // 16/8/4/2/1 tiles under the cap, no padding; the
    // decomposition is counted once per call here, before row
    // dispatch. Activations were quantized once above and are
    // shared by every tile and row block of this matmul.
    const int tile_cap = seq >= 2 && !t.dual_packed
        ? prefill_tile() : 0;
    std::vector<std::pair<int64_t, int>> tiles;
    if (tile_cap > 0) {
        int64_t s0 = 0, rem = seq;
        while (rem > 0) {
            int size = 1;
            for (int cand : {16, 8, 4, 2, 1})
                if (cand <= tile_cap && cand <= rem) {
                    size = cand;
                    break;
                }
            tiles.emplace_back(s0, size);
            s0 += size;
            rem -= size;
        }
        for (const auto & tile : tiles)
            g_prefill_tiles[tile.second].fetch_add(
                1, std::memory_order_relaxed);
    }
    TileCtx tile_ctx;
    tile_ctx.r = t.data();
    tile_ctx.beta_base = t.kind == Kind::N9
        ? t.data() + (t.n_codes / 128) * 68 : nullptr;
    tile_ctx.dy = dy.data();
    tile_ctx.sumq = sumq.data();
    tile_ctx.sumx = sumx.data();
#ifdef TUCY_NEON_DOT
    tile_ctx.qa = qa.data();
    tile_ctx.qb = qb.data();
    tile_ctx.q = nullptr;
#else
    tile_ctx.qa = nullptr;
    tile_ctx.qb = nullptr;
    tile_ctx.q = q.data();
#endif
    tile_ctx.bias = bias ? bias->data() : nullptr;
    tile_ctx.y = yptr;
    tile_ctx.y_stride = ystride;
    tile_ctx.in = in;
    tile_ctx.out = out;
    tile_ctx.nchunk = nchunk;
    tile_ctx.groups_per_row = in / 128;
    auto run_tile_range = [&](int64_t o_begin, int64_t o_end) {
        switch (t.kind) {
            case Kind::N9:
                tile_dispatch<Kind::N9>(tile_ctx, o_begin, o_end,
                                        tiles);
                break;
            case Kind::I4:
                tile_dispatch<Kind::I4>(tile_ctx, o_begin, o_end,
                                        tiles);
                break;
            default:
                tile_dispatch<Kind::I8>(tile_ctx, o_begin, o_end,
                                        tiles);
                break;
        }
    };

    // Exact packed dual rows (opt-in resident, --dual-packed):
    // two ternary planes at 5 trits/byte, row-rounded, gp fp16
    // pairs and beta fp16/row after the planes. Each row's
    // planes decode once into int8 buffers and are reused for
    // every token; integer dots are exact against the same
    // pre-quantized input as the nibble form, so results match
    // within float accumulation rounding. Whether unpack cost
    // eats the byte saving (113,372,160 B/token loop2 on the
    // final file) is a phone A/B question; default stays off.
    auto run_dual_packed = [&](int64_t o_begin, int64_t o_end, int worker) {
        const uint8_t * r = t.data();
        const int64_t groups_per_row = in / 128;
        auto gp2 = [&](const uint8_t * blk, int off, float & p0,
                       float & p1) { read_gp2(blk, off, p0, p1); };
        const uint64_t rb = (uint64_t) ((in + 4) / 5);
        const uint64_t groups = t.n_codes / 128;
        const uint8_t * gpd = r + 2 * (uint64_t) out * rb;
        thread_local std::vector<int8_t> t1, t2;
        thread_local std::vector<double> acc;
        t1.resize((size_t) in);
        t2.resize((size_t) in);
        acc.assign((size_t) seq, 0.0);
        for (int64_t o = o_begin; o < o_end; o++) {
            int64_t pf = std::min(o + 8, out - 1);
            __builtin_prefetch(r + (uint64_t) pf * rb, 0, 0);
            __builtin_prefetch(r + (uint64_t) out * rb
                               + (uint64_t) pf * rb, 0, 0);
            dual_packed_decode_row(t, o, t1.data(), t2.data());
            uint16_t bh;
            std::memcpy(&bh, gpd + groups * 4 + (uint64_t) o * 2, 2);
            float beta = fp16_to_f32(bh);
            for (int64_t s = 0; s < seq; s++)
                acc[(size_t) s] = (bias ? (*bias)[(size_t) o] : 0.0)
                                + (double) beta * sumx[(size_t) s];
            for (int64_t g = 0; g < groups_per_row; g++) {
                uint64_t flat = (uint64_t) o * groups_per_row + g;
                float p0, p1;
                gp2(gpd + flat * 4, 0, p0, p1);
                for (int64_t s = 0; s < seq; s++) {
#if defined(TUCY_NEON_DOT)
                    float32x4_t facc = vdupq_n_f32(0);
#elif defined(__AVX2__)
                    __m256 facc = _mm256_setzero_ps();
#else
                    double gacc = 0;
#endif
                    for (int c = 0; c < 4; c++) {
                        int64_t chunk = g * 4 + c;
                        const int8_t * c1 = &t1[(size_t) chunk * 32];
                        const int8_t * c2 = &t2[(size_t) chunk * 32];
                        float d = dy[(size_t) s * nchunk + chunk];
#ifdef TUCY_NEON_DOT
                        const int8_t * qar =
                            &qa[(size_t) s * in + chunk * 32];
                        const int8_t * qbr =
                            &qb[(size_t) s * in + chunk * 32];
                        auto sdot32 = [&](const int8_t * code) {
                            int32x4_t da = vdotq_s32(
                                vdotq_s32(vdupq_n_s32(0),
                                          vld1q_s8(code),
                                          vld1q_s8(qar)),
                                vld1q_s8(code + 16),
                                vld1q_s8(qar + 16));
                            int32x4_t db = vdotq_s32(
                                vdotq_s32(vdupq_n_s32(0),
                                          vld1q_s8(code),
                                          vld1q_s8(qbr)),
                                vld1q_s8(code + 16),
                                vld1q_s8(qbr + 16));
                            return vmlaq_n_s32(db, da, 256);
                        };
                        facc = vfmaq_n_f32(facc,
                            vcvtq_f32_s32(sdot32(c1)), d * p0);
                        facc = vfmaq_n_f32(facc,
                            vcvtq_f32_s32(sdot32(c2)), d * p1);
#elif defined(__AVX2__)
                        const int16_t * qr =
                            &q[(size_t) s * in + chunk * 32];
                        auto madd32 = [&](const int8_t * code) {
                            __m256i lo = _mm256_madd_epi16(
                                _mm256_cvtepi8_epi16(
                                    _mm_loadu_si128(
                                        (const __m128i *) code)),
                                _mm256_loadu_si256(
                                    (const __m256i *) qr));
                            __m256i hi = _mm256_madd_epi16(
                                _mm256_cvtepi8_epi16(
                                    _mm_loadu_si128(
                                        (const __m128i *) (code + 16))),
                                _mm256_loadu_si256(
                                    (const __m256i *) (qr + 16)));
                            return _mm256_add_epi32(lo, hi);
                        };
                        facc = _mm256_add_ps(facc, _mm256_mul_ps(
                            _mm256_cvtepi32_ps(madd32(c1)),
                            _mm256_set1_ps(d * p0)));
                        facc = _mm256_add_ps(facc, _mm256_mul_ps(
                            _mm256_cvtepi32_ps(madd32(c2)),
                            _mm256_set1_ps(d * p1)));
#else
                        const int16_t * qr =
                            &q[(size_t) s * in + chunk * 32];
                        int32_t dot1 = 0, dot2 = 0;
                        for (int i = 0; i < 32; i++) {
                            dot1 += (int32_t) c1[i] * qr[i];
                            dot2 += (int32_t) c2[i] * qr[i];
                        }
                        gacc += (double) d
                            * ((double) p0 * dot1
                               + (double) p1 * dot2);
#endif
                    }
#if defined(TUCY_NEON_DOT)
                    acc[(size_t) s] += (double) vaddvq_f32(facc);
#elif defined(__AVX2__)
                    __m128 s128 = _mm_add_ps(
                        _mm256_castps256_ps128(facc),
                        _mm256_extractf128_ps(facc, 1));
                    s128 = _mm_hadd_ps(s128, s128);
                    s128 = _mm_hadd_ps(s128, s128);
                    acc[(size_t) s] += (double) _mm_cvtss_f32(s128);
#else
                    acc[(size_t) s] += gacc;
#endif
                }
            }
            for (int64_t s = 0; s < seq; s++) {
                if (sink)
                    sink->consider(worker, o, (float) acc[(size_t) s]);
                else
                    yptr[(size_t) s * ystride + o] =
                        (float) acc[(size_t) s];
            }
        }
    };
    auto run_range = [&](int64_t o_begin, int64_t o_end, int worker) {
        if (t.dual_packed) {
            run_dual_packed(o_begin, o_end, worker);
            return;
        }
        if (tile_cap > 0) { run_tile_range(o_begin, o_end); return; }
        // Prefill default (tile cap 0) keeps the row-outer
        // decode-once form in quant_kernel_range: earlier tiled
        // kernels were measured slower or level on x86 (real
        // shapes, seq 4..32, load ~13) and phone tile speed is
        // UNMEASURED, so the tile above is opt-in for a phone
        // A/B only.
        quant_kernel_range(t, scratch, out, bias, yptr, ystride,
                           o_begin, o_end, worker, sink);
    };
    WorkPhase phase = seq == 1 ? WorkPhase::Decode
                               : WorkPhase::Prefill;
    WorkScheme scheme = t.kind == Kind::N9 ? WorkScheme::N9
                      : t.kind == Kind::I4 ? WorkScheme::I4
                                           : WorkScheme::I8;
    int workers = (int) std::min<int64_t>(
        worker_count(phase, scheme), out);
    if (workers <= 1 || out < 64) {
        if (g_active_profile)
            g_active_profile->worker_rows[0] += (uint64_t) out;
        run_range(0, out, 0);
    } else {
        // Deterministic weighted split first (big core larger
        // share, little core never equal), then limited work
        // stealing: an idle worker may take half the tail of
        // the largest remaining range only while that tail's
        // weight bytes exceed kStealThresholdBytes (~256 KiB).
        // Small tails are never stolen, so atomic traffic and
        // activation migration stay bounded; every steal is
        // counted. Rows are claimed by CAS on the range begin
        // (owner) / end (stealer), so each row runs exactly
        // once with unchanged per-row arithmetic.
        // Stack weighted split (same rounding as
        // weighted_ranges, grain 4): no hot-path allocation.
        double weights[16], total_weight = 0;
        for (int w = 0; w < workers; w++) {
            weights[w] = worker_weight(phase, scheme, w);
            total_weight += weights[w];
        }
        std::atomic<int64_t> range_begin[16], range_end[16];
        int64_t begin = 0;
        double acc_weight = 0;
        for (int w = 0; w < 16; w++) {
            int64_t end = out;
            if (w < workers && w + 1 < workers) {
                acc_weight += weights[w];
                end = (int64_t) std::llround(
                    (double) out * acc_weight / total_weight);
                end = (end + 2) / 4 * 4;
                end = std::max(begin, std::min(out, end));
            }
            range_begin[w].store(w < workers ? begin : out,
                                 std::memory_order_relaxed);
            range_end[w].store(end, std::memory_order_relaxed);
            begin = end;
        }
        uint64_t row_bytes = (uint64_t) (in / 128)
            * (t.kind == Kind::I8 ? 132 : 68)
            + (t.kind == Kind::N9 ? 2 : 0);
        std::exception_ptr errors[16];
        Profile * prof = g_active_profile;
        run_parallel(workers, [&, prof](int w) {
            uint64_t busy0 = prof ? profile_ticks() : 0;
            int64_t rows_done = 0;
            try {
                int owner = w;
                for (;;) {
                    // Claim the next block of the current range.
                    int64_t begin = range_begin[owner].load(
                        std::memory_order_relaxed);
                    int64_t end = range_end[owner].load(
                        std::memory_order_relaxed);
                    if (begin < end) {
                        int64_t block = std::min<int64_t>(
                            end - begin, owner == w ? 16 : 64);
                        if (!range_begin[owner].compare_exchange_weak(
                                begin, begin + block,
                                std::memory_order_relaxed))
                            continue;
                        run_range(begin, begin + block, w);
                        rows_done += block;
                        continue;
                    }
                    // Own range done: look for a stealable tail.
                    int victim = -1;
                    int64_t victim_tail = 0;
                    for (int v = 0; v < workers; v++) {
                        if (v == w) continue;
                        int64_t tail = range_end[v].load(
                                std::memory_order_relaxed)
                            - range_begin[v].load(
                                std::memory_order_relaxed);
                        // A little core does not steal a big
                        // core's critical-path tail unless the
                        // tail is huge (>4x threshold).
                        if (weights[w] < weights[v] * 0.99
                                && (uint64_t) tail * row_bytes
                                       <= 4 * kStealThresholdBytes)
                            continue;
                        if (tail > victim_tail) {
                            victim_tail = tail;
                            victim = v;
                        }
                    }
                    if (victim < 0
                            || (uint64_t) victim_tail * row_bytes
                                   <= kStealThresholdBytes)
                        break;
                    int64_t vend = range_end[victim].load(
                        std::memory_order_relaxed);
                    int64_t vbegin = range_begin[victim].load(
                        std::memory_order_relaxed);
                    int64_t tail = vend - vbegin;
                    if (tail <= 0
                            || (uint64_t) tail * row_bytes
                                   <= kStealThresholdBytes)
                        continue;
                    int64_t steal = std::max<int64_t>(
                        4, (tail / 2 + 3) / 4 * 4);
                    // Bounded steal: at most ~512 KiB of
                    // weight, and always leave the owner at
                    // least one 16-row block so a block the
                    // owner already read (but not yet CASed)
                    // can never overlap the stolen tail.
                    int64_t cap_rows = (int64_t) (
                        (2 * kStealThresholdBytes) / row_bytes);
                    steal = std::min(steal,
                                     std::max<int64_t>(4, cap_rows));
                    steal = std::min(steal, tail - 16);
                    if (steal < 4) continue;
                    int64_t new_end = vend - steal;
                    if (new_end < vbegin + 16) continue;
                    if (!range_end[victim].compare_exchange_weak(
                            vend, new_end,
                            std::memory_order_relaxed))
                        continue;
                    g_steal_count.fetch_add(
                        1, std::memory_order_relaxed);
                    g_steal_bytes.fetch_add(
                        (uint64_t) steal * row_bytes,
                        std::memory_order_relaxed);
                    // Process the stolen tail directly; it is
                    // exclusively ours by the end CAS.
                    run_range(new_end, vend, w);
                    rows_done += steal;
                    owner = w;
                }
            } catch (...) {
                errors[w] = std::current_exception();
            }
            if (prof && w < 16) {
                prof->worker_rows[(size_t) w]
                    += (uint64_t) rows_done;
                prof->worker_busy_ns[(size_t) w]
                    += ticks_to_ns(profile_ticks() - busy0);
            }
        });
        for (int w = 0; w < workers; w++)
            if (errors[w]) std::rethrow_exception(errors[w]);
    }
    qs_record(t, seq, out, qs_t0);
    return y_storage;
}
static ProfileStage quant_stage_for(const Tensor & t) {
    if (t.kind == Kind::I8) return ProfileStage::QuantRestI8;
    if (t.scheme == "rest_int4") return ProfileStage::QuantRestI4;
    return ProfileStage::QuantBody;
}
static void note_quant_call(const Tensor & t, ProfileStage qstage) {
    if (g_active_profile) {
        g_active_profile->quant_calls++;
        // lm_head bytes stay attributed to the lm_head stage
        // (its scope wraps this call in forward); the time here
        // is quant_body exclusive under it.
        profile_add_bytes(t.name == "lm_head.weight"
                              ? ProfileStage::LmHead : qstage,
                          t.resident_bytes);
    }
}
static void validate_quant_tensor(const Tensor & t, int64_t in,
                                  int64_t out) {
    if (t.kind != Kind::N9 && t.kind != Kind::I4 && t.kind != Kind::I8)
        fail("quant_linear on non-quantized tensor " + t.name);
    if (t.resident_empty()) fail("quant_linear on dropped tensor " + t.name);
    if (in <= 0 || out <= 0) fail("quant_linear dims");
    if ((uint64_t) in * (uint64_t) out != t.n_codes)
        fail("quant_linear shape for " + t.name);
    if (t.shape.size() != 2 || t.shape[0] != out || t.shape[1] != in)
        fail("quant_linear tensor shape for " + t.name);
    uint64_t groups = t.n_codes / 128;
    // Batched/q paths run the nibble kernel; packed dual must
    // go through quant_linear_xform (run_dual_packed) instead.
    if (t.dual_packed)
        fail("quant_linear packed dual needs xform path " + t.name);
    uint64_t need = t.kind == Kind::I8 ? groups * 132
                  : groups * 68 + (t.kind == Kind::N9
                                   ? (uint64_t) out * 2 : 0);
    if (t.n_codes % 128 != 0 || t.resident_size() < need)
        fail("quant_linear resident size for " + t.name);
}

// Weighted chunk pulling over [0, total) rows: chunk rows scale
// with worker weight (big core larger chunks, little core
// smaller), faster workers pull more chunks. run_span(begin,
// end) computes those rows; per-row math is unchanged.
template <typename Span>
static void dispatch_rows(int64_t total, int64_t base, Span && run_span) {
    WorkPhase phase = g_work_phase;
    WorkScheme scheme = g_work_scheme;
    int workers = (int) std::min<int64_t>(
        worker_count(phase, scheme), total);
    if (workers <= 1 || total < 64) {
        if (g_active_profile)
            g_active_profile->worker_rows[0] += (uint64_t) total;
        run_span(0, total);
        return;
    }
    std::exception_ptr errors[16];
    std::atomic<int64_t> next{0};
    Profile * prof = g_active_profile;
    run_parallel(workers, [&, prof](int w) {
        int64_t chunk = std::max<int64_t>(
            1, (int64_t) std::llround((double) base
                                      * worker_weight(phase, scheme,
                                                      w)));
        uint64_t busy0 = prof ? profile_ticks() : 0;
        int64_t rows_done = 0;
        try {
            for (;;) {
                int64_t begin = next.fetch_add(
                    chunk, std::memory_order_relaxed);
                if (begin >= total) break;
                int64_t end = std::min(total, begin + chunk);
                run_span(begin, end);
                rows_done += end - begin;
            }
        } catch (...) { errors[w] = std::current_exception(); }
        if (prof && w < 16) {
            prof->worker_rows[(size_t) w] += (uint64_t) rows_done;
            prof->worker_busy_ns[(size_t) w]
                += ticks_to_ns(profile_ticks() - busy0);
        }
    });
    for (int w = 0; w < workers; w++)
        if (errors[w]) std::rethrow_exception(errors[w]);
}

void quantize_input(QuantInput & qi, const std::vector<float> & x,
                    int64_t seq, int64_t in, bool need_sumx) {
    quantize_input_into<ActXform::None>(qi, x, seq, in, nullptr,
                                        need_sumx);
}

static void validate_quant_input(const QuantInput & qi) {
    if (qi.seq <= 0 || qi.in <= 0 || qi.in % 128 != 0)
        fail("quant input dims");
    size_t chunks = (size_t) qi.seq * (qi.in / 32);
    if (qi.dy.size() < chunks || qi.sumq.size() < chunks
            || qi.sumq_d.size() < chunks
            || qi.sumx.size() < (size_t) qi.seq)
        fail("quant input buffers");
#ifdef TUCY_NEON_DOT
    if (qi.qa.size() < (size_t) qi.seq * qi.in
            || qi.qb.size() < (size_t) qi.seq * qi.in)
        fail("quant input buffers");
#else
    if (qi.q.size() < (size_t) qi.seq * qi.in)
        fail("quant input buffers");
#endif
}

void quant_linear_q(const Tensor & t, const QuantInput & qi, int64_t out,
                    const std::vector<float> * bias,
                    std::vector<float> & y) {
    validate_quant_input(qi);
    ProfileStage qstage = quant_stage_for(t);
    ProfileScope qscope(qstage);
    WorkSelection selection(
        qi.seq == 1 ? WorkPhase::Decode : WorkPhase::Prefill,
        t.kind == Kind::N9 ? WorkScheme::N9
        : t.kind == Kind::I4 ? WorkScheme::I4
                             : WorkScheme::I8);
    note_quant_call(t, qstage);
    validate_quant_tensor(t, qi.in, out);
    if (bias && (int64_t) bias->size() != out)
        fail("quant_linear bias size");
    y.resize((size_t) qi.seq * out);
    bool adapter_down =
        t.name.find("loop_conditioning.down_proj") != std::string::npos;
    int workers = (int) std::min<int64_t>(
        worker_count(g_work_phase, g_work_scheme), out);
    int64_t base = adapter_down
        ? 16
        : std::max<int64_t>(4, (out / (std::max(1, workers) * 16) + 3)
                                   / 4 * 4);
    dispatch_rows(out, base, [&](int64_t begin, int64_t end) {
        quant_kernel_range(t, qi, out, bias, y.data(), out,
                           begin, end);
    });
}

// Several matrices sharing one quantized input in a single
// dispatch: GDP v/k/q/a/b/z and attention q/k/v were six and
// three separate dispatches (plus six quantizations of the
// same h) per layer visit. Row space is the concatenation of
// the jobs; each worker walks the jobs its chunk intersects.
// Per-row arithmetic is unchanged.
void quant_linear_multi(const std::vector<QuantJob> & jobs,
                        const QuantInput & qi) {
    validate_quant_input(qi);
    if (jobs.empty()) return;
    ProfileScope qscope(ProfileStage::QuantBody);
    // Mixed schemes share one dispatch: Generic profile.
    WorkSelection selection(
        qi.seq == 1 ? WorkPhase::Decode : WorkPhase::Prefill,
        WorkScheme::Generic);
    int64_t total = 0;
    for (auto & j : jobs) {
        note_quant_call(*j.t, quant_stage_for(*j.t));
        validate_quant_tensor(*j.t, qi.in, j.out);
        if (j.bias && (int64_t) j.bias->size() != j.out)
            fail("quant_linear bias size");
        j.y->resize((size_t) qi.seq * j.out);
        total += j.out;
    }
    auto run_span = [&](int64_t begin, int64_t end) {
        int64_t base = 0;
        for (auto & j : jobs) {
            int64_t lo = std::max(begin, base);
            int64_t hi = std::min(end, base + j.out);
            if (lo < hi)
                quant_kernel_range(*j.t, qi, j.out, j.bias,
                                   j.y->data(), j.out,
                                   lo - base, hi - base);
            base += j.out;
            if (base >= end) break;
        }
    };
    int workers = (int) std::min<int64_t>(
        worker_count(g_work_phase, g_work_scheme), total);
    int64_t base = std::max<int64_t>(
        4, (total / (std::max(1, workers) * 16) + 3) / 4 * 4);
    dispatch_rows(total, base, run_span);
}

template <ActXform XF>
static void quant_linear_xform_into(
                                const Tensor & t,
                                const std::vector<float> & x, int64_t seq,
                                int64_t in, int64_t out,
                                const std::vector<float> * bias,
                                const float * col_mul,
                                std::vector<float> & y) {
    // Prefill tile A/B (opt-in): route through the tile kernel
    // in quant_linear_xform, which profiles and records itself.
    if ((seq >= 2 && prefill_tile() > 0 && in % 128 == 0)
            || t.dual_packed) {
        if (&x == &y) fail("quant_linear_into x/y alias");
        if (in <= 0 || out <= 0) fail("quant_linear dims");
        if ((int64_t) x.size() != seq * in)
            fail("quant_linear input size");
        y.resize((size_t) seq * out);
        quant_linear_xform<XF>(t, x, seq, in, out, bias, col_mul,
                               nullptr, y.data(), out);
        return;
    }
    // Profile stage by scheme/name: body int4/dual, rest I8
    // (adapter included), rest I4 (a/b proj), lm_head separate.
    ProfileStage qstage = ProfileStage::QuantBody;
    if (t.kind == Kind::I8) qstage = ProfileStage::QuantRestI8;
    else if (t.scheme == "rest_int4") qstage = ProfileStage::QuantRestI4;
    ProfileScope qscope(qstage);
    WorkSelection selection(
        seq == 1 ? WorkPhase::Decode : WorkPhase::Prefill,
        t.kind == Kind::N9 ? WorkScheme::N9
        : t.kind == Kind::I4 ? WorkScheme::I4
                             : WorkScheme::I8);
    if (&x == &y) fail("quant_linear_into x/y alias");
    if (g_active_profile) {
        g_active_profile->quant_calls++;
        // lm_head bytes stay attributed to the lm_head stage
        // (its scope wraps this call in forward); the time here
        // is quant_body exclusive under it.
        profile_add_bytes(t.name == "lm_head.weight"
                              ? ProfileStage::LmHead : qstage,
                          t.resident_bytes);
    }
    if constexpr (XF == ActXform::ColMul) if (!col_mul)
        fail("quant_linear ColMul without multipliers");
    if (t.kind != Kind::N9 && t.kind != Kind::I4 && t.kind != Kind::I8)
        fail("quant_linear on non-quantized tensor " + t.name);
    if (t.resident_empty()) fail("quant_linear on dropped tensor " + t.name);
    if (in <= 0 || out <= 0 || seq <= 0) fail("quant_linear dims");
    if ((uint64_t) in * (uint64_t) out != t.n_codes)
        fail("quant_linear shape for " + t.name);
    if (t.shape.size() != 2 || t.shape[0] != out || t.shape[1] != in)
        fail("quant_linear tensor shape for " + t.name);
    {
        uint64_t groups = t.n_codes / 128;
        uint64_t need = t.dual_packed
                      ? dual_packed_resident_bytes(out, in)
                      : t.kind == Kind::I8 ? groups * 132
                      : groups * 68 + (t.kind == Kind::N9
                                       ? (uint64_t) out * 2 : 0);
        if (t.n_codes % 128 != 0 || t.resident_size() < need)
            fail("quant_linear resident size for " + t.name);
    }
    if ((int64_t) x.size() != seq * in) fail("quant_linear input size");
    if (bias && (int64_t) bias->size() != out) fail("quant_linear bias size");
    y.resize((size_t) seq * out);

    if (in % 128 != 0) {
        // Exact fp32 code decode on the fly (fixture widths).
        for (int64_t s = 0; s < seq; s++)
            for (int64_t o = 0; o < out; o++) {
                double acc = bias ? (*bias)[(size_t) o] : 0.0;
                uint64_t base = (uint64_t) o * (uint64_t) in;
                const float * xr = &x[(size_t) s * in];
                for (int64_t i = 0; i < in; i++) {
                    float xv = xr[i];
                    if (XF == ActXform::Relu2) {
                        xv = std::max(xv, 0.0f); xv = xv * xv;
                    } else if (XF == ActXform::ColMul) {
                        xv = xv * col_mul[i];
                    }
                    acc += (double) weight_at(t, base + (uint64_t) i) * xv;
                }
                y[(size_t) s * out + o] = (float) acc;
            }
        return;
    }

    // int16 activations: per-32 absmax, dy and sum(q) hoisted once
    // per call and shared by every row. Rounding is 256x finer
    // than Q8_0, so logits stay at reference precision (fixture
    // max_err reported in the test), unlike an 8-bit activation.
    // 467 calls per decode token (loop2) re-quantize 1.56M
    // activation values on the serial path, so the quantizer is
    // vectorized (identical q values: round-to-nearest-even and
    // clamp are exact in both forms) and its buffers are
    // thread_local scratch instead of five allocations per call.
    // Scratch is per calling thread and quant_linear never nests,
    // so concurrent callers do not share it.
    thread_local QuantInput scratch;
    quantize_input_into<XF>(scratch, x, seq, in, col_mul,
                            t.kind == Kind::N9);
    // Pointer, not the thread_local name: a lambda capturing the
    // thread_local scratch by reference resolves it in the
    // executing worker thread under GCC (empty there), silently
    // skipping worker rows. The pointer pins the caller's
    // instance.
    QuantInput * scratch_ptr = &scratch;
    bool adapter_down =
        t.name.find("loop_conditioning.down_proj") != std::string::npos;
    int workers = (int) std::min<int64_t>(
        worker_count(g_work_phase, g_work_scheme), out);
    int64_t base = adapter_down
        ? 16
        : std::max<int64_t>(4, (out / (std::max(1, workers) * 16) + 3)
                                   / 4 * 4);
    dispatch_rows(out, base, [&](int64_t begin, int64_t end) {
        quant_kernel_range(t, *scratch_ptr, out, bias, y.data(),
                           out, begin, end);
    });
}

void quant_linear_group(const std::vector<QuantGroupSpec> & specs,
                        const std::vector<float> & x, int64_t seq,
                        int64_t in,
                        std::vector<std::vector<float>> & outs) {
    WorkSelection selection(
        seq == 1 ? WorkPhase::Decode : WorkPhase::Prefill,
        WorkScheme::Generic);
    outs.assign(specs.size(), {});
    if (specs.empty()) return;
    if (seq <= 0 || in <= 0 || (int64_t) x.size() != seq * in)
        fail("quant_linear_group dims");
    for (auto & spec : specs)
        if (!spec.t || spec.out <= 0)
            fail("quant_linear_group spec");
    if (in % 128 != 0) {
        for (size_t i = 0; i < specs.size(); i++)
            outs[i] = quant_linear_xform<ActXform::None>(
                *specs[i].t, x, seq, in, specs[i].out, specs[i].bias,
                nullptr, nullptr, specs[i].y_out, specs[i].y_stride);
        return;
    }
    thread_local QuantScratch scratch;
    bool need_sumx = false;
    for (auto & spec : specs)
        need_sumx = need_sumx || spec.t->kind == Kind::N9;
    uint64_t tq = now_ns();
    quantize_scratch<ActXform::None>(x, seq, in, nullptr, scratch,
                                     need_sumx);
    g_qs_quantize_ns.fetch_add(now_ns() - tq,
                               std::memory_order_relaxed);
    for (size_t i = 0; i < specs.size(); i++)
        outs[i] = quant_linear_xform<ActXform::None>(
            *specs[i].t, x, seq, in, specs[i].out, specs[i].bias,
            nullptr, &scratch, specs[i].y_out, specs[i].y_stride);
}

void quant_linear_into(const Tensor & t,
                       const std::vector<float> & x, int64_t seq,
                       int64_t in, int64_t out,
                       const std::vector<float> * bias,
                       std::vector<float> & y) {
    quant_linear_xform_into<ActXform::None>(t, x, seq, in, out, bias,
                                            nullptr, y);
}

int64_t quant_linear_argmax(const Tensor & t,
                            const std::vector<float> & x,
                            int64_t in, int64_t out,
                            const std::vector<float> * bias,
                            const ArgmaxOptions & opt,
                            float * best_value) {
    ArgmaxSink sink(&opt);
    quant_linear_xform<ActXform::None>(t, x, 1, in, out, bias,
                                       nullptr, nullptr, nullptr, 0,
                                       &sink);
    return sink.merge(best_value);
}

std::vector<float> quant_linear(const Tensor & t,
                                const std::vector<float> & x, int64_t seq,
                                int64_t in, int64_t out,
                                const std::vector<float> * bias) {
    std::vector<float> y;
    quant_linear_into(t, x, seq, in, out, bias, y);
    return y;
}

namespace {

void rms_norm(const float * x, const float * w, float * y, int64_t n,
              double eps) {
    double ss = dot_f32(x, x, n);
    float inv = (float) (1.0 / std::sqrt(ss / (double) n + eps));
    if (w) {
        for (int64_t i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
    } else {
        for (int64_t i = 0; i < n; i++) y[i] = x[i] * inv;
    }
}

std::string layer_prefix(int64_t i) {
    return "model.layers." + std::to_string(i) + ".";
}

}  // namespace

Config Config::real() {
    Config c;
    const char * types[] = {
        "linear_attention","mlp","linear_attention","mlp","linear_attention",
        "full_attention","mlp","linear_attention","mlp","linear_attention",
        "mlp","linear_attention","full_attention","mlp","linear_attention",
        "mlp","linear_attention","mlp","linear_attention","full_attention",
        "mlp","linear_attention","mlp","linear_attention","mlp",
        "linear_attention","full_attention","mlp","linear_attention","mlp",
        "linear_attention","mlp","linear_attention","full_attention","mlp",
        "linear_attention","mlp","linear_attention","mlp","linear_attention",
        "mlp","linear_attention","full_attention","mlp","linear_attention",
        "mlp","linear_attention","mlp","linear_attention","mlp",
        "linear_attention","mlp"};
    c.layer_types.assign(types, types + 52);
    return c;
}

// ---- HKV16 -------------------------------------------------------

namespace {
// Archive one hot position (absolute pos, ring slot pos % hot)
// into its cold block. Codes/scales are exactly the previous
// form's: scale = fp16(max(max_abs/127, 1e-12)) clamped up to
// fp16(6e-8), code = clamp(round_nearest_even(bf16/scale)).
void hkv_archive_position(HkvCache & kv, int64_t pos) {
    int64_t block = pos / HkvCache::kBlock;
    int64_t slot = pos % HkvCache::kBlock;
    while ((int64_t) kv.cold_blocks.size() <= block) {
        HkvCache::ColdBlock b;
        size_t codes = (size_t) kv.kv_heads * HkvCache::kBlock
                     * (size_t) kv.head_dim;
        size_t scales = (size_t) kv.kv_heads * HkvCache::kBlock;
        b.storage.reset(new uint8_t[codes * 2 + scales * 4]);
        b.k = (int8_t *) b.storage.get();
        b.v = b.k + codes;
        b.k_scale = (uint16_t *) (b.v + codes);
        b.v_scale = b.k_scale + scales;
        kv.cold_blocks.push_back(std::move(b));
    }
    HkvCache::ColdBlock & b = kv.cold_blocks[(size_t) block];
    int64_t ring = pos % kv.hot;
    for (int side = 0; side < 2; side++) {
        const std::vector<uint16_t> & hot = side ? kv.hot_v : kv.hot_k;
        int8_t * codes = side ? b.v : b.k;
        uint16_t * scales = side ? b.v_scale : b.k_scale;
        for (int64_t h = 0; h < kv.kv_heads; h++) {
            const uint16_t * vec = &hot[((size_t) h * kv.hot + ring)
                                        * kv.head_dim];
            float mx = 0;
            for (int64_t d = 0; d < kv.head_dim; d++)
                mx = std::max(mx, std::fabs(bf16_to_f32(vec[d])));
            float scale32 = std::max(mx / 127.0f, 1e-12f);
            uint16_t s16 = f32_to_fp16(scale32);
            if (fp16_to_f32(s16) < 6e-8f) s16 = f32_to_fp16(6e-8f);
            float scale = fp16_to_f32(s16);
            scales[(size_t) h * HkvCache::kBlock + slot] = s16;
            int8_t * dst = &codes[((size_t) h * HkvCache::kBlock + slot)
                                  * kv.head_dim];
            int64_t d = 0;
#ifdef TUCY_NEON_DOT
            for (; d + 8 <= kv.head_dim; d += 8) {
                uint16x8_t bb = vld1q_u16(vec + d);
                float32x4_t v0 = vreinterpretq_f32_u32(
                    vshll_n_u16(vget_low_u16(bb), 16));
                float32x4_t v1 = vreinterpretq_f32_u32(
                    vshll_n_u16(vget_high_u16(bb), 16));
                float32x4_t c0 = vrndnq_f32(
                    vdivq_f32(v0, vdupq_n_f32(scale)));
                float32x4_t c1 = vrndnq_f32(
                    vdivq_f32(v1, vdupq_n_f32(scale)));
                c0 = vmaxq_f32(vminq_f32(c0, vdupq_n_f32(127.0f)),
                               vdupq_n_f32(-127.0f));
                c1 = vmaxq_f32(vminq_f32(c1, vdupq_n_f32(127.0f)),
                               vdupq_n_f32(-127.0f));
                int16x8_t c16 = vcombine_s16(
                    vmovn_s32(vcvtq_s32_f32(c0)),
                    vmovn_s32(vcvtq_s32_f32(c1)));
                vst1_s8(dst + d, vmovn_s16(c16));
            }
#elif defined(__AVX2__)
            for (; d + 8 <= kv.head_dim; d += 8) {
                __m256i u = _mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(
                        _mm_loadu_si128((const __m128i *) (vec + d))), 16);
                __m256 c = _mm256_round_ps(
                    _mm256_div_ps(_mm256_castsi256_ps(u),
                                  _mm256_set1_ps(scale)),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                c = _mm256_max_ps(
                    _mm256_min_ps(c, _mm256_set1_ps(127.0f)),
                    _mm256_set1_ps(-127.0f));
                alignas(32) int32_t tmp[8];
                _mm256_store_si256((__m256i *) tmp,
                                   _mm256_cvtps_epi32(c));
                for (int j = 0; j < 8; j++) dst[d + j] = (int8_t) tmp[j];
            }
#endif
            for (; d < kv.head_dim; d++) {
                float c = std::nearbyint(bf16_to_f32(vec[d]) / scale);
                c = std::max(-127.0f, std::min(127.0f, c));
                dst[d] = (int8_t) c;
            }
        }
    }
}
}  // namespace

void HkvCache::append(const float * k, const float * v, int64_t n) {
    if (n <= 0) return;
    if (kv_heads <= 0 || head_dim <= 0 || hot <= 0)
        fail("hkv append on uninitialized cache");
    if (hot_k.empty()) {
        size_t ring = (size_t) kv_heads * hot * head_dim;
        hot_k.assign(ring, 0);
        hot_v.assign(ring, 0);
    }
    for (int64_t i = 0; i < n; i++) {
        if (hot_count >= hot) {
            hkv_archive_position(*this, cold_count);
            cold_count++;
            hot_count--;
        }
        int64_t pos = cold_count + hot_count;
        int64_t ring = pos % hot;
        for (int64_t h = 0; h < kv_heads; h++) {
            const float * ks = k + ((size_t) i * kv_heads + h) * head_dim;
            const float * vs = v + ((size_t) i * kv_heads + h) * head_dim;
            uint16_t * kd = &hot_k[((size_t) h * hot + ring) * head_dim];
            uint16_t * vd = &hot_v[((size_t) h * hot + ring) * head_dim];
            for (int64_t d = 0; d < head_dim; d++) {
                kd[d] = f32_to_bf16(ks[d]);
                vd[d] = f32_to_bf16(vs[d]);
            }
        }
        hot_count++;
    }
}

namespace {
// Exact dequantized head vector: cold int8*scale or hot bf16.
void hkv_read(const HkvCache & kv, bool is_k, int64_t pos, int64_t h,
              float * out) {
    int64_t hd = kv.head_dim;
    if (pos < kv.cold_count) {
        const HkvCache::ColdBlock & b =
            kv.cold_blocks[(size_t) (pos / HkvCache::kBlock)];
        int64_t slot = pos % HkvCache::kBlock;
        const int8_t * c = &(is_k ? b.k : b.v)
            [((size_t) h * HkvCache::kBlock + slot) * hd];
        float s = fp16_to_f32((is_k ? b.k_scale : b.v_scale)
                                  [(size_t) h * HkvCache::kBlock + slot]);
        int64_t d = 0;
#ifdef TUCY_NEON_DOT
        for (; d + 8 <= hd; d += 8) {
            int8x8_t cb = vld1_s8(c + d);
            int16x8_t c16 = vmovl_s8(cb);
            float32x4_t v0 = vmulq_n_f32(
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(c16))), s);
            float32x4_t v1 = vmulq_n_f32(
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(c16))), s);
            vst1q_f32(out + d, v0);
            vst1q_f32(out + d + 4, v1);
        }
#elif defined(__AVX2__)
        for (; d + 8 <= hd; d += 8) {
            __m256i ci = _mm256_cvtepi8_epi32(
                _mm_loadl_epi64((const __m128i *) (c + d)));
            _mm256_storeu_ps(out + d, _mm256_mul_ps(
                _mm256_cvtepi32_ps(ci), _mm256_set1_ps(s)));
        }
#endif
        for (; d < hd; d++) out[d] = c[d] * s;
    } else {
        int64_t ring = pos % kv.hot;
        const uint16_t * b = &(is_k ? kv.hot_k : kv.hot_v)
            [((size_t) h * kv.hot + ring) * hd];
        int64_t d = 0;
#ifdef TUCY_NEON_DOT
        for (; d + 8 <= hd; d += 8) {
            uint16x8_t bb = vld1q_u16(b + d);
            vst1q_f32(out + d, vreinterpretq_f32_u32(
                          vshll_n_u16(vget_low_u16(bb), 16)));
            vst1q_f32(out + d + 4, vreinterpretq_f32_u32(
                          vshll_n_u16(vget_high_u16(bb), 16)));
        }
#elif defined(__AVX2__)
        for (; d + 8 <= hd; d += 8) {
            __m256i u = _mm256_slli_epi32(
                _mm256_cvtepu16_epi32(
                    _mm_loadu_si128((const __m128i *) (b + d))), 16);
            _mm256_storeu_ps(out + d, _mm256_castsi256_ps(u));
        }
#endif
        for (; d < hd; d++) out[d] = bf16_to_f32(b[d]);
    }
}
}  // namespace

void HkvCache::read_k(int64_t pos, int64_t h, float * out) const {
    hkv_read(*this, true, pos, h, out);
}
void HkvCache::read_v(int64_t pos, int64_t h, float * out) const {
    hkv_read(*this, false, pos, h, out);
}
void HkvCache::prefetch(int64_t pos, int64_t h) const {
    if (pos < 0 || pos >= length() || h < 0 || h >= kv_heads) return;
    if (pos < cold_count) {
        const ColdBlock & b = cold_blocks[(size_t) (pos / kBlock)];
        int64_t slot = pos % kBlock;
        size_t at = ((size_t) h * kBlock + slot) * head_dim;
        __builtin_prefetch(&b.k[at], 0, 0);
        __builtin_prefetch(&b.v[at], 0, 0);
    } else {
        size_t at = ((size_t) h * hot + pos % hot) * head_dim;
        __builtin_prefetch(&hot_k[at], 0, 0);
        __builtin_prefetch(&hot_v[at], 0, 0);
    }
}

Graph::Graph(const Model & model, Config cfg) : model_(model), cfg_(cfg) {
    if ((int64_t) cfg_.layer_types.size() != cfg_.n_layers())
        fail("layer_types size != n_layers");
    by_name_.reserve(model_.tensors.size() * 2);
    index_.reserve(model_.tensors.size() * 2);
    for (size_t i = 0; i < model_.tensors.size(); i++) {
        by_name_[model_.tensors[i].name] = &model_.tensors[i];
        index_[model_.tensors[i].name] = i;
    }
    tile_baseline_ = prefill_tiles_snapshot();
}

GraphStats Graph::stats() const {
    GraphStats out = stats_;
    std::array<uint64_t, 17> now = prefill_tiles_snapshot();
    for (int i = 0; i < 17; i++)
        out.prefill_tiles[(size_t) i] =
            now[(size_t) i] - tile_baseline_[(size_t) i];
    return out;
}

void Graph::reset_stats() const {
    stats_ = GraphStats{};
    tile_baseline_ = prefill_tiles_snapshot();
}

const std::vector<float> & Graph::w(const std::string & name) const {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) fail("missing tensor " + name);
    if (it->second->resident_empty() && it->second->n_codes > 0)
        fail("tensor dropped from resident " + name);
    if (it->second->n_codes <= (1u << 20)) {
        auto cit = small_w_.find(name);
        if (cit != small_w_.end()) return cit->second;
        return small_w_.emplace(name, dequantize(*it->second))
            .first->second;
    }
    scratch_w_ = dequantize(*it->second);
    return scratch_w_;
}

void Graph::lin_into(const std::string & wname,
                     const std::vector<float> & x, int64_t seq,
                     int64_t in, int64_t out,
                     const std::string * bias_name,
                     ActXform xform,
                     const std::vector<float> * col_mul,
                     std::vector<float> & y) const {
    auto it = by_name_.find(wname);
    if (it == by_name_.end()) fail("missing tensor " + wname);
    if (wname == "lm_head.weight") stats_.lm_head_passes++;
    const Tensor & t = *it->second;
    const std::vector<float> * bp = nullptr;
    if (bias_name) {
        const std::vector<float> & b = w(*bias_name);
        // A large bias would sit in the w() scratch slot and be
        // overwritten by the weight lookup below; copy that case
        // into reused workspace.
        if (b.size() > (1u << 20)) {
            ws_.bias_copy = b;
            bp = &ws_.bias_copy;
        } else bp = &b;
    }
    // Next-matrix prefetch: tensors sit in execution order in
    // the weight arena. While a small matrix runs, warm the
    // first lines of the next large one; a large current matrix
    // already streams sequentially and prefetching past it
    // would only evict its own rows. lm_head is excluded here:
    // it is prefetched only near the end of forward, never
    // during the body.
    if (fast_ && t.resident_bytes < (4u << 20)) {
        auto iit = index_.find(wname);
        if (iit != index_.end()) {
            for (size_t j = iit->second + 1;
                 j < model_.tensors.size() && j <= iit->second + 4;
                 j++) {
                const Tensor & nxt = model_.tensors[j];
                if (nxt.name == "lm_head.weight") break;
                if (nxt.resident_bytes >= (256u << 10) &&
                    !nxt.resident.empty()) {
                    const uint8_t * base = nxt.resident.data();
                    size_t warm = std::min<size_t>(
                        nxt.resident.size(), 16u << 10);
                    for (size_t at = 0; at < warm; at += 64)
                        __builtin_prefetch(base + at, 0, 0);
                    break;
                }
            }
        }
    }
    if (fast_ && (t.kind == Kind::N9 || t.kind == Kind::I4
                  || t.kind == Kind::I8)) {
        const float * cm = col_mul ? col_mul->data() : nullptr;
        switch (xform) {
            case ActXform::Relu2:
                quant_linear_xform_into<ActXform::Relu2>(
                    t, x, seq, in, out, bp, cm, y);
                return;
            case ActXform::ColMul:
                quant_linear_xform_into<ActXform::ColMul>(
                    t, x, seq, in, out, bp, cm, y);
                return;
            default:
                quant_linear_xform_into<ActXform::None>(
                    t, x, seq, in, out, bp, cm, y);
                return;
        }
    }
    if (xform != ActXform::None) {
        if (xform == ActXform::ColMul && !col_mul)
            fail("lin ColMul without multipliers");
        ws_.xt = x;
        for (int64_t s2 = 0; s2 < seq; s2++)
            for (int64_t i = 0; i < in; i++) {
                float & v = ws_.xt[(size_t) s2 * in + i];
                if (xform == ActXform::Relu2) {
                    v = std::max(v, 0.0f);
                    v = v * v;
                } else {
                    v = v * (*col_mul)[(size_t) i];
                }
            }
        linear_into(ws_.xt, seq, in, w(wname), out, bp, y);
        return;
    }
    linear_into(x, seq, in, w(wname), out, bp, y);
}

std::vector<float> Graph::lin(const std::string & wname,
                              const std::vector<float> & x, int64_t seq,
                              int64_t in, int64_t out,
                              const std::string * bias_name,
                              ActXform xform,
                              const std::vector<float> * col_mul) const {
    std::vector<float> y;
    lin_into(wname, x, seq, in, out, bias_name, xform, col_mul, y);
    return y;
}


void Graph::lin_group_into(const std::string & pre,
                           const char * const * suffixes,
                           const int64_t * outs_dim, int n,
                           const std::vector<float> & x, int64_t seq,
                           int64_t in, float * const * y_outs,
                           const int64_t * y_strides) const {
    if (n <= 0) fail("lin_group_into empty");
    bool groupable = fast_ && in % 128 == 0;
    ws_.group_tensors.resize((size_t) n);
    for (int i = 0; i < n; i++) {
        auto it = by_name_.find(tmp_name(pre, suffixes[i]));
        if (it == by_name_.end())
            fail(std::string("missing tensor ") + pre + suffixes[i]);
        ws_.group_tensors[(size_t) i] = it->second;
        if ((it->second->kind != Kind::N9
                && it->second->kind != Kind::I4
                && it->second->kind != Kind::I8)
                || it->second->dual_packed)
            groupable = false;
    }
    if (groupable) {
        ws_.group_specs.resize((size_t) n);
        for (int i = 0; i < n; i++) {
            QuantGroupSpec & spec = ws_.group_specs[(size_t) i];
            spec.t = ws_.group_tensors[(size_t) i];
            spec.out = outs_dim[i];
            spec.bias = nullptr;
            spec.y_out = y_outs[i];
            spec.y_stride = y_strides ? y_strides[i] : 0;
        }
        quant_linear_group(ws_.group_specs, x, seq, in,
                           ws_.group_outs);
        return;
    }
    for (int i = 0; i < n; i++) {
        lin_into(tmp_name(pre, suffixes[i]), x, seq, in,
                 outs_dim[i], nullptr, ActXform::None, nullptr,
                 ws_.group_tmp);
        int64_t stride = y_strides && y_strides[i] > 0
                             ? y_strides[i] : outs_dim[i];
        for (int64_t s2 = 0; s2 < seq; s2++)
            std::memcpy(y_outs[i] + (size_t) s2 * stride,
                        &ws_.group_tmp[(size_t) s2 * outs_dim[i]],
                        sizeof(float) * (size_t) outs_dim[i]);
    }
}

void Graph::lin_batch(const std::string & pre,
                      const char * const * suffixes,
                      const int64_t * outs,
                      std::vector<float> * const * ys, int n,
                      const std::vector<float> & x, int64_t seq,
                      int64_t in) const {
    // Reused scratch: no heap allocation after warmup (the
    // hot-path gate), and tensor names are looked up one at a
    // time through tmp_name instead of copied strings.
    thread_local std::vector<const Tensor *> tensors;
    thread_local std::vector<QuantJob> jobs;
    thread_local QuantInput qi;
    tensors.clear();
    for (int i = 0; i < n; i++) {
        auto it = by_name_.find(tmp_name(pre, suffixes[i]));
        if (it == by_name_.end())
            fail("missing tensor " + pre + suffixes[i]);
        tensors.push_back(it->second);
    }
    // lin_into falls back to dequantized linear_into for
    // non-quantized kinds; keep that behaviour here.
    for (auto * t : tensors)
        if ((t->kind != Kind::N9 && t->kind != Kind::I4
             && t->kind != Kind::I8) || t->resident_empty()
                || t->dual_packed) {
            for (int i = 0; i < n; i++)
                lin_into(tmp_name(pre, suffixes[i]), x, seq, in,
                         outs[i], nullptr, ActXform::None, nullptr,
                         *ys[i]);
            return;
        }
    bool need_sumx = false;
    for (auto * t : tensors)
        need_sumx = need_sumx || t->kind == Kind::N9;
    quantize_input(qi, x, seq, in, need_sumx);
    jobs.clear();
    for (int i = 0; i < n; i++)
        jobs.push_back({tensors[(size_t) i], outs[i], nullptr, ys[i]});
    quant_linear_multi(jobs, qi);
}

Cache Graph::make_cache(int64_t loops) const {
    if (loops < 1 || loops > cfg_.max_loops) fail("loops out of range");
    Cache c;
    c.loops = loops;
    // GDP arena: every (layer, loop) conv+state slice in one
    // allocation, zeroed once here instead of per-entry assigns
    // on first use. Entry order is execution order.
    struct Entry { int64_t layer, loop; };
    std::vector<Entry> entries;
    for (int64_t layer = 0; layer < cfg_.n_layers(); layer++) {
        if (cfg_.layer_types[(size_t) layer] != "linear_attention")
            continue;
        int64_t loop_begin = 0, loop_end = 1;
        if (layer >= cfg_.n_input &&
            layer < cfg_.n_input + cfg_.n_recurrent) {
            loop_begin = 0;
            loop_end = loops;
        } else if (layer >= cfg_.n_input + cfg_.n_recurrent) {
            loop_begin = loops - 1;
            loop_end = loops;
        }
        for (int64_t loop = loop_begin; loop < loop_end; loop++)
            entries.push_back({layer, loop});
    }
    size_t conv_n = (size_t) (cfg_.conv_kernel - 1)
                  * (size_t) cfg_.gdp_conv_dim();
    size_t state_n = (size_t) cfg_.gdp_value_heads
                   * (size_t) cfg_.gdp_value_dim
                   * (size_t) cfg_.gdp_key_dim;
    c.gdp_arena.assign(entries.size() * (conv_n + state_n), 0.0f);
    float * at = c.gdp_arena.data();
    for (auto & e : entries) {
        auto & st = c.gdp[std::make_pair(e.layer, e.loop)];
        st.conv.set_view(at, conv_n);
        at += conv_n;
        st.state.set_view(at, state_n);
        at += state_n;
    }
    return c;
}

void HkvCache::reserve(int64_t positions) {
    if (kv_heads <= 0 || head_dim <= 0 || positions <= 0) return;
    if (hot_k.empty()) {
        size_t ring = (size_t) kv_heads * hot * head_dim;
        hot_k.assign(ring, 0);
        hot_v.assign(ring, 0);
    }
    int64_t blocks = (positions + kBlock - 1) / kBlock;
    while ((int64_t) cold_blocks.size() < blocks) {
        ColdBlock b;
        size_t codes = (size_t) kv_heads * kBlock * head_dim;
        size_t scales = (size_t) kv_heads * kBlock;
        b.storage.reset(new uint8_t[codes * 2 + scales * 4]);
        b.k = (int8_t *) b.storage.get();
        b.v = b.k + codes;
        b.k_scale = (uint16_t *) (b.v + codes);
        b.v_scale = b.k_scale + scales;
        cold_blocks.push_back(std::move(b));
    }
}

void Graph::reserve_workspace(int64_t seq) const {
    if (seq <= 0) return;
    auto cap = [](std::vector<float> & v, size_t n) {
        if (v.capacity() < n) v.reserve(n);
    };
    size_t s = (size_t) seq;
    size_t h = s * (size_t) cfg_.hidden;
    cap(ws_.h, h); cap(ws_.low, s * cfg_.adapter_rank);
    cap(ws_.adapt, h); cap(ws_.mid, s * cfg_.intermediate);
    cap(ws_.q, s * cfg_.attn_heads * cfg_.head_dim);
    cap(ws_.k, s * cfg_.kv_heads * cfg_.head_dim);
    cap(ws_.v, s * cfg_.kv_heads * cfg_.head_dim);
    cap(ws_.att, s * cfg_.attn_heads * cfg_.head_dim);
    cap(ws_.v_proj, s * cfg_.gdp_householder * cfg_.gdp_vd());
    cap(ws_.k_proj, s * cfg_.gdp_householder * cfg_.gdp_kd());
    cap(ws_.q_proj, s * cfg_.gdp_kd());
    cap(ws_.mixed, s * cfg_.gdp_conv_dim());
    cap(ws_.conv_in, (s + cfg_.conv_kernel) * cfg_.gdp_conv_dim());
    cap(ws_.conv, s * cfg_.gdp_conv_dim());
    cap(ws_.a_proj, s * cfg_.gdp_householder * cfg_.gdp_value_heads);
    cap(ws_.b_proj, s * cfg_.gdp_householder * cfg_.gdp_value_heads);
    cap(ws_.out, s * cfg_.gdp_vd()); cap(ws_.z, s * cfg_.gdp_vd());
    cap(ws_.gated, s * cfg_.gdp_vd());
    cap(ws_.normed, s * cfg_.gdp_vd());
    cap(ws_.fwd_a, h); cap(ws_.fwd_b, h); cap(ws_.input_h, h);
    cap(ws_.state, h); cap(ws_.loop_input, h);
    cap(ws_.x_a, h); cap(ws_.x_b, h); cap(ws_.proj, h);
    cap(ws_.hidden, h); cap(ws_.embed_row, cfg_.hidden);
    cap(ws_.xt, s * std::max(cfg_.hidden, cfg_.intermediate));
    if (ws_.conds.capacity() < (size_t) cfg_.max_loops)
        ws_.conds.reserve((size_t) cfg_.max_loops);
}

void Graph::reserve_cache(Cache & cache, int64_t positions) const {
    if (cache.loops < 1 || cache.loops > cfg_.max_loops)
        fail("cache loops out of range; use make_cache");
    for (int64_t layer = 0; layer < cfg_.n_layers(); layer++) {
        int64_t loop_begin = 0, loop_end = 1;
        if (layer >= cfg_.n_input
                && layer < cfg_.n_input + cfg_.n_recurrent) {
            loop_begin = 0;
            loop_end = cache.loops;
        } else if (layer >= cfg_.n_input + cfg_.n_recurrent) {
            loop_begin = cache.loops - 1;
            loop_end = cache.loops;
        }
        const std::string & type = cfg_.layer_types[(size_t) layer];
        for (int64_t loop = loop_begin; loop < loop_end; loop++) {
            if (type == "full_attention") {
                auto & kv = cache.attn[std::make_pair(layer, loop)];
                if (kv.kv_heads == 0) {
                    kv.hot = cfg_.hkv_hot;
                    kv.kv_heads = cfg_.kv_heads;
                    kv.head_dim = cfg_.head_dim;
                }
                kv.reserve(positions);
                int64_t past_cap = std::min<int64_t>(positions, 8192);
                ws_.k_all.reserve((size_t) past_cap * cfg_.kv_heads
                                  * cfg_.head_dim);
                ws_.v_all.reserve((size_t) past_cap * cfg_.kv_heads
                                  * cfg_.head_dim);
            } else if (type == "linear_attention") {
                auto & st = cache.gdp[std::make_pair(layer, loop)];
                int64_t keep = cfg_.conv_kernel - 1;
                if (st.conv.empty())
                    st.conv.assign((size_t) keep * cfg_.gdp_conv_dim(),
                                   0.0f);
                if (st.state.empty())
                    st.state.assign((size_t) cfg_.gdp_value_heads
                                        * cfg_.gdp_value_dim
                                        * cfg_.gdp_key_dim,
                                    0.0f);
            }
        }
    }
}

const std::string & Graph::tmp_name(const char * name) const {
    ws_.wname.assign(name);
    return ws_.wname;
}
const std::string & Graph::tmp_name(const std::string & pre,
                                    const char * suffix) const {
    ws_.wname.assign(pre);
    ws_.wname.append(suffix);
    return ws_.wname;
}

const std::vector<float> & Graph::conditioner(double progress,
                                              double budget) const {
    auto key = std::make_tuple(progress, budget, fast_);
    auto cit = conditioner_cache_.find(key);
    if (cit != conditioner_cache_.end()) return cit->second;
    stats_.conditioner_executions++;
    ProfileScope cond_scope(ProfileStage::ConditioningHeads);
    int64_t d = cfg_.cond_hidden, half = d / 2;
    std::vector<float> x((size_t) 2 * d);
    auto embed = [&](double value, float * out) {
        for (int64_t j = 0; j < half; j++) {
            double freq = std::exp(-std::log(100.0) * j / half);
            double arg = value * freq * 100.0;
            out[j] = (float) std::cos(arg);
            out[half + j] = (float) std::sin(arg);
        }
    };
    embed(progress, x.data());
    embed(budget, x.data() + d);
    std::string b0n = "model.loop_conditioner.mlp.0.bias";
    auto h = lin("model.loop_conditioner.mlp.0.weight", x, 1, 2 * d, d, &b0n);
    silu_inplace(h.data(), (int64_t) h.size());
    std::string b2n = "model.loop_conditioner.mlp.2.bias";
    auto out = lin("model.loop_conditioner.mlp.2.weight", h, 1, d, d, &b2n);
    return conditioner_cache_.emplace(key, std::move(out)).first->second;
}

// Returns pointers into the fp32 conditioning cache (precomputed
// path, the phone path) or into cond_owned_ (computed path).
// The old form copied 3*hidden+rank floats and allocated four
// vectors on every conditioned layer visit (62 per decode token
// at loop2). Pointers stay valid until the next cond_vectors
// call on this graph; run_layer uses them within the visit.
void Graph::cond_vectors(int64_t layer, int64_t loops, int64_t loop_idx,
                         const std::vector<float> & cond,
                         const std::vector<float> *& scale,
                         const std::vector<float> *& shift,
                         const std::vector<float> *& adapter_gate,
                         const std::vector<float> *& branch_gate) const {
    int64_t h = cfg_.hidden, r = cfg_.adapter_rank;
    auto key = std::make_tuple(layer, loops, loop_idx);
    auto it = precomp_.find(key);
    if (it != precomp_.end()) {
        stats_.conditioning_precomputed_hits++;
        auto cit = cond_f32_.find(key);
        if (cit == cond_f32_.end()) {
            const auto & p = it->second;
            std::array<std::vector<float>, 4> v;
            const int64_t offs[4] = {0, h, 2 * h, 2 * h + r};
            const int64_t ns[4] = {h, h, r, h};
            for (int k = 0; k < 4; k++) {
                v[k].resize((size_t) ns[k]);
                for (int64_t i = 0; i < ns[k]; i++)
                    v[k][(size_t) i] = fp16_to_f32(p[offs[k] + i]);
            }
            cit = cond_f32_.emplace(key, std::move(v)).first;
        }
        scale = &cit->second[0];
        shift = &cit->second[1];
        adapter_gate = &cit->second[2];
        branch_gate = &cit->second[3];
        return;
    }
    // Non-precomputed path: four conditioning heads execute
    // for this visit (gamma/beta/gate/adapter_gate). The
    // precomputed path above returns without counting, so a
    // prefill after precompute_conditioning() counts zero.
    std::string pre = layer_prefix(layer) + "loop_conditioning.";
    auto head = [&](const char * name, int64_t out) {
        stats_.conditioning_head_executions++;
        ProfileScope head_scope(ProfileStage::ConditioningHeads);
        std::string bn = pre + name + ".bias";
        return lin(pre + name + ".weight", cond, 1, cfg_.cond_hidden,
                   out, &bn);
    };
    cond_owned_[0] = head("gamma_head", h);
    for (auto & v : cond_owned_[0]) v += 1.0f;
    cond_owned_[1] = head("beta_head", h);
    cond_owned_[2] = head("adapter_gate", r);
    cond_owned_[3] = head("gate_head", h);
    for (auto & v : cond_owned_[3]) v += 1.0f;
    scale = &cond_owned_[0];
    shift = &cond_owned_[1];
    adapter_gate = &cond_owned_[2];
    branch_gate = &cond_owned_[3];
}

// Warm every loop-only cache at load: conditioner MLP outputs,
// fp32 conditioning vectors, and seam heads, for the current
// fast_ mode. First decode then executes no conditioning or seam
// head at all (stats counters prove it after reset_stats()).
// Values are exactly what the first forward would compute.
void Graph::warm_loop_caches() {
    for (int64_t loops = 1; loops <= cfg_.max_loops; loops++) {
        double budget = (double) std::min(loops, cfg_.max_loops)
                      / cfg_.max_loops;
        for (int64_t t = 0; t < loops; t++) {
            const auto & cond =
                conditioner((double) (t + 1) / loops, budget);
            auto key = std::make_tuple(loops, t, fast_);
            if (seam_cache_.find(key) != seam_cache_.end()) continue;
            const char * names[4] = {"entry_gamma", "entry_beta",
                                     "input_mix", "exit_gate"};
            bool have = true;
            for (const char * name : names)
                have = have && by_name_.count(
                    std::string("model.loop_seam.") + name + ".weight");
            if (!have) continue;
            std::array<std::vector<float>, 4> v;
            for (int k = 0; k < 4; k++) {
                stats_.seam_head_executions++;
                std::string bn = std::string("model.loop_seam.")
                               + names[k] + ".bias";
                v[k] = lin(std::string("model.loop_seam.") + names[k]
                               + ".weight",
                           cond, 1, cfg_.cond_hidden, cfg_.hidden, &bn);
            }
            seam_cache_.emplace(key, std::move(v));
        }
    }
    std::vector<float> unused;
    for (auto & kv : precomp_) {
        const std::vector<float> *s, *sh, *ag, *bg;
        cond_vectors(std::get<0>(kv.first), std::get<1>(kv.first),
                     std::get<2>(kv.first), unused, s, sh, ag, bg);
    }
}

uint64_t Graph::precompute_conditioning() {
    if (!precomp_.empty()) {
        uint64_t bytes = 0;
        for (auto & kv : precomp_) bytes += 2 * kv.second.size();
        warm_loop_caches();
        return bytes;
    }
    // Exact reference math for the stored vectors. On failure the
    // partial precomp is discarded and fast_ restored, so a retry
    // starts clean and heads are never droppable half-precomputed.
    bool saved_fast = fast_;
    fast_ = false;
    uint64_t bytes = 0;
    try {
    for (int64_t loops = 1; loops <= cfg_.max_loops; loops++) {
        double budget = (double) std::min(loops, cfg_.max_loops) / cfg_.max_loops;
        for (int64_t t = 0; t < loops; t++) {
            auto cond = conditioner((double) (t + 1) / loops, budget);
            for (int64_t layer = cfg_.n_input; layer < cfg_.n_layers(); layer++) {
                // Recurrent layers see loop index t; output layers
                // see conds[-1] (t = loops-1). Store both under
                // their visit key; cond_vectors is called with
                // loop_idx = t for recurrent and loops-1 for output.
                bool recurrent = layer < cfg_.n_input + cfg_.n_recurrent;
                if (!recurrent && t != loops - 1) continue;
                const std::vector<float> *s, *sh, *ag, *bg;
                cond_vectors(layer, loops, t, cond, s, sh, ag, bg);
                std::vector<uint16_t> p;
                for (auto * v : {s, sh, ag, bg})
                    for (float f : *v) p.push_back(f32_to_fp16(f));
                bytes += 2 * p.size();
                precomp_[std::make_tuple(layer, loops, t)] = std::move(p);
            }
        }
    }
    } catch (...) {
        precomp_.clear();
        fast_ = saved_fast;
        throw;
    }
    fast_ = saved_fast;
    warm_loop_caches();
    return bytes;
}

uint64_t Graph::drop_conditioning_heads(Model & model) {
    if (precomp_.empty())
        fail("drop_conditioning_heads before precompute_conditioning");
    if (&model != &model_)
        fail("drop_conditioning_heads model is not the graph model");
    const char * heads[] = {"gamma_head", "beta_head", "gate_head",
                            "adapter_gate"};
    // Validate every head tensor first: a failure frees nothing.
    std::vector<Tensor *> targets;
    for (int64_t layer = cfg_.n_input; layer < cfg_.n_layers(); layer++) {
        std::string pre = layer_prefix(layer) + "loop_conditioning.";
        for (const char * head : heads)
            for (const char * suffix : {".weight", ".bias"}) {
                std::string name = pre + head + suffix;
                auto it = by_name_.find(name);
                if (it == by_name_.end()) fail("missing tensor " + name);
                // by_name_ points into model.tensors; the vector
                // itself never moves here, only resident bytes go.
                targets.push_back(const_cast<Tensor *>(it->second));
            }
    }
    uint64_t freed = 0;
    for (Tensor * t : targets) {
        if (t->dropped) continue;
        freed += t->resident_bytes;
        model.release_resident(*t);
        t->dropped = true;
        t->resident_bytes = 0;
    }
    if (freed > model.resident_bytes)
        fail("drop_conditioning_heads freed more than resident");
    model.resident_bytes -= freed;
    return freed;
}

uint64_t Graph::conditioning_read_bytes(int64_t loops) const {
    int64_t visits = cfg_.n_recurrent * loops + cfg_.n_output;
    return (uint64_t) visits * (3 * cfg_.hidden + cfg_.adapter_rank) * 2;
}


CacheSnapshot Graph::snapshot_cache(const Cache & cache) const {
    CacheSnapshot snap;
    snap.loops = cache.loops;
    snap.positions = cache.positions;
    for (auto & [key, st] : cache.gdp) {
        auto & dst = snap.gdp[key];
        dst.conv.owned.assign(st.conv.data(),
                              st.conv.data() + st.conv.size());
        dst.state.owned.assign(st.state.data(),
                               st.state.data() + st.state.size());
    }
    for (auto & [key, kv] : cache.attn) {
        CacheSnapshot::HkvSnap h;
        h.hot = kv.hot;
        h.kv_heads = kv.kv_heads;
        h.head_dim = kv.head_dim;
        h.cold_count = kv.cold_count;
        h.hot_count = kv.hot_count;
        h.hot_k = kv.hot_k;
        h.hot_v = kv.hot_v;
        snap.attn[key] = std::move(h);
    }
    return snap;
}

void Graph::restore_cache(Cache & cache,
                          const CacheSnapshot & snap) const {
    // Validate before mutating: a stale or cross-cache
    // snapshot must fail with the cache untouched.
    for (auto & [key, h] : snap.attn) {
        auto it = cache.attn.find(key);
        if (it == cache.attn.end()) continue;
        const auto & kv = it->second;
        if (kv.cold_count < h.cold_count)
            fail("restore_cache cold archive shrank");
    }
    cache.loops = snap.loops;
    cache.positions = snap.positions;
    for (auto & [key, st] : snap.gdp) {
        auto & dst = cache.gdp[key];
        if (dst.conv.size() == st.conv.size() && dst.conv.data())
            std::memcpy(dst.conv.data(), st.conv.data(),
                        st.conv.size() * sizeof(float));
        else
            dst.conv.owned.assign(st.conv.data(),
                                  st.conv.data() + st.conv.size());
        if (dst.state.size() == st.state.size() && dst.state.data())
            std::memcpy(dst.state.data(), st.state.data(),
                        st.state.size() * sizeof(float));
        else
            dst.state.owned.assign(st.state.data(),
                                   st.state.data() + st.state.size());
    }
    // Caches created inside a rejected speculative chunk go away.
    for (auto it = cache.attn.begin(); it != cache.attn.end();) {
        if (!snap.attn.count(it->first)) it = cache.attn.erase(it);
        else ++it;
    }
    for (auto & [key, h] : snap.attn) {
        auto & kv = cache.attn[key];
        kv.hot = h.hot;
        kv.kv_heads = h.kv_heads;
        kv.head_dim = h.head_dim;
        // Cold archive is append-only, so truncation restores
        // it exactly (sizes validated above, before mutation).
        // Blocked cold archive: truncation is just the count;
        // blocks stay allocated and re-archiving overwrites.
        kv.cold_count = h.cold_count;
        kv.hot_count = h.hot_count;
        kv.hot_k = h.hot_k;
        kv.hot_v = h.hot_v;
    }
}

uint64_t Graph::repack_execution_order(Model & model) {
    if (&model != &model_)
        fail("repack_execution_order model is not the graph model");
    std::vector<Tensor *> order;
    std::map<std::string, bool> seen;
    auto push = [&](Tensor & t) {
        if (seen[t.name] || t.dropped || t.resident_size() == 0) return;
        seen[t.name] = true;
        order.push_back(&t);
    };
    auto push_name = [&](const std::string & name) {
        for (auto & t : model.tensors)
            if (t.name == name) { push(t); return; }
    };
    auto push_prefix = [&](const std::string & prefix) {
        for (auto & t : model.tensors)
            if (t.name.compare(0, prefix.size(), prefix) == 0) push(t);
    };
    push_name("model.embed_tokens.weight");
    for (int64_t i = 0; i < cfg_.n_layers(); i++)
        push_prefix(layer_prefix(i));
    push_prefix("model.loop_seam.");
    push_prefix("model.state_update.");
    push_name("model.norm_f.weight");
    push_name("lm_head.weight");
    push_prefix("model.loop_conditioner.");
    for (auto & t : model.tensors) push(t);

    uint64_t total = 0;
    for (Tensor * t : order) {
        total = (total + 127) & ~127ULL;
        total += t->resident_size();
    }
    // Slice 3 loader already transcoded straight into the
    // execution-order arena: repacking would only copy 2 GB.
    if (model.arena) return model.arena_bytes;
    // Synthetic/owned tensors: one arena allocation, views set.
    auto * buf = new uint8_t[(size_t) total];
    model.arena = buf;
    model.arena_bytes = total;
    model.arena_owner = std::shared_ptr<void>(
        buf, [](void * q) { delete[] (uint8_t *) q; });
    uint64_t off = 0;
    for (Tensor * t : order) {
        off = (off + 127) & ~127ULL;
        uint64_t size = t->resident_size();
        std::memcpy(buf + off, t->data(), (size_t) size);
        t->arena_offset = off;
        t->resident.set_view(buf + off, (size_t) size);
        off += size;
    }
    return total;
}


void Graph::set_profile_enabled(bool on) {
    if (on) calibrate_profile_clock();
    profile_.enabled = on;
}
void Graph::reset_profile() {
    bool on = profile_.enabled;
    profile_ = Profile{};
    profile_.enabled = on;
}

Traffic Graph::logical_traffic(int64_t loops,
                               bool conditioning_precomputed) const {
    if (loops < 1 || loops > cfg_.max_loops)
        fail("logical_traffic loops out of range");
    Traffic tr;
    auto logical_bytes = [](const Tensor & t) -> uint64_t {
        uint64_t n = t.n_codes;
        uint64_t groups = (n + 127) / 128;
        if (t.scheme == "raw") return n * 2;
        if (t.scheme == "dual_gptq") {
            if (t.dual_packed && t.shape.size() == 2)
                return dual_packed_resident_bytes(t.shape[0],
                                                  t.shape[1]);
            return groups * 68
                 + (t.shape.empty() ? 0 : (uint64_t) t.shape[0] * 2);
        }
        if (t.scheme == "rest_int8") return n + groups * 4;
        return groups * 68;  // int4_gptq/int4_vocab/rest_int4
    };
    for (const Tensor & t : model_.tensors) {
        int64_t visits = 1;  // global rest once per token
        const std::string & name = t.name;
        const std::string layer_pre = "model.layers.";
        if (name.rfind(layer_pre, 0) == 0) {
            int64_t layer = std::stoll(name.substr(layer_pre.size()));
            visits = (layer >= cfg_.n_input
                      && layer < cfg_.n_input + cfg_.n_recurrent)
                   ? loops : 1;
        }
        uint64_t bytes = logical_bytes(t) * (uint64_t) visits;
        bool head = name.find(".loop_conditioning.gamma_head")
                        != std::string::npos
                 || name.find(".loop_conditioning.beta_head")
                        != std::string::npos
                 || name.find(".loop_conditioning.gate_head")
                        != std::string::npos
                 || name.find(".loop_conditioning.adapter_gate")
                        != std::string::npos;
        if (head) tr.conditioning_heads += bytes;
        if (name == "model.embed_tokens.weight") {
            tr.embedding_row = t.shape.empty() || t.shape[0] == 0
                ? 0 : logical_bytes(t) / (uint64_t) t.shape[0];
            continue;
        }
        if (name == "lm_head.weight") { tr.lm_head += bytes; continue; }
        if (head && conditioning_precomputed) continue;
        if (t.scheme == "dual_gptq" || t.scheme == "int4_gptq") {
            tr.body += bytes;
            continue;
        }
        tr.rest += bytes;
        if (t.scheme == "rest_int8") tr.rest_i8 += bytes;
        if (name.find(".loop_conditioning.down_proj")
                != std::string::npos
            || name.find(".loop_conditioning.up_proj")
                != std::string::npos)
            tr.adapter += bytes;
    }
    if (conditioning_precomputed) {
        tr.conditioning_read = conditioning_read_bytes(loops);
        tr.rest += tr.conditioning_read;
    }
    tr.total = tr.body + tr.rest + tr.lm_head + tr.embedding_row;
    return tr;
}

void Graph::run_layer(int64_t layer,
                      const std::vector<float> & x, int64_t seq,
                      int64_t loops, int64_t loop_idx,
                      const std::vector<float> * cond,
                      Cache & cache, std::vector<float> & y) const {
    const int64_t H = cfg_.hidden;
    uint64_t t_layer = now_ns();
    ProfileScope norm_scope(ProfileStage::Norms);
    ws_.pre.assign("model.layers.");
    {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%lld.", (long long) layer);
        ws_.pre.append(buf);
    }
    const std::string & pre = ws_.pre;
    const auto & norm_w = w(tmp_name(pre, "norm.weight"));
    std::vector<float> & h = ws_.h;
    h.resize((size_t) seq * H);
    parallel_ranges(seq, 4, [&](int64_t s0, int64_t s1) {
        for (int64_t s = s0; s < s1; s++)
            rms_norm(&x[(size_t) s * H], norm_w.data(),
                     &h[(size_t) s * H], H, cfg_.rms_eps);
    });
    norm_scope.reset();

    const std::vector<float> * branch_gate = nullptr;
    uint64_t t_cond = now_ns();
    if (cond) {
        ProfileScope apply_scope(ProfileStage::ConditioningApply);
        if (precomp_.find(std::make_tuple(layer, loops, loop_idx))
                != precomp_.end())
            profile_add_bytes(ProfileStage::ConditioningApply,
                              (uint64_t) (3 * H + cfg_.adapter_rank) * 2);
        const std::vector<float> *scale, *shift, *agate;
        cond_vectors(layer, loops, loop_idx, *cond, scale, shift, agate,
                     branch_gate);
        parallel_ranges(seq, 4, [&](int64_t s0, int64_t s1) {
            for (int64_t s = s0; s < s1; s++)
                for (int64_t i = 0; i < H; i++)
                    h[(size_t) s * H + i] =
                        (*scale)[(size_t) i] * h[(size_t) s * H + i]
                        + (*shift)[(size_t) i];
        });
        apply_scope.reset();
        ProfileScope adapter_scope(ProfileStage::Adapter);
        std::vector<float> & low = ws_.low;
        lin_into(tmp_name(pre, "loop_conditioning.down_proj.weight"),
                 h, seq, H, cfg_.adapter_rank, nullptr,
                 ActXform::None, nullptr, low);
        // Adapter gate fused into up_proj's quantizer (ColMul):
        // same float products, no pass over low.
        std::vector<float> & adapt = ws_.adapt;
        lin_into(tmp_name(pre, "loop_conditioning.up_proj.weight"),
                 low, seq, cfg_.adapter_rank, H, nullptr,
                 ActXform::ColMul, agate, adapt);
        parallel_ranges((int64_t) h.size(), 32768,
                        [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; i++)
                h[(size_t) i] += adapt[(size_t) i];
        });
        adapter_scope.reset();
    }

    stats_.cond_ns += now_ns() - t_cond;
    const std::string & type = cfg_.layer_types[(size_t) layer];
    uint64_t t_branch = now_ns();
    if (type == "mlp") {
        ProfileScope gate_scope(ProfileStage::MlpGateUp);
        std::vector<float> & mid = ws_.mid;
        lin_into(tmp_name(pre, "mixer.up_proj.weight"), h, seq, H,
                 cfg_.intermediate, nullptr, ActXform::None,
                 nullptr, mid);
        gate_scope.reset();
        // relu2 fused into down_proj's quantizer (profiled under
        // activation_quant inside mlp_down): same float values,
        // no pass over seq*intermediate.
        ProfileScope down_scope(ProfileStage::MlpDown);
        ProfileScope act_scope(ProfileStage::MlpAct);
        lin_into(tmp_name(pre, "mixer.down_proj.weight"), mid, seq,
                 cfg_.intermediate, H, nullptr, ActXform::Relu2,
                 nullptr, y);
    } else if (type == "full_attention") {
        int64_t qh = cfg_.attn_heads, kvh = cfg_.kv_heads, hd = cfg_.head_dim;
        // q/k/v share h: one activation quantization for three
        // linears instead of three, writing into the reused
        // workspace buffers (no hot-path allocation).
        ProfileScope qkv_scope(ProfileStage::AttentionQkv);
        std::vector<float> & q = ws_.q;
        std::vector<float> & k = ws_.k;
        std::vector<float> & v = ws_.v;
        if (seq >= 2 && prefill_tile() > 0 && fast_
                && H % 128 == 0) {
            // Prefill tile A/B path: grouped linears through the
            // tile kernel, same workspace buffers.
            q.resize((size_t) seq * qh * hd);
            k.resize((size_t) seq * kvh * hd);
            v.resize((size_t) seq * kvh * hd);
            static const char * const suffixes[3] = {
                "mixer.q_proj.weight", "mixer.k_proj.weight",
                "mixer.v_proj.weight"};
            const int64_t outs_dim[3] = {qh * hd, kvh * hd,
                                         kvh * hd};
            float * y_outs[3] = {q.data(), k.data(), v.data()};
            lin_group_into(pre, suffixes, outs_dim, 3, h, seq, H,
                           y_outs, nullptr);
        } else if (fast_ && H % 128 == 0) {
            static const char * const suffixes[3] = {
                "mixer.q_proj.weight", "mixer.k_proj.weight",
                "mixer.v_proj.weight"};
            const int64_t outs[3] = {qh * hd, kvh * hd, kvh * hd};
            std::vector<float> * ys[3] = {&q, &k, &v};
            lin_batch(pre, suffixes, outs, ys, 3, h, seq, H);
        } else {
            lin_into(tmp_name(pre, "mixer.q_proj.weight"), h, seq, H,
                     qh * hd, nullptr, ActXform::None, nullptr, q);
            lin_into(tmp_name(pre, "mixer.k_proj.weight"), h, seq, H,
                     kvh * hd, nullptr, ActXform::None, nullptr, k);
            lin_into(tmp_name(pre, "mixer.v_proj.weight"), h, seq, H,
                     kvh * hd, nullptr, ActXform::None, nullptr, v);
        }
        qkv_scope.reset();
        auto & kv = cache.attn[std::make_pair(layer, loop_idx)];
        if (kv.kv_heads == 0) { kv.hot = cfg_.hkv_hot; kv.kv_heads = kvh; kv.head_dim = hd; }
        int64_t past = kv.length();
        ProfileScope kv_scope(ProfileStage::AttentionKv);
        std::vector<float> & att = ws_.att;
        att.assign((size_t) seq * qh * hd, 0.0f);
        // Dequantize past K/V once per visit. The old form called
        // read_k/read_v per (query head, position): with GQA 24/8
        // every KV vector was dequantized 3x for scores and 3x
        // again for the weighted sum, plus a scores allocation
        // per head. Values are identical; only the repetition
        // and the double softmax arithmetic are gone.
        std::vector<float> & k_all = ws_.k_all;
        std::vector<float> & v_all = ws_.v_all;
        // Dequant-once scratch is past*kvh*hd floats x2, retained
        // thread_local; above 8192 past positions (64 MB) fall
        // back to per-head reads with O(head_dim) memory.
        const bool dequant_once = past <= 8192 && seq > 1;
        if (dequant_once) {
            k_all.resize((size_t) past * kvh * hd);
            v_all.resize((size_t) past * kvh * hd);
            parallel_ranges(past, 64, [&](int64_t p0, int64_t p1) {
                for (int64_t p = p0; p < p1; p++)
                    for (int64_t h = 0; h < kvh; h++) {
                        kv.read_k(p, h,
                                  &k_all[((size_t) p * kvh + h) * hd]);
                        kv.read_v(p, h,
                                  &v_all[((size_t) p * kvh + h) * hd]);
                    }
            });
        }
        kv_scope.reset();
        ProfileScope score_scope(ProfileStage::AttentionScore);
        float scale = (float) (1.0 / std::sqrt((double) hd));
        // Heads are independent and write disjoint att slices;
        // scores/kvec/vvec are per worker thread. Split by head,
        // not by (token, head) task: token cost grows with
        // past+s, so contiguous task ranges are imbalanced at
        // the start of prefill, while every head sums over all
        // tokens. Serial attention scaled with seq in prefill
        // while the projections around it were parallel.
        // Online softmax over 64-position blocks: running max
        // and sum, output rescaled whenever the max grows, so
        // no full score row is ever materialized (the old form
        // built scores[past + seq] per head). Causal bound
        // npos = past + s + 1, GQA kv_head mapping and the
        // dequant-once K/V above are unchanged; only the
        // softmax accumulation order differs, at float
        // rounding level.
        auto attn_heads = [&](int, int64_t h0, int64_t h1) {
            thread_local std::vector<float> kvec, vvec;
            kvec.resize((size_t) hd);
            vvec.resize((size_t) hd);
            for (int64_t head = h0; head < h1; head++)
              for (int64_t s = 0; s < seq; s++) {
                int64_t kv_head = head / (qh / kvh);
                const float * qv = &q[((size_t) s * qh + head) * hd];
                int64_t npos = past + s + 1;
                float * out = &att[((size_t) s * qh + head) * hd];
                float mx = -std::numeric_limits<float>::infinity();
                float sum = 0;
                float scores[64];
                for (int64_t b = 0; b < npos; b += 64) {
                    int64_t bend = std::min(b + 64, npos);
                    float bmax = -std::numeric_limits<float>::infinity();
                    for (int64_t p = b; p < bend; p++) {
                        const float * kp;
                        if (p < past && dequant_once)
                            kp = &k_all[((size_t) p * kvh + kv_head) * hd];
                        else if (p < past) {
                            kv.read_k(p, kv_head, kvec.data());
                            kp = kvec.data();
                        } else if (p - past < s) {
                            // Exact chunk semantics: in plain
                            // seq=1 decode this earlier token was
                            // appended to HKV (bf16 pack) before
                            // the current token attended to it.
                            // Round-trip its K through bf16 so
                            // chunk logits are bit-identical to
                            // single-step decode, which exact
                            // n-gram verify depends on. The
                            // current token's own K stays raw.
                            const float * src =
                                &k[((size_t) (p - past) * kvh
                                    + kv_head) * hd];
                            for (int64_t d = 0; d < hd; d++)
                                kvec[(size_t) d] = bf16_to_f32(
                                    f32_to_bf16(src[d]));
                            kp = kvec.data();
                        } else
                            kp = &k[((size_t) (p - past) * kvh
                                     + kv_head) * hd];
                        float sc = dot_f32(qv, kp, hd) * scale;
                        scores[p - b] = sc;
                        bmax = std::max(bmax, sc);
                    }
                    if (bmax > mx) {
                        if (sum > 0) {
                            float rescale = std::exp(mx - bmax);
                            sum *= rescale;
                            for (int64_t d = 0; d < hd; d++)
                                out[d] *= rescale;
                        }
                        mx = bmax;
                    }
                    for (int64_t p = b; p < bend; p++)
                        scores[p - b] -= mx;
                    exp_inplace(scores, bend - b);
                    for (int64_t p = b; p < bend; p++) {
                        const float * vp;
                        if (p < past && dequant_once)
                            vp = &v_all[((size_t) p * kvh + kv_head) * hd];
                        else if (p < past) {
                            kv.read_v(p, kv_head, vvec.data());
                            vp = vvec.data();
                        } else if (p - past < s) {
                            const float * src =
                                &v[((size_t) (p - past) * kvh
                                    + kv_head) * hd];
                            for (int64_t d = 0; d < hd; d++)
                                vvec[(size_t) d] = bf16_to_f32(
                                    f32_to_bf16(src[d]));
                            vp = vvec.data();
                        } else
                            vp = &v[((size_t) (p - past) * kvh
                                     + kv_head) * hd];
                        float wt = scores[p - b];
                        sum += wt;
                        for (int64_t d = 0; d < hd; d++)
                            out[d] += wt * vp[d];
                    }
                }
                float inv_sum = 1.0f / sum;
                for (int64_t d = 0; d < hd; d++) out[d] *= inv_sum;
              }
        };
        // Decode (seq==1): split by KV head and compute its
        // whole query-head group together. Each blocked KV
        // vector is dequantized once and reused across the
        // group (3 query heads on the real config) instead of
        // once into k_all/v_all plus one read per query head.
        // Online softmax per query head over 16-position blocks
        // (the KV block size); no score row is materialized.
        const int64_t group = kvh ? qh / kvh : 0;
        if (seq == 1 && group >= 1 && group <= 4 && qh % kvh == 0) {
            auto attn_kv_heads = [&](int, int64_t h0, int64_t h1) {
                thread_local std::vector<float> kvec, vvec;
                kvec.resize((size_t) hd);
                vvec.resize((size_t) hd);
                for (int64_t kv_head = h0; kv_head < h1; kv_head++) {
                    float mx[4], sum[4];
                    float * out[4];
                    const float * qv[4];
                    for (int64_t g = 0; g < group; g++) {
                        int64_t head = kv_head * group + g;
                        qv[g] = &q[(size_t) head * hd];
                        out[g] = &att[(size_t) head * hd];
                        mx[g] = -std::numeric_limits<float>::infinity();
                        sum[g] = 0;
                    }
                    int64_t npos = past + 1;
                    for (int64_t b = 0; b < npos; b += 16) {
                        int64_t bend = std::min(b + 16, npos);
                        if (bend < npos) kv.prefetch(bend, kv_head);
                        float scores[4][16];
                        float bmax[4];
                        for (int64_t g = 0; g < group; g++)
                            bmax[g] =
                                -std::numeric_limits<float>::infinity();
                        for (int64_t pos = b; pos < bend; pos++) {
                            const float * kp;
                            if (pos < past) {
                                kv.read_k(pos, kv_head, kvec.data());
                                kp = kvec.data();
                            } else {
                                kp = &k[(size_t) kv_head * hd];
                            }
                            for (int64_t g = 0; g < group; g++) {
                                float sc = dot_f32(qv[g], kp, hd)
                                         * scale;
                                scores[g][pos - b] = sc;
                                bmax[g] = std::max(bmax[g], sc);
                            }
                        }
                        for (int64_t g = 0; g < group; g++) {
                            if (bmax[g] > mx[g]) {
                                if (sum[g] > 0) {
                                    float rescale =
                                        std::exp(mx[g] - bmax[g]);
                                    sum[g] *= rescale;
                                    for (int64_t d = 0; d < hd; d++)
                                        out[g][d] *= rescale;
                                }
                                mx[g] = bmax[g];
                            }
                            for (int64_t pos = b; pos < bend; pos++)
                                scores[g][pos - b] -= mx[g];
                            exp_inplace(scores[g], bend - b);
                        }
                        for (int64_t pos = b; pos < bend; pos++) {
                            const float * vp;
                            if (pos < past) {
                                kv.read_v(pos, kv_head, vvec.data());
                                vp = vvec.data();
                            } else {
                                vp = &v[(size_t) kv_head * hd];
                            }
                            for (int64_t g = 0; g < group; g++) {
                                float wt = scores[g][pos - b];
                                sum[g] += wt;
                                for (int64_t d = 0; d < hd; d++)
                                    out[g][d] += wt * vp[d];
                            }
                        }
                    }
                    for (int64_t g = 0; g < group; g++) {
                        float inv_sum = 1.0f / sum[g];
                        for (int64_t d = 0; d < hd; d++)
                            out[g][d] *= inv_sum;
                    }
                }
            };
            if (kvh >= 4 && past >= 64)
                parallel_ranges_w(kvh, 1, attn_kv_heads);
            else
                attn_kv_heads(0, 0, kvh);
        } else if (seq * qh >= 48)
            parallel_ranges_w(qh, 3, attn_heads);
        else
            attn_heads(0, 0, qh);
        score_scope.reset();
        {
            ProfileScope append_scope(ProfileStage::AttentionKv);
            kv.append(k.data(), v.data(), seq);
        }
        {
            ProfileScope o_scope(ProfileStage::AttentionScore);
            lin_into(tmp_name(pre, "mixer.o_proj.weight"), att, seq,
                     qh * hd, H, nullptr, ActXform::None, nullptr, y);
        }
    } else if (type == "linear_attention") {
        int64_t m = cfg_.gdp_householder, hv = cfg_.gdp_value_heads;
        int64_t hk = cfg_.gdp_key_heads, dv = cfg_.gdp_value_dim;
        int64_t dk = cfg_.gdp_key_dim, vd = cfg_.gdp_vd(), kd = cfg_.gdp_kd();
        int64_t conv_dim = cfg_.gdp_conv_dim(), keep = cfg_.conv_kernel - 1;
        // v/k/q/a/b/z all read h: one activation quantization
        // for six linears. v/k/q write straight into the mixed
        // [seq][conv_dim] = [v | k | q] layout, so the three
        // temporaries and their copies into mixed are gone;
        // a/b/z write into the reused workspace buffers.
        ProfileScope proj_scope(ProfileStage::GdpProj);
        std::vector<float> & v_proj = ws_.v_proj;
        std::vector<float> & k_proj = ws_.k_proj;
        std::vector<float> & q_proj = ws_.q_proj;
        std::vector<float> & a_proj = ws_.a_proj;
        std::vector<float> & b_proj = ws_.b_proj;
        std::vector<float> & z = ws_.z;
        if (seq >= 2 && prefill_tile() > 0 && fast_
                && H % 128 == 0) {
            // Prefill tile A/B path: grouped linears through the
            // tile kernel into the same segment buffers the conv
            // reads below.
            v_proj.resize((size_t) seq * m * vd);
            k_proj.resize((size_t) seq * m * kd);
            q_proj.resize((size_t) seq * kd);
            a_proj.resize((size_t) seq * hv);
            b_proj.resize((size_t) seq * m * hv);
            z.resize((size_t) seq * vd);
            static const char * const suffixes[6] = {
                "mixer.v_proj.weight", "mixer.k_proj.weight",
                "mixer.q_proj.weight", "mixer.a_proj.weight",
                "mixer.b_proj.weight", "mixer.z_proj.weight"};
            const int64_t outs_dim[6] = {m * vd, m * kd, kd, hv,
                                         m * hv, vd};
            float * y_outs[6] = {v_proj.data(), k_proj.data(),
                                 q_proj.data(), a_proj.data(),
                                 b_proj.data(), z.data()};
            lin_group_into(pre, suffixes, outs_dim, 6, h, seq, H,
                           y_outs, nullptr);
        } else if (fast_ && H % 128 == 0) {
            // Six projections of same h: one quantization, one
            // dispatch (was six of each per GDP visit). a/b/z
            // computed early; same values, consumed later.
            static const char * const suffixes[6] = {
                "mixer.v_proj.weight", "mixer.k_proj.weight",
                "mixer.q_proj.weight", "mixer.a_proj.weight",
                "mixer.b_proj.weight", "mixer.z_proj.weight"};
            const int64_t outs[6] = {m * vd, m * kd, kd, hv,
                                     m * hv, vd};
            std::vector<float> * ys[6] = {&v_proj, &k_proj, &q_proj,
                                          &a_proj, &b_proj, &z};
            lin_batch(pre, suffixes, outs, ys, 6, h, seq, H);
        } else {
            lin_into(tmp_name(pre, "mixer.v_proj.weight"), h, seq, H,
                     m * vd, nullptr, ActXform::None, nullptr, v_proj);
            lin_into(tmp_name(pre, "mixer.k_proj.weight"), h, seq, H,
                     m * kd, nullptr, ActXform::None, nullptr, k_proj);
            lin_into(tmp_name(pre, "mixer.q_proj.weight"), h, seq, H,
                     kd, nullptr, ActXform::None, nullptr, q_proj);
            lin_into(tmp_name(pre, "mixer.a_proj.weight"), h, seq, H,
                     hv, nullptr, ActXform::None, nullptr, a_proj);
            lin_into(tmp_name(pre, "mixer.b_proj.weight"), h, seq, H,
                     m * hv, nullptr, ActXform::None, nullptr, b_proj);
            lin_into(tmp_name(pre, "mixer.z_proj.weight"), h, seq, H,
                     vd, nullptr, ActXform::None, nullptr, z);
        }
        proj_scope.reset();
        ProfileScope conv_scope(ProfileStage::GdpConv);
        auto & st = cache.gdp[std::make_pair(layer, loop_idx)];
        if (st.conv.empty()) st.conv.assign((size_t) keep * conv_dim, 0.0f);
        if (st.state.empty()) st.state.assign((size_t) hv * dv * dk, 0.0f);
        // Depthwise conv1d kernel K over [conv_state | mixed], silu.
        // Weights are cached transposed to [K][conv_dim] so each
        // tap is a contiguous float FMA stream; the old form was a
        // scalar double loop over strided rows plus scalar expf
        // silu (measured 0.21 ms per GDP visit on x86).
        auto cw_it = conv_wt_.find(pre);
        if (cw_it == conv_wt_.end()) {
            const auto & conv_w = w(tmp_name(pre, "mixer.conv1d.weight"));
            std::vector<float> wt((size_t) cfg_.conv_kernel * conv_dim);
            for (int64_t c = 0; c < conv_dim; c++)
                for (int64_t j = 0; j < cfg_.conv_kernel; j++)
                    wt[(size_t) j * conv_dim + c] =
                        conv_w[(size_t) c * cfg_.conv_kernel + j];
            cw_it = conv_wt_.emplace(pre, std::move(wt)).first;
        }
        const std::vector<float> & conv_wt = cw_it->second;
        // Conv reads [v | k | q] segments straight from the
        // projection outputs and conv state rows; the old form
        // copied mixed + conv_in on the serial path of every
        // GDP visit. Tap order and per-element arithmetic are
        // unchanged.
        struct Seg { const float * base; int64_t rows_out; int64_t off; };
        const Seg segs[3] = {
            {v_proj.data(), m * vd, 0},
            {k_proj.data(), m * kd, m * vd},
            {q_proj.data(), kd, m * vd + m * kd}};
        std::vector<float> & conv = ws_.conv;
        conv.assign((size_t) seq * conv_dim, 0.0f);
        parallel_ranges(seq, 4, [&](int64_t s0, int64_t s1) {
            for (int64_t s = s0; s < s1; s++) {
                float * dst = &conv[(size_t) s * conv_dim];
                for (int64_t j = 0; j < cfg_.conv_kernel; j++) {
                    const float * wrow = &conv_wt[(size_t) j * conv_dim];
                    int64_t row = s + j;
                    if (row < keep) {
                        const float * src =
                            &st.conv[(size_t) row * conv_dim];
                        for (int64_t c = 0; c < conv_dim; c++)
                            dst[c] += wrow[c] * src[c];
                    } else {
                        int64_t ms = row - keep;
                        for (auto & sg : segs) {
                            const float * src =
                                sg.base + (size_t) ms * sg.rows_out;
                            const float * wseg = wrow + sg.off;
                            float * dseg = dst + sg.off;
                            for (int64_t c = 0; c < sg.rows_out; c++)
                                dseg[c] += wseg[c] * src[c];
                        }
                    }
                }
                silu_inplace(dst, conv_dim);
            }
        });
        {
            std::vector<float> & old_state = ws_.conv_in;
            old_state.assign(st.conv.data(),
                             st.conv.data() + st.conv.size());
            for (int64_t rrow = 0; rrow < keep; rrow++) {
                int64_t row = seq + rrow;
                float * dst = &st.conv[(size_t) rrow * conv_dim];
                if (row < keep) {
                    std::memcpy(dst,
                                &old_state[(size_t) row * conv_dim],
                                sizeof(float) * conv_dim);
                } else {
                    int64_t ms = row - keep;
                    for (auto & sg : segs)
                        std::memcpy(dst + sg.off,
                                    sg.base + (size_t) ms * sg.rows_out,
                                    sizeof(float) * sg.rows_out);
                }
            }
        }
        conv_scope.reset();
        ProfileScope proj2_scope(ProfileStage::GdpProj);
        sigmoid_inplace(b_proj.data(), (int64_t) b_proj.size());
        auto ea_it = exp_alog_.find(pre);
        if (ea_it == exp_alog_.end()) {
            const auto & a_log = w(tmp_name(pre, "mixer.A_log"));
            std::vector<float> ea((size_t) hv);
            for (int64_t head = 0; head < hv; head++)
                ea[(size_t) head] = (float) std::exp(
                    std::min((double) a_log[(size_t) head], 80.0));
            ea_it = exp_alog_.emplace(pre, std::move(ea)).first;
        }
        const std::vector<float> & exp_a_log = ea_it->second;
        const auto & dt_bias = w(tmp_name(pre, "mixer.dt_bias"));
        proj2_scope.reset();
        ProfileScope state_scope(ProfileStage::GdpState);
        int64_t repeat = hv / hk;
        std::vector<float> & out = ws_.out;
        out.resize((size_t) seq * vd);
        for (int64_t s = 0; s < seq; s++) {
            const float * cv = &conv[(size_t) s * conv_dim];
            const float * v_flat = cv;
            const float * k_flat = cv + m * vd;
            const float * q_flat = cv + m * vd + m * kd;
            // l2norm k per (step, key head), q per key head * dk^-0.5
            thread_local std::vector<float> kn, qn;
            kn.resize((size_t) m * hk * dk);
            qn.resize((size_t) hk * dk);
            // Pinned pointers for the head lambda below: a
            // lambda capturing the thread_local name by
            // reference re-resolves it in the executing worker
            // thread under GCC (empty there), an out-of-bounds
            // read on every GDP visit with workers > 1.
            const float * kn_p = kn.data();
            const float * qn_p = qn.data();
            for (int64_t step = 0; step < m; step++)
                for (int64_t head = 0; head < hk; head++) {
                    const float * src = k_flat + (step * hk + head) * dk;
                    float inv = (float) (1.0 / std::sqrt(
                        (double) dot_f32(src, src, dk) + 1e-6));
                    float * dst = &kn[((size_t) step * hk + head) * dk];
                    for (int64_t d = 0; d < dk; d++) dst[d] = src[d] * inv;
                }
            for (int64_t head = 0; head < hk; head++) {
                const float * src = q_flat + head * dk;
                float inv = (float) (1.0 / std::sqrt(
                    (double) dot_f32(src, src, dk) + 1e-6)
                    / std::sqrt((double) dk));
                float * dst = &qn[(size_t) head * dk];
                for (int64_t d = 0; d < dk; d++) dst[d] = src[d] * inv;
            }
            // Heads are independent: each head's state slice,
            // decay, three Householder writes and read happen in
            // the same per-head order as the serial form, on
            // disjoint state. This was the largest serial stage
            // in prefill: 56 GDP visits at loop4, each streaming
            // a 786 KB state per token on one thread while the
            // projections around it used both workers.
            parallel_ranges(hv, 24, [&](int64_t h0, int64_t h1) {
                for (int64_t head = h0; head < h1; head++) {
                    float decay = (float) std::exp(
                        -(double) exp_a_log[(size_t) head]
                        * softplus(a_proj[(size_t) s * hv + head]
                                   + dt_bias[(size_t) head]));
                    float * state = &st.state[(size_t) head * dv * dk];
                    int64_t kh = head / repeat;
                    const float * qt = qn_p + (size_t) kh * dk;
                    // dk == 64 (real config): each state row
                    // lives in registers across decay, three
                    // Householder writes and read, instead of
                    // seven passes over the 786 KB state that
                    // no longer fits L2 between tokens. Dot
                    // accumulation order matches dot_f32.
                    if (dk == 64) {
                        for (int64_t i = 0; i < dv; i++) {
                            float * row = state + i * dk;
#ifdef TUCY_NEON_DOT
                            float32x4_t rv[16];
                            float32x4_t dec = vdupq_n_f32(decay);
                            for (int j = 0; j < 16; j++)
                                rv[j] = vmulq_f32(
                                    vld1q_f32(row + j * 4), dec);
                            auto row_dot = [&](const float * kt) {
                                float32x4_t acc0 = vdupq_n_f32(0);
                                float32x4_t acc1 = vdupq_n_f32(0);
                                for (int j = 0; j < 16; j += 2) {
                                    acc0 = vfmaq_f32(acc0, rv[j],
                                        vld1q_f32(kt + j * 4));
                                    acc1 = vfmaq_f32(acc1, rv[j + 1],
                                        vld1q_f32(kt + j * 4 + 4));
                                }
                                return vaddvq_f32(
                                    vaddq_f32(acc0, acc1));
                            };
                            for (int64_t step = 0; step < m; step++) {
                                const float * kt = kn_p
                                    + ((size_t) step * hk + kh) * dk;
                                float pred = row_dot(kt);
                                float delta = b_proj[((size_t) s * m
                                    + step) * hv + head]
                                    * (v_flat[(step * hv + head) * dv
                                              + i] - pred);
                                float32x4_t dvec = vdupq_n_f32(delta);
                                for (int j = 0; j < 16; j++)
                                    rv[j] = vfmaq_f32(rv[j], dvec,
                                        vld1q_f32(kt + j * 4));
                            }
                            out[(size_t) s * vd + head * dv + i] =
                                row_dot(qt);
                            for (int j = 0; j < 16; j++)
                                vst1q_f32(row + j * 4, rv[j]);
#elif defined(__AVX2__) && defined(__FMA__)
                            __m256 rv[8];
                            __m256 dec = _mm256_set1_ps(decay);
                            for (int j = 0; j < 8; j++)
                                rv[j] = _mm256_mul_ps(
                                    _mm256_loadu_ps(row + j * 8), dec);
                            auto row_dot = [&](const float * kt) {
                                __m256 acc0 = _mm256_setzero_ps();
                                __m256 acc1 = _mm256_setzero_ps();
                                for (int j = 0; j < 8; j += 2) {
                                    acc0 = _mm256_add_ps(acc0,
                                        _mm256_mul_ps(rv[j],
                                            _mm256_loadu_ps(kt + j * 8)));
                                    acc1 = _mm256_add_ps(acc1,
                                        _mm256_mul_ps(rv[j + 1],
                                            _mm256_loadu_ps(
                                                kt + j * 8 + 8)));
                                }
                                __m128 s128 = _mm_add_ps(
                                    _mm256_castps256_ps128(acc0),
                                    _mm256_extractf128_ps(acc0, 1));
                                s128 = _mm_add_ps(s128, _mm_add_ps(
                                    _mm256_castps256_ps128(acc1),
                                    _mm256_extractf128_ps(acc1, 1)));
                                s128 = _mm_hadd_ps(s128, s128);
                                s128 = _mm_hadd_ps(s128, s128);
                                return _mm_cvtss_f32(s128);
                            };
                            for (int64_t step = 0; step < m; step++) {
                                const float * kt = kn_p
                                    + ((size_t) step * hk + kh) * dk;
                                float pred = row_dot(kt);
                                float delta = b_proj[((size_t) s * m
                                    + step) * hv + head]
                                    * (v_flat[(step * hv + head) * dv
                                              + i] - pred);
                                __m256 dvec = _mm256_set1_ps(delta);
                                for (int j = 0; j < 8; j++)
                                    rv[j] = _mm256_fmadd_ps(dvec,
                                        _mm256_loadu_ps(kt + j * 8),
                                        rv[j]);
                            }
                            out[(size_t) s * vd + head * dv + i] =
                                row_dot(qt);
                            for (int j = 0; j < 8; j++)
                                _mm256_storeu_ps(row + j * 8, rv[j]);
#else
                            for (int64_t j = 0; j < dk; j++)
                                row[j] *= decay;
                            for (int64_t step = 0; step < m; step++) {
                                const float * kt = kn_p
                                    + ((size_t) step * hk + kh) * dk;
                                float pred = dot_f32(row, kt, dk);
                                float delta = b_proj[((size_t) s * m
                                    + step) * hv + head]
                                    * (v_flat[(step * hv + head) * dv
                                              + i] - pred);
                                for (int64_t j = 0; j < dk; j++)
                                    row[j] += delta * kt[j];
                            }
                            out[(size_t) s * vd + head * dv + i] =
                                dot_f32(row, qt, dk);
#endif
                        }
                        continue;
                    }
                    for (int64_t i = 0; i < dv * dk; i++)
                        state[i] *= decay;
                    for (int64_t step = 0; step < m; step++) {
                        const float * kt = kn_p
                            + ((size_t) step * hk + kh) * dk;
                        const float * vt =
                            v_flat + (step * hv + head) * dv;
                        float beta =
                            b_proj[((size_t) s * m + step) * hv + head];
                        for (int64_t i = 0; i < dv; i++) {
                            float pred = dot_f32(state + i * dk, kt, dk);
                            float delta = beta * (vt[i] - pred);
                            for (int64_t j = 0; j < dk; j++)
                                state[i * dk + j] += delta * kt[j];
                        }
                    }
                    for (int64_t i = 0; i < dv; i++)
                        out[(size_t) s * vd + head * dv + i] =
                            dot_f32(state + i * dk, qt, dk);
                }
            });
        }
        state_scope.reset();
        ProfileScope out_scope(ProfileStage::GdpOut);
        parallel_ranges((int64_t) z.size(), 32768,
                        [&](int64_t i0, int64_t i1) {
            silu_inplace(z.data() + i0, i1 - i0);
        });
        // grouped RMS norm no affine (hk groups), then norm
        // weight; gated product lands in normed buffer directly.
        const auto & norm_w2 = w(tmp_name(pre, "mixer.norm.weight"));
        std::vector<float> & normed = ws_.normed;
        normed.resize((size_t) seq * vd);
        parallel_ranges((int64_t) normed.size(), 32768,
                        [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; i++)
                normed[(size_t) i] = out[(size_t) i] * z[(size_t) i];
        });
        int64_t gsz = vd / hk;
        parallel_ranges(seq, 4, [&](int64_t s0, int64_t s1) {
            for (int64_t s = s0; s < s1; s++) {
                for (int64_t g = 0; g < hk; g++)
                    rms_norm(&normed[(size_t) s * vd + g * gsz], nullptr,
                             &normed[(size_t) s * vd + g * gsz], gsz,
                             cfg_.rms_eps);
                for (int64_t i = 0; i < vd; i++)
                    normed[(size_t) s * vd + i] *= norm_w2[(size_t) i];
            }
        });
        lin_into(tmp_name(pre, "mixer.out_proj.weight"), normed, seq,
                 vd, H, nullptr, ActXform::None, nullptr, y);
    } else {
        fail("unknown layer type " + type);
    }
    {
        uint64_t dt = now_ns() - t_branch;
        if (type == "mlp") stats_.mlp_ns += dt;
        else if (type == "full_attention") stats_.attn_ns += dt;
        else stats_.gdp_ns += dt;
    }

    ProfileScope residual_scope(ProfileStage::Residual);
    parallel_ranges(seq, 4, [&](int64_t s0, int64_t s1) {
        for (int64_t s = s0; s < s1; s++)
            for (int64_t i = 0; i < H; i++) {
                float v = y[(size_t) s * H + i];
                if (branch_gate) v *= (*branch_gate)[(size_t) i];
                y[(size_t) s * H + i] = v + x[(size_t) s * H + i];
            }
    });
    stats_.layer_ns += now_ns() - t_layer;
}

void Graph::forward_into(const std::vector<int64_t> & tokens,
                         Cache & cache, int logits,
                         std::vector<float> & out) const {
    forward_impl(tokens, cache, logits, out, nullptr, nullptr,
                 nullptr);
}

int64_t Graph::forward_greedy(const std::vector<int64_t> & tokens,
                              Cache & cache,
                              const GreedyOptions & opt,
                              float * best_value) const {
    std::vector<float> unused;
    int64_t token = -1;
    forward_impl(tokens, cache, 3, unused, &opt, &token, best_value);
    return token;
}

void Graph::forward_impl(const std::vector<int64_t> & tokens,
                         Cache & cache, int logits,
                         std::vector<float> & out,
                         const GreedyOptions * greedy,
                         int64_t * greedy_token,
                         float * greedy_value) const {
    ProfileActivation activation(profile_);
    ProfileScope other_scope(ProfileStage::Other);
    const int64_t H = cfg_.hidden;
    int64_t seq = (int64_t) tokens.size();
    if (seq <= 0) fail("empty tokens");
    int64_t loops = cache.loops;
    if (loops < 1 || loops > cfg_.max_loops)
        fail("cache loops out of range; use make_cache");
    stats_.forward_calls++;
    stats_.forward_tokens += (uint64_t) seq;
    uint64_t t_embed = now_ns();
    WorkSelection selection(seq == 1 ? WorkPhase::Decode
                                     : WorkPhase::Prefill,
                            WorkScheme::Generic);
    std::vector<float> * hcur = &ws_.fwd_a;
    std::vector<float> * hnext = &ws_.fwd_b;
    hcur->resize((size_t) seq * H);
    std::vector<float> & h = *hcur;
    ProfileScope embed_scope(ProfileStage::Embedding);
    if (fast_) {
        // Row lookup only: never dequantize the whole embedding.
        auto it = by_name_.find(tmp_name("model.embed_tokens.weight"));
        if (it == by_name_.end()) fail("missing tensor model.embed_tokens.weight");
        for (int64_t s = 0; s < seq; s++) {
            if (tokens[(size_t) s] < 0 || tokens[(size_t) s] >= cfg_.vocab)
                fail("token out of vocab");
            dequantize_row_into(*it->second, tokens[(size_t) s],
                                ws_.embed_row);
            if ((int64_t) ws_.embed_row.size() != H)
                fail("embedding row width");
            std::memcpy(&h[(size_t) s * H], ws_.embed_row.data(),
                        sizeof(float) * H);
        }
    } else {
        const auto & embed = w(tmp_name("model.embed_tokens.weight"));
        for (int64_t s = 0; s < seq; s++) {
            if (tokens[(size_t) s] < 0 || tokens[(size_t) s] >= cfg_.vocab)
                fail("token out of vocab");
            std::memcpy(&h[(size_t) s * H],
                        &embed[(size_t) tokens[(size_t) s] * H],
                        sizeof(float) * H);
        }
    }
    stats_.embed_ns += now_ns() - t_embed;
    if (g_active_profile) {
        auto it = by_name_.find(tmp_name("model.embed_tokens.weight"));
        if (it != by_name_.end() && !it->second->shape.empty()
                && it->second->shape[0] > 0)
            profile_add_bytes(ProfileStage::Embedding,
                (uint64_t) seq * it->second->resident_bytes
                    / (uint64_t) it->second->shape[0]);
    }
    embed_scope.reset();
    for (int64_t i = 0; i < cfg_.n_input; i++) {
        run_layer(i, *hcur, seq, loops, 0, nullptr, cache, *hnext);
        std::swap(hcur, hnext);
    }
    std::vector<float> & input_h = ws_.input_h;
    std::vector<float> & state = ws_.state;
    input_h = *hcur;
    state = *hcur;
    double budget = (double) std::min(loops, cfg_.max_loops) / cfg_.max_loops;
    std::vector<const std::vector<float> *> & conds = ws_.conds;
    conds.clear();
    for (int64_t t = 0; t < loops; t++)
        conds.push_back(&conditioner((double) (t + 1) / loops, budget));

    const auto & seam_norm_w =
        w(tmp_name("model.loop_seam.entry_norm.weight"));
    static const std::string su_proj_bn =
        "model.state_update.proj.bias";
    const auto & su_alpha =
        w(tmp_name("model.state_update.base_alpha_raw"));

    for (int64_t loop = 0; loop < loops; loop++) {
        ProfileScope seam_scope(ProfileStage::Seam);
        std::vector<float> & loop_input = ws_.loop_input;
        loop_input.resize(state.size());
        parallel_ranges((int64_t) state.size(), 32768,
                        [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; i++)
                loop_input[(size_t) i] =
                    state[(size_t) i] + input_h[(size_t) i];
        });
        // Seam vectors depend only on (loops, loop): cache them
        // instead of four small linears per token.
        auto seam_key = std::make_tuple(loops, loop, fast_);
        auto seam_it = seam_cache_.find(seam_key);
        if (seam_it == seam_cache_.end()) {
            auto seam_head = [&](const char * name) {
                stats_.seam_head_executions++;
                std::string bn =
                    std::string("model.loop_seam.") + name + ".bias";
                return lin(std::string("model.loop_seam.") + name
                               + ".weight",
                           *conds[(size_t) loop], 1, cfg_.cond_hidden, H,
                           &bn);
            };
            std::array<std::vector<float>, 4> v;
            v[0] = seam_head("entry_gamma");
            v[1] = seam_head("entry_beta");
            v[2] = seam_head("input_mix");
            v[3] = seam_head("exit_gate");
            seam_it = seam_cache_.emplace(seam_key, std::move(v)).first;
        }
        const auto & entry_gamma = seam_it->second[0];
        const auto & entry_beta = seam_it->second[1];
        const auto & input_mix = seam_it->second[2];
        const auto & exit_gate = seam_it->second[3];
        // state_update proj depends only on loop_input: compute
        // it before the recurrent layers so loop_input can move
        // into x at loop 0 instead of being copied (same values).
        std::vector<float> & proj = ws_.proj;
        lin_into(tmp_name("model.state_update.proj.weight"),
                 loop_input, seq, H, H, &su_proj_bn, ActXform::None,
                 nullptr, proj);
        parallel_ranges((int64_t) proj.size(), 32768,
                        [&](int64_t i0, int64_t i1) {
            sigmoid_inplace(proj.data() + i0, i1 - i0);
        });
        std::vector<float> * xcur = &ws_.x_a;
        std::vector<float> * xnext = &ws_.x_b;
        std::vector<float> & x = *xcur;
        if (loop == 0) {
            x = loop_input;
        } else {
            x.resize(state.size());
            parallel_ranges(seq, 4, [&](int64_t s0, int64_t s1) {
                thread_local std::vector<float> normed;
                normed.resize((size_t) H);
                for (int64_t s = s0; s < s1; s++) {
                    rms_norm(&loop_input[(size_t) s * H],
                             seam_norm_w.data(), normed.data(), H,
                             cfg_.rms_eps);
                    for (int64_t i = 0; i < H; i++)
                        x[(size_t) s * H + i] =
                            (1.0f + entry_gamma[(size_t) i])
                                * normed[(size_t) i]
                            + entry_beta[(size_t) i]
                            + input_mix[(size_t) i]
                                * input_h[(size_t) s * H + i];
                }
            });
        }
        seam_scope.reset();
        for (int64_t i = cfg_.n_input; i < cfg_.n_input + cfg_.n_recurrent; i++) {
            run_layer(i, *xcur, seq, loops, loop, conds[(size_t) loop],
                      cache, *xnext);
            std::swap(xcur, xnext);
        }
        // state update (proj computed above, before the layers)
        ProfileScope seam2_scope(ProfileStage::Seam);
        if (softplus_alpha_.empty()) {
            softplus_alpha_.resize((size_t) H);
            for (int64_t i = 0; i < H; i++)
                softplus_alpha_[(size_t) i] = softplus(su_alpha[(size_t) i]);
        }
        // Proposal and state update fused per element (same
        // arithmetic, one pass instead of two plus a seq*H
        // temporary) and parallel over tokens in prefill.
        float base = loop == 0 ? 1.0f : 0.0f;
        parallel_ranges(seq, 4, [&](int64_t s0, int64_t s1) {
            for (int64_t s = s0; s < s1; s++)
                for (int64_t i = 0; i < H; i++) {
                    size_t idx = (size_t) s * H + i;
                    float beta = proj[idx] * softplus_alpha_[(size_t) i];
                    float proposal =
                        state[idx] + beta * ((*xcur)[idx] - state[idx]);
                    float gate = base + exit_gate[(size_t) i];
                    state[idx] =
                        state[idx] + gate * (proposal - state[idx]);
                }
        });
    }
    *hcur = state;
    for (int64_t i = cfg_.n_input + cfg_.n_recurrent; i < cfg_.n_layers(); i++) {
        run_layer(i, *hcur, seq, loops, loops - 1, conds.back(), cache,
                  *hnext);
        std::swap(hcur, hnext);
    }
    cache.positions += seq;
    if (logits == 2) { out.clear(); return; }
    // lm_head (213,909,504 B on the real file) is prefetched
    // only here, at the end of the body: warming it during the
    // layers would steal bandwidth and cache from them. Only
    // the first lines; the row kernel streams the rest.
    {
        auto lit = by_name_.find(tmp_name("lm_head.weight"));
        if (lit != by_name_.end() && !lit->second->resident.empty()) {
            const uint8_t * base = lit->second->resident.data();
            size_t warm = std::min<size_t>(lit->second->resident.size(),
                                           32u << 10);
            for (size_t at = 0; at < warm; at += 64)
                __builtin_prefetch(base + at, 0, 0);
        }
    }
    ProfileScope lm_scope(ProfileStage::LmHead);
    const auto & norm_f = w(tmp_name("model.norm_f.weight"));
    std::vector<float> & hidden = ws_.hidden;
    if (logits == 3) {
        stats_.lm_head_rows += 1;
        hidden.resize((size_t) H);
        rms_norm(&(*hcur)[(size_t) (seq - 1) * H], norm_f.data(),
                 hidden.data(), H, cfg_.rms_eps);
        auto lit = by_name_.find(tmp_name("lm_head.weight"));
        if (lit == by_name_.end()) fail("missing tensor lm_head.weight");
        ArgmaxOptions ao;
        ao.rep_counts = greedy->rep_counts;
        ao.rep_penalty = greedy->rep_penalty;
        ao.ban_below = greedy->ban_below;
        ao.allow_a = greedy->allow_a;
        ao.allow_b = greedy->allow_b;
        if (fast_ && (lit->second->kind == Kind::N9 ||
                      lit->second->kind == Kind::I4 ||
                      lit->second->kind == Kind::I8)) {
            stats_.lm_head_passes++;
            *greedy_token = quant_linear_argmax(
                *lit->second, hidden, H, cfg_.vocab, nullptr, ao,
                greedy_value);
        } else {
            // Reference path: materialize then apply the same
            // adjustment/tie rule.
            lin_into(tmp_name("lm_head.weight"), hidden, 1, H,
                     cfg_.vocab, nullptr, ActXform::None, nullptr,
                     out);
            int64_t best = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (int64_t id = 0; id < cfg_.vocab; id++) {
                float v = out[(size_t) id];
                if (std::isnan(v))
                    v = -std::numeric_limits<float>::infinity();
                if (id < ao.ban_below && id != ao.allow_a &&
                    id != ao.allow_b)
                    v = -1e30f;
                if (ao.rep_counts && ao.rep_penalty != 1.0 &&
                    ao.rep_counts[id] > 0)
                    v = v > 0 ? v / (float) ao.rep_penalty
                              : v * (float) ao.rep_penalty;
                if (best < 0 || v > best_val) {
                    best = id;
                    best_val = v;
                }
            }
            *greedy_token = best;
            if (greedy_value) *greedy_value = best_val;
        }
        return;
    }
    if (logits == 1) {
        stats_.lm_head_rows += 1;
        hidden.resize((size_t) H);
        rms_norm(&(*hcur)[(size_t) (seq - 1) * H], norm_f.data(),
                 hidden.data(), H, cfg_.rms_eps);
        lin_into(tmp_name("lm_head.weight"), hidden, 1, H,
                 cfg_.vocab, nullptr, ActXform::None, nullptr, out);
        return;
    }
    stats_.lm_head_rows += (uint64_t) seq;
    hidden.resize(hcur->size());
    for (int64_t s = 0; s < seq; s++)
        rms_norm(&(*hcur)[(size_t) s * H], norm_f.data(),
                 &hidden[(size_t) s * H], H, cfg_.rms_eps);
    lin_into(tmp_name("lm_head.weight"), hidden, seq, H, cfg_.vocab,
             nullptr, ActXform::None, nullptr, out);
}

std::vector<float> Graph::forward(const std::vector<int64_t> & tokens,
                                  Cache & cache, int logits) const {
    std::vector<float> out;
    forward_into(tokens, cache, logits, out);
    return out;
}


uint64_t cache_snapshot_bytes(const Cache & cache) {
    // Stored bytes plus map/vector overhead allowance: a deep
    // copy allocates size, not the live cache's reserved
    // capacity, but the cap must not undercount containers.
    uint64_t bytes = 256;
    for (auto & [key, kv] : cache.attn) {
        (void) key;
        bytes += kv.stored_bytes() + 192;
    }
    for (auto & [key, st] : cache.gdp) {
        (void) key;
        bytes += 4 * (st.conv.size() + st.state.size()) + 128;
    }
    return bytes;
}

namespace {
// Structural validation, fail-closed: every KV entry must hold
// exactly `positions` positions with consistent cold/hot sizes,
// every GDP entry non-empty conv+state. An empty or truncated
// cache is never a valid snapshot.
bool cache_structure_valid(const Cache & cache) {
    if (cache.loops < 1 || cache.positions < 1) return false;
    // Tucy always has both attention KV and GDP state.
    if (cache.attn.empty() || cache.gdp.empty()) return false;
    for (auto & [key, kv] : cache.attn) {
        (void) key;
        if (kv.kv_heads <= 0 || kv.head_dim <= 0 || kv.hot <= 0)
            return false;
        int64_t hd = kv.kv_heads * kv.head_dim;
        if (kv.hot_k.size() != kv.hot_v.size()
                || (int64_t) kv.hot_k.size() != kv.hot * hd
                || kv.cold_count < 0 || kv.hot_count < 0
                || (int64_t) kv.cold_blocks.size()
                       < (kv.cold_count + HkvCache::kBlock - 1)
                             / HkvCache::kBlock)
            return false;
        for (auto & b : kv.cold_blocks)
            if (!b.storage || !b.k || !b.v || !b.k_scale
                    || !b.v_scale)
                return false;
        if (kv.length() != cache.positions
                || kv.hot_len() > kv.hot)
            return false;
    }
    for (auto & [key, st] : cache.gdp) {
        (void) key;
        if (st.conv.empty() || st.state.empty()) return false;
    }
    return true;
}
uint64_t prompt_key_bytes(const PromptCacheKey & key) {
    return 256 + key.model_hash.size() + key.template_hash.size()
        + key.system_hash.size() + key.runtime_version.size()
        + key.token_ids.size() * sizeof(int64_t);
}
}  // namespace

bool PromptCache::put(const PromptCacheKey & key,
                      const Cache & cache) {
    if (!key.complete() || cache.loops != key.loops
            || cache.positions != (int64_t) key.token_ids.size()
            || !cache_structure_valid(cache))
        return false;
    uint64_t bytes = cache_snapshot_bytes(cache)
                   + prompt_key_bytes(key);
    if (bytes > cap_) return false;
    for (size_t i = 0; i < entries_.size(); i++)
        if (entries_[i].key == key) {
            bytes_ -= entries_[i].bytes;
            entries_.erase(entries_.begin() + (ptrdiff_t) i);
            break;
        }
    while (bytes_ + bytes > cap_ && !entries_.empty()) {
        bytes_ -= entries_.back().bytes;
        entries_.pop_back();
    }
    FullCacheSnapshot snap;
    snap.key = key;
    snap.cache = cache;  // deep copy, no aliasing
    snap.bytes = bytes;
    entries_.insert(entries_.begin(), std::move(snap));
    bytes_ += bytes;
    return true;
}

bool PromptCache::get(const PromptCacheKey & key, Cache & out) {
    if (!key.complete()) return false;
    for (size_t i = 0; i < entries_.size(); i++) {
        if (!(entries_[i].key == key)) continue;
        out = entries_[i].cache;  // deep copy
        if (i > 0) {
            FullCacheSnapshot hit = std::move(entries_[i]);
            entries_.erase(entries_.begin() + (ptrdiff_t) i);
            entries_.insert(entries_.begin(), std::move(hit));
        }
        return true;
    }
    return false;
}

FullCacheSnapshot Graph::full_snapshot(const PromptCacheKey & key,
                                    const Cache & cache) const {
    if (!key.complete()) fail("snapshot key incomplete");
    if (cache.loops != key.loops
            || cache.positions != (int64_t) key.token_ids.size()
            || !cache_structure_valid(cache))
        fail("snapshot cache/key mismatch");
    // Every expected (layer, loop) entry must exist with the
    // config's exact dimensions.
    for (int64_t layer = 0; layer < cfg_.n_layers(); layer++) {
        int64_t loop_begin = 0, loop_end = 1;
        if (layer >= cfg_.n_input
                && layer < cfg_.n_input + cfg_.n_recurrent) {
            loop_begin = 0; loop_end = cache.loops;
        } else if (layer >= cfg_.n_input + cfg_.n_recurrent) {
            loop_begin = cache.loops - 1; loop_end = cache.loops;
        }
        const std::string & type = cfg_.layer_types[(size_t) layer];
        for (int64_t loop = loop_begin; loop < loop_end; loop++) {
            if (type == "full_attention") {
                auto it = cache.attn.find({layer, loop});
                if (it == cache.attn.end()
                        || it->second.kv_heads != cfg_.kv_heads
                        || it->second.head_dim != cfg_.head_dim
                        || it->second.hot != cfg_.hkv_hot)
                    fail("snapshot attention entry mismatch");
            } else if (type == "linear_attention") {
                auto it = cache.gdp.find({layer, loop});
                if (it == cache.gdp.end()
                        || (int64_t) it->second.conv.size()
                               != (cfg_.conv_kernel - 1)
                                      * cfg_.gdp_conv_dim()
                        || (int64_t) it->second.state.size()
                               != cfg_.gdp_value_heads
                                      * cfg_.gdp_value_dim
                                      * cfg_.gdp_key_dim)
                    fail("snapshot gdp entry mismatch");
            }
        }
    }
    FullCacheSnapshot snap;
    snap.key = key;
    snap.cache = cache;
    snap.bytes = cache_snapshot_bytes(cache);
    return snap;
}

void Graph::restore_full_snapshot(const FullCacheSnapshot & snapshot,
                             Cache & cache) const {
    if (!snapshot.key.complete()) fail("restore key incomplete");
    if (snapshot.cache.loops != snapshot.key.loops
            || snapshot.cache.positions
                   != (int64_t) snapshot.key.token_ids.size()
            || !cache_structure_valid(snapshot.cache))
        fail("restore snapshot mismatch");
    cache = snapshot.cache;  // deep copy
}

int64_t Graph::speculative_ngram_step(
        Cache & cache, const std::vector<float> & last_logits,
        const std::vector<int64_t> & draft, int64_t & next_token,
        std::vector<float> & next_logits) const {
    if ((int64_t) last_logits.size() != cfg_.vocab)
        fail("speculative last_logits size");
    auto argmax = [](const float * v, int64_t n) {
        int64_t best = 0;
        for (int64_t i = 1; i < n; i++)
            if (v[i] > v[best]) best = i;
        return best;
    };
    if (draft.empty()) {
        next_token = argmax(last_logits.data(), cfg_.vocab);
        next_logits = last_logits;
        return 0;
    }
    if ((int64_t) draft.size() > 8)
        fail("speculative draft too long (max 8)");
    for (int64_t tok : draft)
        if (tok < 0 || tok >= cfg_.vocab)
            fail("speculative draft token out of vocab");
    // Complete snapshot for rollback: KV, GDP state, conv halo,
    // positions. The key is synthetic-internal; identity fields
    // are filled so restore validation stays fail-closed.
    PromptCacheKey key;
    key.model_hash = "speculative-internal";
    key.loops = cache.loops;
    key.template_hash = "speculative-internal";
    key.system_hash = "speculative-internal";
    key.token_ids.assign((size_t) std::max<int64_t>(cache.positions, 1),
                         0);
    key.runtime_version = "speculative-internal";
    FullCacheSnapshot snap;
    snap.key = key;
    snap.cache = cache;
    snap.bytes = cache_snapshot_bytes(cache);
    std::vector<float> verify_logits;
    try {
        forward_into(draft, cache, 0, verify_logits);
    } catch (...) {
        cache = snap.cache;  // never leave a half-mutated cache
        throw;
    }
    int64_t accepted = 0;
    int64_t predicted = argmax(last_logits.data(), cfg_.vocab);
    while (accepted < (int64_t) draft.size()
            && draft[(size_t) accepted] == predicted) {
        accepted++;
        predicted = argmax(
            &verify_logits[(size_t) (accepted - 1) * cfg_.vocab],
            cfg_.vocab);
    }
    next_token = predicted;
    if (accepted == (int64_t) draft.size()) {
        next_logits.assign(
            verify_logits.end() - cfg_.vocab, verify_logits.end());
        return accepted;
    }
    // Partial rejection: restore the complete snapshot and
    // re-feed only the accepted prefix. The resulting cache is
    // exactly the non-speculative state.
    cache = snap.cache;
    if (accepted > 0) {
        std::vector<int64_t> prefix(
            draft.begin(), draft.begin() + (ptrdiff_t) accepted);
        try {
            forward_into(prefix, cache, 1, next_logits);
        } catch (...) {
            cache = snap.cache;
            throw;
        }
    } else {
        next_logits = last_logits;
    }
    return accepted;
}

}  // namespace tucy
