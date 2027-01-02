// Tucy A Chat 4B reference graph, stage 2 (2026-12-29).
//
// Architecture math follows the reference implementation
// (impl/tucy_chat/model.py) exactly: 52 physical layers (14 input,
// 24 recurrent shared, 14 output), GDP linear attention with three
// Householder writes, full attention with per_loop KV, relu2 MLP,
// loop conditioning FiLM + adapter, seam entry/exit, state update.
//
// Stage 3 adds the fast quantized path: mixer (and every other
// linear) matrices in N9/I4/I8 resident blocks run directly on the
// codes with int16 activations and the same block math as the
// ggml SDT kernels, with no full dequantize. Weights are unchanged;
// activation rounding is per-32 absmax/32767, 256x finer than the
// Q8_0 form, and the fixture test measures the resulting max_err
// against the reference graph. The
// reference path (full fp32 dequantize) stays available via
// set_fast_kernels(false) for comparison. Nothing here claims
// phone speed.
//
// Attention KV is HKV16: newest 16 positions hot bf16, older
// positions archived int8 with one fp16 scale per (K/V, KV head,
// position) head vector, scale = max_abs/127 clamped, codes in
// [-127,127], archived from the bf16 hot values after each chunk.
// Semantics match hkv16_cache.py.
//
// Loop conditioning heads (gamma/beta/gate/adapter_gate) depend only
// on (loop index, loop budget), never on the token, so they can be
// precomputed once at load and stored fp16. On the real file that
// removes 155,643,312 B/token of head reads in loop2 and adds
// 1,174,528 B/token of fp16 vector reads: net saving
// 154,468,784 B/token. Exact up to the fp16 rounding of the stored
// vectors, which the fixture test measures.
#pragma once

#include "tucy_loader.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <unordered_map>
#include <tuple>
#include <string>
#include <utility>
#include <vector>

namespace tucy {

struct Config {
    int64_t vocab = 131072;
    int64_t hidden = 3072;
    int64_t intermediate = 12288;
    int64_t n_input = 14;
    int64_t n_recurrent = 24;
    int64_t n_output = 14;
    int64_t attn_heads = 24;
    int64_t kv_heads = 8;
    int64_t head_dim = 128;
    int64_t gdp_value_heads = 96;
    int64_t gdp_value_dim = 32;
    int64_t gdp_key_heads = 8;
    int64_t gdp_key_dim = 64;
    int64_t gdp_householder = 3;
    int64_t conv_kernel = 4;
    int64_t cond_hidden = 256;
    int64_t adapter_rank = 256;
    int64_t max_loops = 4;
    double rms_eps = 1e-5;
    int64_t hkv_hot = 16;
    // Per physical layer: "linear_attention", "full_attention", "mlp".
    std::vector<std::string> layer_types;

    int64_t n_layers() const { return n_input + n_recurrent + n_output; }
    int64_t gdp_vd() const { return gdp_value_heads * gdp_value_dim; }
    int64_t gdp_kd() const { return gdp_key_heads * gdp_key_dim; }
    int64_t gdp_conv_dim() const {
        return gdp_householder * gdp_vd() + gdp_householder * gdp_kd() + gdp_kd();
    }
    static Config real();
};

// One full-attention HKV16 cache (per physical layer, per loop).
//
// Blocked exact layout (values identical to the previous
// position-major form; only placement changes):
//   cold archive: segmented blocks of 16 positions, each block
//     [kv_heads][16][head_dim] int8 codes + [kv_heads][16] fp16
//     scales, separately for K and V. Blocks are allocated once
//     and never copied on growth, so append has no realloc copy
//     of the whole cache at long context.
//   hot window: one ring block [kv_heads][hot][head_dim] bf16,
//     slot = absolute position % hot. Archiving the oldest
//     position needs no erase/shift of the window.
// A KV head's 16 positions are contiguous, so decode attention
// reads each KV head once and reuses it across its query heads.
struct HkvCache {
    static constexpr int64_t kBlock = 16;
    int64_t hot = 16;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
    struct ColdBlock {
        // Uninitialized storage: reserve() for a long context
        // must not touch (zero) hundreds of MB per cache; every
        // slot is written by archiving before it can be read.
        std::unique_ptr<uint8_t[]> storage;  // one allocation
        int8_t * k = nullptr;   // [kv_heads][16][head_dim]
        int8_t * v = nullptr;
        uint16_t * k_scale = nullptr;  // [kv_heads][16]
        uint16_t * v_scale = nullptr;
        ColdBlock() = default;
        ColdBlock(const ColdBlock & o) { *this = o; }
        ColdBlock & operator=(const ColdBlock & o) {
            if (this == &o) return *this;
            if (!o.storage) {
                storage.reset(); k = v = nullptr;
                k_scale = v_scale = nullptr;
                return *this;
            }
            size_t codes = (size_t) (o.v - o.k);
            size_t scales = (size_t) (o.v_scale - o.k_scale);
            size_t bytes = codes * 2 + scales * 4;
            storage.reset(new uint8_t[bytes]);
            std::memcpy(storage.get(), o.storage.get(), bytes);
            k = (int8_t *) storage.get();
            v = k + codes;
            k_scale = (uint16_t *) (v + codes);
            v_scale = k_scale + scales;
            return *this;
        }
        ColdBlock(ColdBlock &&) = default;
        ColdBlock & operator=(ColdBlock &&) = default;
    };
    std::vector<ColdBlock> cold_blocks;
    std::vector<uint16_t> hot_k, hot_v;  // [kv_heads][hot][head_dim]
    int64_t cold_count = 0;
    int64_t hot_count = 0;

    int64_t cold_len() const { return cold_count; }
    int64_t hot_len() const { return hot_count; }
    int64_t length() const { return cold_count + hot_count; }
    uint64_t stored_bytes() const {
        uint64_t hd = (uint64_t) kv_heads * (uint64_t) head_dim;
        return (uint64_t) cold_count * hd * 2
             + (uint64_t) cold_count * (uint64_t) kv_heads * 4
             + (uint64_t) hot_count * hd * 4;
    }
    // Append positions [n][kv_heads][head_dim] fp32, archiving
    // overflow beyond the hot window from the bf16 hot values.
    // Call after attention for those positions has been computed.
    void append(const float * k, const float * v, int64_t n);
    // Pre-allocate cold blocks for `positions` total positions so
    // decode appends do not allocate after warmup.
    void reserve(int64_t positions);
    // Dequantized K or V at absolute position pos, head h:
    // writes head_dim fp32 values to out.
    void read_k(int64_t pos, int64_t h, float * out) const;
    void read_v(int64_t pos, int64_t h, float * out) const;
    // Prefetch the K/V storage of (pos, h) (next attention block).
    void prefetch(int64_t pos, int64_t h) const;
};

// Float storage view: either a slice of the Cache GDP arena or an
// owned buffer (lazy path before reserve_cache).
struct FloatView {
    std::vector<float> owned;
    float * view = nullptr;
    size_t view_size = 0;
    FloatView() = default;
    // Deep copy into owned storage (prompt-cache snapshots);
    // Cache copy rebases arena views instead of using this.
    FloatView(const FloatView & o) { *this = o; }
    FloatView & operator=(const FloatView & o) {
        if (this != &o) {
            view = nullptr; view_size = 0;
            owned.assign(o.data(), o.data() + o.size());
        }
        return *this;
    }
    FloatView(FloatView && o) noexcept
        : owned(std::move(o.owned)), view(o.view),
          view_size(o.view_size) { o.view = nullptr; o.view_size = 0; }
    FloatView & operator=(FloatView && o) noexcept {
        if (this != &o) {
            owned = std::move(o.owned);
            view = o.view; view_size = o.view_size;
            o.view = nullptr; o.view_size = 0;
        }
        return *this;
    }
    void set_view(float * p, size_t n) {
        owned.clear(); owned.shrink_to_fit();
        view = p; view_size = n;
    }
    float * data() { return view ? view : owned.data(); }
    const float * data() const { return view ? view : owned.data(); }
    size_t size() const { return view ? view_size : owned.size(); }
    bool empty() const { return size() == 0; }
    float & operator[](size_t i) { return data()[i]; }
    const float & operator[](size_t i) const { return data()[i]; }
    void assign(size_t n, float v) {
        if (view && view_size == n) {
            for (size_t i = 0; i < n; i++) view[i] = v;
            return;
        }
        view = nullptr; view_size = 0;
        owned.assign(n, v);
    }
};

struct GdpState {
    FloatView conv;   // [conv_kernel-1][conv_dim]
    FloatView state;  // [value_heads][value_dim][key_dim]
};

// Per-sequence cache. Identity is (loops) fixed at creation, KV is
// per_loop: recurrent attention/GDP state is separate per loop.
// GDP conv+state for every entry live in one arena allocation
// (gdp_arena), separate from the weight arena, KV blocks and the
// graph workspace, so the hot state is not interleaved with
// weight reads. Moving a Cache moves the arena buffer without
// moving its bytes, so the FloatViews stay valid.
struct Cache {
    int64_t loops = 0;
    std::map<std::pair<int64_t, int64_t>, HkvCache> attn;  // (layer, loop)
    std::map<std::pair<int64_t, int64_t>, GdpState> gdp;   // (layer, loop)
    std::vector<float> gdp_arena;
    int64_t positions = 0;
    Cache() = default;
    Cache(const Cache & o)
        : loops(o.loops), attn(o.attn), gdp_arena(o.gdp_arena),
          positions(o.positions) {
        for (auto & [key, st] : o.gdp) {
            auto & dst = gdp[key];
            auto rebase = [&](FloatView & d, const FloatView & src) {
                if (src.view && !o.gdp_arena.empty() &&
                    src.view >= o.gdp_arena.data() &&
                    src.view + src.view_size <=
                        o.gdp_arena.data() + o.gdp_arena.size())
                    d.set_view(gdp_arena.data()
                                   + (src.view - o.gdp_arena.data()),
                               src.view_size);
                else
                    d = src;
            };
            rebase(dst.conv, st.conv);
            rebase(dst.state, st.state);
        }
    }
    Cache & operator=(const Cache & o) {
        if (this != &o) *this = Cache(o);
        return *this;
    }
    Cache(Cache &&) = default;
    Cache & operator=(Cache &&) = default;
};

// Full prompt-cache identity. Every field is load-bearing: one
// changed token, loop count, template, system prompt, model or
// runtime version must miss. An incomplete key never hits.
struct PromptCacheKey {
    std::string model_hash;
    int64_t loops = 0;
    std::string template_hash;
    std::string system_hash;
    std::vector<int64_t> token_ids;
    std::string runtime_version;
    bool complete() const {
        return !model_hash.empty() && loops > 0
            && !template_hash.empty() && !system_hash.empty()
            && !token_ids.empty() && !runtime_version.empty();
    }
    bool operator==(const PromptCacheKey & o) const {
        return model_hash == o.model_hash && loops == o.loops
            && template_hash == o.template_hash
            && system_hash == o.system_hash
            && token_ids == o.token_ids
            && runtime_version == o.runtime_version;
    }
};
// Complete state snapshot: every per-loop KV cache, every GDP
// state and conv halo, loops and positions (deep copy; the
// snapshot never aliases the live cache).
struct FullCacheSnapshot {
    PromptCacheKey key;
    Cache cache;
    uint64_t bytes = 0;
};
uint64_t cache_snapshot_bytes(const Cache & cache);
// Bounded in-RAM prompt cache (never disk: prompt state is
// private). LRU eviction by snapshot bytes; get() returns a
// deep copy so continuing one chat cannot corrupt another.
class PromptCache {
  public:
    explicit PromptCache(uint64_t byte_cap) : cap_(byte_cap) {}
    bool put(const PromptCacheKey & key, const Cache & cache);
    bool get(const PromptCacheKey & key, Cache & out);
    uint64_t bytes() const { return bytes_; }
    size_t size() const { return entries_.size(); }
    void clear() { entries_.clear(); bytes_ = 0; }

  private:
    uint64_t cap_;
    uint64_t bytes_ = 0;
    std::vector<FullCacheSnapshot> entries_;  // front = most recent
};

// Quantized linear y[seq][out] = x[seq][in] @ W[out][in]^T + bias
// directly on N9/I4/I8 resident blocks, no full dequantize.
// in % 128 == 0 uses int16 activations (per-32 absmax/32767) and
// integer dots (NEON widening multiply-accumulate where
// available), mirroring the ggml SDT vec_dot block math. Other widths decode codes on the fly in fp32
// (exact weights, fixture shapes). Throws on shape mismatch.
// Rollback snapshot for exact speculative verify: GDP conv+state
// copied (recurrent, cannot truncate), HKV cold/hot sizes plus
// hot window contents (archive shifts hot into cold, so sizes
// alone cannot restore). Cold archive bytes are only appended,
// so truncation restores them exactly.
struct CacheSnapshot {
    int64_t loops = 0;
    int64_t positions = 0;
    std::map<std::pair<int64_t, int64_t>, GdpState> gdp;
    struct HkvSnap {
        int64_t hot = 16, kv_heads = 0, head_dim = 0;
        int64_t cold_count = 0, hot_count = 0;
        std::vector<uint16_t> hot_k, hot_v;
    };
    std::map<std::pair<int64_t, int64_t>, HkvSnap> attn;
};

// Activation transform fused into quant_linear's quantizer, so
// the elementwise pass over the activation (relu2 on MLP mid,
// adapter gate on the low-rank vector) and its memory traffic
// disappear. The transformed float values are identical to
// materializing the pass first, so q/sumx/checksums are unchanged.
enum class ActXform { None, Relu2, ColMul };

// Worker threads for quant_linear row partitions (default 1;
// the phone test sets 2 and pins the process to the big cores).
void set_quant_threads(int threads);
int quant_threads();

// quant_linear execution profile (all callers, cumulative).
// bytes counts resident weight bytes streamed (groups*stride +
// N9 beta), ns is wall time inside quant_linear (for grouped
// calls the shared quantize is in quantize_ns only, not in
// each spec's ns); quantize_ns is the quantizer part alone.
struct QuantStats {
    uint64_t calls = 0;
    uint64_t bytes = 0;
    uint64_t ns = 0;
    uint64_t quantize_ns = 0;
    uint64_t decode_calls = 0;   // seq == 1
    uint64_t prefill_calls = 0;  // seq > 1
};
QuantStats quant_stats();
void reset_quant_stats();
// Multi-token prefill tile cap for quant_linear (seq >= 2,
// in % 128 == 0). 0 = the previous row-outer form (each weight
// block decoded once, applied token by token inside the row).
// 4/8/16 = tile cap: seq is split greedily into tiles of
// 16/8/4/2/1 tokens under the cap (no padding) and each tile
// runs a ROWS x TOKENS microkernel (4x8 main, 4x4 short, 2x16
// test form, 4x2 / 4x1 remainder; leftover output rows use the
// 2-row and 1-row forms) that decodes each 32-wide weight chunk
// once per tile and applies it to every token in the tile, with
// activation loads shared between rows. Values outside
// {0, 4, 8, 16} are clamped down to the largest allowed cap not
// above the request (negative and 1..3 become 0, 5..7 become 4,
// 9..15 become 8, 16 and above become 16), so the cap is never
// exceeded. seq == 1 never tiles; decode is untouched.
//
// Default is 0 on every architecture. The previous x86 bench
// (real shapes, seq 4..32, load ~13) measured the tile slower
// than or level with row-outer, and phone tile speed is
// UNMEASURED, so the tile is opt-in for a phone A/B
// (tucy_chat --prefill-tile). No phone speed is claimed.
void set_prefill_tile(int tile);
int prefill_tile();

// Execution counters for profiling exactness of the prefill
// path (design doc: conditioning heads must not re-run in
// prefill, lm_head must run exactly once per prompt).
struct GraphStats {
    // gamma/beta/gate/adapter_gate head executions on the
    // non-precomputed path: 4 per conditioned layer visit.
    // Zero in forward() once conditioning is precomputed
    // (precompute_conditioning itself counts its head runs).
    uint64_t conditioning_head_executions = 0;
    // lin() calls on lm_head.weight. forward(logits=1) is 1,
    // forward(logits=2) is 0, forward(logits=0) is 1.
    uint64_t lm_head_passes = 0;
    uint64_t conditioning_precomputed_hits = 0;
    uint64_t conditioner_executions = 0;
    uint64_t seam_head_executions = 0;
    // lm_head output rows computed: logits=1 adds 1, logits=2
    // adds 0, logits=0 adds seq.
    uint64_t lm_head_rows = 0;
    // Tile decomposition of each quant_linear call on the tile
    // path (seq >= 2, cap > 0), counted once per call before
    // row dispatch, indexed by tile token count (only 1, 2, 4,
    // 8, 16 are ever nonzero). quant_linear is a free function,
    // so these are counted in process-wide atomics and each
    // Graph reports the delta since its construction or its
    // last reset_stats(); tiles run by other callers in between
    // are included in that delta.
    std::array<uint64_t, 17> prefill_tiles{};
    // Stage wall times (ns, cumulative since reset_stats).
    uint64_t layer_ns = 0;
    uint64_t gdp_ns = 0;
    uint64_t attn_ns = 0;
    uint64_t mlp_ns = 0;
    uint64_t cond_ns = 0;
    uint64_t embed_ns = 0;
    uint64_t forward_calls = 0;
    uint64_t forward_tokens = 0;
};

// Heterogeneous worker profile. weights[i] is worker i's relative
// throughput (big core 1.0, little core e.g. 0.35); cores[i] is the
// CPU worker i pins itself to (-1 = inherit the caller's mask).
// Profiles are separate for decode/prefill and for each work
// scheme: the optimal little-core share is a measured throughput
// ratio per scheme, not a core-name constant, and prefill must
// not silently inherit the decode split (or the reverse).
// Row work starts from a deterministic weighted split, so a
// little core never receives an equal share; limited stealing
// (below) only moves a tail larger than the steal threshold.
// Empty vectors restore equal weights and inherited affinity.
// Worker 0 is the calling thread and is hard-pinned for the job
// when cores[0] >= 0, with the caller's mask restored after.
enum class WorkPhase : int { Decode = 0, Prefill = 1 };
enum class WorkScheme : int { N9 = 0, I4 = 1, I8 = 2, Generic = 3 };
struct WorkerProfile {
    std::vector<double> weights;
    std::vector<int> cores;
};
void set_quant_worker_profile(std::vector<double> weights,
                              std::vector<int> cores);
void set_quant_worker_profile(WorkPhase phase, WorkScheme scheme,
                              WorkerProfile profile);
WorkerProfile quant_worker_profile(WorkPhase phase, WorkScheme scheme);
std::vector<double> quant_worker_weights();
std::vector<int> quant_worker_cores();
// Phone configurations from the Dory slice-4 audit: 2 big,
// 2 big + 2/4/6 little, explicit distinct cores, big weight 1.0
// and little weight `little_weight` (a tunable starting ratio to
// be replaced by measured per-scheme throughput, not a phone
// claim). Throws on any other worker count or duplicate cores.
WorkerProfile phone_worker_profile(
    int workers, double little_weight = 0.35,
    std::vector<int> big_cores = {6, 7},
    std::vector<int> little_cores = {0, 1, 2, 3, 4, 5});
// Limited work stealing: a tail is stolen only while its weight
// bytes exceed this threshold (Dory starting value ~256 KiB,
// to be tuned by phone profile). Steals are counted so a high
// steal count with no total gain can disable/tighten it.
constexpr uint64_t kStealThresholdBytes = 256 * 1024;
struct StealStats {
    uint64_t count = 0;
    uint64_t bytes = 0;
    uint64_t affinity_failures = 0;
};
StealStats work_steal_stats();
void reset_work_steal_stats();

// Default selection is by sustained speed, never burst: a
// candidate is eligible only when exact and wait_fraction <=
// 0.10; among candidates within 3% of the best sustained
// tok/s the fewer-worker (cooler/simpler) one wins. Returns
// the index, or -1 when nothing is eligible (keep baseline).
struct ThreadCandidate {
    std::string name;
    int workers = 0;
    double burst_tok_s = 0;
    double sustained_tok_s = 0;
    double wait_fraction = 1.0;
    bool exact = false;
};
int choose_sustained_default(
    const std::vector<ThreadCandidate> & candidates);

// Tile gate (Dory): prefill at prompt 128/512 at least 10%
// faster than baseline, prompt 32 at most 1% slower, exact.
struct TileGate {
    double prompt32_ratio = 0;
    double prompt128_ratio = 0;
    double prompt512_ratio = 0;
    bool exact = false;
};
bool tile_gate_pass(const TileGate & gate);
// N-gram gate (Dory): decode at least 10% faster, worst prompt
// category at most 3% slower, exact tokens and full rollback.
struct NgramGate {
    double decode_ratio = 0;
    double worst_category_ratio = 0;
    bool exact = false;
    bool rollback_verified = false;
};
bool ngram_gate_pass(const NgramGate & gate);
// Acceptance threshold a where E(k,a)=sum_{i=0..k} a^i equals
// C(k)=1+(beta+draft_cost)*k. beta is the measured extra
// verify-position cost in decode units; both are phone-measured
// inputs, never assumed here.
double ngram_acceptance_threshold(int k, double beta,
                                  double draft_cost = 0.0);
// Draft tokens after the most recent previous occurrence of the
// last `context` history tokens (empty when none / no room).
std::vector<int64_t> ngram_draft(
    const std::vector<int64_t> & history, int64_t context, int64_t k);
// Deterministic weighted split of [0, n), boundaries aligned to
// grain (except the last). Exposed for tests and profile reports.
std::vector<std::pair<int64_t, int64_t>> weighted_ranges(
    int64_t n, const std::vector<double> & weights, int64_t grain);

// Decode rows processed together at seq == 1: 2, 4, or 0 = auto
// (default; four on NEON and for I8 on AVX2, two for AVX2
// I4/dual where four measured slower). The toggle exists for
// interleaved A/B gates in one process; per-row accumulation
// order is identical either way.
void set_decode_rows(int rows);
int decode_rows();

std::vector<float> quant_linear(const Tensor & t,
                                const std::vector<float> & x, int64_t seq,
                                int64_t in, int64_t out,
                                const std::vector<float> * bias);
// Same, writing into a caller-owned buffer whose capacity is
// reused (hot-path allocation gate). x and y must not alias.
// Streaming argmax over one input row: scores vocab rows in
// blocks in the quant epilogue without materializing logits.
// Adjustment (ban/allow/repetition penalty) matches
// Graph::GreedyOptions; ties keep the lowest id.
struct ArgmaxOptions {
    const int32_t * rep_counts = nullptr;
    double rep_penalty = 1.0;
    int64_t ban_below = 0;
    int64_t allow_a = -1;
    int64_t allow_b = -1;
};
int64_t quant_linear_argmax(const Tensor & t,
                            const std::vector<float> & x,
                            int64_t in, int64_t out,
                            const std::vector<float> * bias,
                            const ArgmaxOptions & opt,
                            float * best_value = nullptr);
void quant_linear_into(const Tensor & t,
                       const std::vector<float> & x, int64_t seq,
                       int64_t in, int64_t out,
                       const std::vector<float> * bias,
                       std::vector<float> & y);

// Pre-quantized activation shared by every projection with the
// same input. Buffers are reused across calls (resize only).
struct QuantInput {
    int64_t seq = 0, in = 0;
    std::vector<float> dy;      // [seq][in/32] per-32 absmax scale
    std::vector<float> sumq_d;  // [seq][in/32] dy * sum(q)
    std::vector<int32_t> sumq;  // [seq][in/32]
    std::vector<double> sumx;   // [seq]
    std::vector<int8_t> qa, qb; // NEON split q = 256*qa + qb
    std::vector<int16_t> q;     // x86/scalar int16 codes
};
// need_sumx=false skips the serial sum(x) loop: sumx feeds only
// the N9 beta term, so I4/I8-only callers never read it.
void quantize_input(QuantInput & qi, const std::vector<float> & x,
                    int64_t seq, int64_t in, bool need_sumx = true);
void quant_linear_q(const Tensor & t, const QuantInput & qi, int64_t out,
                    const std::vector<float> * bias,
                    std::vector<float> & y);
struct QuantJob {
    const Tensor * t;
    int64_t out;
    const std::vector<float> * bias;
    std::vector<float> * y;
};
// Several matrices sharing one quantized input in a single
// dispatch (GDP v/k/q/a/b/z, attention q/k/v).
void quant_linear_multi(const std::vector<QuantJob> & jobs,
                        const QuantInput & qi);

// ---- Stage profile (Dory speed gates) ---------------------------
// Exclusive stage times sum with the residual (Other exclusive)
// to the forward wall time. residual_fraction() must stay <= 0.02
// for a profile to be decision-grade, and profile on/off wall
// medians must differ by <= 1% (checked by the bench harness).
enum class ProfileStage : int {
    Embedding, Norms, ConditioningHeads, ConditioningApply,
    Adapter, GdpProj, GdpConv, GdpState, GdpOut,
    AttentionQkv, AttentionKv, AttentionScore,
    MlpGateUp, MlpAct, MlpDown, Seam, Residual,
    QuantBody, QuantRestI8, QuantRestI4, ActivationQuant,
    LmHead, ThreadWait, Other, Count
};
const char * profile_stage_name(ProfileStage stage);

struct StageStats {
    uint64_t calls = 0;
    uint64_t inclusive_ns = 0;
    uint64_t exclusive_ns = 0;
    uint64_t bytes_read = 0;   // logical quant/embedding/
                               // conditioning bytes (not small
                               // norm/bias tensors)
    uint64_t alloc_count = 0;  // fed by profile_note_allocation
    uint64_t alloc_bytes = 0;
};

struct Profile {
    bool enabled = false;
    uint64_t wall_ns = 0;      // summed forward wall time
    uint64_t forwards = 0;
    std::array<StageStats, (size_t) ProfileStage::Count> stages{};
    uint64_t quant_calls = 0;
    uint64_t barrier_dispatches = 0;
    // Per-worker quant rows and busy time (imbalance evidence).
    std::array<uint64_t, 16> worker_rows{};
    std::array<uint64_t, 16> worker_busy_ns{};
    // Barrier wait per worker (dispatch makespan minus busy),
    // actual CPU each worker last ran on, and steal evidence.
    // wait_fraction() > 0.10 rejects a default candidate.
    std::array<uint64_t, 16> worker_wait_ns{};
    std::array<int, 16> worker_core_actual{};
    uint64_t dispatch_worker_ns = 0;  // sum makespan*workers
    uint64_t steal_count = 0;
    uint64_t steal_bytes = 0;
    uint64_t affinity_failures = 0;
    Profile() { worker_core_actual.fill(-1); }
    double wait_fraction() const {
        if (!dispatch_worker_ns) return 0;
        uint64_t wait = 0;
        for (uint64_t w : worker_wait_ns) wait += w;
        return (double) wait / (double) dispatch_worker_ns;
    }
    const StageStats & stage(ProfileStage s) const {
        return stages[(size_t) s];
    }
    double residual_fraction() const {
        if (!wall_ns) return 0;
        return (double) stage(ProfileStage::Other).exclusive_ns
             / (double) wall_ns;
    }
    uint64_t alloc_count() const {
        uint64_t n = 0;
        for (auto & st : stages) n += st.alloc_count;
        return n;
    }
};
// Allocation hook for bench/test binaries that interpose global
// operator new: records into the innermost active profile stage
// on this thread. No-op when no profile is active.
void profile_note_allocation(uint64_t bytes);

// Logical weight-traffic accounting (Dory definition): input
// layers once, recurrent layers per loop, output layers once,
// lm_head once, one embedding row, global rest once per token.
// rest_int8 logical bytes are codes + 4 B gp per started group
// (no code padding), so the real file loop2 total after
// conditioning precompute is exactly 2,762,848,320 B.
struct Traffic {
    uint64_t body = 0;         // dual_gptq + int4_gptq visits
    uint64_t rest = 0;         // rest visits, heads excluded if
                               // precomputed, precomp read added
    uint64_t lm_head = 0;
    uint64_t embedding_row = 0;
    uint64_t conditioning_heads = 0;  // gross, before precompute
    uint64_t conditioning_read = 0;   // fp16 vectors, if precomp
    uint64_t adapter = 0;      // down+up visits (inside rest)
    uint64_t rest_i8 = 0;      // rest_int8 visits (inside rest)
    uint64_t total = 0;
};

// Several linears sharing one input: activations are quantized
// once and reused (GDP v/k/q/a/b/z and attn q/k/v share h).
// y_out may point into a larger [seq][y_stride] buffer at the
// spec's column offset, so GDP v/k/q write straight into the
// conv input layout with no mixed copy. Bit-identical to
// separate quant_linear calls.
struct QuantGroupSpec {
    const Tensor * t;
    int64_t out;
    const std::vector<float> * bias = nullptr;
    float * y_out = nullptr;
    int64_t y_stride = 0;
};
void quant_linear_group(const std::vector<QuantGroupSpec> & specs,
                        const std::vector<float> & x, int64_t seq,
                        int64_t in,
                        std::vector<std::vector<float>> & outs);

class Graph {
  public:
    Graph(const Model & model, Config cfg);

    // Copy every live tensor's resident bytes into one contiguous
    // 64B-aligned arena in execution visit order (embed, input
    // layers, recurrent, output, norm_f, lm_head, then the rest),
    // freeing the per-tensor allocations. Decode streams ~2.76GB
    // per token at loop2; manifest order scatters that stream
    // over ~1500 heap allocations, execution order makes it one
    // sequential stream per pass. Bytes copied exactly; results
    // bit-identical. Returns arena bytes. Call after
    // drop_conditioning_heads so dropped heads stay out.
    uint64_t repack_execution_order(Model & model);

    CacheSnapshot snapshot_cache(const Cache & cache) const;
    void restore_cache(Cache & cache, const CacheSnapshot & snap) const;

    // Fast quantized kernels on (default) or reference dequantize.
    void set_fast_kernels(bool on) { fast_ = on; }
    bool fast_kernels() const { return fast_; }

    Cache make_cache(int64_t loops) const;
    // Create/reserve every attention/GDP cache entry for up to
    // `positions` total positions (hot-path allocation gate).
    void reserve_cache(Cache & cache, int64_t positions) const;

    Traffic logical_traffic(int64_t loops,
                            bool conditioning_precomputed) const;

    void set_profile_enabled(bool on);
    bool profile_enabled() const { return profile_.enabled; }
    const Profile & profile() const { return profile_; }
    void reset_profile();

    // Precompute conditioning head vectors for every conditioned
    // layer and every (loops, loop index) pair, stored fp16.
    // Returns resident bytes of the precomputed vectors.
    uint64_t precompute_conditioning();
    bool conditioning_precomputed() const { return !precomp_.empty(); }
    // Traffic accounting for the real config is in the header
    // comment; this returns the fp16 bytes read per token for the
    // given loop count (conditioned layer visits).
    uint64_t conditioning_read_bytes(int64_t loops) const;

    // After precompute_conditioning(), free the conditioning head
    // weights+biases (gamma/beta/gate/adapter_gate, conditioned
    // layers) from resident: clears their bytes in `model` (must be
    // the same object passed to the constructor) and subtracts them
    // from model.resident_bytes. Returns bytes freed; a second call
    // returns 0. Throws if conditioning is not precomputed, since
    // the heads are then still needed. On the real file the freed
    // resident is the head weights (95,394,288 B of int8 blocks)
    // plus the fp32-resident head biases; the exact total is the
    // returned value, counted from resident_bytes.
    uint64_t drop_conditioning_heads(Model & model);

    // Forward a chunk of tokens. Cache is mutated (KV/GDP state
    // appended) exactly like the reference incremental path.
    // logits: 0 = all positions [seq][vocab], 1 = last position
    // only [vocab], 2 = none (empty return; prefill chunks whose
    // logits nobody reads skip the lm_head read entirely).
    std::vector<float> forward(const std::vector<int64_t> & tokens,
                               Cache & cache, int logits = 0) const;
    // Same, reusing the caller's output buffer capacity.
    void forward_into(const std::vector<int64_t> & tokens,
                      Cache & cache, int logits,
                      std::vector<float> & out) const;

    // Streaming greedy lm_head: the vocab rows are scored in
    // blocks and compared in the quant epilogue, so the full
    // [vocab] logits vector is never materialized. Exact same
    // row values as forward_into(logits=1); ties keep the lowest
    // id, matching std::max_element. Ids below ban_below are
    // suppressed except allow_a/allow_b (package control tokens
    // vs stop ids). Repetition penalty applies once to ids with
    // rep_counts[id] > 0, with the sampler's exact formula
    // (positive logit / penalty, otherwise * penalty).
    struct GreedyOptions {
        const int32_t * rep_counts = nullptr;  // [vocab] or null
        double rep_penalty = 1.0;
        int64_t ban_below = 0;
        int64_t allow_a = -1;
        int64_t allow_b = -1;
    };
    int64_t forward_greedy(const std::vector<int64_t> & tokens,
                           Cache & cache,
                           const GreedyOptions & opt,
                           float * best_value = nullptr) const;

    // Pre-size every reused workspace buffer for chunks up to
    // `seq` tokens (separate workspace arena; after this and
    // reserve_cache, forward performs no heap allocation).
    void reserve_workspace(int64_t seq) const;

    // Counters (see GraphStats). stats_ is mutable because
    // forward()/lin()/cond_vectors() are const; the tile counts
    // come from process-wide atomics minus this graph's
    // baseline, captured at construction and at reset_stats().
    GraphStats stats() const;
    void reset_stats() const;
    // Complete snapshot / restore (KV + GDP state + conv halo +
    // positions). Restore fails closed on an incomplete key or a
    // loop/position mismatch with the key.
    FullCacheSnapshot full_snapshot(const PromptCacheKey & key,
                                 const Cache & cache) const;
    void restore_full_snapshot(const FullCacheSnapshot & snapshot,
                          Cache & cache) const;

    // Exact greedy n-gram speculative step. `cache` holds the
    // history before the draft; `last_logits` predicts the next
    // token. Draft tokens are verified by one full forward;
    // only the prefix matching greedy argmax at every position
    // is accepted. On partial rejection the complete snapshot
    // is restored and only accepted tokens are re-fed, so GDP
    // state, conv halo, every per-loop KV cache and positions
    // are exactly the non-speculative state. Returns accepted
    // count; next_token is the greedy token after the accepted
    // prefix and next_logits its logits. Sampling is not
    // speculative here: greedy only, by design.
    int64_t speculative_ngram_step(
        Cache & cache, const std::vector<float> & last_logits,
        const std::vector<int64_t> & draft, int64_t & next_token,
        std::vector<float> & next_logits) const;

  private:
    mutable GraphStats stats_;
    mutable std::array<uint64_t, 17> tile_baseline_{};
    const Model & model_;
    Config cfg_;
    bool fast_ = true;
    mutable Profile profile_;
    std::unordered_map<std::string, const Tensor *> by_name_;
    std::unordered_map<std::string, size_t> index_;  // execution order
    // (layer, loops, loop index) -> fp16 [scale, shift, adapter_gate,
    // branch_gate] concatenated: hidden*3 + adapter_rank values.
    std::map<std::tuple<int64_t, int64_t, int64_t>, std::vector<uint16_t>>
        precomp_;
    // Speed caches, exact same values as recomputing: small
    // dequantized tensors, fp32 conditioning vectors converted
    // from the fp16 precompute, conditioner output per
    // (loops, t, fast), seam head vectors per (loops, loop).
    // Conditioner and seam heads depend only on the loop index,
    // never on the token, so per-token recompute was pure waste.
    mutable std::unordered_map<std::string, std::vector<float>> small_w_;
    mutable std::vector<float> scratch_w_;
    mutable std::map<std::tuple<int64_t, int64_t, int64_t>,
                     std::array<std::vector<float>, 4>> cond_f32_;
    mutable std::map<std::tuple<double, double, bool>,
                     std::vector<float>> conditioner_cache_;
    mutable std::map<std::tuple<int64_t, int64_t, bool>,
                     std::array<std::vector<float>, 4>> seam_cache_;
    // Owned storage for cond_vectors on the non-precomputed path,
    // transposed conv1d weights per layer ([kernel][conv_dim]),
    // and softplus(state_update.base_alpha_raw), a per-channel
    // constant that was recomputed with exp+log1p per token.
    mutable std::array<std::vector<float>, 4> cond_owned_;
    mutable std::unordered_map<std::string, std::vector<float>> conv_wt_;
    mutable std::unordered_map<std::string, std::vector<float>> exp_alog_;
    mutable std::vector<float> softplus_alpha_;
    // Reused hot-path workspace: after a warmup forward at the
    // same seq/loops, forward_into performs no heap allocation
    // (Dory hot-path gate). Buffers only grow. Graph is therefore
    // single-threaded per instance, as the caches already imply.
    struct Workspace {
        std::vector<float> h, low, adapt, mid;
        std::vector<float> q, k, v, att;
        std::vector<float> v_proj, k_proj, q_proj, mixed;
        std::vector<float> conv_in, conv, a_proj, b_proj;
        std::vector<float> out, z, gated, normed;
        std::vector<float> fwd_a, fwd_b, input_h, state;
        std::vector<float> loop_input, x_a, x_b, proj, hidden;
        std::vector<float> embed_row, bias_copy, xt;
        std::vector<float> k_all, v_all;
        std::array<std::vector<float>, 16> attn_scores;
        std::vector<const std::vector<float> *> conds;
        std::vector<const Tensor *> group_tensors;
        std::vector<QuantGroupSpec> group_specs;
        std::vector<std::vector<float>> group_outs;
        std::vector<float> group_tmp;
        std::string pre, wname;
    };
    mutable Workspace ws_;

    // Dequantized tensor by name. Small tensors (norms, biases,
    // conv, a_log: n_codes <= 1M) are dequantized once and cached;
    // they were re-dequantized on every layer visit. Large tensors
    // use a single scratch slot overwritten by the next large w()
    // call, so a caller must not hold that reference across
    // another w() call. Throws on a dropped tensor before any
    // cache lookup, so freeing heads still fails closed.
    const std::vector<float> & w(const std::string & name) const;
    // Reused name scratch (no hot-path string allocation). The
    // returned reference is overwritten by the next tmp_name call.
    const std::string & tmp_name(const char * name) const;
    const std::string & tmp_name(const std::string & pre,
                                 const char * suffix) const;
    // Linear by tensor name: fast quantized path when enabled and
    // the tensor is N9/I4/I8, reference dequantize otherwise.
    std::vector<float> lin(const std::string & wname,
                           const std::vector<float> & x, int64_t seq,
                           int64_t in, int64_t out,
                           const std::string * bias_name = nullptr,
                           ActXform xform = ActXform::None,
                           const std::vector<float> * col_mul = nullptr)
        const;
    // Grouped linears sharing one input and one activation
    // quantization, writing into caller-owned buffers (y_outs[i]
    // at row stride y_strides[i], or outs_dim[i] when null).
    // Suffixes are appended to pre. Scratch is workspace-owned,
    // so the decode hot path allocates nothing after warmup.
    void lin_group_into(const std::string & pre,
                        const char * const * suffixes,
                        const int64_t * outs_dim, int n,
                        const std::vector<float> & x, int64_t seq,
                        int64_t in, float * const * y_outs,
                        const int64_t * y_strides) const;

    void lin_into(const std::string & wname,
                  const std::vector<float> & x, int64_t seq,
                  int64_t in, int64_t out,
                  const std::string * bias_name,
                  ActXform xform,
                  const std::vector<float> * col_mul,
                  std::vector<float> & y) const;
    // Batched projections sharing one quantized input (fast path
    // only; caller checks fast_ and aligned width). Falls back
    // to per-tensor lin_into for non-quantized kinds.
    void lin_batch(const std::string & pre,
                   const char * const * suffixes,
                   const int64_t * outs,
                   std::vector<float> * const * ys, int n,
                   const std::vector<float> & x, int64_t seq,
                   int64_t in) const;
    const std::vector<float> & conditioner(double progress,
                                           double budget) const;
    void warm_loop_caches();
    // Conditioning vectors for a layer: scale, shift, adapter_gate,
    // branch_gate (fp32), as pointers into caches (no per-visit
    // copy). Uses precomputed fp16 when available. Pointers stay
    // valid until the next cond_vectors call on this graph.
    void cond_vectors(int64_t layer, int64_t loops, int64_t loop_idx,
                      const std::vector<float> & cond,
                      const std::vector<float> *& scale,
                      const std::vector<float> *& shift,
                      const std::vector<float> *& adapter_gate,
                      const std::vector<float> *& branch_gate) const;
    // logits: 0/1/2 as forward_into; 3 = streaming greedy
    // (greedy_token set, out untouched).
    void forward_impl(const std::vector<int64_t> & tokens,
                      Cache & cache, int logits,
                      std::vector<float> & out,
                      const GreedyOptions * greedy,
                      int64_t * greedy_token,
                      float * greedy_value) const;
    void run_layer(int64_t layer, const std::vector<float> & x,
                   int64_t seq, int64_t loops, int64_t loop_idx,
                   const std::vector<float> * cond,
                   Cache & cache, std::vector<float> & y) const;
};

}  // namespace tucy
