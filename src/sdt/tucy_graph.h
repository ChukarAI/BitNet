// Tucy A Chat 4B reference graph, stage 2 (2026-12-29).
//
// Architecture math follows the reference implementation
// (impl/tucy_chat/model.py) exactly: 52 physical layers (14 input,
// 24 recurrent shared, 14 output), GDP linear attention with three
// Householder writes, full attention with per_loop KV, relu2 MLP,
// loop conditioning FiLM + adapter, seam entry/exit, state update.
//
// This is the correctness reference path: weights are dequantized
// from the stage-1 loader resident blocks on each use (fp32), so no
// weight changes and no quality change. Fast quantized kernels for
// the mixer matmuls are a later stage; nothing here claims speed.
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

#include <cstdint>
#include <map>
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
struct HkvCache {
    int64_t hot = 16;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
    // Cold archive: [cold_len][kv_heads][head_dim] int8 + fp16 scales.
    std::vector<int8_t> cold_k, cold_v;
    std::vector<uint16_t> cold_k_scale, cold_v_scale;  // fp16 bits
    // Hot window: [hot_len][kv_heads][head_dim] bf16 bits.
    std::vector<uint16_t> hot_k, hot_v;

    int64_t cold_len() const {
        return kv_heads && head_dim
            ? (int64_t) cold_k.size() / (kv_heads * head_dim) : 0;
    }
    int64_t hot_len() const {
        return kv_heads && head_dim
            ? (int64_t) hot_k.size() / (kv_heads * head_dim) : 0;
    }
    int64_t length() const { return cold_len() + hot_len(); }
    uint64_t stored_bytes() const {
        return cold_k.size() + cold_v.size()
            + 2 * (cold_k_scale.size() + cold_v_scale.size())
            + 2 * (hot_k.size() + hot_v.size());
    }
    // Append positions [n][kv_heads][head_dim] fp32, then archive
    // overflow beyond the hot window. Call after attention for
    // those positions has been computed.
    void append(const float * k, const float * v, int64_t n);
    // Dequantized K or V at absolute position pos, head h:
    // writes head_dim fp32 values to out.
    void read_k(int64_t pos, int64_t h, float * out) const;
    void read_v(int64_t pos, int64_t h, float * out) const;
};

struct GdpState {
    std::vector<float> conv;   // [conv_kernel-1][conv_dim]
    std::vector<float> state;  // [value_heads][value_dim][key_dim]
};

// Per-sequence cache. Identity is (loops) fixed at creation, KV is
// per_loop: recurrent attention/GDP state is separate per loop.
struct Cache {
    int64_t loops = 0;
    std::map<std::pair<int64_t, int64_t>, HkvCache> attn;  // (layer, loop)
    std::map<std::pair<int64_t, int64_t>, GdpState> gdp;   // (layer, loop)
    int64_t positions = 0;
};

class Graph {
  public:
    Graph(const Model & model, Config cfg);

    Cache make_cache(int64_t loops) const;

    // Precompute conditioning head vectors for every conditioned
    // layer and every (loops, loop index) pair, stored fp16.
    // Returns resident bytes of the precomputed vectors.
    uint64_t precompute_conditioning();
    bool conditioning_precomputed() const { return !precomp_.empty(); }
    // Traffic accounting for the real config is in the header
    // comment; this returns the fp16 bytes read per token for the
    // given loop count (conditioned layer visits).
    uint64_t conditioning_read_bytes(int64_t loops) const;

    // Forward a chunk of tokens. Returns logits [seq][vocab].
    // Cache is mutated (KV/GDP state appended) exactly like the
    // reference incremental path.
    std::vector<float> forward(const std::vector<int64_t> & tokens,
                               Cache & cache) const;

  private:
    const Model & model_;
    Config cfg_;
    std::map<std::string, const Tensor *> by_name_;
    // (layer, loops, loop index) -> fp16 [scale, shift, adapter_gate,
    // branch_gate] concatenated: hidden*3 + adapter_rank values.
    std::map<std::tuple<int64_t, int64_t, int64_t>, std::vector<uint16_t>>
        precomp_;

    std::vector<float> w(const std::string & name) const;
    std::vector<float> conditioner(double progress, double budget) const;
    // Conditioning vectors for a layer: scale, shift, adapter_gate,
    // branch_gate (fp32). Uses precomputed fp16 when available.
    void cond_vectors(int64_t layer, int64_t loops, int64_t loop_idx,
                      const std::vector<float> & cond,
                      std::vector<float> & scale, std::vector<float> & shift,
                      std::vector<float> & adapter_gate,
                      std::vector<float> & branch_gate) const;
    std::vector<float> run_layer(int64_t layer, const std::vector<float> & x,
                                 int64_t seq, int64_t loops, int64_t loop_idx,
                                 const std::vector<float> * cond,
                                 Cache & cache) const;
};

}  // namespace tucy
