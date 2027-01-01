// Tucy A Chat 4B loader, stage 1 (2026-12-29): read the
// tucy-elastic-rest-rans-v3 file (magic TUCYSDT1), verify every
// codes_sha256 / raw sha256, and transcode to the canonical
// resident blocks the existing SDT kernels already run:
//   dual_gptq              -> SDT_N9 blocks (68B/128) + fp16 beta/row
//   int4_gptq/int4_vocab/
//   rest_int4              -> SDT_I4 blocks (68B/128)
//   rest_int8 (matrix)     -> SDT_I8 blocks (132B/128)
//   rest_int8 (1D vector)  -> fp32 dequantized resident
//   raw bf16               -> raw bf16 bytes resident, unchanged
// No weight changes: codes are copied exactly, gp fp16 pairs are
// copied or shifted exactly as the GGUF converter shifts them
// (min' = fp16(min + 8*scale) for I4, fp16(min + 128*scale) for
// I8). Graph/GDP/attention are stage 2, not here.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tucy {

enum class Kind { N9, I4, I8, F32, RawBf16 };

struct Tensor {
    std::string name;
    std::string scheme;
    std::vector<int64_t> shape;
    Kind kind = Kind::RawBf16;
    // Canonical resident bytes. For N9 the fp16 beta row vector is
    // appended after the blocks. Empty when loaded with keep=false.
    std::vector<uint8_t> resident;
    // Execution-order arena view (Graph::repack_execution_order):
    // when set, resident bytes live in one shared contiguous arena
    // at arena_off and `resident` is empty. dropped tensors keep
    // their arena bytes allocated but are unreadable (fail closed).
    std::shared_ptr<const std::vector<uint8_t>> arena;
    uint64_t arena_off = 0;
    bool dropped = false;
    const uint8_t * data() const {
        if (dropped) return nullptr;
        return arena ? arena->data() + arena_off : resident.data();
    }
    uint64_t resident_size() const {
        return arena ? resident_bytes : (uint64_t) resident.size();
    }
    bool resident_empty() const {
        return dropped || (arena ? resident_bytes == 0
                                  : resident.empty());
    }
    uint64_t resident_bytes = 0;
    uint64_t n_codes = 0;
};

struct Model {
    std::string format;
    int64_t params = 0;
    int64_t group = 0;
    std::vector<Tensor> tensors;  // entries then rest, manifest order
    uint64_t resident_bytes = 0;
};

// Throws std::runtime_error on any format/hash/bounds violation
// (fail closed). keep=false verifies and transcodes every tensor
// but discards resident bytes, for counting on small machines.
Model load(const std::string & path, bool keep = true);

// Dequantize one resident tensor back to fp32 weights, row-major,
// for roundtrip tests. N9 includes beta. F32/RawBf16 widen exactly.
std::vector<float> dequantize(const Tensor & t);

// Dequantize a single row of a 2D tensor (embedding lookup) without
// materializing the whole matrix. Exact same values as dequantize.
std::vector<float> dequantize_row(const Tensor & t, int64_t row);
// Same, reusing caller buffer capacity (hot embedding lookup).
void dequantize_row_into(const Tensor & t, int64_t row,
                         std::vector<float> & out);

}  // namespace tucy
