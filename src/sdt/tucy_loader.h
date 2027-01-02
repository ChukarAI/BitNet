// Tucy A Chat 4B loader: read the tucy-elastic-rest-rans-v3 file
// (magic TUCYSDT1), verify every codes_sha256 / raw sha256, and
// transcode each rANS stream in one pass directly into its final
// slot in a single execution-ordered weight arena:
//   dual_gptq              -> SDT_N9 blocks (68B/128) + fp16 beta/row
//   int4_gptq/int4_vocab/
//   rest_int4              -> SDT_I4 blocks (68B/128)
//   rest_int8 (matrix)     -> SDT_I8 blocks (132B/128)
//   rest_int8 (1D vector)  -> fp32 dequantized resident
//   raw bf16               -> raw bf16 bytes resident, unchanged
// No weight changes: codes are copied exactly, gp fp16 pairs are
// copied or shifted exactly as the GGUF converter shifts them
// (min' = fp16(min + 8*scale) for I4, fp16(min + 128*scale) for
// I8). The compressed file is mmap'd read-only and each payload
// segment's interior pages are dropped (MADV_DONTNEED) after its
// tensor is transcoded, and codes are decoded group-by-group into
// the arena, so load peak is the resident arena plus one group,
// never file + codes + resident. Tensor slots are 128B aligned
// and ordered by execution (embedding, layers 0..51 with their
// rest tensors beside them, seam/state-update, final norm,
// lm_head, conditioning heads last so dropping them releases the
// arena tail pages).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tucy {

enum class Kind { N9, I4, I8, F32, RawBf16 };

// Resident bytes of one tensor: either a view into the model's
// weight arena (loader path, no per-tensor allocation) or an
// owned buffer (tests / synthetic tensors). The view stays valid
// while the owning Model lives and is not moved-from; moving the
// Model moves the arena mapping, not the bytes, so views stay
// valid across Model moves.
struct ResidentBytes {
    std::vector<uint8_t> owned;
    uint8_t * view = nullptr;
    size_t view_size = 0;

    ResidentBytes() = default;
    // Deep copy into owned storage (repack/test copies).
    ResidentBytes(const ResidentBytes & o) { *this = o; }
    ResidentBytes & operator=(const ResidentBytes & o) {
        if (this != &o) {
            view = nullptr; view_size = 0;
            owned.assign(o.data(), o.data() + o.size());
        }
        return *this;
    }
    ResidentBytes(ResidentBytes && o) noexcept
        : owned(std::move(o.owned)), view(o.view),
          view_size(o.view_size) {
        o.view = nullptr;
        o.view_size = 0;
    }
    ResidentBytes & operator=(ResidentBytes && o) noexcept {
        if (this != &o) {
            owned = std::move(o.owned);
            view = o.view;
            view_size = o.view_size;
            o.view = nullptr;
            o.view_size = 0;
        }
        return *this;
    }
    ResidentBytes & operator=(std::vector<uint8_t> v) {
        owned = std::move(v);
        view = nullptr;
        view_size = 0;
        return *this;
    }
    void set_view(uint8_t * p, size_t n) {
        owned.clear();
        owned.shrink_to_fit();
        view = p;
        view_size = n;
    }
    uint8_t * data() { return view ? view : owned.data(); }
    const uint8_t * data() const {
        return view ? view : owned.data();
    }
    size_t size() const { return view ? view_size : owned.size(); }
    bool empty() const { return size() == 0; }
    uint8_t & operator[](size_t i) { return data()[i]; }
    const uint8_t & operator[](size_t i) const { return data()[i]; }
    // Owned-buffer mutation (synthetic tensors). A view is first
    // materialized into owned storage so arena bytes never change
    // size under other tensors.
    void materialize() {
        if (view) {
            owned.assign(view, view + view_size);
            view = nullptr;
            view_size = 0;
        }
    }
    void assign(size_t n, uint8_t v) {
        owned.assign(n, v);
        view = nullptr;
        view_size = 0;
    }
    void assign(const uint8_t * b, const uint8_t * e) {
        owned.assign(b, e);
        view = nullptr;
        view_size = 0;
    }
    void resize(size_t n) {
        materialize();
        owned.resize(n);
    }
    void push_back(uint8_t v) {
        materialize();
        owned.push_back(v);
    }
    // Drop the bytes. For an arena view this only clears the view;
    // Model::release_resident also returns the arena pages.
    void clear() {
        std::vector<uint8_t>().swap(owned);
        view = nullptr;
        view_size = 0;
    }
};

struct Tensor {
    std::string name;
    std::string scheme;
    std::vector<int64_t> shape;
    Kind kind = Kind::RawBf16;
    // dual_gptq only: resident is the exact packed form (two
    // ternary planes, 5 trits/byte per plane, row-rounded; then
    // fp16 gp pairs, then fp16 beta/row) instead of N9 nibble
    // blocks. Same codes/gp/beta values, fewer resident bytes:
    // loop2 logical traffic drops by exactly 113,372,160 B/token
    // on the final file (Dory traffic-reallocation audit).
    bool dual_packed = false;
    // Canonical resident bytes. For N9 the fp16 beta row vector is
    // appended after the blocks. Empty when loaded with keep=false
    // or after drop_conditioning_heads.
    ResidentBytes resident;
    uint64_t resident_bytes = 0;
    uint64_t n_codes = 0;
    // Offset of this tensor's slot in the model weight arena
    // (execution order, 128B aligned); UINT64_MAX when not in an
    // arena (keep=false or synthetic tensor).
    uint64_t arena_offset = UINT64_MAX;
    bool dropped = false;
    const uint8_t * data() const {
        return dropped ? nullptr : resident.data();
    }
    uint64_t resident_size() const {
        return dropped ? 0 : resident_bytes;
    }
    bool resident_empty() const {
        return dropped || resident.empty();
    }
};

struct Model {
    std::string format;
    int64_t params = 0;
    int64_t group = 0;
    // Execution order (see header comment), not manifest order.
    std::vector<Tensor> tensors;
    uint64_t resident_bytes = 0;
    // Single weight arena (anonymous mmap), separate from GDP
    // state / KV / workspace arenas. arena_bytes includes the
    // 128B alignment padding between tensor slots.
    std::shared_ptr<void> arena_owner;
    uint8_t * arena = nullptr;
    uint64_t arena_bytes = 0;

    // Return the arena pages fully inside t's slot to the OS and
    // clear t's view (conditioning-head drop). Pages shared with
    // a neighbouring live tensor are kept.
    void release_resident(Tensor & t);
};

// Throws std::runtime_error on any format/hash/bounds violation
// (fail closed). keep=false verifies and transcodes every tensor
// but discards resident bytes, for counting on small machines.
Model load(const std::string & path, bool keep = true,
           bool dual_packed = false);

// Exact packed dual resident bytes for a rows x cols matrix:
// 2 planes * rows * ceil(cols/5) + gp (rows*ceil(cols/128)*4)
// + beta (rows*2).
uint64_t dual_packed_resident_bytes(int64_t rows, int64_t cols);

// Repack a canonical N9 dual tensor into the exact packed form.
// Codes, gp and beta values are preserved bit for bit.
Tensor repack_dual_packed(const Tensor & t);

// Decode one packed dual row into ternary planes t1/t2 in
// {-1,0,1}, cols entries each. Throws on a non-packed tensor.
void dual_packed_decode_row(const Tensor & t, int64_t row,
                            int8_t * t1, int8_t * t2);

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
