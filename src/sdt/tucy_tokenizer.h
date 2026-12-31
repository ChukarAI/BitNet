// Tucy byte-level BPE tokenizer for the phone package
// tokenizer.json (HF tokenizers format, model type BPE).
//
// The .sdt weight file carries no tokenizer, and the phone test
// runner hardcoded one prompt's ids, so normal chat needs this:
// encode arbitrary user text and decode generated ids back to
// text. The pre-tokenizer is the package's llama-style split
// regex followed by ByteLevel; it is implemented directly here
// (no regex engine, no external dependency). Unicode letter /
// digit / mark classification is exact for ASCII and Latin-1 and
// approximate for other scripts (letters vs punctuation blocks);
// Tucy A Chat is English-only, and byte-level fallback keeps any
// input encodable. Added special tokens are never produced from
// user text (a literal "<|im_end|>" in a prompt stays text), and
// decode() can suppress special ids so control tokens never leak
// into chat output.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tucy {

class Tokenizer {
  public:
    // Parse a HF tokenizer.json. Throws std::runtime_error on any
    // structural problem (fail closed, like the weight loader).
    static Tokenizer load(const std::string & path);

    std::vector<int64_t> encode(const std::string & text) const;
    // Decode ids to UTF-8 text. Special added-token ids are
    // dropped when skip_special is true.
    std::string decode(const std::vector<int64_t> & ids,
                       bool skip_special = true) const;
    // Decode one id to raw bytes (may be a partial UTF-8 sequence;
    // streaming callers buffer until a full sequence arrives).
    std::string decode_one(int64_t id, bool skip_special = true) const;

    int64_t vocab_size() const { return (int64_t) id_to_token_.size(); }
    bool is_special(int64_t id) const { return special_ids_.count(id) > 0; }

  private:
    std::unordered_map<std::string, int64_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> merge_rank_;  // a\x1f b
    std::unordered_set<int64_t> special_ids_;
};

}  // namespace tucy
