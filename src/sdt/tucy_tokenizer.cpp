#include "tucy_tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <queue>
#include <stdexcept>
#include <utility>

namespace tucy {
namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tucy tokenizer: " + msg);
}

std::string read_file(const std::string & path) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) fail("cannot open " + path);
    std::string out;
    char buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    std::fclose(f);
    if (out.empty()) fail("empty file " + path);
    return out;
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += (char) cp;
    } else if (cp < 0x800) {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char) (0xE0 | (cp >> 12));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    } else {
        out += (char) (0xF0 | (cp >> 18));
        out += (char) (0x80 | ((cp >> 12) & 0x3F));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    }
}

// Decode UTF-8 to codepoints. Invalid bytes become U+FFFD-sized
// placeholders carrying the raw byte in the low bits via a private
// range, so encode() can still byte-fallback them exactly.
struct Cp {
    uint32_t cp;
    uint8_t raw;  // valid when cp >= 0x110000
};
std::vector<Cp> decode_utf8(const std::string & s) {
    std::vector<Cp> out;
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = (uint8_t) s[i];
        if (c < 0x80) {
            out.push_back({c, c});
            i++;
            continue;
        }
        int len = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3
                  : (c & 0xF8) == 0xF0 ? 4 : 0;
        uint32_t cp = len ? (c & (0x7F >> len)) : 0;
        bool ok = len > 0 && i + (size_t) len <= s.size();
        for (int k = 1; ok && k < len; k++) {
            uint8_t cc = (uint8_t) s[i + k];
            if ((cc & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok || cp > 0x10FFFF) {
            out.push_back({0x110000u + c, c});
            i++;
        } else {
            out.push_back({cp, 0});
            i += (size_t) len;
        }
    }
    return out;
}

// GPT-2 byte-level alphabet: byte -> codepoint.
uint32_t byte_to_cp(uint8_t b) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        init = true;
        bool printable[256] = {};
        for (int i = '!'; i <= '~'; i++) printable[i] = true;
        for (int i = 0xA1; i <= 0xAC; i++) printable[i] = true;
        for (int i = 0xAE; i <= 0xFF; i++) printable[i] = true;
        int next = 256;
        for (int i = 0; i < 256; i++)
            table[i] = printable[i] ? (uint32_t) i : (uint32_t) next++;
    }
    return table[b];
}
int cp_to_byte(uint32_t cp) {
    for (int i = 0; i < 256; i++)
        if (byte_to_cp((uint8_t) i) == cp) return i;
    return -1;
}

// Minimal JSON scanner for the known tokenizer.json shape.
struct Scanner {
    const std::string & s;
    size_t i = 0;
    explicit Scanner(const std::string & str) : s(str) {}
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' ||
                                s[i] == '\r' || s[i] == '\t'))
            i++;
    }
    char peek() {
        ws();
        return i < s.size() ? s[i] : '\0';
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        i++;
    }
    bool consume(char c) {
        if (peek() == c) {
            i++;
            return true;
        }
        return false;
    }
    std::string string() {
        expect('"');
        std::string out;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i >= s.size()) fail("truncated escape");
            char e = s[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    auto hex4 = [&]() -> uint32_t {
                        if (i + 4 > s.size()) fail("truncated \\u");
                        uint32_t v = 0;
                        for (int k = 0; k < 4; k++) {
                            char h = s[i++];
                            v <<= 4;
                            if (h >= '0' && h <= '9') v |= (uint32_t) (h - '0');
                            else if (h >= 'a' && h <= 'f') v |= (uint32_t) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') v |= (uint32_t) (h - 'A' + 10);
                            else fail("bad \\u escape");
                        }
                        return v;
                    };
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() &&
                        s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2;
                        uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        expect('"');
        return out;
    }
    int64_t integer() {
        ws();
        size_t start = i;
        if (i < s.size() && s[i] == '-') i++;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        if (i == start) fail("expected number");
        return std::stoll(s.substr(start, i - start));
    }
    // Skip one JSON value of any shape.
    void skip_value() {
        char c = peek();
        if (c == '"') {
            string();
        } else if (c == '{') {
            i++;
            if (consume('}')) return;
            for (;;) {
                string();
                expect(':');
                skip_value();
                if (consume('}')) return;
                expect(',');
            }
        } else if (c == '[') {
            i++;
            if (consume(']')) return;
            for (;;) {
                skip_value();
                if (consume(']')) return;
                expect(',');
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']')
                i++;
        }
    }
};

// Unicode classes, exact for ASCII/Latin-1, approximate beyond.
bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == 0x0B || cp == 0x0C || cp == 0xA0 || cp == 0x202F ||
           cp == 0x3000 || (cp >= 0x2000 && cp <= 0x200A);
}
bool is_digit_cp(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    return (cp >= 0x660 && cp <= 0x669) || (cp >= 0x6F0 && cp <= 0x6F9) ||
           (cp >= 0x966 && cp <= 0x96F) || (cp >= 0xFF10 && cp <= 0xFF19);
}
bool is_mark_cp(uint32_t cp) {
    return (cp >= 0x300 && cp <= 0x36F) || (cp >= 0x483 && cp <= 0x489) ||
           (cp >= 0x591 && cp <= 0x5BD) || (cp >= 0x610 && cp <= 0x61A) ||
           (cp >= 0x64B && cp <= 0x65F) || cp == 0x670 ||
           (cp >= 0x6D6 && cp <= 0x6DC) || (cp >= 0x20D0 && cp <= 0x20F0) ||
           (cp >= 0xFE20 && cp <= 0xFE2F);
}
bool is_upper_cp(uint32_t cp) {  // Lu/Lt approximation
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) return true;
    if (cp >= 0x391 && cp <= 0x3A1) return true;
    if (cp >= 0x3A3 && cp <= 0x3AB) return true;
    if (cp >= 0x410 && cp <= 0x42F) return true;
    return false;
}
bool is_lower_cp(uint32_t cp) {  // Ll approximation
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp >= 0xE0 && cp <= 0xFE && cp != 0xF7) return true;
    if (cp == 0xFF || cp == 0xB5 || cp == 0xDF) return true;
    if (cp >= 0x3B1 && cp <= 0x3CB) return true;
    if (cp >= 0x430 && cp <= 0x44F) return true;
    return false;
}
bool is_letter_cp(uint32_t cp) {
    if (is_upper_cp(cp) || is_lower_cp(cp)) return true;
    if (cp < 0xAA) return false;
    if (is_digit_cp(cp) || is_space_cp(cp) || is_mark_cp(cp)) return false;
    // Punctuation / symbol / separator blocks are not letters.
    if (cp >= 0x2000 && cp <= 0x2FFF) return false;
    if (cp >= 0x3000 && cp <= 0x303F) return false;
    if (cp >= 0xFE30 && cp <= 0xFE6F) return false;
    if (cp >= 0xFF01 && cp <= 0xFF65) return false;
    if (cp >= 0x1F000) return false;
    if (cp == 0xD7 || cp == 0xF7) return false;
    // Latin-1 punctuation/symbols: « ¬ ® ° ± ² ³ ¶ · ¹ » ¼ ½ ¾ ¿
    if (cp == 0xAB || cp == 0xAC || cp == 0xAE || cp == 0xB0 ||
        cp == 0xB1 || cp == 0xB2 || cp == 0xB3 || cp == 0xB6 ||
        cp == 0xB7 || cp == 0xB9 || cp == 0xBB || cp == 0xBC ||
        cp == 0xBD || cp == 0xBE || cp == 0xBF)
        return false;
    return true;
}
// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}]:
// caseless letters (Lo/Lm) belong to both classes.
bool upper_class(uint32_t cp) {
    return is_mark_cp(cp) ||
           (is_letter_cp(cp) && !is_lower_cp(cp));
}
bool lower_class(uint32_t cp) {
    return is_mark_cp(cp) ||
           (is_letter_cp(cp) && !is_upper_cp(cp));
}

// Split into pre-tokenizer chunks (codepoint ranges), following
// the package regex alternatives in order.
std::vector<std::pair<size_t, size_t>> pretokenize(const std::vector<Cp> & cps) {
    std::vector<std::pair<size_t, size_t>> chunks;
    size_t n = cps.size(), i = 0;
    auto cp_at = [&](size_t k) { return cps[k].cp; };
    while (i < n) {
        size_t start = i;
        // Alternatives 1 and 2: optional single non-letter/digit
        // prefix (not CR/LF), then an upper/lower letter run.
        {
            size_t j = i;
            if (j < n && cp_at(j) != '\r' && cp_at(j) != '\n' &&
                !is_letter_cp(cp_at(j)) && !is_digit_cp(cp_at(j)) &&
                cp_at(j) < 0x110000)
                j++;
            size_t k = j;
            while (k < n && upper_class(cp_at(k))) k++;
            size_t m = k;
            while (m < n && lower_class(cp_at(m))) m++;
            if (m > k) {  // alt 1: upper* lower+
                chunks.push_back({start, m});
                i = m;
                continue;
            }
            if (k > j) {  // alt 2: upper+ lower*
                chunks.push_back({start, k});
                i = k;
                continue;
            }
        }
        uint32_t cp = cp_at(i);
        if (is_digit_cp(cp)) {  // alt 3: single digit
            chunks.push_back({i, i + 1});
            i++;
            continue;
        }
        // Alt 4: optional space, punctuation run, then [\r\n/]*
        {
            size_t j = i;
            if (j < n && cp_at(j) == ' ') j++;
            size_t k = j;
            while (k < n && !is_space_cp(cp_at(k)) &&
                   !is_letter_cp(cp_at(k)) && !is_digit_cp(cp_at(k)))
                k++;
            if (k > j) {
                while (k < n && (cp_at(k) == '\r' || cp_at(k) == '\n' ||
                                 cp_at(k) == '/'))
                    k++;
                chunks.push_back({start, k});
                i = k;
                continue;
            }
        }
        // Alt 5: \s*[\r\n]+
        {
            size_t j = i;
            while (j < n && is_space_cp(cp_at(j)) && cp_at(j) != '\r' &&
                   cp_at(j) != '\n')
                j++;
            size_t k = j;
            while (k < n && (cp_at(k) == '\r' || cp_at(k) == '\n')) k++;
            if (k > j) {
                chunks.push_back({start, k});
                i = k;
                continue;
            }
        }
        // Alt 6/7: whitespace run; \s+(?!\S) keeps the last space
        // for the next chunk when more text follows.
        {
            size_t j = i;
            while (j < n && is_space_cp(cp_at(j))) j++;
            if (j > i) {
                size_t end = (j < n && j - i > 1) ? j - 1 : j;
                chunks.push_back({start, end});
                i = end;
                continue;
            }
        }
        // Fallback: one codepoint (invalid byte etc.).
        chunks.push_back({i, i + 1});
        i++;
    }
    return chunks;
}

}  // namespace

Tokenizer Tokenizer::load(const std::string & path) {
    std::string text = read_file(path);
    Tokenizer tok;

    // added_tokens: [{id, content, ..., special}, ...]
    size_t at = text.find("\"added_tokens\"");
    if (at != std::string::npos) {
        Scanner sc(text);
        sc.i = text.find('[', at);
        if (sc.i == std::string::npos) fail("added_tokens not an array");
        sc.i++;
        while (!sc.consume(']')) {
            sc.expect('{');
            int64_t id = -1;
            bool special = false;
            while (!sc.consume('}')) {
                std::string key = sc.string();
                sc.expect(':');
                if (key == "id") id = sc.integer();
                else if (key == "special") {
                    sc.ws();
                    special = text.compare(sc.i, 4, "true") == 0;
                    sc.skip_value();
                } else sc.skip_value();
                sc.consume(',');
            }
            if (id >= 0 && special) tok.special_ids_.insert(id);
            sc.consume(',');
        }
    }

    size_t model = text.find("\"model\"");
    if (model == std::string::npos) fail("no model section");

    size_t vpos = text.find("\"vocab\"", model);
    if (vpos == std::string::npos) fail("no vocab");
    {
        Scanner sc(text);
        sc.i = text.find('{', vpos);
        if (sc.i == std::string::npos) fail("vocab not an object");
        sc.i++;
        int64_t max_id = -1;
        std::vector<std::pair<std::string, int64_t>> entries;
        while (!sc.consume('}')) {
            std::string token = sc.string();
            sc.expect(':');
            int64_t id = sc.integer();
            entries.push_back({token, id});
            max_id = std::max(max_id, id);
            sc.consume(',');
        }
        if (entries.empty() || max_id < 0) fail("empty vocab");
        if (max_id > 4000000) fail("vocab id out of range");
        tok.id_to_token_.assign((size_t) max_id + 1, "");
        tok.vocab_.reserve(entries.size() * 2);
        for (auto & e : entries) {
            if (e.second < 0) fail("negative vocab id");
            if (e.first.empty()) fail("empty vocab token");
            if (!tok.id_to_token_[(size_t) e.second].empty())
                fail("duplicate vocab id");
            if (tok.vocab_.count(e.first)) fail("duplicate vocab token");
            tok.vocab_[e.first] = e.second;
            tok.id_to_token_[(size_t) e.second] = e.first;
        }
        for (auto & t : tok.id_to_token_)
            if (t.empty()) fail("vocab id hole");
    }

    size_t mpos = text.find("\"merges\"", model);
    if (mpos == std::string::npos) fail("no merges");
    {
        Scanner sc(text);
        sc.i = text.find('[', mpos);
        if (sc.i == std::string::npos) fail("merges not an array");
        sc.i++;
        int32_t rank = 0;
        tok.merge_rank_.reserve(1 << 19);
        while (!sc.consume(']')) {
            std::string a, b;
            if (sc.peek() == '[') {
                sc.i++;
                a = sc.string();
                sc.expect(',');
                b = sc.string();
                sc.expect(']');
            } else {
                std::string both = sc.string();
                size_t sp = both.find(' ');
                if (sp == std::string::npos) fail("bad merge entry");
                a = both.substr(0, sp);
                b = both.substr(sp + 1);
            }
            tok.merge_rank_[a + '\x1f' + b] = rank++;
            sc.consume(',');
        }
        if (rank == 0) fail("empty merges");
    }
    return tok;
}

std::vector<int64_t> Tokenizer::encode(const std::string & text) const {
    std::vector<Cp> cps = decode_utf8(text);
    std::vector<int64_t> out;
    for (auto chunk : pretokenize(cps)) {
        // Chunk bytes -> byte-level symbols (one per byte).
        std::vector<std::string> syms;
        for (size_t k = chunk.first; k < chunk.second; k++) {
            std::string bytes;
            if (cps[k].cp >= 0x110000) bytes += (char) cps[k].raw;
            else append_utf8(bytes, cps[k].cp);
            for (uint8_t b : bytes) {
                std::string sym;
                append_utf8(sym, byte_to_cp(b));
                syms.push_back(sym);
            }
        }
        // BPE: repeatedly merge the lowest-rank adjacent pair.
        // Linked list + priority queue, so a long spaceless chunk
        // does not rescan every pair after every merge.
        if (syms.size() > 1) {
            size_t m = syms.size();
            std::vector<int64_t> prev(m), next(m);
            std::vector<char> alive(m, 1);
            for (size_t k = 0; k < m; k++) {
                prev[k] = (int64_t) k - 1;
                next[k] = k + 1 < m ? (int64_t) k + 1 : -1;
            }
            using Item = std::pair<int32_t, size_t>;  // rank, left
            std::priority_queue<Item, std::vector<Item>,
                                std::greater<Item>> pq;
            auto pair_rank = [&](size_t a, size_t b) -> int32_t {
                auto it = merge_rank_.find(syms[a] + '\x1f' + syms[b]);
                return it == merge_rank_.end() ? -1 : it->second;
            };
            for (size_t k = 0; k + 1 < m; k++) {
                int32_t r = pair_rank(k, k + 1);
                if (r >= 0) pq.push({r, k});
            }
            while (!pq.empty()) {
                auto [rank, a] = pq.top();
                pq.pop();
                if (!alive[a] || next[a] < 0) continue;
                size_t b = (size_t) next[a];
                if (!alive[b] || pair_rank(a, b) != rank) continue;
                syms[a] += syms[b];
                alive[b] = 0;
                next[a] = next[b];
                if (next[a] >= 0) prev[(size_t) next[a]] = (int64_t) a;
                if (prev[a] >= 0) {
                    int32_t r = pair_rank((size_t) prev[a], a);
                    if (r >= 0) pq.push({r, (size_t) prev[a]});
                }
                if (next[a] >= 0) {
                    int32_t r = pair_rank(a, (size_t) next[a]);
                    if (r >= 0) pq.push({r, a});
                }
            }
            std::vector<std::string> merged;
            for (size_t k = 0; k < m; k++)
                if (alive[k]) merged.push_back(syms[k]);
            syms = merged;
        }
        for (auto & sym : syms) {
            auto it = vocab_.find(sym);
            if (it != vocab_.end()) {
                out.push_back(it->second);
            } else {
                // Byte fallback: every byte-level symbol is in the
                // vocab of a byte-level BPE; if a merged symbol is
                // missing, emit its bytes one by one.
                for (Cp c : decode_utf8(sym)) {
                    std::string one;
                    append_utf8(one, c.cp);
                    auto it2 = vocab_.find(one);
                    if (it2 == vocab_.end())
                        fail("symbol not in vocab");
                    out.push_back(it2->second);
                }
            }
        }
    }
    return out;
}

std::string Tokenizer::decode_one(int64_t id, bool skip_special) const {
    if (id < 0 || id >= (int64_t) id_to_token_.size()) return "";
    if (skip_special && is_special(id)) return "";
    const std::string & token = id_to_token_[(size_t) id];
    std::string out;
    for (Cp c : decode_utf8(token)) {
        int b = c.cp < 0x110000 ? cp_to_byte(c.cp) : -1;
        if (b >= 0) out += (char) b;
        else append_utf8(out, c.cp);  // special-token literal text
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int64_t> & ids,
                              bool skip_special) const {
    std::string out;
    for (int64_t id : ids) out += decode_one(id, skip_special);
    return out;
}

}  // namespace tucy
