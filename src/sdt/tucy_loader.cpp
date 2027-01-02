#include "tucy_loader.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tucy {
namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tucy loader: " + msg);
}

uint64_t mul64(uint64_t a, uint64_t b, const char * what) {
    __uint128_t r = (__uint128_t) a * b;
    if (r > UINT64_MAX) fail(std::string("overflow in ") + what);
    return (uint64_t) r;
}

// ---- minimal JSON parser (manifest only) ----
struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json * find(const char * key) const {
        for (auto & kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct Parser {
    const char * p;
    const char * end;
    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    char peek() { ws(); return p < end ? *p : '\0'; }
    void expect(char c) { if (peek() != c) fail("bad manifest json"); ++p; }
    Json value() {
        char c = peek();
        if (c == '{') {
            Json j; j.type = Json::Obj; ++p;
            if (peek() == '}') { ++p; return j; }
            for (;;) {
                Json k = value();
                if (k.type != Json::Str) fail("bad manifest key");
                expect(':');
                j.obj.emplace_back(k.str, value());
                if (peek() == ',') { ++p; continue; }
                expect('}');
                return j;
            }
        }
        if (c == '[') {
            Json j; j.type = Json::Arr; ++p;
            if (peek() == ']') { ++p; return j; }
            for (;;) {
                j.arr.push_back(value());
                if (peek() == ',') { ++p; continue; }
                expect(']');
                return j;
            }
        }
        if (c == '"') {
            Json j; j.type = Json::Str; ++p;
            while (p < end && *p != '"') {
                if (*p == '\\') {
                    ++p;
                    if (p >= end) fail("bad manifest string");
                    switch (*p) {
                        case 'n': j.str += '\n'; break;
                        case 't': j.str += '\t'; break;
                        case 'r': j.str += '\r'; break;
                        case 'u': {
                            if (end - p < 5) fail("bad manifest unicode");
                            unsigned v = 0;
                            for (int i = 1; i <= 4; ++i) {
                                char h = p[i]; v <<= 4;
                                v += (h >= '0' && h <= '9') ? h - '0'
                                   : (h >= 'a' && h <= 'f') ? h - 'a' + 10
                                   : (h >= 'A' && h <= 'F') ? h - 'A' + 10 : 0;
                            }
                            p += 4;
                            if (v < 0x80) j.str += (char) v;
                            else if (v < 0x800) {
                                j.str += (char) (0xC0 | (v >> 6));
                                j.str += (char) (0x80 | (v & 0x3F));
                            } else {
                                j.str += (char) (0xE0 | (v >> 12));
                                j.str += (char) (0x80 | ((v >> 6) & 0x3F));
                                j.str += (char) (0x80 | (v & 0x3F));
                            }
                            break;
                        }
                        default: j.str += *p; break;
                    }
                    ++p;
                } else {
                    j.str += *p++;
                }
            }
            expect('"');
            return j;
        }
        if (c == 't' || c == 'f' || c == 'n') {
            Json j; j.type = (c == 'n') ? Json::Null : Json::Bool;
            while (p < end && *p >= 'a' && *p <= 'z') ++p;
            return j;
        }
        char * e = nullptr;
        Json j; j.type = Json::Num;
        j.num = std::strtod(p, &e);
        if (e == p) fail("bad manifest number");
        p = e;
        return j;
    }
};

int64_t j_int(const Json & o, const char * key, const std::string & name) {
    const Json * v = o.find(key);
    if (!v || v->type != Json::Num) fail("missing " + std::string(key) + " for " + name);
    return (int64_t) v->num;
}
std::string j_str(const Json & o, const char * key, const std::string & name) {
    const Json * v = o.find(key);
    if (!v || v->type != Json::Str) fail("missing " + std::string(key) + " for " + name);
    return v->str;
}

// ---- SHA-256 (FIPS 180-4) ----
struct Sha256 {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                     0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint64_t len = 0;
    uint8_t buf[64];
    size_t buflen = 0;
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t) p[4*i] << 24) | ((uint32_t) p[4*i+1] << 16) |
                   ((uint32_t) p[4*i+2] << 8) | p[4*i+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const uint8_t * p, size_t n) {
        len += n;
        while (n) {
            size_t take = 64 - buflen < n ? 64 - buflen : n;
            std::memcpy(buf + buflen, p, take);
            buflen += take; p += take; n -= take;
            if (buflen == 64) { block(buf); buflen = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buflen != 56) update(&zero, 1);
        uint8_t lb[8];
        for (int i = 0; i < 8; ++i) lb[i] = (uint8_t) (bits >> (56 - 8*i));
        // feed length without counting it
        for (int i = 0; i < 8; ++i) {
            buf[buflen++] = lb[i];
            if (buflen == 64) { block(buf); buflen = 0; }
        }
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8*i, 9, "%08x", h[i]);
        return std::string(out, 64);
    }
};

std::string sha256_hex(const uint8_t * p, size_t n) {
    Sha256 s; s.update(p, n); return s.hex();
}

// ---- fp16 helpers (same rounding as converter) ----
float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            float f = (float) frac * 5.960464477539063e-08f;  // 2^-24
            if (sign) f = -f;
            return f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((uint32_t) (exp - 15 + 127) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000;
    int exp = (int) ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t frac = bits & 0x7FFFFF;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00 | (frac ? 0x200 : 0));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        frac |= 0x800000;
        int shift = 14 - exp;
        uint32_t half = 1u << (shift - 1);
        uint32_t lsb = (frac >> shift) & 1;
        uint32_t rounded = (frac + half - 1 + lsb) >> shift;
        return (uint16_t) (sign | rounded);
    }
    uint32_t lsb = (frac >> 13) & 1;
    uint32_t rounded = frac + 0xFFF + lsb;
    if (rounded & 0x800000) { rounded = 0; ++exp; if (exp >= 31) return (uint16_t) (sign | 0x7C00); }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (rounded >> 13));
}

// Canonical nibble layout, identical to sdt-convert pack_nibble_canon.
void pack_nibble_canon(const uint8_t * codes128, uint8_t * out) {
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 16; ++i)
            out[k*16 + i] = (uint8_t) (codes128[k*32 + i] |
                                       (codes128[k*32 + 16 + i] << 4));
}
void unpack_nibble_canon(const uint8_t * in, uint8_t * codes128) {
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 16; ++i) {
            codes128[k*32 + i] = in[k*16 + i] & 0xF;
            codes128[k*32 + 16 + i] = in[k*16 + i] >> 4;
        }
}

// Exact packed dual: two ternary planes, 5 trits per byte per
// plane (digit d in {0,1,2} for trit d-1, first trit least
// significant: byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4 <= 242),
// row-rounded, then fp16 gp pairs (a1,a2 per group128), then
// fp16 beta per row. Same values as the N9 nibble form.
uint64_t dual_plane_row_bytes(int64_t cols) {
    return (uint64_t) ((cols + 4) / 5);
}
void pack_trit_plane(const uint8_t * digits, int64_t cols,
                     uint8_t * out) {
    uint64_t rb = dual_plane_row_bytes(cols);
    for (uint64_t i = 0; i < rb; i++) {
        int v = 0, mul = 1;
        for (int k = 0; k < 5; k++) {
            int64_t j = (int64_t) i * 5 + k;
            int d = j < cols ? digits[j] : 1;  // pad trit 0
            v += d * mul;
            mul *= 3;
        }
        out[i] = (uint8_t) v;
    }
}
void unpack_trit_plane(const uint8_t * in, int64_t cols,
                       int8_t * out) {
    // 243-entry digit table, built once; byte > 242 never occurs
    // in loader-produced resident (codes validated <= 8).
    static int8_t tab[243][5];
    static bool init = [] {
        for (int v = 0; v < 243; v++) {
            int x = v;
            for (int k = 0; k < 5; k++) {
                tab[v][k] = (int8_t) (x % 3 - 1);
                x /= 3;
            }
        }
        return true;
    }();
    (void) init;
    uint64_t rb = dual_plane_row_bytes(cols);
    for (uint64_t i = 0; i < rb; i++) {
        if (in[i] > 242) fail("dual packed trit byte > 242");
        uint8_t b = in[i];
        int64_t base = (int64_t) i * 5;
        int64_t n = std::min<int64_t>(5, cols - base);
        if (n == 5) std::memcpy(out + base, tab[b], 5);
        else for (int64_t k = 0; k < n; k++) out[base + k] = tab[b][k];
    }
}

// Byte rANS, 14-bit freq (sum 16384), 4 contiguous streams, each
// stream: u32 state, u32 byte len, renorm bytes forward. This is
// the Tucy export format; it differs from the GGUF v4 entropy
// section (4096 freq, single stream) and must not be conflated.
//
// Streaming form: symbols are produced group by group straight
// into the caller's resident block, so a 402M-code vocab tensor
// never materializes a codes buffer beside the resident arena.
struct RansDecoder {
    const uint8_t * in = nullptr;
    size_t in_len = 0;
    size_t pos = 0;        // next stream header offset in `in`
    size_t symbol = 0;     // symbols produced so far
    size_t n_symbols = 0;
    int stream = -1;
    size_t stream_end = 0; // symbol index where current stream ends
    uint32_t x = 0;
    const uint8_t * bytes = nullptr;
    size_t len = 0, bp = 0;
    uint32_t freq[256] = {0};
    uint32_t cum[257] = {0};
    uint8_t slot2sym[16384];
    std::string name;

    RansDecoder(const uint8_t * in_, size_t in_len_,
                const std::vector<uint16_t> & freq_, int alphabet,
                size_t n_symbols_, const std::string & name_)
        : in(in_), in_len(in_len_), n_symbols(n_symbols_),
          name(name_) {
        if ((int) freq_.size() != alphabet)
            fail("freq size for " + name);
        for (int i = 0; i < alphabet; ++i) {
            freq[i] = freq_[i];
            cum[i+1] = cum[i] + freq_[i];
            if (cum[i+1] > 16384) fail("freq sum for " + name);
            for (uint32_t j = cum[i]; j < cum[i+1]; ++j)
                slot2sym[j] = (uint8_t) i;
        }
        if (cum[alphabet] != 16384) fail("freq sum for " + name);
    }
    void next_stream() {
        stream++;
        if (stream >= 4) fail("rans streams for " + name);
        if (stream > 0 && bp != len)
            fail("rans stream not fully consumed for " + name);
        stream_end = n_symbols * (size_t) (stream + 1) / 4;
        if (pos + 8 > in_len) fail("rans stream header for " + name);
        std::memcpy(&x, in + pos, 4);
        uint32_t len32;
        std::memcpy(&len32, in + pos + 4, 4);
        len = len32;
        pos += 8;
        if (pos + len > in_len) fail("rans stream bytes for " + name);
        bytes = in + pos;
        bp = 0;
        pos += len;
    }
    // Produce up to `want` symbols into out; returns the count
    // (0 only when all n_symbols are done).
    size_t decode(uint8_t * out, size_t want) {
        size_t done = 0;
        const uint32_t kL = 1u << 23;
        while (done < want && symbol < n_symbols) {
            if (symbol >= stream_end) next_stream();
            size_t take = std::min(want - done, stream_end - symbol);
            for (size_t i = 0; i < take; ++i) {
                uint32_t slot = x & 16383;
                uint8_t sym = slot2sym[slot];
                out[done++] = sym;
                symbol++;
                x = freq[sym] * (x >> 14) + (slot - cum[sym]);
                while (x < kL) {
                    if (bp >= len) fail("rans underrun for " + name);
                    x = (x << 8) | bytes[bp++];
                }
            }
        }
        return done;
    }
    void finish() {
        if (symbol != n_symbols) fail("rans short for " + name);
        // Streams with zero symbols still have headers to consume
        // and validate (tiny tensors: n_symbols < 4).
        while (stream < 3) next_stream();
        if (bp != len)
            fail("rans stream not fully consumed for " + name);
        if (pos != in_len) fail("rans trailing bytes for " + name);
    }
};

struct File {
    const uint8_t * data = nullptr;  // mmap, not owned copy
    size_t size = 0;
    uint64_t payload = 0;  // offset of payload start
    const uint8_t * slice(uint64_t off, uint64_t len, const std::string & name) const {
        __uint128_t end = (__uint128_t) payload + off + len;
        if (end > size) fail("payload outside file for " + name);
        return data + payload + off;
    }
};

}  // namespace

namespace {

// Execution-order key for the resident arena layout. Lower runs
// earlier in a loop2 decode token. Conditioning heads go last:
// after precompute they are dropped, and their arena tail pages
// are returned to the OS.
int64_t layer_of(const std::string & name) {
    const std::string pre = "model.layers.";
    if (name.compare(0, pre.size(), pre) != 0) return -1;
    size_t i = pre.size();
    if (i >= name.size() || name[i] < '0' || name[i] > '9') return -1;
    int64_t v = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        if (v > 100000) return -1;
        v = v * 10 + (name[i++] - '0');
    }
    return i < name.size() && name[i] == '.' ? v : -1;
}
bool contains(const std::string & s, const char * sub) {
    return s.find(sub) != std::string::npos;
}
int64_t execution_rank(const std::string & name) {
    if (name == "model.embed_tokens.weight") return 0;
    if (name == "lm_head.weight") return 800000;
    if (name == "model.norm_f.weight") return 790000;
    if (contains(name, "loop_conditioning.gamma_head") ||
        contains(name, "loop_conditioning.beta_head") ||
        contains(name, "loop_conditioning.gate_head") ||
        contains(name, "loop_conditioning.adapter_gate"))
        return 950000 + layer_of(name);
    if (contains(name, "model.loop_conditioner")) return 900000;
    int64_t layer = layer_of(name);
    if (layer >= 0) {
        // Within a layer, in run_layer order: norm, adapter,
        // mixer projections, conv, a/b, z/out, down/o.
        int sub = 50;
        if (contains(name, ".norm.weight")) sub = 0;
        else if (contains(name, "down_proj") &&
                 contains(name, "loop_conditioning")) sub = 1;
        else if (contains(name, "up_proj") &&
                 contains(name, "loop_conditioning")) sub = 2;
        else if (contains(name, "mixer.up_proj")) sub = 3;
        else if (contains(name, "mixer.v_proj")) sub = 3;
        else if (contains(name, "mixer.q_proj")) sub = 4;
        else if (contains(name, "mixer.k_proj")) sub = 5;
        else if (contains(name, "mixer.conv1d")) sub = 6;
        else if (contains(name, "mixer.a_proj")) sub = 7;
        else if (contains(name, "mixer.b_proj")) sub = 8;
        else if (contains(name, "mixer.A_log")) sub = 9;
        else if (contains(name, "mixer.dt_bias")) sub = 10;
        else if (contains(name, "mixer.z_proj")) sub = 11;
        else if (contains(name, "mixer.norm")) sub = 12;
        else if (contains(name, "mixer.out_proj")) sub = 13;
        else if (contains(name, "mixer.down_proj")) sub = 13;
        else if (contains(name, "mixer.o_proj")) sub = 13;
        return 1000 + layer * 100 + sub;
    }
    if (contains(name, "model.loop_seam") ||
        contains(name, "model.state_update"))
        return 700000;
    return 500000;
}

size_t page_size() {
    long ps = ::sysconf(_SC_PAGESIZE);
    return ps > 0 ? (size_t) ps : 4096;
}
// Drop the interior full pages of [p, p+n) from the working set.
// Edge pages are kept: they may hold a neighbour's bytes. For the
// read-only file mapping this only forces a refault from disk if
// a later segment shares the page; for the anonymous arena it
// returns the pages to the OS.
void drop_interior_pages(const void * p, size_t n) {
#if defined(__linux__) || defined(__APPLE__)
    size_t ps = page_size();
    uintptr_t begin = (uintptr_t) p;
    uintptr_t end = begin + n;
    uintptr_t a = (begin + ps - 1) & ~(uintptr_t) (ps - 1);
    uintptr_t b = end & ~(uintptr_t) (ps - 1);
    if (b > a) ::madvise((void *) a, (size_t) (b - a), MADV_DONTNEED);
#else
    (void) p; (void) n;
#endif
}

struct Plan {
    const Json * entry = nullptr;
    Tensor tensor;
    uint64_t resident_size = 0;
    size_t manifest_index = 0;
};

}  // namespace

void Model::release_resident(Tensor & t) {
    if (arena && t.arena_offset != UINT64_MAX &&
        t.resident.view == arena + t.arena_offset)
        drop_interior_pages(t.resident.view, t.resident.view_size);
    t.resident.clear();
    t.arena_offset = UINT64_MAX;
}

Model load(const std::string & path, bool keep,
           bool dual_packed) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + path);
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        fail("file too small");
    }
    void * map = ::mmap(nullptr, (size_t) st.st_size, PROT_READ,
                        MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) fail("mmap failed");
    struct Unmap {
        void * p; size_t n;
        ~Unmap() { ::munmap(p, n); }
    } unmap{map, (size_t) st.st_size};
    File file;
    file.data = (const uint8_t *) map;
    file.size = (size_t) st.st_size;
    if (std::memcmp(file.data, "TUCYSDT1", 8) != 0) fail("bad magic");
    uint64_t mlen;
    std::memcpy(&mlen, file.data + 8, 8);
    if (16 + mlen > file.size) fail("manifest outside file");
    Parser parser{(const char *) file.data + 16,
                  (const char *) file.data + 16 + mlen};
    Json manifest = parser.value();
    file.payload = 16 + mlen;

    Model model;
    model.format = j_str(manifest, "format", "<manifest>");
    if (model.format != "tucy-elastic-rest-rans-v3")
        fail("unknown format " + model.format);
    model.params = j_int(manifest, "params", "<manifest>");
    model.group = j_int(manifest, "group", "<manifest>");
    if (model.group != 128) fail("group is not 128");

    const Json * entries = manifest.find("entries");
    const Json * rest = manifest.find("rest");
    if (!entries || entries->type != Json::Arr ||
        !rest || rest->type != Json::Arr) fail("manifest entries/rest missing");

    // Metadata pre-pass: kind and resident size per tensor, so
    // the arena is allocated once at its final size and every
    // tensor transcodes straight into its execution-order slot.
    std::vector<Plan> plans;
    auto plan_entry = [&](const Json & e) {
        Plan plan;
        plan.entry = &e;
        plan.manifest_index = plans.size();
        Tensor & t = plan.tensor;
        t.name = j_str(e, "name", "<entry>");
        t.scheme = j_str(e, "scheme", t.name);
        const Json * shape = e.find("shape");
        if (!shape || shape->type != Json::Arr || shape->arr.empty())
            fail("bad shape for " + t.name);
        uint64_t n = 1;
        for (auto & d : shape->arr) {
            if (d.type != Json::Num || d.num <= 0)
                fail("bad shape for " + t.name);
            t.shape.push_back((int64_t) d.num);
            n = mul64(n, (uint64_t) d.num, "shape");
        }
        t.n_codes = n;
        uint64_t groups = (n + 127) / 128;
        if (t.scheme == "raw") {
            if (j_str(e, "dtype", t.name) != "torch.bfloat16")
                fail("raw dtype for " + t.name);
            uint64_t len = (uint64_t) j_int(e, "len", t.name);
            if (len != mul64(n, 2, "raw len"))
                fail("raw len for " + t.name);
            t.kind = Kind::RawBf16;
            plan.resident_size = len;
        } else if (t.scheme == "dual_gptq") {
            int alpha = (int) j_int(e, "alpha", t.name);
            if (alpha != 9 || t.shape.size() != 2 || t.shape[1] % 128 != 0)
                fail("dual shape/alpha for " + t.name);
            uint64_t beta_len = (uint64_t) j_int(e, "beta_len", t.name);
            if (beta_len != (uint64_t) t.shape[0] * 2)
                fail("beta_len for " + t.name);
            t.kind = Kind::N9;
            t.dual_packed = dual_packed;
            plan.resident_size = dual_packed
                ? dual_packed_resident_bytes(t.shape[0], t.shape[1])
                : mul64(groups, 68, "n9 resident") + beta_len;
        } else if (t.scheme == "int4_gptq" ||
                   t.scheme == "int4_vocab" ||
                   t.scheme == "rest_int4") {
            int alpha = (int) j_int(e, "alpha", t.name);
            if (alpha != 16 || n % 128 != 0)
                fail("int4 shape/alpha for " + t.name);
            t.kind = Kind::I4;
            plan.resident_size = mul64(groups, 68, "i4 resident");
        } else if (t.scheme == "rest_int8") {
            int alpha = (int) j_int(e, "alpha", t.name);
            if (alpha != 256) fail("rest_int8 alpha for " + t.name);
            if (t.shape.size() >= 2 && n % 128 == 0) {
                t.kind = Kind::I8;
                plan.resident_size = mul64(groups, 132, "i8 resident");
            } else {
                t.kind = Kind::F32;
                plan.resident_size = mul64(n, 4, "f32 resident");
            }
        } else {
            fail("unknown scheme " + t.scheme + " for " + t.name);
        }
        t.resident_bytes = plan.resident_size;
        model.resident_bytes += plan.resident_size;
        plans.push_back(std::move(plan));
    };
    for (auto & e : entries->arr) plan_entry(e);
    for (auto & e : rest->arr) plan_entry(e);

    std::stable_sort(plans.begin(), plans.end(),
                     [](const Plan & a, const Plan & b) {
        int64_t ra = execution_rank(a.tensor.name);
        int64_t rb = execution_rank(b.tensor.name);
        if (ra != rb) return ra < rb;
        return a.manifest_index < b.manifest_index;
    });

    if (keep) {
        uint64_t offset = 0;
        for (auto & plan : plans) {
            offset = (offset + 127) & ~uint64_t(127);
            plan.tensor.arena_offset = offset;
            if (plan.resident_size > UINT64_MAX - offset)
                fail("resident arena overflow");
            offset += plan.resident_size;
        }
        // A resident arena larger than the file by orders of
        // magnitude is a corrupt manifest, not a model: fail
        // before mmap. Real ratio is ~1.14.
        if (offset > file.size * 4 + (64ull << 20))
            fail("resident arena implausible for file size");
        model.arena_bytes = offset;
        size_t ps = page_size();
        size_t map_size = (size_t) ((offset + ps - 1) & ~(uint64_t) (ps - 1));
        if (map_size == 0) map_size = ps;
        void * arena = ::mmap(nullptr, map_size, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (arena == MAP_FAILED) fail("weight arena mmap failed");
#if defined(MADV_HUGEPAGE)
        // Best effort only; absence of huge pages is not an error.
        ::madvise(arena, map_size, MADV_HUGEPAGE);
#endif
        model.arena = (uint8_t *) arena;
        model.arena_owner = std::shared_ptr<void>(
            arena, [map_size](void * p) { ::munmap(p, map_size); });
    }

    for (auto & plan : plans) {
        const Json & e = *plan.entry;
        Tensor & t = plan.tensor;
        uint8_t * dest = keep ? model.arena + t.arena_offset : nullptr;
        if (keep) t.resident.set_view(dest, (size_t) plan.resident_size);

        if (t.scheme == "raw") {
            uint64_t off = (uint64_t) j_int(e, "offset", t.name);
            const uint8_t * raw =
                file.slice(off, plan.resident_size, t.name);
            if (sha256_hex(raw, (size_t) plan.resident_size) !=
                    j_str(e, "sha256", t.name))
                fail("raw sha256 mismatch for " + t.name);
            if (dest) std::memcpy(dest, raw, (size_t) plan.resident_size);
            drop_interior_pages(raw, (size_t) plan.resident_size);
            model.tensors.push_back(std::move(t));
            continue;
        }

        int alpha = (int) j_int(e, "alpha", t.name);
        const Json * freqj = e.find("freq");
        if (!freqj || freqj->type != Json::Arr) fail("freq for " + t.name);
        std::vector<uint16_t> freq;
        for (auto & v : freqj->arr) {
            if (v.type != Json::Num || v.num < 0 || v.num > 16384)
                fail("freq value for " + t.name);
            freq.push_back((uint16_t) v.num);
        }
        uint64_t rans_off = (uint64_t) j_int(e, "rans_offset", t.name);
        uint64_t rans_len = (uint64_t) j_int(e, "rans_len", t.name);
        uint64_t gp_off = (uint64_t) j_int(e, "gp_offset", t.name);
        uint64_t gp_len = (uint64_t) j_int(e, "gp_len", t.name);
        const uint8_t * rans = file.slice(rans_off, rans_len, t.name);
        const uint8_t * gp = file.slice(gp_off, gp_len, t.name);
        uint64_t n = t.n_codes;
        uint64_t groups = (n + 127) / 128;
        if (gp_len != mul64(groups, 4, "gp len"))
            fail("gp_len for " + t.name);
        auto gp16 = [&](uint64_t g, int which) {
            uint16_t v;
            std::memcpy(&v, gp + g * 4 + which * 2, 2);
            return v;
        };
        const uint8_t * beta = nullptr;
        uint64_t beta_len = 0;
        if (t.kind == Kind::N9) {
            uint64_t beta_off = (uint64_t) j_int(e, "beta_offset", t.name);
            beta_len = (uint64_t) j_int(e, "beta_len", t.name);
            beta = file.slice(beta_off, beta_len, t.name);
        }

        // One pass: decode a 128-code group, hash it, pack it
        // into the final arena block. No codes buffer, no second
        // resident copy.
        RansDecoder decoder(rans, (size_t) rans_len, freq, alpha,
                            (size_t) n, t.name);
        Sha256 hash;
        uint8_t codes[128];
        // Dual-packed: one row of codes buffered to pack the
        // two trit planes (5 trits/byte crosses group edges).
        std::vector<uint8_t> rowbuf, d1, d2;
        if (dest && t.dual_packed) {
            rowbuf.resize((size_t) t.shape[1]);
            d1.resize((size_t) t.shape[1]);
            d2.resize((size_t) t.shape[1]);
        }
        for (uint64_t g = 0; g < groups; ++g) {
            size_t want = (size_t) std::min<uint64_t>(128, n - g * 128);
            size_t got = decoder.decode(codes, want);
            if (got != want) fail("rans short group for " + t.name);
            hash.update(codes, want);
            if (t.kind == Kind::N9) {
                for (size_t j = 0; j < want; ++j)
                    if (codes[j] > 8) fail("dual code range for " + t.name);
                uint16_t a1 = gp16(g, 0), a2 = gp16(g, 1);
                if (!std::isfinite(fp16_to_fp32(a1)) ||
                    !std::isfinite(fp16_to_fp32(a2)))
                    fail("dual gp not finite for " + t.name);
                if (dest && t.dual_packed) {
                    int64_t cols = t.shape[1];
                    uint64_t rb = dual_plane_row_bytes(cols);
                    uint64_t gpr = (uint64_t) cols / 128;
                    uint8_t * gpd = dest + 2 * (uint64_t) t.shape[0] * rb;
                    std::memcpy(gpd + g * 4, &a1, 2);
                    std::memcpy(gpd + g * 4 + 2, &a2, 2);
                    std::memcpy(rowbuf.data() + (g % gpr) * 128,
                                codes, want);
                    if ((g + 1) % gpr == 0) {
                        uint64_t row = g / gpr;
                        for (int64_t j = 0; j < cols; j++) {
                            d1[(size_t) j] =
                                (uint8_t) (rowbuf[(size_t) j] / 3);
                            d2[(size_t) j] =
                                (uint8_t) (rowbuf[(size_t) j] % 3);
                        }
                        pack_trit_plane(d1.data(), cols,
                                        dest + row * rb);
                        pack_trit_plane(d2.data(), cols,
                                        dest + (uint64_t) t.shape[0] * rb
                                            + row * rb);
                    }
                } else if (dest) {
                    uint8_t * blk = dest + g * 68;
                    pack_nibble_canon(codes, blk);
                    std::memcpy(blk + 64, &a1, 2);
                    std::memcpy(blk + 66, &a2, 2);
                }
            } else if (t.kind == Kind::I4) {
                for (size_t j = 0; j < want; ++j)
                    if (codes[j] > 15)
                        fail("int4 code range for " + t.name);
                float mn = fp16_to_fp32(gp16(g, 0));
                float scale = fp16_to_fp32(gp16(g, 1));
                if (!std::isfinite(mn) || !std::isfinite(scale) ||
                    scale < 0)
                    fail("int4 gp for " + t.name);
                if (dest) {
                    uint8_t * blk = dest + g * 68;
                    pack_nibble_canon(codes, blk);
                    uint16_t sc = gp16(g, 1);
                    uint16_t mn_shift = fp32_to_fp16(mn + 8.0f * scale);
                    std::memcpy(blk + 64, &sc, 2);
                    std::memcpy(blk + 66, &mn_shift, 2);
                }
            } else if (t.kind == Kind::I8) {
                float mn = fp16_to_fp32(gp16(g, 0));
                float scale = fp16_to_fp32(gp16(g, 1));
                if (!std::isfinite(mn) || !std::isfinite(scale) ||
                    scale < 0)
                    fail("rest_int8 gp for " + t.name);
                if (dest) {
                    uint8_t * blk = dest + g * 132;
                    for (int j = 0; j < 128; ++j)
                        blk[j] = (uint8_t) ((int) codes[j] - 128);
                    uint16_t sc = gp16(g, 1);
                    uint16_t mn_shift =
                        fp32_to_fp16(mn + 128.0f * scale);
                    std::memcpy(blk + 128, &sc, 2);
                    std::memcpy(blk + 130, &mn_shift, 2);
                }
            } else {  // F32 small vector
                float mn = fp16_to_fp32(gp16(g, 0));
                float scale = fp16_to_fp32(gp16(g, 1));
                if (dest) {
                    for (size_t j = 0; j < want; ++j) {
                        float v = mn + (float) codes[j] * scale;
                        std::memcpy(dest + (g * 128 + j) * 4, &v, 4);
                    }
                }
            }
        }
        decoder.finish();
        if (hash.hex() != j_str(e, "codes_sha256", t.name))
            fail("codes_sha256 mismatch for " + t.name);
        if (dest && beta) {
            uint8_t * beta_dest = t.dual_packed
                ? dest + 2 * (uint64_t) t.shape[0]
                             * dual_plane_row_bytes(t.shape[1])
                      + groups * 4
                : dest + groups * 68;
            std::memcpy(beta_dest, beta, (size_t) beta_len);
        }
        // The compressed segments are dead now: return their
        // interior pages so load peak stays near the arena.
        drop_interior_pages(rans, (size_t) rans_len);
        drop_interior_pages(gp, (size_t) gp_len);
        if (beta) drop_interior_pages(beta, (size_t) beta_len);
        model.tensors.push_back(std::move(t));
    }
    return model;
}

uint64_t dual_packed_resident_bytes(int64_t rows, int64_t cols) {
    if (rows <= 0 || cols <= 0) fail("dual_packed dims");
    uint64_t rb = dual_plane_row_bytes(cols);
    uint64_t groups = (uint64_t) rows * (uint64_t) ((cols + 127) / 128);
    return 2 * (uint64_t) rows * rb + groups * 4
         + (uint64_t) rows * 2;
}

void dual_packed_decode_row(const Tensor & t, int64_t row,
                            int8_t * t1, int8_t * t2) {
    if (!t.dual_packed || t.kind != Kind::N9 || t.shape.size() != 2)
        fail("dual_packed_decode_row on non-packed " + t.name);
    int64_t rows = t.shape[0], cols = t.shape[1];
    if (row < 0 || row >= rows) fail("dual_packed row range " + t.name);
    if (t.resident_empty()
            || t.resident_size()
                   < dual_packed_resident_bytes(rows, cols))
        fail("dual_packed resident size for " + t.name);
    uint64_t rb = dual_plane_row_bytes(cols);
    const uint8_t * plane1 = t.data();
    const uint8_t * plane2 = plane1 + (uint64_t) rows * rb;
    unpack_trit_plane(plane1 + (uint64_t) row * rb, cols, t1);
    unpack_trit_plane(plane2 + (uint64_t) row * rb, cols, t2);
}

Tensor repack_dual_packed(const Tensor & t) {
    if (t.kind != Kind::N9 || t.dual_packed || t.shape.size() != 2)
        fail("repack_dual_packed on non-canonical " + t.name);
    int64_t rows = t.shape[0], cols = t.shape[1];
    uint64_t groups = t.n_codes / 128;
    if (t.n_codes != (uint64_t) rows * (uint64_t) cols
            || cols % 128 != 0
            || t.resident_empty()
            || t.resident_size() < groups * 68 + (uint64_t) rows * 2)
        fail("repack_dual_packed shape for " + t.name);
    const uint8_t * src = t.data();
    Tensor out = t;
    out.dual_packed = true;
    out.arena_offset = UINT64_MAX;
    out.dropped = false;
    out.resident.assign(
        (size_t) dual_packed_resident_bytes(rows, cols), 0);
    uint64_t rb = dual_plane_row_bytes(cols);
    uint8_t * plane1 = out.resident.data();
    uint8_t * plane2 = plane1 + (uint64_t) rows * rb;
    uint8_t * gpd = plane2 + (uint64_t) rows * rb;
    std::vector<uint8_t> d1((size_t) cols), d2((size_t) cols);
    uint8_t codes[128];
    for (int64_t row = 0; row < rows; row++) {
        for (int64_t g = 0; g < cols / 128; g++) {
            uint64_t flat = (uint64_t) row * (cols / 128) + g;
            unpack_nibble_canon(src + flat * 68, codes);
            for (int j = 0; j < 128; j++) {
                if (codes[j] > 8) fail("dual code range for " + t.name);
                d1[(size_t) g * 128 + j] = (uint8_t) (codes[j] / 3);
                d2[(size_t) g * 128 + j] = (uint8_t) (codes[j] % 3);
            }
        }
        pack_trit_plane(d1.data(), cols, plane1 + (uint64_t) row * rb);
        pack_trit_plane(d2.data(), cols, plane2 + (uint64_t) row * rb);
    }
    for (uint64_t g = 0; g < groups; g++)
        std::memcpy(gpd + g * 4, src + g * 68 + 64, 4);
    std::memcpy(gpd + groups * 4, src + groups * 68,
                (size_t) rows * 2);
    out.resident_bytes = out.resident.size();
    return out;
}


std::vector<float> dequantize(const Tensor & t) {
    if (t.resident_empty())
        fail("dequantize on dropped tensor " + t.name);
    uint64_t n = t.n_codes;
    std::vector<float> out((size_t) n);
    const uint8_t * r = t.data();
    if (t.kind == Kind::F32) {
        std::memcpy(out.data(), r, (size_t) (n * 4));
    } else if (t.kind == Kind::RawBf16) {
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t bits = ((uint32_t) r[2*i] | ((uint32_t) r[2*i+1] << 8)) << 16;
            std::memcpy(&out[i], &bits, 4);
        }
    } else if (t.kind == Kind::N9 && t.dual_packed) {
        if (t.shape.size() != 2 || t.shape[1] % 128 != 0
                || t.n_codes != (uint64_t) t.shape[0] * (uint64_t) t.shape[1]
                || t.resident_size()
                       < dual_packed_resident_bytes(t.shape[0], t.shape[1]))
            fail("dequantize dual packed shape for " + t.name);
        int64_t rows = t.shape[0], cols = t.shape[1];
        uint64_t rb = dual_plane_row_bytes(cols);
        uint64_t groups = n / 128;
        const uint8_t * gpd = r + 2 * (uint64_t) rows * rb;
        const uint8_t * beta = gpd + groups * 4;
        std::vector<int8_t> t1((size_t) cols), t2((size_t) cols);
        for (int64_t row = 0; row < rows; row++) {
            dual_packed_decode_row(t, row, t1.data(), t2.data());
            uint16_t bh;
            std::memcpy(&bh, beta + (uint64_t) row * 2, 2);
            float b = fp16_to_fp32(bh);
            for (int64_t j = 0; j < cols; j++) {
                uint64_t g = (uint64_t) row * (cols / 128) + j / 128;
                uint16_t a1h, a2h;
                std::memcpy(&a1h, gpd + g * 4, 2);
                std::memcpy(&a2h, gpd + g * 4 + 2, 2);
                out[(size_t) row * cols + j] =
                    fp16_to_fp32(a1h) * t1[(size_t) j]
                    + fp16_to_fp32(a2h) * t2[(size_t) j] + b;
            }
        }
    } else if (t.kind == Kind::N9) {
        uint64_t rows = (uint64_t) t.shape[0];
        uint64_t cols = (uint64_t) t.shape[1];
        uint64_t groups = n / 128;
        const uint8_t * beta = r + groups * 68;
        uint8_t codes[128];
        for (uint64_t g = 0; g < groups; ++g) {
            const uint8_t * blk = r + g * 68;
            unpack_nibble_canon(blk, codes);
            uint16_t a1h, a2h;
            std::memcpy(&a1h, blk + 64, 2);
            std::memcpy(&a2h, blk + 66, 2);
            float a1 = fp16_to_fp32(a1h), a2 = fp16_to_fp32(a2h);
            uint64_t row = (g * 128) / cols;
            uint16_t bh;
            std::memcpy(&bh, beta + row * 2, 2);
            float b = fp16_to_fp32(bh);
            for (int j = 0; j < 128; ++j) {
                int idx = codes[j];
                int t1 = idx / 3 - 1, t2 = idx % 3 - 1;
                out[g * 128 + j] = a1 * t1 + a2 * t2 + b;
            }
            (void) rows;
        }
    } else if (t.kind == Kind::I4) {
        uint64_t groups = n / 128;
        uint8_t codes[128];
        for (uint64_t g = 0; g < groups; ++g) {
            const uint8_t * blk = r + g * 68;
            unpack_nibble_canon(blk, codes);
            uint16_t sch, mnh;
            std::memcpy(&sch, blk + 64, 2);
            std::memcpy(&mnh, blk + 66, 2);
            float scale = fp16_to_fp32(sch), mn_shift = fp16_to_fp32(mnh);
            // kernel form: scale*(code-8) + min'
            for (int j = 0; j < 128; ++j)
                out[g * 128 + j] = scale * ((int) codes[j] - 8) + mn_shift;
        }
    } else if (t.kind == Kind::I8) {
        uint64_t groups = n / 128;
        for (uint64_t g = 0; g < groups; ++g) {
            const uint8_t * blk = r + g * 132;
            uint16_t sch, mnh;
            std::memcpy(&sch, blk + 128, 2);
            std::memcpy(&mnh, blk + 130, 2);
            float scale = fp16_to_fp32(sch), mn_shift = fp16_to_fp32(mnh);
            for (int j = 0; j < 128; ++j)
                out[g * 128 + j] = scale * (float) (int8_t) blk[j] + mn_shift;
        }
    }
    return out;
}

void dequantize_row_into(const Tensor & t, int64_t row,
                         std::vector<float> & out) {
    if (t.shape.size() != 2) fail("dequantize_row needs 2D tensor " + t.name);
    int64_t rows = t.shape[0], cols = t.shape[1];
    if (row < 0 || row >= rows) fail("dequantize_row row range " + t.name);
    if (t.resident_empty()) fail("dequantize_row on dropped tensor " + t.name);
    if (t.n_codes != (uint64_t) rows * (uint64_t) cols)
        fail("dequantize_row codes for " + t.name);
    if (t.kind == Kind::N9 && t.dual_packed) {
        if (t.resident_size() < dual_packed_resident_bytes(rows, cols))
            fail("dequantize_row resident size for " + t.name);
        std::vector<int8_t> t1((size_t) cols), t2((size_t) cols);
        dual_packed_decode_row(t, row, t1.data(), t2.data());
        uint64_t rb = dual_plane_row_bytes(cols);
        uint64_t groups = t.n_codes / 128;
        const uint8_t * gpd = t.data() + 2 * (uint64_t) rows * rb;
        uint16_t bh;
        std::memcpy(&bh, gpd + groups * 4 + (uint64_t) row * 2, 2);
        float beta = fp16_to_fp32(bh);
        out.resize((size_t) cols);
        for (int64_t j = 0; j < cols; j++) {
            uint64_t g = (uint64_t) row * (cols / 128) + j / 128;
            uint16_t a1h, a2h;
            std::memcpy(&a1h, gpd + g * 4, 2);
            std::memcpy(&a2h, gpd + g * 4 + 2, 2);
            out[(size_t) j] = fp16_to_fp32(a1h) * t1[(size_t) j]
                            + fp16_to_fp32(a2h) * t2[(size_t) j] + beta;
        }
        return;
    }
    if (t.kind == Kind::N9 || t.kind == Kind::I4 || t.kind == Kind::I8) {
        uint64_t groups = t.n_codes / 128;
        uint64_t need = t.kind == Kind::I8 ? groups * 132
                      : groups * 68 + (t.kind == Kind::N9
                                       ? (uint64_t) rows * 2 : 0);
        if (t.n_codes % 128 != 0 || t.resident_size() < need)
            fail("dequantize_row resident size for " + t.name);
    }
    out.resize((size_t) cols);
    const uint8_t * r = t.data();
    uint64_t base = (uint64_t) row * (uint64_t) cols;
    if (t.kind == Kind::F32) {
        std::memcpy(out.data(), r + base * 4, (size_t) cols * 4);
        return;
    }
    if (t.kind == Kind::RawBf16) {
        for (int64_t i = 0; i < cols; ++i) {
            uint64_t idx = base + (uint64_t) i;
            uint32_t bits = ((uint32_t) r[2*idx] | ((uint32_t) r[2*idx+1] << 8)) << 16;
            std::memcpy(&out[(size_t) i], &bits, 4);
        }
        return;
    }
    // Quantized kinds: groups of 128 consecutive flat codes.
    uint64_t groups = t.n_codes / 128;
    float beta = 0.0f;
    if (t.kind == Kind::N9) {
        uint16_t bh;
        std::memcpy(&bh, r + groups * 68 + (uint64_t) row * 2, 2);
        beta = fp16_to_fp32(bh);
    }
    uint8_t codes[128];
    uint64_t cur_group = UINT64_MAX;
    float p0 = 0, p1 = 0;  // N9: a1,a2. I4/I8: scale, min_shift.
    for (int64_t i = 0; i < cols; ++i) {
        uint64_t idx = base + (uint64_t) i;
        uint64_t g = idx / 128;
        int j = (int) (idx % 128);
        if (g != cur_group) {
            cur_group = g;
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + g * 68;
                unpack_nibble_canon(blk, codes);
                uint16_t a1h, a2h;
                std::memcpy(&a1h, blk + 64, 2);
                std::memcpy(&a2h, blk + 66, 2);
                p0 = fp16_to_fp32(a1h);
                p1 = fp16_to_fp32(a2h);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + g * 68;
                unpack_nibble_canon(blk, codes);
                uint16_t sch, mnh;
                std::memcpy(&sch, blk + 64, 2);
                std::memcpy(&mnh, blk + 66, 2);
                p0 = fp16_to_fp32(sch);
                p1 = fp16_to_fp32(mnh);
            } else {  // I8
                const uint8_t * blk = r + g * 132;
                std::memcpy(codes, blk, 128);
                uint16_t sch, mnh;
                std::memcpy(&sch, blk + 128, 2);
                std::memcpy(&mnh, blk + 130, 2);
                p0 = fp16_to_fp32(sch);
                p1 = fp16_to_fp32(mnh);
            }
        }
        if (t.kind == Kind::N9) {
            int id = codes[j];
            out[(size_t) i] = p0 * (id / 3 - 1) + p1 * (id % 3 - 1) + beta;
        } else if (t.kind == Kind::I4) {
            out[(size_t) i] = p0 * ((int) codes[j] - 8) + p1;
        } else {
            out[(size_t) i] = p0 * (float) (int8_t) codes[j] + p1;
        }
    }
}

std::vector<float> dequantize_row(const Tensor & t, int64_t row) {
    std::vector<float> out;
    dequantize_row_into(t, row, out);
    return out;
}

}  // namespace tucy
