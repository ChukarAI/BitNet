// Stage-1 Tucy loader test.
//   test_tucy_loader <fixture.sdt>            roundtrip vs expected.json
//   test_tucy_loader --verify <real.sdt>      hash-verify + transcode
//                                             all tensors, count bytes,
//                                             discard resident
#include "tucy_loader.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { ++failures; std::printf("FAIL: "); \
        std::printf(__VA_ARGS__); std::printf("\n"); } \
} while (0)

// expected.json: {"name": [floats...], ...} tiny fixture only
static std::map<std::string, std::vector<float>> read_expected(
        const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("cannot open %s\n", path.c_str()); ++failures; return {}; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string s((size_t) n, '\0');
    if (std::fread(&s[0], 1, s.size(), f) != s.size()) ++failures;
    std::fclose(f);
    std::map<std::string, std::vector<float>> out;
    size_t pos = 0;
    while ((pos = s.find('"', pos)) != std::string::npos) {
        size_t e = s.find('"', pos + 1);
        std::string name = s.substr(pos + 1, e - pos - 1);
        size_t lb = s.find('[', e), rb = s.find(']', lb);
        std::vector<float> vals;
        const char * p = s.c_str() + lb + 1;
        const char * end = s.c_str() + rb;
        while (p < end) {
            char * nxt = nullptr;
            double v = std::strtod(p, &nxt);
            if (nxt == p) break;
            vals.push_back((float) v);
            p = nxt;
            while (p < end && (*p == ',' || *p == ' ')) ++p;
        }
        out[name] = vals;
        pos = rb + 1;
    }
    return out;
}

int main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::strcmp(argv[1], "--verify") == 0) {
            tucy::Model m = tucy::load(argv[2], /*keep=*/false);
            std::map<std::string, uint64_t> by_scheme;
            std::map<std::string, int> count;
            for (auto & t : m.tensors) {
                by_scheme[t.scheme] += t.resident_bytes;
                count[t.scheme]++;
            }
            std::printf("format=%s params=%lld tensors=%zu\n",
                        m.format.c_str(), (long long) m.params,
                        m.tensors.size());
            for (auto & kv : by_scheme)
                std::printf("  %-12s count=%d resident=%llu\n", kv.first.c_str(),
                            count[kv.first],
                            (unsigned long long) kv.second);
            std::printf("resident_total=%llu\n",
                        (unsigned long long) m.resident_bytes);
            std::printf("ALL TUCY VERIFY PASS\n");
            return 0;
        }
        if (argc != 2) {
            std::printf("usage: test_tucy_loader <fixture.sdt> | --verify <file.sdt>\n");
            return 2;
        }
        tucy::Model m = tucy::load(argv[1], /*keep=*/true);
        auto expected = read_expected(std::string(argv[1]) + ".expected.json");
        CHECK(m.tensors.size() == expected.size(),
              "tensor count %zu vs expected %zu", m.tensors.size(), expected.size());
        uint64_t sum = 0;
        for (auto & t : m.tensors) {
            sum += t.resident_bytes;
            CHECK(t.resident.size() == t.resident_bytes,
                  "%s resident size", t.name.c_str());
            auto it = expected.find(t.name);
            CHECK(it != expected.end(), "%s missing in expected", t.name.c_str());
            if (it == expected.end()) continue;
            std::vector<float> got = tucy::dequantize(t);
            CHECK(got.size() == it->second.size(), "%s dequant size", t.name.c_str());
            double max_err = 0;
            for (size_t i = 0; i < got.size() && i < it->second.size(); ++i)
                max_err = std::fmax(max_err, std::fabs(got[i] - it->second[i]));
            std::printf("%-16s scheme=%-12s resident=%llu max_err=%.3g\n",
                        t.name.c_str(), t.scheme.c_str(),
                        (unsigned long long) t.resident_bytes, max_err);
            CHECK(max_err < 1e-6, "%s roundtrip max_err %g", t.name.c_str(), max_err);
        }
        CHECK(sum == m.resident_bytes, "resident sum");
        // Slice 3 arena: one allocation, 128B-aligned slots in
        // execution order, views inside the arena.
        CHECK(m.arena != nullptr, "arena present");
        CHECK(m.arena_bytes >= m.resident_bytes, "arena bytes");
        {
            uint64_t prev = 0;
            for (auto & t : m.tensors) {
                CHECK(t.arena_offset % 128 == 0, "%s arena align",
                      t.name.c_str());
                CHECK(t.arena_offset >= prev, "%s arena order",
                      t.name.c_str());
                CHECK(t.resident.data() == m.arena + t.arena_offset,
                      "%s arena view", t.name.c_str());
                prev = t.arena_offset;
            }
            std::printf("arena_bytes=%llu resident=%llu tensors=%zu\n",
                        (unsigned long long) m.arena_bytes,
                        (unsigned long long) m.resident_bytes,
                        m.tensors.size());
        }
        // byte-count contract per scheme on the fixture shapes
        for (auto & t : m.tensors) {
            uint64_t groups = (t.n_codes + 127) / 128;
            if (t.scheme == "dual_gptq")
                CHECK(t.resident_bytes == groups * 68 + (uint64_t) t.shape[0] * 2,
                      "%s N9 bytes", t.name.c_str());
            if (t.scheme == "int4_gptq" || t.scheme == "int4_vocab" ||
                t.scheme == "rest_int4")
                CHECK(t.resident_bytes == groups * 68, "%s I4 bytes", t.name.c_str());
            if (t.name == "cond.weight")
                CHECK(t.resident_bytes == groups * 132, "cond I8 bytes");
            if (t.name == "dt_bias")
                CHECK(t.resident_bytes == t.n_codes * 4, "dt_bias F32 bytes");
            if (t.scheme == "raw")
                CHECK(t.resident_bytes == t.n_codes * 2, "%s raw bytes", t.name.c_str());
        }
        // corrupt file must fail closed
        {
            FILE * f = std::fopen(argv[1], "rb");
            std::fseek(f, 0, SEEK_END);
            long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::vector<uint8_t> bytes((size_t) n);
            if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size())
                ++failures;
            std::fclose(f);
            bytes[bytes.size() - 1] ^= 0xFF;
            std::string bad = std::string(argv[1]) + ".bad";
            f = std::fopen(bad.c_str(), "wb");
            std::fwrite(bytes.data(), 1, bytes.size(), f);
            std::fclose(f);
            bool threw = false;
            try { tucy::load(bad, true); } catch (...) { threw = true; }
            CHECK(threw, "corrupt fixture must fail closed");
        }
        if (failures == 0) std::printf("ALL TUCY LOADER TESTS PASS\n");
        return failures ? 1 : 0;
    } catch (const std::exception & e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 1;
    }
}
