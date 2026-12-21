#include "sdt_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace sdt {
namespace {

// Minimal GGUF v3 reader: header, metadata KV, tensor infos, then blobs.
// Only the field types Stage 1 writes are supported (uint32, float32,
// string); anything else in metadata is skipped by its declared size.
struct Reader {
    FILE* f = nullptr;
    uint64_t size = 0;

    bool read(void* dst, size_t n) {
        return std::fread(dst, 1, n, f) == n;
    }
    bool u32(uint32_t& v) { return read(&v, 4); }
    bool u64(uint64_t& v) { return read(&v, 8); }
    bool f32(float& v) { return read(&v, 4); }
    bool seek(uint64_t pos) { return std::fseek(f, static_cast<long>(pos), SEEK_SET) == 0; }
    bool tell(uint64_t& pos) {
        const long p = std::ftell(f);
        if (p < 0) return false;
        pos = static_cast<uint64_t>(p);
        return true;
    }
};

bool read_string(Reader& r, std::string& out) {
    uint64_t len = 0;
    if (!r.u64(len)) return false;
    if (len > (1u << 24)) return false;
    out.assign(static_cast<size_t>(len), '\0');
    if (len == 0) return true;
    return r.read(out.data(), static_cast<size_t>(len));
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 0x1;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            // Subnormal fp16 -> normalise into fp32.
            float v = static_cast<float>(mant) / 1024.0f;
            // 2^-14 * (mant/1024)
            v *= 6.103515625e-05f;
            bits = sign << 31;
            float out = 0.0f;
            std::memcpy(&out, &bits, 4);
            return (sign ? -v : v);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

bool skip_metadata_value(Reader& r, uint32_t type) {
    // GGUF metadata value types: 0 uint8, 1 int8, 2 uint16, 3 int16,
    // 4 uint32, 5 int32, 6 float32, 7 bool, 8 string, 9 array,
    // 10 uint64, 11 int64, 12 float64.
    uint8_t buf[8];
    switch (type) {
        case 0: case 1: case 7: return r.read(buf, 1);
        case 2: case 3: return r.read(buf, 2);
        case 4: case 5: case 6: return r.read(buf, 4);
        case 10: case 11: case 12: return r.read(buf, 8);
        case 8: {
            std::string s;
            return read_string(r, s);
        }
        case 9: {
            uint32_t elem = 0;
            uint64_t len = 0;
            if (!r.u32(elem) || !r.u64(len)) return false;
            if (len > (1u << 24)) return false;
            for (uint64_t i = 0; i < len; ++i) {
                if (!skip_metadata_value(r, elem)) return false;
            }
            return true;
        }
        default: return false;
    }
}

}  // namespace

bool load_gguf(const std::string& path, Model& out, std::string& error) {
    Reader r;
    r.f = std::fopen(path.c_str(), "rb");
    if (!r.f) {
        error = "cannot open file: " + path;
        return false;
    }
    // File size.
    if (std::fseek(r.f, 0, SEEK_END) != 0) {
        error = "cannot seek file";
        std::fclose(r.f);
        return false;
    }
    const long end = std::ftell(r.f);
    if (end < 0) {
        error = "cannot stat file";
        std::fclose(r.f);
        return false;
    }
    r.size = static_cast<uint64_t>(end);
    if (!r.seek(0)) {
        error = "cannot rewind file";
        std::fclose(r.f);
        return false;
    }

    auto fail = [&](const std::string& msg) {
        error = msg;
        std::fclose(r.f);
        return false;
    };

    uint32_t magic = 0, version = 0;
    uint64_t tensor_count = 0, metadata_count = 0;
    if (!r.u32(magic) || !r.u32(version) || !r.u64(tensor_count) ||
        !r.u64(metadata_count)) {
        return fail("truncated GGUF header");
    }
    if (magic != 0x46554747u) return fail("bad GGUF magic");
    if (version != 3) return fail("unsupported GGUF version (want 3)");
    if (tensor_count == 0 || tensor_count > 100000) {
        return fail("implausible tensor count");
    }

    uint32_t format_version = 0, group_size = 0;
    bool have_format_version = false, have_group_size = false;
    uint32_t alignment = 32;
    std::vector<uint64_t> cols_meta;
    Model model;
    for (uint64_t i = 0; i < metadata_count; ++i) {
        std::string key;
        if (!read_string(r, key)) return fail("truncated metadata key");
        uint32_t type = 0;
        if (!r.u32(type)) return fail("truncated metadata type");
        if (key == "sdt.format_version" && type == 4) {
            if (!r.u32(format_version)) return fail("truncated metadata value");
            have_format_version = true;
        } else if (key == "sdt.group_size" && type == 4) {
            if (!r.u32(group_size)) return fail("truncated metadata value");
            have_group_size = true;
        } else if (key == "general.name" && type == 8) {
            if (!read_string(r, model.model_name)) return fail("truncated metadata value");
        } else if (key == "sdt.granularity" && type == 8) {
            if (!read_string(r, model.granularity)) return fail("truncated metadata value");
        } else if (key == "sdt.source" && type == 8) {
            if (!read_string(r, model.source)) return fail("truncated metadata value");
        } else if (key == "sdt.t2_ratio" && type == 6) {
            if (!r.f32(model.t2_ratio)) return fail("truncated metadata value");
        } else if (key == "sdt.body_bpw" && type == 6) {
            if (!r.f32(model.body_bpw)) return fail("truncated metadata value");
        } else if (key == "general.alignment" && type == 4) {
            if (!r.u32(alignment)) return fail("truncated metadata value");
        } else if (key == "sdt.cols" && type == 9) {
            uint32_t elem = 0;
            uint64_t len = 0;
            if (!r.u32(elem) || !r.u64(len)) {
                return fail("truncated sdt.cols metadata");
            }
            if (elem != 10 || len != tensor_count || len > 100000) {
                return fail("bad sdt.cols metadata");
            }
            cols_meta.resize(static_cast<size_t>(len));
            for (uint64_t i = 0; i < len; ++i) {
                if (!r.u64(cols_meta[static_cast<size_t>(i)])) {
                    return fail("truncated sdt.cols metadata");
                }
            }
        } else {
            if (!skip_metadata_value(r, type)) {
                return fail("cannot skip metadata value for key " + key);
            }
        }
    }
    if (!have_format_version) return fail("missing sdt.format_version");
    if (!have_group_size) return fail("missing sdt.group_size");
    if (format_version != kFormatVersion &&
        format_version != kFormatVersionV1 &&
        format_version != kFormatVersionV3) {
        return fail("unsupported sdt.format_version");
    }
    if (group_size != kGroupSize) {
        return fail("unsupported sdt.group_size (want 128)");
    }
    if (alignment == 0 || alignment > 4096 || (alignment & (alignment - 1)) != 0) {
        return fail("bad general.alignment");
    }

    struct Info {
        std::string name;
        uint64_t ne0 = 0, ne1 = 0;
        uint32_t type = 0;
        uint64_t offset = 0;
    };
    std::vector<Info> infos;
    infos.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        Info info;
        if (!read_string(r, info.name)) return fail("truncated tensor name");
        uint32_t n_dims = 0;
        if (!r.u32(n_dims)) return fail("truncated tensor dims");
        if (n_dims != 2) return fail("SDT tensors must be 2-D");
        if (!r.u64(info.ne0) || !r.u64(info.ne1)) {
            return fail("truncated tensor shape");
        }
        if (!r.u32(info.type)) return fail("truncated tensor type");
        if (!r.u64(info.offset)) return fail("truncated tensor offset");
        infos.push_back(info);
    }

    uint64_t pos = 0;
    if (!r.tell(pos)) return fail("cannot tell data start");
    const uint64_t data_start =
        (pos + alignment - 1) / alignment * alignment;
    if (data_start > r.size) return fail("data section outside file");

    for (size_t ti = 0; ti < infos.size(); ++ti) {
        const auto& info = infos[ti];
        const bool is_t2 = info.type == kTypeT2;
        const bool is_v6 = info.type == kTypeV6;
        if (info.type != kTypeT1 && info.type != kTypeT2 && !is_v6) {
            return fail("unknown tensor type for " + info.name);
        }
        if (is_v6 && format_version != kFormatVersionV3) {
            return fail("vocab6 tensor in pre-v3 file for " + info.name);
        }
        if (info.ne0 == 0 || info.ne1 == 0 || info.ne0 % kGroupSize != 0) {
            return fail("bad tensor shape for " + info.name);
        }
        Tensor t;
        t.name = info.name;
        t.is_t2 = is_t2;
        t.is_v6 = is_v6;
        t.cols_padded = static_cast<int64_t>(info.ne0);
        t.rows = static_cast<int64_t>(info.ne1);
        t.groups = t.cols_padded / static_cast<int64_t>(kGroupSize);
        // Unpadded I comes from the sdt.cols metadata array (one entry
        // per tensor, in order). Without it, fall back to the padded
        // width; the kernel then treats the padding as zero input.
        if (!cols_meta.empty()) {
            if (cols_meta.size() != infos.size()) {
                return fail("sdt.cols length does not match tensor count");
            }
            const uint64_t c = cols_meta[ti];
            if (c == 0 || c > static_cast<uint64_t>(t.cols_padded) ||
                static_cast<uint64_t>(t.cols_padded) - c >=
                    static_cast<uint64_t>(kGroupSize)) {
                return fail("bad sdt.cols entry for " + info.name);
            }
            t.cols = static_cast<int64_t>(c);
        } else {
            t.cols = t.cols_padded;
        }

        const uint64_t n_codes =
            static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols_padded);
        // Code section size depends on the packing: v1 = 2 bits/code,
        // v2 = trit packing, 26 bytes per 128 codes; vocab6 = 6-bit
        // codes, 96 bytes per 128 codes, no row_bias section.
        const uint64_t code_bytes =
            is_v6 ? (n_codes / kGroupSize) * kV6BytesPerGroup
            : format_version == kFormatVersionV1
                ? n_codes / 4
                : (n_codes / kGroupSize) * kTritBytesPerGroup;
        uint64_t expect = code_bytes;                    // code1
        if (is_t2) expect += code_bytes;                 // code2
        expect += static_cast<uint64_t>(t.rows) *
                  static_cast<uint64_t>(t.groups) * 2;  // alpha1
        if (is_t2) {
            expect += static_cast<uint64_t>(t.rows) *
                      static_cast<uint64_t>(t.groups) * 2;  // alpha2
        }
        if (!is_v6) {
            expect += static_cast<uint64_t>(t.rows) * 2;  // row_bias
        }
        const uint64_t file_off = data_start + info.offset;
        if (info.offset % alignment != 0) {
            return fail("unaligned tensor offset for " + info.name);
        }
        if (file_off + expect > r.size) {
            return fail("tensor data outside file for " + info.name);
        }
        if (!r.seek(file_off)) return fail("cannot seek to tensor data");

        std::vector<uint8_t> blob(static_cast<size_t>(expect));
        if (!r.read(blob.data(), blob.size())) {
            return fail("truncated tensor data for " + info.name);
        }
        size_t p = 0;
        t.code1.assign(static_cast<size_t>(n_codes), 0);
        {
            std::string err;
            const bool ok =
                is_v6 ? unpack_codes_v6(blob.data() + p,
                                        static_cast<size_t>(n_codes),
                                        t.code1.data(), err)
                : format_version == kFormatVersionV1
                    ? unpack_codes_bit2(blob.data() + p,
                                        static_cast<size_t>(n_codes),
                                        t.code1.data(), err)
                    : unpack_codes_trit(blob.data() + p,
                                        static_cast<size_t>(n_codes),
                                        t.code1.data(), err);
            if (!ok) {
                return fail("code1 unpack failed for " + info.name + ": " + err);
            }
        }
        p += static_cast<size_t>(code_bytes);
        if (is_t2) {
            t.code2.assign(static_cast<size_t>(n_codes), 0);
            std::string err;
            const bool ok =
                format_version == kFormatVersionV1
                    ? unpack_codes_bit2(blob.data() + p,
                                        static_cast<size_t>(n_codes),
                                        t.code2.data(), err)
                    : unpack_codes_trit(blob.data() + p,
                                        static_cast<size_t>(n_codes),
                                        t.code2.data(), err);
            if (!ok) {
                return fail("code2 unpack failed for " + info.name + ": " + err);
            }
            p += static_cast<size_t>(code_bytes);
        }
        auto read_fp16 = [&](std::vector<float>& dst, size_t n) {
            dst.resize(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, blob.data() + p, 2);
                p += 2;
                dst[i] = fp16_to_fp32(h);
            }
        };
        read_fp16(t.alpha1, static_cast<size_t>(t.rows * t.groups));
        if (is_t2) {
            read_fp16(t.alpha2, static_cast<size_t>(t.rows * t.groups));
        }
        if (!is_v6) {
            read_fp16(t.row_bias, static_cast<size_t>(t.rows));
        }

        // Validate scales and ratios (fail-closed).
        for (int64_t o = 0; o < t.rows; ++o) {
            for (int64_t g = 0; g < t.groups; ++g) {
                const size_t idx = static_cast<size_t>(o * t.groups + g);
                const float a1 = t.alpha1[idx];
                if (a1 < 0.0f || !std::isfinite(a1)) {
                    return fail("bad alpha1 for " + info.name);
                }
                if (is_t2) {
                    const float a2 = t.alpha2[idx];
                    if (a2 < 0.0f || !std::isfinite(a2)) {
                        return fail("bad alpha2 for " + info.name);
                    }
                    if (a1 == 0.0f) {
                        if (a2 != 0.0f) {
                            return fail("alpha1==0 with alpha2!=0 for " + info.name);
                        }
                    } else {
                        const float ratio = a2 / a1;
                        if (ratio < 0.24f || ratio > 0.45f) {
                            return fail("alpha2/alpha1 out of range for " + info.name);
                        }
                    }
                }
            }
            if (!is_v6 &&
                !std::isfinite(t.row_bias[static_cast<size_t>(o)])) {
                return fail("bad row_bias for " + info.name);
            }
        }
        model.tensors.push_back(std::move(t));
    }

    std::fclose(r.f);
    out = std::move(model);
    return true;
}

}  // namespace sdt
