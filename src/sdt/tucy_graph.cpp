// Tucy reference graph implementation. See tucy_graph.h.
#include "tucy_graph.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define TUCY_NEON_DOT 1
#endif

namespace tucy {
namespace {
std::atomic<int> g_quant_threads{0};
}  // namespace

void set_quant_threads(int threads) {
    g_quant_threads.store(std::max(1, std::min(threads, 16)));
}
int quant_threads() {
    int n = g_quant_threads.load();
    if (n > 0) return n;
    const char * env = std::getenv("TUCY_THREADS");
    n = env ? std::atoi(env) : 1;
    return std::max(1, std::min(n, 16));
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
std::vector<float> linear(const std::vector<float> & x, int64_t seq,
                          int64_t in, const std::vector<float> & W,
                          int64_t out, const std::vector<float> * bias) {
    if ((int64_t) W.size() != out * in) fail("linear weight size");
    std::vector<float> y((size_t) seq * out);
    for (int64_t s = 0; s < seq; s++)
        for (int64_t o = 0; o < out; o++) {
            const float * wrow = &W[(size_t) o * in];
            const float * xrow = &x[(size_t) s * in];
            double acc = bias ? (*bias)[(size_t) o] : 0.0;
            for (int64_t i = 0; i < in; i++) acc += (double) wrow[i] * xrow[i];
            y[(size_t) s * out + o] = (float) acc;
        }
    return y;
}

// Exact single weight from resident blocks (flat index), for the
// unaligned-width fallback. No full dequantize.
float weight_at(const Tensor & t, uint64_t idx) {
    const uint8_t * r = t.resident.data();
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

// int8 codes x int16 activations, exact integer dot. Chunk is 32,
// |code| <= 127 and |q| <= 32767, so |dot| <= 133M fits int32.
int32_t dot_i8_i16(const int8_t * a, const int16_t * b, int64_t n) {
#ifdef TUCY_NEON_DOT
    int32x4_t acc = vdupq_n_s32(0);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        int8x16_t ca = vld1q_s8(a + i);
        int16x8_t lo = vmovl_s8(vget_low_s8(ca));
        int16x8_t hi = vmovl_s8(vget_high_s8(ca));
        acc = vmlal_s16(acc, vget_low_s16(lo), vld1_s16(b + i));
        acc = vmlal_s16(acc, vget_high_s16(lo), vld1_s16(b + i + 4));
        acc = vmlal_s16(acc, vget_low_s16(hi), vld1_s16(b + i + 8));
        acc = vmlal_s16(acc, vget_high_s16(hi), vld1_s16(b + i + 12));
    }
    int32_t s = vaddvq_s32(acc);
    for (; i < n; i++) s += (int32_t) a[i] * b[i];
    return s;
#else
    int32_t s = 0;
    for (int64_t i = 0; i < n; i++) s += (int32_t) a[i] * b[i];
    return s;
#endif
}

}  // namespace

std::vector<float> quant_linear(const Tensor & t,
                                const std::vector<float> & x, int64_t seq,
                                int64_t in, int64_t out,
                                const std::vector<float> * bias) {
    if (t.kind != Kind::N9 && t.kind != Kind::I4 && t.kind != Kind::I8)
        fail("quant_linear on non-quantized tensor " + t.name);
    if (t.resident.empty()) fail("quant_linear on dropped tensor " + t.name);
    if (in <= 0 || out <= 0 || seq <= 0) fail("quant_linear dims");
    if ((uint64_t) in * (uint64_t) out != t.n_codes)
        fail("quant_linear shape for " + t.name);
    if (t.shape.size() != 2 || t.shape[0] != out || t.shape[1] != in)
        fail("quant_linear tensor shape for " + t.name);
    {
        uint64_t groups = t.n_codes / 128;
        uint64_t need = t.kind == Kind::I8 ? groups * 132
                      : groups * 68 + (t.kind == Kind::N9
                                       ? (uint64_t) out * 2 : 0);
        if (t.n_codes % 128 != 0 || t.resident.size() < need)
            fail("quant_linear resident size for " + t.name);
    }
    if ((int64_t) x.size() != seq * in) fail("quant_linear input size");
    if (bias && (int64_t) bias->size() != out) fail("quant_linear bias size");
    std::vector<float> y((size_t) seq * out);

    if (in % 128 != 0) {
        // Exact fp32 code decode on the fly (fixture widths).
        for (int64_t s = 0; s < seq; s++)
            for (int64_t o = 0; o < out; o++) {
                double acc = bias ? (*bias)[(size_t) o] : 0.0;
                uint64_t base = (uint64_t) o * (uint64_t) in;
                const float * xr = &x[(size_t) s * in];
                for (int64_t i = 0; i < in; i++)
                    acc += (double) weight_at(t, base + (uint64_t) i) * xr[i];
                y[(size_t) s * out + o] = (float) acc;
            }
        return y;
    }

    // int16 activations: per-32 absmax/32767, dy and sum(q) hoisted
    // once per call and shared by every row. Rounding is 256x finer
    // than Q8_0, so logits stay at reference precision (fixture
    // max_err reported in the test), unlike an 8-bit activation.
    int64_t nchunk = in / 32;
    std::vector<int16_t> q((size_t) seq * in);
    std::vector<float> dy((size_t) seq * nchunk);
    std::vector<int32_t> sumq((size_t) seq * nchunk);
    std::vector<double> sumx((size_t) seq, 0.0);
    for (int64_t s = 0; s < seq; s++) {
        const float * xr = &x[(size_t) s * in];
        for (int64_t i = 0; i < in; i++) sumx[(size_t) s] += xr[i];
        for (int64_t c = 0; c < nchunk; c++) {
            const float * xc = xr + c * 32;
            float mx = 0;
            for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(xc[i]));
            float d = mx / 32767.0f;
            dy[(size_t) s * nchunk + c] = d;
            int16_t * qc = &q[(size_t) s * in + c * 32];
            int32_t sq = 0;
            if (d == 0) {
                std::memset(qc, 0, 32 * sizeof(int16_t));
            } else {
                float inv = 1.0f / d;
                for (int i = 0; i < 32; i++) {
                    float v = std::nearbyint(xc[i] * inv);
                    v = std::max(-32767.0f, std::min(32767.0f, v));
                    qc[i] = (int16_t) v;
                    sq += qc[i];
                }
            }
            sumq[(size_t) s * nchunk + c] = sq;
        }
    }

    const uint8_t * r = t.resident.data();
    int64_t groups_per_row = in / 128;
    auto gp = [&](const uint8_t * blk, int off) {
        uint16_t h;
        std::memcpy(&h, blk + off, 2);
        return fp16_to_f32(h);
    };
    // Row outer, token inner: each weight block is decoded once and
    // reused for every token in the chunk (decode-once). Rows are
    // independent, so the phone path partitions them over the big
    // cores; each worker writes only its own output columns.
    auto run_rows = [&](int64_t o_begin, int64_t o_end) {
    for (int64_t o = o_begin; o < o_end; o++) {
        float beta = 0;
        if (t.kind == Kind::N9) {
            uint64_t groups = t.n_codes / 128;
            uint16_t bh;
            std::memcpy(&bh, r + groups * 68 + (uint64_t) o * 2, 2);
            beta = fp16_to_f32(bh);
        }
        for (int64_t s = 0; s < seq; s++) {
            double acc = bias ? (*bias)[(size_t) o] : 0.0;
            acc += (double) beta * sumx[(size_t) s];
            y[(size_t) s * out + o] = (float) acc;
        }
        for (int64_t g = 0; g < groups_per_row; g++) {
            uint64_t flat_g = (uint64_t) o * groups_per_row + g;
            int8_t code_a[128], code_b[128];
            const int8_t * pa = code_a;
            const int8_t * pb = nullptr;
            float p0 = 0, p1 = 0;
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + flat_g * 68;
#ifdef TUCY_NEON_DOT
                // Vector nibble decode + tbl remap idx -> (t1, t2),
                // same tables as the ggml N9 kernel.
                static const int8_t t1_tab[16] =
                    {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
                static const int8_t t2_tab[16] =
                    {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
                int8x16_t vt1 = vld1q_s8(t1_tab);
                int8x16_t vt2 = vld1q_s8(t2_tab);
                uint8x16_t mask = vdupq_n_u8(0xF);
                for (int k = 0; k < 4; k++) {
                    uint8x16_t b = vld1q_u8(blk + k * 16);
                    uint8x16_t lo = vandq_u8(b, mask);
                    uint8x16_t hi = vshrq_n_u8(b, 4);
                    vst1q_s8(code_a + k*32, vqtbl1q_s8(vt1, lo));
                    vst1q_s8(code_b + k*32, vqtbl1q_s8(vt2, lo));
                    vst1q_s8(code_a + k*32 + 16, vqtbl1q_s8(vt1, hi));
                    vst1q_s8(code_b + k*32 + 16, vqtbl1q_s8(vt2, hi));
                }
#else
                for (int k = 0; k < 4; k++)
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[k * 16 + i];
                        int lo = b & 0xF, hi = b >> 4;
                        code_a[k*32 + i]      = (int8_t) (lo / 3 - 1);
                        code_b[k*32 + i]      = (int8_t) (lo % 3 - 1);
                        code_a[k*32 + 16 + i] = (int8_t) (hi / 3 - 1);
                        code_b[k*32 + 16 + i] = (int8_t) (hi % 3 - 1);
                    }
#endif
                pb = code_b;
                p0 = gp(blk, 64);
                p1 = gp(blk, 66);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + flat_g * 68;
#ifdef TUCY_NEON_DOT
                uint8x16_t mask = vdupq_n_u8(0xF);
                int8x16_t eight = vdupq_n_s8(8);
                for (int k = 0; k < 4; k++) {
                    uint8x16_t b = vld1q_u8(blk + k * 16);
                    vst1q_s8(code_a + k*32,
                             vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, mask)),
                                      eight));
                    vst1q_s8(code_a + k*32 + 16,
                             vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)),
                                      eight));
                }
#else
                for (int k = 0; k < 4; k++)
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[k * 16 + i];
                        code_a[k*32 + i]      = (int8_t) ((b & 0xF) - 8);
                        code_a[k*32 + 16 + i] = (int8_t) ((b >> 4) - 8);
                    }
#endif
                p0 = gp(blk, 64);
                p1 = gp(blk, 66);
            } else {  // I8: codes already signed in resident
                const uint8_t * blk = r + flat_g * 132;
                pa = (const int8_t *) blk;
                p0 = gp(blk, 128);
                p1 = gp(blk, 130);
            }
            for (int64_t s = 0; s < seq; s++) {
                const int16_t * qr = &q[(size_t) s * in + g * 128];
                double acc = 0;
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) s * nchunk + chunk];
                    int32_t da = dot_i8_i16(pa + c * 32, qr + c * 32, 32);
                    if (pb) {
                        int32_t db = dot_i8_i16(pb + c * 32, qr + c * 32, 32);
                        acc += (double) d * (p0 * da + p1 * db);
                    } else {
                        acc += (double) d * (p0 * da
                               + p1 * sumq[(size_t) s * nchunk + chunk]);
                    }
                }
                y[(size_t) s * out + o] += (float) acc;
            }
        }
    }
    };
    int workers = std::min<int64_t>(quant_threads(), out);
    if (workers <= 1 || out < 64) {
        run_rows(0, out);
    } else {
        std::vector<std::thread> pool;
        std::vector<std::exception_ptr> errors((size_t) workers);
        int64_t chunk = (out + workers - 1) / workers;
        for (int w = 0; w < workers; w++) {
            int64_t begin = w * chunk;
            int64_t end = std::min(out, begin + chunk);
            if (begin >= end) break;
            pool.emplace_back([&, w, begin, end] {
                try { run_rows(begin, end); }
                catch (...) { errors[(size_t) w] = std::current_exception(); }
            });
        }
        for (auto & th : pool) th.join();
        for (auto & e : errors) if (e) std::rethrow_exception(e);
    }
    return y;
}

namespace {

void rms_norm(const float * x, const float * w, float * y, int64_t n,
              double eps) {
    double ss = 0;
    for (int64_t i = 0; i < n; i++) ss += (double) x[i] * x[i];
    double inv = 1.0 / std::sqrt(ss / (double) n + eps);
    for (int64_t i = 0; i < n; i++)
        y[i] = (float) (x[i] * inv * (w ? w[i] : 1.0f));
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

void HkvCache::append(const float * k, const float * v, int64_t n) {
    if (n <= 0) return;
    int64_t hd = kv_heads * head_dim;
    size_t base = hot_k.size();
    hot_k.resize(base + (size_t) n * hd);
    hot_v.resize(base + (size_t) n * hd);
    for (int64_t i = 0; i < n * hd; i++) {
        hot_k[base + i] = f32_to_bf16(k[i]);
        hot_v[base + i] = f32_to_bf16(v[i]);
    }
    int64_t excess = hot_len() - hot;
    if (excess <= 0) return;
    // Archive oldest excess positions from bf16 hot values.
    auto archive = [&](const std::vector<uint16_t> & src,
                       std::vector<int8_t> & codes,
                       std::vector<uint16_t> & scales) {
        for (int64_t p = 0; p < excess; p++)
            for (int64_t h = 0; h < kv_heads; h++) {
                const uint16_t * vec = &src[((size_t) p * kv_heads + h) * head_dim];
                float mx = 0;
                for (int64_t d = 0; d < head_dim; d++)
                    mx = std::max(mx, std::fabs(bf16_to_f32(vec[d])));
                float scale32 = std::max(mx / 127.0f, 1e-12f);
                uint16_t s16 = f32_to_fp16(scale32);
                if (fp16_to_f32(s16) < 6e-8f) s16 = f32_to_fp16(6e-8f);
                float scale = fp16_to_f32(s16);
                scales.push_back(s16);
                for (int64_t d = 0; d < head_dim; d++) {
                    float c = std::nearbyint(bf16_to_f32(vec[d]) / scale);
                    c = std::max(-127.0f, std::min(127.0f, c));
                    codes.push_back((int8_t) c);
                }
            }
    };
    archive(hot_k, cold_k, cold_k_scale);
    archive(hot_v, cold_v, cold_v_scale);
    hot_k.erase(hot_k.begin(), hot_k.begin() + (size_t) excess * hd);
    hot_v.erase(hot_v.begin(), hot_v.begin() + (size_t) excess * hd);
}

void HkvCache::read_k(int64_t pos, int64_t h, float * out) const {
    if (pos < cold_len()) {
        const int8_t * c = &cold_k[((size_t) pos * kv_heads + h) * head_dim];
        float s = fp16_to_f32(cold_k_scale[(size_t) pos * kv_heads + h]);
        for (int64_t d = 0; d < head_dim; d++) out[d] = c[d] * s;
    } else {
        const uint16_t * b =
            &hot_k[((size_t) (pos - cold_len()) * kv_heads + h) * head_dim];
        for (int64_t d = 0; d < head_dim; d++) out[d] = bf16_to_f32(b[d]);
    }
}
void HkvCache::read_v(int64_t pos, int64_t h, float * out) const {
    if (pos < cold_len()) {
        const int8_t * c = &cold_v[((size_t) pos * kv_heads + h) * head_dim];
        float s = fp16_to_f32(cold_v_scale[(size_t) pos * kv_heads + h]);
        for (int64_t d = 0; d < head_dim; d++) out[d] = c[d] * s;
    } else {
        const uint16_t * b =
            &hot_v[((size_t) (pos - cold_len()) * kv_heads + h) * head_dim];
        for (int64_t d = 0; d < head_dim; d++) out[d] = bf16_to_f32(b[d]);
    }
}

// ---- Graph -------------------------------------------------------

Graph::Graph(const Model & model, Config cfg) : model_(model), cfg_(cfg) {
    if ((int64_t) cfg_.layer_types.size() != cfg_.n_layers())
        fail("layer_types size != n_layers");
    for (auto & t : model_.tensors) by_name_[t.name] = &t;
}

std::vector<float> Graph::w(const std::string & name) const {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) fail("missing tensor " + name);
    if (it->second->resident.empty() && it->second->n_codes > 0)
        fail("tensor dropped from resident " + name);
    return dequantize(*it->second);
}

std::vector<float> Graph::lin(const std::string & wname,
                              const std::vector<float> & x, int64_t seq,
                              int64_t in, int64_t out,
                              const std::string * bias_name) const {
    auto it = by_name_.find(wname);
    if (it == by_name_.end()) fail("missing tensor " + wname);
    const Tensor & t = *it->second;
    std::vector<float> bias;
    const std::vector<float> * bp = nullptr;
    if (bias_name) {
        bias = w(*bias_name);
        bp = &bias;
    }
    if (fast_ && (t.kind == Kind::N9 || t.kind == Kind::I4
                  || t.kind == Kind::I8))
        return quant_linear(t, x, seq, in, out, bp);
    return linear(x, seq, in, w(wname), out, bp);
}

Cache Graph::make_cache(int64_t loops) const {
    if (loops < 1 || loops > cfg_.max_loops) fail("loops out of range");
    Cache c;
    c.loops = loops;
    return c;
}

std::vector<float> Graph::conditioner(double progress, double budget) const {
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
    for (auto & v : h) v = silu(v);
    std::string b2n = "model.loop_conditioner.mlp.2.bias";
    return lin("model.loop_conditioner.mlp.2.weight", h, 1, d, d, &b2n);
}

void Graph::cond_vectors(int64_t layer, int64_t loops, int64_t loop_idx,
                         const std::vector<float> & cond,
                         std::vector<float> & scale,
                         std::vector<float> & shift,
                         std::vector<float> & adapter_gate,
                         std::vector<float> & branch_gate) const {
    int64_t h = cfg_.hidden, r = cfg_.adapter_rank;
    auto it = precomp_.find(std::make_tuple(layer, loops, loop_idx));
    if (it != precomp_.end()) {
        const auto & p = it->second;
        auto take = [&](int64_t off, int64_t n) {
            std::vector<float> v((size_t) n);
            for (int64_t i = 0; i < n; i++) v[(size_t) i] = fp16_to_f32(p[off + i]);
            return v;
        };
        scale = take(0, h);
        shift = take(h, h);
        adapter_gate = take(2 * h, r);
        branch_gate = take(2 * h + r, h);
        return;
    }
    std::string pre = layer_prefix(layer) + "loop_conditioning.";
    auto head = [&](const char * name, int64_t out) {
        std::string bn = pre + name + ".bias";
        return lin(pre + name + ".weight", cond, 1, cfg_.cond_hidden,
                   out, &bn);
    };
    scale = head("gamma_head", h);
    for (auto & v : scale) v += 1.0f;
    shift = head("beta_head", h);
    adapter_gate = head("adapter_gate", r);
    branch_gate = head("gate_head", h);
    for (auto & v : branch_gate) v += 1.0f;
}

uint64_t Graph::precompute_conditioning() {
    if (!precomp_.empty()) {
        uint64_t bytes = 0;
        for (auto & kv : precomp_) bytes += 2 * kv.second.size();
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
                std::vector<float> s, sh, ag, bg;
                cond_vectors(layer, loops, t, cond, s, sh, ag, bg);
                std::vector<uint16_t> p;
                for (auto * v : {&s, &sh, &ag, &bg})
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
        if (t->resident.empty()) continue;
        freed += t->resident_bytes;
        std::vector<uint8_t>().swap(t->resident);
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

std::vector<float> Graph::run_layer(int64_t layer,
                                    const std::vector<float> & x, int64_t seq,
                                    int64_t loops, int64_t loop_idx,
                                    const std::vector<float> * cond,
                                    Cache & cache) const {
    const int64_t H = cfg_.hidden;
    std::string pre = layer_prefix(layer);
    auto norm_w = w(pre + "norm.weight");
    std::vector<float> h((size_t) seq * H);
    for (int64_t s = 0; s < seq; s++)
        rms_norm(&x[(size_t) s * H], norm_w.data(), &h[(size_t) s * H], H,
                 cfg_.rms_eps);

    std::vector<float> branch_gate;
    if (cond) {
        std::vector<float> scale, shift, agate;
        cond_vectors(layer, loops, loop_idx, *cond, scale, shift, agate,
                     branch_gate);
        for (int64_t s = 0; s < seq; s++)
            for (int64_t i = 0; i < H; i++)
                h[(size_t) s * H + i] =
                    scale[(size_t) i] * h[(size_t) s * H + i] + shift[(size_t) i];
        auto low = lin(pre + "loop_conditioning.down_proj.weight", h, seq,
                       H, cfg_.adapter_rank);
        for (int64_t s = 0; s < seq; s++)
            for (int64_t i = 0; i < cfg_.adapter_rank; i++)
                low[(size_t) s * cfg_.adapter_rank + i] *= agate[(size_t) i];
        auto adapt = lin(pre + "loop_conditioning.up_proj.weight", low, seq,
                         cfg_.adapter_rank, H);
        for (size_t i = 0; i < h.size(); i++) h[i] += adapt[i];
    }

    const std::string & type = cfg_.layer_types[(size_t) layer];
    std::vector<float> y;
    if (type == "mlp") {
        auto mid = lin(pre + "mixer.up_proj.weight", h, seq, H,
                       cfg_.intermediate);
        for (auto & v : mid) { v = std::max(v, 0.0f); v *= v; }
        y = lin(pre + "mixer.down_proj.weight", mid, seq,
                cfg_.intermediate, H);
    } else if (type == "full_attention") {
        int64_t qh = cfg_.attn_heads, kvh = cfg_.kv_heads, hd = cfg_.head_dim;
        auto q = lin(pre + "mixer.q_proj.weight", h, seq, H, qh * hd);
        auto k = lin(pre + "mixer.k_proj.weight", h, seq, H, kvh * hd);
        auto v = lin(pre + "mixer.v_proj.weight", h, seq, H, kvh * hd);
        auto & kv = cache.attn[std::make_pair(layer, loop_idx)];
        if (kv.kv_heads == 0) { kv.hot = cfg_.hkv_hot; kv.kv_heads = kvh; kv.head_dim = hd; }
        int64_t past = kv.length();
        int64_t total = past + seq;
        std::vector<float> att((size_t) seq * qh * hd, 0.0f);
        std::vector<float> kvec((size_t) hd), vvec((size_t) hd);
        double scale = 1.0 / std::sqrt((double) hd);
        for (int64_t s = 0; s < seq; s++)
            for (int64_t head = 0; head < qh; head++) {
                int64_t kv_head = head / (qh / kvh);
                const float * qv = &q[((size_t) s * qh + head) * hd];
                std::vector<double> scores((size_t) past + s + 1);
                for (int64_t p = 0; p < past + s + 1; p++) {
                    const float * kp;
                    if (p < past) { kv.read_k(p, kv_head, kvec.data()); kp = kvec.data(); }
                    else kp = &k[((size_t) (p - past) * kvh + kv_head) * hd];
                    double acc = 0;
                    for (int64_t d = 0; d < hd; d++) acc += (double) qv[d] * kp[d];
                    scores[(size_t) p] = acc * scale;
                }
                double mx = *std::max_element(scores.begin(), scores.end());
                double sum = 0;
                for (auto & sc : scores) { sc = std::exp(sc - mx); sum += sc; }
                float * out = &att[((size_t) s * qh + head) * hd];
                for (int64_t p = 0; p < past + s + 1; p++) {
                    const float * vp;
                    if (p < past) { kv.read_v(p, kv_head, vvec.data()); vp = vvec.data(); }
                    else vp = &v[((size_t) (p - past) * kvh + kv_head) * hd];
                    double wt = scores[(size_t) p] / sum;
                    for (int64_t d = 0; d < hd; d++) out[d] += (float) (wt * vp[d]);
                }
                (void) total;
            }
        kv.append(k.data(), v.data(), seq);
        y = lin(pre + "mixer.o_proj.weight", att, seq, qh * hd, H);
    } else if (type == "linear_attention") {
        int64_t m = cfg_.gdp_householder, hv = cfg_.gdp_value_heads;
        int64_t hk = cfg_.gdp_key_heads, dv = cfg_.gdp_value_dim;
        int64_t dk = cfg_.gdp_key_dim, vd = cfg_.gdp_vd(), kd = cfg_.gdp_kd();
        int64_t conv_dim = cfg_.gdp_conv_dim(), keep = cfg_.conv_kernel - 1;
        auto v_proj = lin(pre + "mixer.v_proj.weight", h, seq, H, m * vd);
        auto k_proj = lin(pre + "mixer.k_proj.weight", h, seq, H, m * kd);
        auto q_proj = lin(pre + "mixer.q_proj.weight", h, seq, H, kd);
        // mixed [seq][conv_dim] = [v | k | q]
        std::vector<float> mixed((size_t) seq * conv_dim);
        for (int64_t s = 0; s < seq; s++) {
            float * dst = &mixed[(size_t) s * conv_dim];
            std::memcpy(dst, &v_proj[(size_t) s * m * vd], sizeof(float) * m * vd);
            std::memcpy(dst + m * vd, &k_proj[(size_t) s * m * kd], sizeof(float) * m * kd);
            std::memcpy(dst + m * vd + m * kd, &q_proj[(size_t) s * kd], sizeof(float) * kd);
        }
        auto & st = cache.gdp[std::make_pair(layer, loop_idx)];
        if (st.conv.empty()) st.conv.assign((size_t) keep * conv_dim, 0.0f);
        if (st.state.empty()) st.state.assign((size_t) hv * dv * dk, 0.0f);
        // Depthwise conv1d kernel K over [conv_state | mixed], silu.
        auto conv_w = w(pre + "mixer.conv1d.weight");  // [conv_dim][1][K]
        std::vector<float> conv_in((size_t) (keep + seq) * conv_dim);
        std::memcpy(conv_in.data(), st.conv.data(), sizeof(float) * keep * conv_dim);
        std::memcpy(conv_in.data() + (size_t) keep * conv_dim, mixed.data(),
                    sizeof(float) * seq * conv_dim);
        std::vector<float> conv((size_t) seq * conv_dim);
        for (int64_t s = 0; s < seq; s++)
            for (int64_t c = 0; c < conv_dim; c++) {
                double acc = 0;
                for (int64_t j = 0; j < cfg_.conv_kernel; j++)
                    acc += (double) conv_w[(size_t) c * cfg_.conv_kernel + j]
                         * conv_in[(size_t) (s + j) * conv_dim + c];
                conv[(size_t) s * conv_dim + c] = silu((float) acc);
            }
        std::memcpy(st.conv.data(),
                    conv_in.data() + (size_t) seq * conv_dim,
                    sizeof(float) * keep * conv_dim);

        auto a_proj = lin(pre + "mixer.a_proj.weight", h, seq, H, hv);
        auto b_proj = lin(pre + "mixer.b_proj.weight", h, seq, H, m * hv);
        auto a_log = w(pre + "mixer.A_log");
        auto dt_bias = w(pre + "mixer.dt_bias");
        int64_t repeat = hv / hk;
        std::vector<float> out((size_t) seq * vd);
        for (int64_t s = 0; s < seq; s++) {
            const float * cv = &conv[(size_t) s * conv_dim];
            const float * v_flat = cv;
            const float * k_flat = cv + m * vd;
            const float * q_flat = cv + m * vd + m * kd;
            // l2norm k per (step, key head), q per key head * dk^-0.5
            std::vector<float> kn((size_t) m * hk * dk), qn((size_t) hk * dk);
            for (int64_t step = 0; step < m; step++)
                for (int64_t head = 0; head < hk; head++) {
                    const float * src = k_flat + (step * hk + head) * dk;
                    double ss = 0;
                    for (int64_t d = 0; d < dk; d++) ss += (double) src[d] * src[d];
                    double inv = 1.0 / std::sqrt(ss + 1e-6);
                    for (int64_t d = 0; d < dk; d++)
                        kn[((size_t) step * hk + head) * dk + d] = (float) (src[d] * inv);
                }
            for (int64_t head = 0; head < hk; head++) {
                const float * src = q_flat + head * dk;
                double ss = 0;
                for (int64_t d = 0; d < dk; d++) ss += (double) src[d] * src[d];
                double inv = 1.0 / std::sqrt(ss + 1e-6) / std::sqrt((double) dk);
                for (int64_t d = 0; d < dk; d++)
                    qn[(size_t) head * dk + d] = (float) (src[d] * inv);
            }
            // decay once before writes
            for (int64_t head = 0; head < hv; head++) {
                double decay = std::exp(
                    -std::exp(std::min((double) a_log[(size_t) head], 80.0))
                    * softplus(a_proj[(size_t) s * hv + head] + dt_bias[(size_t) head]));
                float * state = &st.state[(size_t) head * dv * dk];
                for (int64_t i = 0; i < dv * dk; i++) state[i] *= (float) decay;
            }
            for (int64_t step = 0; step < m; step++)
                for (int64_t head = 0; head < hv; head++) {
                    int64_t kh = head / repeat;
                    const float * kt = &kn[((size_t) step * hk + kh) * dk];
                    const float * vt = v_flat + (step * hv + head) * dv;
                    float beta = sigmoid(b_proj[((size_t) s * m + step) * hv + head]);
                    float * state = &st.state[(size_t) head * dv * dk];
                    for (int64_t i = 0; i < dv; i++) {
                        double pred = 0;
                        for (int64_t j = 0; j < dk; j++)
                            pred += (double) state[i * dk + j] * kt[j];
                        double delta = beta * (vt[i] - pred);
                        for (int64_t j = 0; j < dk; j++)
                            state[i * dk + j] += (float) (delta * kt[j]);
                    }
                }
            for (int64_t head = 0; head < hv; head++) {
                int64_t kh = head / repeat;
                const float * qt = &qn[(size_t) kh * dk];
                const float * state = &st.state[(size_t) head * dv * dk];
                for (int64_t i = 0; i < dv; i++) {
                    double acc = 0;
                    for (int64_t j = 0; j < dk; j++)
                        acc += (double) state[i * dk + j] * qt[j];
                    out[(size_t) s * vd + head * dv + i] = (float) acc;
                }
            }
        }
        auto z = lin(pre + "mixer.z_proj.weight", h, seq, H, vd);
        std::vector<float> gated((size_t) seq * vd);
        for (size_t i = 0; i < gated.size(); i++) gated[i] = out[i] * silu(z[i]);
        // grouped RMS norm no affine (hk groups), then norm weight
        auto norm_w2 = w(pre + "mixer.norm.weight");
        std::vector<float> normed((size_t) seq * vd);
        int64_t gsz = vd / hk;
        for (int64_t s = 0; s < seq; s++)
            for (int64_t g = 0; g < hk; g++)
                rms_norm(&gated[(size_t) s * vd + g * gsz], nullptr,
                         &normed[(size_t) s * vd + g * gsz], gsz, cfg_.rms_eps);
        for (int64_t s = 0; s < seq; s++)
            for (int64_t i = 0; i < vd; i++)
                normed[(size_t) s * vd + i] *= norm_w2[(size_t) i];
        y = lin(pre + "mixer.out_proj.weight", normed, seq, vd, H);
    } else {
        fail("unknown layer type " + type);
    }

    if (!branch_gate.empty())
        for (int64_t s = 0; s < seq; s++)
            for (int64_t i = 0; i < H; i++)
                y[(size_t) s * H + i] *= branch_gate[(size_t) i];
    for (size_t i = 0; i < y.size(); i++) y[i] += x[i];
    return y;
}

std::vector<float> Graph::forward(const std::vector<int64_t> & tokens,
                                  Cache & cache) const {
    const int64_t H = cfg_.hidden;
    int64_t seq = (int64_t) tokens.size();
    if (seq <= 0) fail("empty tokens");
    int64_t loops = cache.loops;
    if (loops < 1 || loops > cfg_.max_loops)
        fail("cache loops out of range; use make_cache");
    std::vector<float> h((size_t) seq * H);
    if (fast_) {
        // Row lookup only: never dequantize the whole embedding.
        auto it = by_name_.find("model.embed_tokens.weight");
        if (it == by_name_.end()) fail("missing tensor model.embed_tokens.weight");
        for (int64_t s = 0; s < seq; s++) {
            if (tokens[(size_t) s] < 0 || tokens[(size_t) s] >= cfg_.vocab)
                fail("token out of vocab");
            auto row = dequantize_row(*it->second, tokens[(size_t) s]);
            if ((int64_t) row.size() != H) fail("embedding row width");
            std::memcpy(&h[(size_t) s * H], row.data(), sizeof(float) * H);
        }
    } else {
        auto embed = w("model.embed_tokens.weight");
        for (int64_t s = 0; s < seq; s++) {
            if (tokens[(size_t) s] < 0 || tokens[(size_t) s] >= cfg_.vocab)
                fail("token out of vocab");
            std::memcpy(&h[(size_t) s * H],
                        &embed[(size_t) tokens[(size_t) s] * H],
                        sizeof(float) * H);
        }
    }
    for (int64_t i = 0; i < cfg_.n_input; i++)
        h = run_layer(i, h, seq, loops, 0, nullptr, cache);
    std::vector<float> input_h = h, state = h;
    double budget = (double) std::min(loops, cfg_.max_loops) / cfg_.max_loops;
    std::vector<std::vector<float>> conds;
    for (int64_t t = 0; t < loops; t++)
        conds.push_back(conditioner((double) (t + 1) / loops, budget));

    auto seam_norm_w = w("model.loop_seam.entry_norm.weight");
    std::string su_proj_bn = "model.state_update.proj.bias";
    auto su_alpha = w("model.state_update.base_alpha_raw");

    for (int64_t loop = 0; loop < loops; loop++) {
        std::vector<float> loop_input(state.size());
        for (size_t i = 0; i < state.size(); i++) loop_input[i] = state[i] + input_h[i];
        // seam vectors
        auto seam_head = [&](const char * name) {
            std::string bn = std::string("model.loop_seam.") + name + ".bias";
            return lin(std::string("model.loop_seam.") + name + ".weight",
                       conds[(size_t) loop], 1, cfg_.cond_hidden, H, &bn);
        };
        auto entry_gamma = seam_head("entry_gamma");
        auto entry_beta = seam_head("entry_beta");
        auto input_mix = seam_head("input_mix");
        auto exit_gate = seam_head("exit_gate");
        std::vector<float> x = loop_input;
        if (loop > 0) {
            for (int64_t s = 0; s < seq; s++) {
                std::vector<float> normed((size_t) H);
                rms_norm(&loop_input[(size_t) s * H], seam_norm_w.data(),
                         normed.data(), H, cfg_.rms_eps);
                for (int64_t i = 0; i < H; i++)
                    x[(size_t) s * H + i] =
                        (1.0f + entry_gamma[(size_t) i]) * normed[(size_t) i]
                        + entry_beta[(size_t) i]
                        + input_mix[(size_t) i] * input_h[(size_t) s * H + i];
            }
        }
        for (int64_t i = cfg_.n_input; i < cfg_.n_input + cfg_.n_recurrent; i++)
            x = run_layer(i, x, seq, loops, loop, &conds[(size_t) loop], cache);
        // state update
        auto proj = lin("model.state_update.proj.weight", loop_input, seq, H, H, &su_proj_bn);
        std::vector<float> proposal(state.size());
        for (int64_t s = 0; s < seq; s++)
            for (int64_t i = 0; i < H; i++) {
                size_t idx = (size_t) s * H + i;
                float beta = sigmoid(proj[idx]) * softplus(su_alpha[(size_t) i]);
                proposal[idx] = state[idx] + beta * (x[idx] - state[idx]);
            }
        float base = loop == 0 ? 1.0f : 0.0f;
        for (int64_t s = 0; s < seq; s++)
            for (int64_t i = 0; i < H; i++) {
                size_t idx = (size_t) s * H + i;
                float gate = base + exit_gate[(size_t) i];
                state[idx] = state[idx] + gate * (proposal[idx] - state[idx]);
            }
    }
    h = state;
    for (int64_t i = cfg_.n_input + cfg_.n_recurrent; i < cfg_.n_layers(); i++)
        h = run_layer(i, h, seq, loops, loops - 1, &conds.back(), cache);
    auto norm_f = w("model.norm_f.weight");
    std::vector<float> hidden(h.size());
    for (int64_t s = 0; s < seq; s++)
        rms_norm(&h[(size_t) s * H], norm_f.data(), &hidden[(size_t) s * H], H,
                 cfg_.rms_eps);
    cache.positions += seq;
    return lin("lm_head.weight", hidden, seq, H, cfg_.vocab);
}

}  // namespace tucy
