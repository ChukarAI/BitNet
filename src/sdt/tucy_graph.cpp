// Tucy reference graph implementation. See tucy_graph.h.
#include "tucy_graph.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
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
#if defined(__AVX2__)
#include <immintrin.h>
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

// Exact int16-activation dot, fast form. The activation q (per-32
// absmax/32767, unchanged) is split exactly as
//   q = 256 * qa + (qb + 128),  qa = q >> 8,  qb = (q & 0xFF) - 128
// with qa, qb int8, so on NEON dot(code, q) is two sdot per 16
// codes plus the scalar correction 128 * sum(code) per chunk.
// The previous form widened codes to int16 and used smlal with a
// stack roundtrip and a horizontal reduction per chunk: measured
// on the phone at 0.2 tok/s decode (loop2), far under the traffic
// ceiling. Integer dots here are exact; only the final dy * dot
// combine moves from double-per-chunk to float-vector-per-group,
// a rounding change at the 1e-7 relative level, checked by the
// fixture max_err. On x86 the same q runs through AVX2 madd when
// compiled with it; the scalar fallback uses table decode, never
// division, for the N9 pair index.

// Persistent worker pool: quant_linear is called hundreds of times
// per token, so spawning a thread per call (the old form) paid
// thread creation on every matrix. Workers park on a condition
// variable; dispatch is serialized so concurrent callers cannot
// interleave jobs.
struct QuantPool {
    std::mutex m;
    std::condition_variable cv_start, cv_done;
    std::function<void(int)> job;
    int generation = 0;
    int done = 0;
    int active = 0;  // workers taking part in the current job
    std::vector<std::thread> threads;
    ~QuantPool() {
        {
            std::lock_guard<std::mutex> lk(m);
            generation = -1;
        }
        cv_start.notify_all();
        for (auto & th : threads) th.join();
    }
    void ensure(int extra) {
        while ((int) threads.size() < extra) {
            int idx = (int) threads.size() + 1;  // worker slot
            threads.emplace_back([this, idx] {
                int seen = 0;
                for (;;) {
                    std::function<void(int)> j;
                    {
                        std::unique_lock<std::mutex> lk(m);
                        cv_start.wait(lk, [&] {
                            return generation < 0
                                || (generation != seen && idx <= active);
                        });
                        if (generation < 0) return;
                        seen = generation;
                        j = job;
                    }
                    j(idx);
                    {
                        std::lock_guard<std::mutex> lk(m);
                        if (++done >= active) cv_done.notify_one();
                    }
                }
            });
        }
    }
};

void run_parallel(int workers, const std::function<void(int)> & job) {
    static QuantPool pool;
    static std::mutex dispatch_m;
    std::lock_guard<std::mutex> dispatch(dispatch_m);
    if (workers <= 1) { job(0); return; }
    pool.ensure(workers - 1);
    {
        std::lock_guard<std::mutex> lk(pool.m);
        pool.job = job;
        pool.done = 0;
        pool.active = workers - 1;
        pool.generation++;
    }
    pool.cv_start.notify_all();
    std::exception_ptr main_err;
    try { job(0); } catch (...) { main_err = std::current_exception(); }
    {
        std::unique_lock<std::mutex> lk(pool.m);
        pool.cv_done.wait(lk, [&] { return pool.done >= pool.active; });
        pool.job = nullptr;
    }
    if (main_err) std::rethrow_exception(main_err);
}

// float dot with vector accumulators (GDP state read/write,
// attention scores, rms norm). Replaces scalar double reduction
// chains; rounding differs from double at float precision only.
float dot_f32(const float * a, const float * b, int64_t n) {
#ifdef TUCY_NEON_DOT
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(
            _mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(
            _mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc0),
                             _mm256_extractf128_ps(acc0, 1));
    s128 = _mm_add_ps(s128, _mm_add_ps(_mm256_castps256_ps128(acc1),
                                       _mm256_extractf128_ps(acc1, 1)));
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    float s = _mm_cvtss_f32(s128);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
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
    std::vector<float> dy((size_t) seq * nchunk);
    std::vector<int32_t> sumq((size_t) seq * nchunk);
    std::vector<double> sumx((size_t) seq, 0.0);
#ifdef TUCY_NEON_DOT
    std::vector<int8_t> qa((size_t) seq * in), qb((size_t) seq * in);
#else
    std::vector<int16_t> q((size_t) seq * in);
#endif
    for (int64_t s = 0; s < seq; s++) {
        const float * xr = &x[(size_t) s * in];
        for (int64_t i = 0; i < in; i++) sumx[(size_t) s] += xr[i];
        for (int64_t c = 0; c < nchunk; c++) {
            const float * xc = xr + c * 32;
            float mx = 0;
            for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(xc[i]));
            float d = mx / 32767.0f;
            dy[(size_t) s * nchunk + c] = d;
            int32_t sq = 0;
            if (d == 0) {
#ifdef TUCY_NEON_DOT
                std::memset(&qa[(size_t) s * in + c * 32], 0, 32);
                std::memset(&qb[(size_t) s * in + c * 32], 0, 32);
#else
                std::memset(&q[(size_t) s * in + c * 32], 0,
                            32 * sizeof(int16_t));
#endif
            } else {
                float inv = 1.0f / d;
                for (int i = 0; i < 32; i++) {
                    float v = std::nearbyint(xc[i] * inv);
                    v = std::max(-32767.0f, std::min(32767.0f, v));
                    int32_t qv = (int32_t) v;
                    sq += qv;
#ifdef TUCY_NEON_DOT
                    qa[(size_t) s * in + c * 32 + i] = (int8_t) (qv >> 8);
                    qb[(size_t) s * in + c * 32 + i] =
                        (int8_t) ((qv & 0xFF) - 128);
#else
                    q[(size_t) s * in + c * 32 + i] = (int16_t) qv;
#endif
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
#ifdef TUCY_NEON_DOT
    static const int8_t t1_tab[16] =
        {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
    static const int8_t t2_tab[16] =
        {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
    const int8x16_t vt1 = vld1q_s8(t1_tab);
    const int8x16_t vt2 = vld1q_s8(t2_tab);
    const uint8x16_t vmask = vdupq_n_u8(0xF);
    const int8x16_t veight = vdupq_n_s8(8);
#endif
    // Row outer, token inner: each weight block is decoded once and
    // reused for every token in the chunk (decode-once). Rows are
    // independent, partitioned over the worker pool; each worker
    // writes only its own output columns and accumulates a row in
    // registers, writing y once per row.
    auto run_rows = [&](int64_t o_begin, int64_t o_end) {
    thread_local std::vector<double> acc;
    acc.assign((size_t) seq, 0.0);
    for (int64_t o = o_begin; o < o_end; o++) {
        float beta = 0;
        if (t.kind == Kind::N9) {
            uint64_t groups = t.n_codes / 128;
            uint16_t bh;
            std::memcpy(&bh, r + groups * 68 + (uint64_t) o * 2, 2);
            beta = fp16_to_f32(bh);
        }
        for (int64_t s = 0; s < seq; s++)
            acc[(size_t) s] = (bias ? (*bias)[(size_t) o] : 0.0)
                            + (double) beta * sumx[(size_t) s];
        for (int64_t g = 0; g < groups_per_row; g++) {
            uint64_t flat_g = (uint64_t) o * groups_per_row + g;
            float p0 = 0, p1 = 0;
#ifdef TUCY_NEON_DOT
            int8x16_t ca[8], cb[8];
            int sum_a[4] = {0, 0, 0, 0}, sum_b[4] = {0, 0, 0, 0};
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 8, 0, 0);
                for (int k = 0; k < 4; k++) {
                    uint8x16_t b = vld1q_u8(blk + k * 16);
                    uint8x16_t lo = vandq_u8(b, vmask);
                    uint8x16_t hi = vshrq_n_u8(b, 4);
                    ca[k*2]   = vqtbl1q_s8(vt1, lo);
                    cb[k*2]   = vqtbl1q_s8(vt2, lo);
                    ca[k*2+1] = vqtbl1q_s8(vt1, hi);
                    cb[k*2+1] = vqtbl1q_s8(vt2, hi);
                }
                p0 = gp(blk, 64); p1 = gp(blk, 66);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 8, 0, 0);
                for (int k = 0; k < 4; k++) {
                    uint8x16_t b = vld1q_u8(blk + k * 16);
                    ca[k*2]   = vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(b, vmask)), veight);
                    ca[k*2+1] = vsubq_s8(
                        vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), veight);
                }
                p0 = gp(blk, 64); p1 = gp(blk, 66);
            } else {  // I8: codes already signed in resident
                const uint8_t * blk = r + flat_g * 132;
                __builtin_prefetch(blk + 132 * 8, 0, 0);
                for (int k = 0; k < 8; k++)
                    ca[k] = vld1q_s8((const int8_t *) blk + k * 16);
                p0 = gp(blk, 128); p1 = gp(blk, 130);
            }
            for (int c = 0; c < 4; c++) {
                sum_a[c] = vaddlvq_s8(ca[c*2]) + vaddlvq_s8(ca[c*2+1]);
                if (t.kind == Kind::N9)
                    sum_b[c] = vaddlvq_s8(cb[c*2]) + vaddlvq_s8(cb[c*2+1]);
            }
            for (int64_t s = 0; s < seq; s++) {
                const int8_t * qar = &qa[(size_t) s * in + g * 128];
                const int8_t * qbr = &qb[(size_t) s * in + g * 128];
                float32x4_t facc = vdupq_n_f32(0);
                double corr = 0;
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) s * nchunk + chunk];
                    int32x4_t da = vdotq_s32(vdupq_n_s32(0),
                        ca[c*2], vld1q_s8(qar + c * 32));
                    da = vdotq_s32(da, ca[c*2+1],
                                   vld1q_s8(qar + c * 32 + 16));
                    int32x4_t db = vdotq_s32(vdupq_n_s32(0),
                        ca[c*2], vld1q_s8(qbr + c * 32));
                    db = vdotq_s32(db, ca[c*2+1],
                                   vld1q_s8(qbr + c * 32 + 16));
                    int32x4_t dot = vmlaq_n_s32(db, da, 256);
                    facc = vfmaq_n_f32(facc, vcvtq_f32_s32(dot), d * p0);
                    corr += (double) d * (128.0 * p0 * sum_a[c]
                        + (t.kind == Kind::N9
                               ? 0.0
                               : (double) p1
                                     * sumq[(size_t) s * nchunk + chunk]));
                    if (t.kind == Kind::N9) {
                        int32x4_t ea = vdotq_s32(vdupq_n_s32(0),
                            cb[c*2], vld1q_s8(qar + c * 32));
                        ea = vdotq_s32(ea, cb[c*2+1],
                                       vld1q_s8(qar + c * 32 + 16));
                        int32x4_t eb = vdotq_s32(vdupq_n_s32(0),
                            cb[c*2], vld1q_s8(qbr + c * 32));
                        eb = vdotq_s32(eb, cb[c*2+1],
                                       vld1q_s8(qbr + c * 32 + 16));
                        int32x4_t dot2 = vmlaq_n_s32(eb, ea, 256);
                        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(dot2),
                                           d * p1);
                        corr += (double) d * 128.0 * p1 * sum_b[c];
                    }
                }
                acc[(size_t) s] += (double) vaddvq_f32(facc) + corr;
            }
#elif defined(__AVX2__)
            __m256i ca[4], cb[4];
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 8, 0, 0);
                alignas(16) static const int8_t t1_tab[16] =
                    {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
                alignas(16) static const int8_t t2_tab[16] =
                    {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
                __m128i vt1 = _mm_load_si128((const __m128i *) t1_tab);
                __m128i vt2 = _mm_load_si128((const __m128i *) t2_tab);
                __m128i vmask = _mm_set1_epi8(0xF);
                for (int k = 0; k < 4; k++) {
                    __m128i b = _mm_loadu_si128(
                        (const __m128i *) (blk + k * 16));
                    __m128i lo = _mm_and_si128(b, vmask);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), vmask);
                    ca[k] = _mm256_set_m128i(_mm_shuffle_epi8(vt1, hi),
                                             _mm_shuffle_epi8(vt1, lo));
                    cb[k] = _mm256_set_m128i(_mm_shuffle_epi8(vt2, hi),
                                             _mm_shuffle_epi8(vt2, lo));
                }
                p0 = gp(blk, 64); p1 = gp(blk, 66);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + flat_g * 68;
                __builtin_prefetch(blk + 68 * 8, 0, 0);
                __m128i vmask = _mm_set1_epi8(0xF);
                __m128i veight = _mm_set1_epi8(8);
                for (int k = 0; k < 4; k++) {
                    __m128i b = _mm_loadu_si128(
                        (const __m128i *) (blk + k * 16));
                    __m128i lo = _mm_sub_epi8(_mm_and_si128(b, vmask), veight);
                    __m128i hi = _mm_sub_epi8(
                        _mm_and_si128(_mm_srli_epi16(b, 4), vmask), veight);
                    ca[k] = _mm256_set_m128i(hi, lo);
                }
                p0 = gp(blk, 64); p1 = gp(blk, 66);
            } else {
                const uint8_t * blk = r + flat_g * 132;
                __builtin_prefetch(blk + 132 * 8, 0, 0);
                for (int k = 0; k < 4; k++)
                    ca[k] = _mm256_loadu_si256(
                        (const __m256i *) (blk + k * 32));
                p0 = gp(blk, 128); p1 = gp(blk, 130);
            }
            auto dot32 = [&](__m256i code, const int16_t * qr) {
                __m256i lo = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(code)),
                    _mm256_loadu_si256((const __m256i *) qr));
                __m256i hi = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(code, 1)),
                    _mm256_loadu_si256((const __m256i *) (qr + 16)));
                return _mm256_add_epi32(lo, hi);
            };
            for (int64_t s = 0; s < seq; s++) {
                const int16_t * qr = &q[(size_t) s * in + g * 128];
                __m256 facc = _mm256_setzero_ps();
                double corr = 0;
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) s * nchunk + chunk];
                    __m256 term = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(dot32(ca[c], qr + c * 32)),
                        _mm256_set1_ps(d * p0));
                    facc = _mm256_add_ps(facc, term);
                    if (t.kind == Kind::N9) {
                        __m256 term2 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(dot32(cb[c], qr + c * 32)),
                            _mm256_set1_ps(d * p1));
                        facc = _mm256_add_ps(facc, term2);
                    } else {
                        corr += (double) d * p1
                              * sumq[(size_t) s * nchunk + chunk];
                    }
                }
                __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(facc),
                                         _mm256_extractf128_ps(facc, 1));
                s128 = _mm_hadd_ps(s128, s128);
                s128 = _mm_hadd_ps(s128, s128);
                acc[(size_t) s] += (double) _mm_cvtss_f32(s128) + corr;
            }
#else
            int8_t code_a[128], code_b[128];
            const int8_t * pa = code_a;
            const int8_t * pb = nullptr;
            if (t.kind == Kind::N9) {
                const uint8_t * blk = r + flat_g * 68;
                static const int8_t t1_tab[16] =
                    {-1,-1,-1,0,0,0,1,1,1,0,0,0,0,0,0,0};
                static const int8_t t2_tab[16] =
                    {-1,0,1,-1,0,1,-1,0,1,0,0,0,0,0,0,0};
                for (int k = 0; k < 4; k++)
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[k * 16 + i];
                        code_a[k*32 + i]      = t1_tab[b & 0xF];
                        code_b[k*32 + i]      = t2_tab[b & 0xF];
                        code_a[k*32 + 16 + i] = t1_tab[b >> 4];
                        code_b[k*32 + 16 + i] = t2_tab[b >> 4];
                    }
                pb = code_b;
                p0 = gp(blk, 64); p1 = gp(blk, 66);
            } else if (t.kind == Kind::I4) {
                const uint8_t * blk = r + flat_g * 68;
                for (int k = 0; k < 4; k++)
                    for (int i = 0; i < 16; i++) {
                        uint8_t b = blk[k * 16 + i];
                        code_a[k*32 + i]      = (int8_t) ((b & 0xF) - 8);
                        code_a[k*32 + 16 + i] = (int8_t) ((b >> 4) - 8);
                    }
                p0 = gp(blk, 64); p1 = gp(blk, 66);
            } else {
                const uint8_t * blk = r + flat_g * 132;
                pa = (const int8_t *) blk;
                p0 = gp(blk, 128); p1 = gp(blk, 130);
            }
            for (int64_t s = 0; s < seq; s++) {
                const int16_t * qr = &q[(size_t) s * in + g * 128];
                double gacc = 0;
                for (int c = 0; c < 4; c++) {
                    int64_t chunk = g * 4 + c;
                    float d = dy[(size_t) s * nchunk + chunk];
                    int32_t da = 0;
                    for (int i = 0; i < 32; i++)
                        da += (int32_t) pa[c*32+i] * qr[c*32+i];
                    if (pb) {
                        int32_t db = 0;
                        for (int i = 0; i < 32; i++)
                            db += (int32_t) pb[c*32+i] * qr[c*32+i];
                        gacc += (double) d * (p0 * da + p1 * db);
                    } else {
                        gacc += (double) d * (p0 * da
                               + p1 * sumq[(size_t) s * nchunk + chunk]);
                    }
                }
                acc[(size_t) s] += gacc;
            }
#endif
        }
        for (int64_t s = 0; s < seq; s++)
            y[(size_t) s * out + o] = (float) acc[(size_t) s];
    }
    };
    int workers = std::min<int64_t>(quant_threads(), out);
    if (workers <= 1 || out < 64) {
        run_rows(0, out);
    } else {
        std::vector<std::exception_ptr> errors((size_t) workers);
        int64_t chunk = (out + workers - 1) / workers;
        run_parallel(workers, [&](int w) {
            int64_t begin = w * chunk;
            int64_t end = std::min(out, begin + chunk);
            if (begin >= end) return;
            try { run_rows(begin, end); }
            catch (...) { errors[(size_t) w] = std::current_exception(); }
        });
        for (auto & e : errors) if (e) std::rethrow_exception(e);
    }
    return y;
}

namespace {

void rms_norm(const float * x, const float * w, float * y, int64_t n,
              double eps) {
    double ss = dot_f32(x, x, n);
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

const std::vector<float> & Graph::w(const std::string & name) const {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) fail("missing tensor " + name);
    if (it->second->resident.empty() && it->second->n_codes > 0)
        fail("tensor dropped from resident " + name);
    if (it->second->n_codes <= (1u << 20)) {
        auto cit = small_w_.find(name);
        if (cit != small_w_.end()) return cit->second;
        return small_w_.emplace(name, dequantize(*it->second))
            .first->second;
    }
    scratch_w_ = dequantize(*it->second);
    return scratch_w_;
}

std::vector<float> Graph::lin(const std::string & wname,
                              const std::vector<float> & x, int64_t seq,
                              int64_t in, int64_t out,
                              const std::string * bias_name) const {
    auto it = by_name_.find(wname);
    if (it == by_name_.end()) fail("missing tensor " + wname);
    const Tensor & t = *it->second;
    std::vector<float> bias_copy;
    const std::vector<float> * bp = nullptr;
    if (bias_name) {
        const std::vector<float> & b = w(*bias_name);
        // A large bias would sit in the w() scratch slot and be
        // overwritten by the weight lookup below; copy that case.
        if (b.size() > (1u << 20)) { bias_copy = b; bp = &bias_copy; }
        else bp = &b;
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
    auto key = std::make_tuple(progress, budget, fast_);
    auto cit = conditioner_cache_.find(key);
    if (cit != conditioner_cache_.end()) return cit->second;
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
    auto out = lin("model.loop_conditioner.mlp.2.weight", h, 1, d, d, &b2n);
    conditioner_cache_[key] = out;
    return out;
}

void Graph::cond_vectors(int64_t layer, int64_t loops, int64_t loop_idx,
                         const std::vector<float> & cond,
                         std::vector<float> & scale,
                         std::vector<float> & shift,
                         std::vector<float> & adapter_gate,
                         std::vector<float> & branch_gate) const {
    int64_t h = cfg_.hidden, r = cfg_.adapter_rank;
    auto key = std::make_tuple(layer, loops, loop_idx);
    auto it = precomp_.find(key);
    if (it != precomp_.end()) {
        auto cit = cond_f32_.find(key);
        if (cit == cond_f32_.end()) {
            const auto & p = it->second;
            std::array<std::vector<float>, 4> v;
            const int64_t offs[4] = {0, h, 2 * h, 2 * h + r};
            const int64_t ns[4] = {h, h, r, h};
            for (int k = 0; k < 4; k++) {
                v[k].resize((size_t) ns[k]);
                for (int64_t i = 0; i < ns[k]; i++)
                    v[k][(size_t) i] = fp16_to_f32(p[offs[k] + i]);
            }
            cit = cond_f32_.emplace(key, std::move(v)).first;
        }
        scale = cit->second[0];
        shift = cit->second[1];
        adapter_gate = cit->second[2];
        branch_gate = cit->second[3];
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
    const auto & norm_w = w(pre + "norm.weight");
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
                    scores[(size_t) p] = dot_f32(qv, kp, hd) * scale;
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
        const auto & conv_w = w(pre + "mixer.conv1d.weight");  // [conv_dim][1][K]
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
        const auto & a_log = w(pre + "mixer.A_log");
        const auto & dt_bias = w(pre + "mixer.dt_bias");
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
                        float pred = dot_f32(state + i * dk, kt, dk);
                        double delta = beta * (vt[i] - pred);
                        for (int64_t j = 0; j < dk; j++)
                            state[i * dk + j] += (float) (delta * kt[j]);
                    }
                }
            for (int64_t head = 0; head < hv; head++) {
                int64_t kh = head / repeat;
                const float * qt = &qn[(size_t) kh * dk];
                const float * state = &st.state[(size_t) head * dv * dk];
                for (int64_t i = 0; i < dv; i++)
                    out[(size_t) s * vd + head * dv + i] =
                        dot_f32(state + i * dk, qt, dk);
            }
        }
        auto z = lin(pre + "mixer.z_proj.weight", h, seq, H, vd);
        std::vector<float> gated((size_t) seq * vd);
        for (size_t i = 0; i < gated.size(); i++) gated[i] = out[i] * silu(z[i]);
        // grouped RMS norm no affine (hk groups), then norm weight
        const auto & norm_w2 = w(pre + "mixer.norm.weight");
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
                                  Cache & cache, int logits) const {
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
        const auto & embed = w("model.embed_tokens.weight");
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

    const auto & seam_norm_w = w("model.loop_seam.entry_norm.weight");
    std::string su_proj_bn = "model.state_update.proj.bias";
    const auto & su_alpha = w("model.state_update.base_alpha_raw");

    for (int64_t loop = 0; loop < loops; loop++) {
        std::vector<float> loop_input(state.size());
        for (size_t i = 0; i < state.size(); i++) loop_input[i] = state[i] + input_h[i];
        // Seam vectors depend only on (loops, loop): cache them
        // instead of four small linears per token.
        auto seam_key = std::make_tuple(loops, loop, fast_);
        auto seam_it = seam_cache_.find(seam_key);
        if (seam_it == seam_cache_.end()) {
            auto seam_head = [&](const char * name) {
                std::string bn =
                    std::string("model.loop_seam.") + name + ".bias";
                return lin(std::string("model.loop_seam.") + name
                               + ".weight",
                           conds[(size_t) loop], 1, cfg_.cond_hidden, H,
                           &bn);
            };
            std::array<std::vector<float>, 4> v;
            v[0] = seam_head("entry_gamma");
            v[1] = seam_head("entry_beta");
            v[2] = seam_head("input_mix");
            v[3] = seam_head("exit_gate");
            seam_it = seam_cache_.emplace(seam_key, std::move(v)).first;
        }
        const auto & entry_gamma = seam_it->second[0];
        const auto & entry_beta = seam_it->second[1];
        const auto & input_mix = seam_it->second[2];
        const auto & exit_gate = seam_it->second[3];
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
    cache.positions += seq;
    if (logits == 2) return {};
    const auto & norm_f = w("model.norm_f.weight");
    if (logits == 1) {
        std::vector<float> hidden((size_t) H);
        rms_norm(&h[(size_t) (seq - 1) * H], norm_f.data(), hidden.data(),
                 H, cfg_.rms_eps);
        return lin("lm_head.weight", hidden, 1, H, cfg_.vocab);
    }
    std::vector<float> hidden(h.size());
    for (int64_t s = 0; s < seq; s++)
        rms_norm(&h[(size_t) s * H], norm_f.data(), &hidden[(size_t) s * H], H,
                 cfg_.rms_eps);
    return lin("lm_head.weight", hidden, seq, H, cfg_.vocab);
}

}  // namespace tucy
