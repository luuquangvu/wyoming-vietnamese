// ZeroTTS on ggml. See ../include/zerotts.h for the contract and why this
// exists; docs/RUNTIME.md in the repo root for the reference semantics this
// reproduces, and model/backbone.py / inference/export_onnx.py in the research
// repo for the originals.
//
// Layout conventions, once, because everything below assumes them:
//
//   * A weight is stored the way nn.Linear stores it, (out, in), which in ggml
//     is ne0=in, ne1=out — exactly what ggml_mul_mat wants on its left. No
//     transposes at run time; the converter did the one that was needed.
//   * Activations are (d_model, n_tokens). Heads split as (d_head, n_head,
//     n_tokens) and permute to (d_head, n_tokens, n_head) for the score matmul.
//   * The K cache is position-major — element (dh, h, p) at p*d_model +
//     h*d_head + dh. The V cache is stored transposed, (n_ctx, d_model), so the
//     attention-weight matmul reads it without a per-frame copy. This is
//     llama.cpp's layout and the views below mirror it.

#include "zerotts.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

// From config.json's special_tokens. The control channel only ever emits
// <slot> or <eoa>; <soa> opens the audio stream.
static const int32_t SOA_ID  = 3;
static const int32_t SLOT_ID = 4;
static const int32_t EOA_ID  = 5;

// KV cache depth. The Python runtime's max_frames ceiling is 1500 frames
// (120 s at 12.5 Hz); the cache holds the voice block and <soa> on top.
static const int ZT_MAX_FRAMES = 1500;
static const int ZT_MAX_TEXT   = 512;   // Backbone.max_text_len

struct zt_norm { ggml_tensor * w = nullptr; ggml_tensor * b = nullptr; };
struct zt_attn {
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;
    ggml_tensor * qkv = nullptr;  // stacked local projections, when their types match
};
struct zt_ffn  { ggml_tensor * up_w = nullptr, * up_b = nullptr,
                             * down_w = nullptr, * down_b = nullptr; };

struct zt_txt_layer { zt_norm n_attn, n_ffn; zt_attn attn; zt_ffn ffn; };
struct zt_dec_layer { zt_norm n_self, n_cross, n_context, n_ffn;
                      zt_attn self_a, cross_a; zt_ffn ffn; };
struct zt_loc_layer { zt_norm n_attn, n_ffn; zt_attn attn; zt_ffn ffn; };

namespace {

// A scratch context for one graph build. ggml graphs here are small (a few
// hundred nodes) and cheap to rebuild, so callers that run once per frame
// construct one on the stack rather than caching graphs keyed on shape.
struct scratch {
    uint8_t * mem_ptr = nullptr;
    size_t    mem_size = 0;
    ggml_context * c  = nullptr;
    ggml_cgraph  * gf = nullptr;

    explicit scratch(size_t n_nodes = 4096) {
        thread_local static std::vector<uint8_t> tls_mem;
        const size_t req_size = ggml_tensor_overhead() * n_nodes +
                                ggml_graph_overhead_custom(n_nodes, false);
        if (tls_mem.size() < req_size) {
            tls_mem.resize(req_size);
        }
        mem_ptr = tls_mem.data();
        mem_size = req_size;
        ggml_init_params ip = { mem_size, mem_ptr, /*no_alloc*/ true };
        c  = ggml_init(ip);
        gf = ggml_new_graph_custom(c, n_nodes, false);
    }
    ~scratch() { if (c) ggml_free(c); }
};

// One depth of the local (frame) transformer, built once per model load.
//
// The topology of a local step never changes while a model is loaded, and
// building its 139-node graph plus re-planning its allocations accounts for
// roughly 8% of the local transformer's run time when repeated 17 times per
// frame. Each depth therefore keeps its own graph and allocator alive; the
// per-frame path only writes the input tensor, computes, and reads the logits.
// A private allocator per depth is required because ggml's graph allocator only
// tracks the allocations of the last graph it planned.
struct zt_local_graph {
    std::vector<uint8_t> mem;
    ggml_context *       ctx   = nullptr;
    ggml_cgraph *        gf    = nullptr;
    ggml_gallocr_t       alloc = nullptr;
    ggml_tensor *        in_h        = nullptr;
    ggml_tensor *        in_id       = nullptr;
    ggml_tensor *        in_ctrl_ids = nullptr;
    ggml_tensor *        logits      = nullptr;

    ~zt_local_graph() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx)   ggml_free(ctx);
    }
};

} // namespace

struct zt_pack_workspace {
    std::mutex mu;
    std::condition_variable pack_cv;
    std::condition_variable exit_cv;
    std::vector<int8_t> yqs;
    std::vector<float> yd;
    int phase = 0;
    int arrived = 0;
    int pack_done = 0;
    int exit_done = 0;
    int exit_generation = 0;
    bool pack_ready = false;
};

struct zerotts_context {
    zerotts_hparams hp{};

    ggml_backend_t         backend  = nullptr;
    ggml_threadpool *      threadpool = nullptr;
    ggml_context *         ctx_w    = nullptr;
    ggml_backend_buffer_t  buf_w    = nullptr;
    ggml_context *         ctx_kv   = nullptr;
    ggml_backend_buffer_t  buf_kv   = nullptr;
    ggml_gallocr_t         alloc    = nullptr;
    zt_pack_workspace      pack_ws;
    std::vector<std::unique_ptr<zt_local_graph>> local_graphs;
    int                    n_threads = 4;
    int                    max_codebooks = 0;

    // weights
    ggml_tensor * text_embed = nullptr;      // also the control head (tied)
    ggml_tensor * text_ln_f_w = nullptr, * text_ln_f_b = nullptr;
    ggml_tensor * ln_f_w = nullptr, * ln_f_b = nullptr;
    ggml_tensor * depth_embed = nullptr;
    ggml_tensor * local_ln_f_w = nullptr, * local_ln_f_b = nullptr;
    std::vector<zt_txt_layer> txt;
    std::vector<zt_dec_layer> dec;
    std::vector<zt_loc_layer> loc;
    std::vector<ggml_tensor *> audio_embed, audio_head;

    // caches
    int n_ctx = 0;                            // n_voice_queries + 1 + max frames
    std::vector<ggml_tensor *> kv_k, kv_v;    // global decoder self-attention
    std::vector<ggml_tensor *> cx_k, cx_v;    // cross-attention to text (per segment)
    std::vector<ggml_tensor *> lkv_k, lkv_v;  // local depth transformer

    int n_kv   = 0;   // decoder positions written so far
    int n_text = 0;   // text tokens in the current segment

    std::vector<float>   h;      // current global hidden, d_model
    std::vector<uint8_t> seen;   // repetition history, num_codebooks * codebook_size
    // Voice latent whose prefix already occupies decoder positions [0, V).
    std::vector<float>   prefix_voice;

    double t_text = 0, t_frame = 0, t_advance = 0;   // ms
    int    n_frames = 0;
};

// ── small helpers ───────────────────────────────────────────────────────────

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static ggml_tensor * zt_layer_norm(ggml_context * c, ggml_tensor * x,
                                   const zt_norm & n, float eps) {
    x = ggml_norm(c, x, eps);
    x = ggml_mul(c, x, n.w);
    return ggml_add(c, x, n.b);
}

static constexpr size_t ZT_INPUT_ROW_BYTES = 4352;  // 4096 columns in Q8_0

#if (defined(__x86_64__) || defined(__i386__)) && defined(__SSSE3__) && \
    (!defined(__AVX__) || (defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)))
// Fast single-row (Q4_0) and multi-token (Q8_0) matmuls for x86 CPUs that use
// the 128-bit SSSE3 path or the AVX2/FMA/F16C path in ggml. The integer dot
// lanes and float accumulation order match those reference paths so audio
// output stays bit-identical. Wider variants without this guard keep ggml's
// native kernels unchanged.
#define ZT_X86_FAST_KERNELS 1
#include <immintrin.h>
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define ZT_AVX2_KERNELS 1
#else
#define ZT_SSSE3_KERNELS 1
#endif

struct zt_q8_block { uint16_t d; int8_t qs[32]; };
struct zt_block_q4_0 { uint16_t d; uint8_t qs[16]; };
static_assert(sizeof(zt_q8_block) == 34, "q8_0 block layout");
static_assert(sizeof(zt_block_q4_0) == 18, "q4_0 block layout");

static inline float zt_fp32_from_bits(uint32_t v) {
    float f;
    memcpy(&f, &v, sizeof(f));
    return f;
}

static inline uint32_t zt_fp32_to_bits(float f) {
    uint32_t v;
    memcpy(&v, &f, sizeof(v));
    return v;
}

#if !defined(ZT_AVX2_KERNELS)
static inline float zt_f16_to_f32_software(uint16_t h) {
    // Same IEEE conversion as ggml's fp16 lookup table, without linking its
    // internal table symbol.
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value =
        zt_fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float denormalized_value =
        zt_fp32_from_bits((two_w >> 17) | magic_mask) - 0.5f;
    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? zt_fp32_to_bits(denormalized_value)
                                     : zt_fp32_to_bits(normalized_value));
    return zt_fp32_from_bits(result);
}

struct zt_f16_table {
    float values[1 << 16];
    zt_f16_table() {
        for (uint32_t i = 0; i < (1u << 16); ++i) {
            values[i] = zt_f16_to_f32_software((uint16_t) i);
        }
    }
};

static const zt_f16_table zt_f16_lookup;
#endif

static inline float zt_f16_to_f32(uint16_t h) {
#if defined(ZT_AVX2_KERNELS)
    return _cvtsh_ss(h);
#else
    return zt_f16_lookup.values[h];
#endif
}

#if defined(ZT_AVX2_KERNELS)

static inline __m256 zt_mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, dot));
}

static inline float zt_hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

struct zt_yblock_info {
    __m256i y;
    __m256i corr;
    float d;
};

static inline void zt_prepare_yblock_info(const uint8_t * input, int nb,
                                          zt_yblock_info * infos) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const uint8_t * ptr = input;
    for (int ib = 0; ib < nb; ++ib) {
        const auto * yb = (const zt_q8_block *) ptr;
        infos[ib].d = zt_f16_to_f32(yb->d);
        infos[ib].y = _mm256_loadu_si256((const __m256i *) yb->qs);
        const __m256i s = _mm256_madd_epi16(
            ones16, _mm256_maddubs_epi16(ones8, infos[ib].y));
        infos[ib].corr = _mm256_slli_epi32(s, 3);
        ptr += sizeof(zt_q8_block);
    }
}

// Q4_0 unsigned nibbles times Q8_0 weights, minus 8*sum(weights) per int32 lane.
static inline float zt_dot_q4_0_q8_0_kernel(const uint8_t * xrow, int nb,
                                            const zt_yblock_info * infos) {
    const __m128i mask128 = _mm_set1_epi8(0xF);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const auto * xb = (const zt_block_q4_0 *) xrow + ib;
        const __m128i tmp = _mm_loadu_si128((const __m128i *) xb->qs);
        const __m128i lo = _mm_and_si128(mask128, tmp);
        const __m128i hi = _mm_and_si128(mask128, _mm_srli_epi16(tmp, 4));
        const __m256i nibbles = _mm256_inserti128_si256(
            _mm256_castsi128_si256(lo), hi, 1);
        __m256i dot = _mm256_madd_epi16(
            ones16, _mm256_maddubs_epi16(nibbles, infos[ib].y));
        dot = _mm256_sub_epi32(dot, infos[ib].corr);
        const __m256 q = _mm256_cvtepi32_ps(dot);
        const __m256 d = _mm256_set1_ps(zt_f16_to_f32(xb->d) * infos[ib].d);
        acc = _mm256_fmadd_ps(d, q, acc);
    }
    return zt_hsum_float_8(acc);
}

static inline void zt_q8_matmul_rows(const uint8_t * rows, int64_t row_stride,
                                     int nb, int n_tok, float * out,
                                     int64_t out_stride, const float * bias,
                                     int64_t row_start, int64_t row_end,
                                     const int8_t * yqs, const float * yd) {
    alignas(32) static thread_local float accs[512][8];
    static thread_local float sums[512];
    for (int64_t row = row_start; row < row_end; ++row) {
        for (int t = 0; t < n_tok; ++t) {
            _mm256_store_ps(accs[t], _mm256_setzero_ps());
        }
        const uint8_t * wrow = rows + row_stride * row;
        for (int ib = 0; ib < nb; ++ib) {
            const auto * wb = (const zt_q8_block *) (wrow + (size_t) ib * sizeof(zt_q8_block));
            const __m256i qx = _mm256_loadu_si256((const __m256i *) wb->qs);
            const float dx = zt_f16_to_f32(wb->d);
            const int8_t * yptr = yqs + (size_t) ib * n_tok * 32;
            const float * dptr = yd + (size_t) ib * n_tok;
            for (int t = 0; t < n_tok; ++t) {
                const __m256i qy = _mm256_loadu_si256(
                    (const __m256i *) (yptr + (size_t) t * 32));
                const __m256 q = zt_mul_sum_i8_pairs_float(qx, qy);
                const __m256 d = _mm256_set1_ps(dx * dptr[t]);
                __m256 acc = _mm256_load_ps(accs[t]);
                acc = _mm256_fmadd_ps(d, q, acc);
                _mm256_store_ps(accs[t], acc);
            }
        }
        for (int t = 0; t < n_tok; ++t) {
            sums[t] = zt_hsum_float_8(_mm256_load_ps(accs[t]));
        }
        const float b = bias ? bias[row] : 0.0f;
        for (int t = 0; t < n_tok; ++t) {
            out[(size_t) t * out_stride + row] = bias ? sums[t] + b : sums[t];
        }
    }
}

#else

static inline __m128i zt_mul_sum_i8_pairs(const __m128i x, const __m128i y) {
    const __m128i ax = _mm_sign_epi8(x, x);
    const __m128i sy = _mm_sign_epi8(y, x);
    const __m128i dot = _mm_maddubs_epi16(ax, sy);
    const __m128i ones = _mm_set1_epi16(1);
    return _mm_madd_epi16(ones, dot);
}

static inline int zt_dot_q8_0_q8_0_32(const int8_t * x, const int8_t * y) {
    __m128i s0 = zt_mul_sum_i8_pairs(
        _mm_loadu_si128((const __m128i *) x),
        _mm_loadu_si128((const __m128i *) y));
    __m128i s1 = zt_mul_sum_i8_pairs(
        _mm_loadu_si128((const __m128i *) (x + 16)),
        _mm_loadu_si128((const __m128i *) (y + 16)));
    __m128i v = _mm_add_epi32(s0, s1);
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return _mm_cvtsi128_si32(v);
}

static inline float zt_hsum_float_4x4(const __m128 a, const __m128 b,
                                      const __m128 c, const __m128 d) {
    __m128 res_0 = _mm_hadd_ps(a, b);
    __m128 res_1 = _mm_hadd_ps(c, d);
    __m128 res = _mm_hadd_ps(res_0, res_1);
    res = _mm_hadd_ps(res, res);
    res = _mm_hadd_ps(res, res);
    return _mm_cvtss_f32(res);
}

struct zt_yblock_info {
    __m128i y0;
    __m128i y1;
    __m128i corr0;
    __m128i corr1;
    float d;
};

static inline void zt_prepare_yblock_info(const uint8_t * input, int nb,
                                          zt_yblock_info * infos) {
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const uint8_t * ptr = input;
    for (int ib = 0; ib < nb; ++ib) {
        const auto * yb = (const zt_q8_block *) ptr;
        infos[ib].d = zt_f16_to_f32(yb->d);
        infos[ib].y0 = _mm_loadu_si128((const __m128i *) yb->qs);
        infos[ib].y1 = _mm_loadu_si128((const __m128i *) (yb->qs + 16));
        const __m128i s0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, infos[ib].y0), ones16);
        const __m128i s1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, infos[ib].y1), ones16);
        infos[ib].corr0 = _mm_slli_epi32(s0, 3);
        infos[ib].corr1 = _mm_slli_epi32(s1, 3);
        ptr += sizeof(zt_q8_block);
    }
}

static inline float zt_dot_q4_0_q8_0_kernel(const uint8_t * xrow, int nb,
                                            const zt_yblock_info * infos) {
    const __m128i lowMask = _mm_set1_epi8(0xF);
    const __m128i ones16 = _mm_set1_epi16(1);
    __m128 acc_0 = _mm_setzero_ps();
    __m128 acc_1 = _mm_setzero_ps();
    __m128 acc_2 = _mm_setzero_ps();
    __m128 acc_3 = _mm_setzero_ps();
    for (int ib = 0; ib + 1 < nb; ib += 2) {
        const auto * xb0 = (const zt_block_q4_0 *) xrow + ib;
        const auto * xb1 = (const zt_block_q4_0 *) xrow + ib + 1;
        const __m128i q0 = _mm_loadu_si128((const __m128i *) xb0->qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) xb1->qs);
        const __m128i q0_lo = _mm_and_si128(lowMask, q0);
        const __m128i q0_hi = _mm_and_si128(lowMask, _mm_srli_epi64(q0, 4));
        const __m128i q1_lo = _mm_and_si128(lowMask, q1);
        const __m128i q1_hi = _mm_and_si128(lowMask, _mm_srli_epi64(q1, 4));
        __m128i i32_0 = _mm_madd_epi16(_mm_maddubs_epi16(q0_lo, infos[ib].y0), ones16);
        i32_0 = _mm_sub_epi32(i32_0, infos[ib].corr0);
        __m128i i32_1 = _mm_madd_epi16(_mm_maddubs_epi16(q0_hi, infos[ib].y1), ones16);
        i32_1 = _mm_sub_epi32(i32_1, infos[ib].corr1);
        __m128i i32_2 = _mm_madd_epi16(_mm_maddubs_epi16(q1_lo, infos[ib + 1].y0), ones16);
        i32_2 = _mm_sub_epi32(i32_2, infos[ib + 1].corr0);
        __m128i i32_3 = _mm_madd_epi16(_mm_maddubs_epi16(q1_hi, infos[ib + 1].y1), ones16);
        i32_3 = _mm_sub_epi32(i32_3, infos[ib + 1].corr1);

        const __m128 d_0_1 = _mm_set1_ps(zt_f16_to_f32(xb0->d) * infos[ib].d);
        const __m128 d_2_3 = _mm_set1_ps(zt_f16_to_f32(xb1->d) * infos[ib + 1].d);
        acc_0 = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(i32_0), d_0_1), acc_0);
        acc_1 = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(i32_1), d_0_1), acc_1);
        acc_2 = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(i32_2), d_2_3), acc_2);
        acc_3 = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(i32_3), d_2_3), acc_3);
    }
    return zt_hsum_float_4x4(acc_0, acc_1, acc_2, acc_3);
}

static inline void zt_q8_matmul_rows(const uint8_t * rows, int64_t row_stride,
                                     int nb, int n_tok, float * out,
                                     int64_t out_stride, const float * bias,
                                     int64_t row_start, int64_t row_end,
                                     const int8_t * yqs, const float * yd) {
    static thread_local std::vector<float> sums;
    sums.resize((size_t) n_tok);
    for (int64_t row = row_start; row < row_end; ++row) {
        std::fill(sums.begin(), sums.end(), 0.0f);
        const uint8_t * wrow = rows + row_stride * row;
        for (int ib = 0; ib < nb; ++ib) {
            const auto * wb = (const zt_q8_block *) (wrow + (size_t) ib * sizeof(zt_q8_block));
            const float dx = zt_f16_to_f32(wb->d);
            const int8_t * yptr = yqs + (size_t) ib * n_tok * 32;
            const float * dptr = yd + (size_t) ib * n_tok;
            for (int t = 0; t < n_tok; ++t) {
                const int sumi = zt_dot_q8_0_q8_0_32(wb->qs, yptr + (size_t) t * 32);
                sums[t] += (float) sumi * (dx * dptr[t]);
            }
        }
        const float b = bias ? bias[row] : 0.0f;
        for (int t = 0; t < n_tok; ++t) {
            out[(size_t) t * out_stride + row] = bias ? sums[t] + b : sums[t];
        }
    }
}

#endif

// Pack every token of an F32 matrix into block-major Q8_0 rows once per op.
static void zt_pack_q8_tokens(const ggml_tensor * x, int ith, int nth,
                              int8_t * yqs, float * yd) {
    const int cols = (int) x->ne[0];
    const int n_tok = (int) x->ne[1];
    const int nb = cols / 32;
    static thread_local std::vector<uint8_t> tmp;
    const size_t row_size = (size_t) nb * sizeof(zt_q8_block);
    const size_t x_row_bytes = x->nb[1];
    const auto from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    tmp.resize(row_size);
    for (int t = ith; t < n_tok; t += nth) {
        const char * token = (const char *) x->data + (size_t) t * x_row_bytes;
        from_float((const float *) token, tmp.data(), cols);
        for (int ib = 0; ib < nb; ++ib) {
            const auto * yb = (const zt_q8_block *) (tmp.data() +
                                                     (size_t) ib * sizeof(zt_q8_block));
            memcpy(yqs + ((size_t) ib * n_tok + t) * 32, yb->qs, 32);
            yd[(size_t) ib * n_tok + t] = zt_f16_to_f32(yb->d);
        }
    }
}

static void zt_quantized_matmul(ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ws = static_cast<zt_pack_workspace *>(userdata);
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const float * bias = dst->src[2] ? (const float *) dst->src[2]->data : nullptr;
    const int cols = (int) w->ne[0];
    const int n_tok = (int) x->ne[1];
    const int nb = cols / 32;
    const auto * rows = (const uint8_t *) w->data;
    const size_t n_blocks = (size_t) nb * n_tok;

    int8_t * yqs = nullptr;
    const float * yd = nullptr;
    int phase = 0;
    int exit_gen = 0;
    if (nth > 1) {
        // ggml runs custom ops on all OpenMP team threads with nth == team size.
        // Both barriers below also make workspace reuse safe without relying on
        // the caller's barrier between consecutive graph nodes.
        std::unique_lock<std::mutex> lock(ws->mu);
        if (ws->arrived == 0) {
            ws->phase++;
            ws->pack_ready = false;
            ws->pack_done = 0;
            ws->exit_done = 0;
            ws->yqs.resize(n_blocks * 32);
            ws->yd.resize(n_blocks);
        }
        phase = ws->phase;
        exit_gen = ws->exit_generation;
        ws->arrived++;
        lock.unlock();

        zt_pack_q8_tokens(x, ith, nth, ws->yqs.data(), ws->yd.data());

        lock.lock();
        ws->pack_done++;
        if (ws->pack_done == nth) {
            ws->pack_ready = true;
            ws->pack_cv.notify_all();
        } else {
            ws->pack_cv.wait(lock, [&] {
                return ws->pack_ready && ws->phase == phase;
            });
        }
        yqs = ws->yqs.data();
        yd = ws->yd.data();
        lock.unlock();
    } else {
        ws->yqs.resize(n_blocks * 32);
        ws->yd.resize(n_blocks);
        zt_pack_q8_tokens(x, ith, nth, ws->yqs.data(), ws->yd.data());
        yqs = ws->yqs.data();
        yd = ws->yd.data();
    }

    const int64_t row_start = w->ne[1] * ith / nth;
    const int64_t row_end = w->ne[1] * (ith + 1) / nth;
    zt_q8_matmul_rows(rows, w->nb[1], nb, n_tok, (float *) dst->data,
                      dst->ne[0], bias, row_start, row_end, yqs, yd);

    if (nth > 1) {
        std::unique_lock<std::mutex> lock(ws->mu);
        ws->exit_done++;
        if (ws->exit_done == nth) {
            ws->arrived = 0;
            ws->pack_done = 0;
            ws->exit_done = 0;
            ws->pack_ready = false;
            ws->exit_generation++;
            ws->exit_cv.notify_all();
        } else {
            ws->exit_cv.wait(lock, [&] {
                return ws->exit_generation != exit_gen;
            });
        }
    }
}
#endif

// The synchronization saving is specific to GGML's OpenMP execution path.
// Query the loaded backend: the wrapper and GGML can be built separately.
static bool zt_use_fused_decode() {
    static const bool enabled = [] {
        auto reg = ggml_backend_cpu_reg();
        auto features = reinterpret_cast<ggml_backend_get_features_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
        if (!features) return false;
        for (auto f = features(reg); f && f->name; ++f) {
            if (strcmp(f->name, "OPENMP") == 0) return strcmp(f->value, "1") == 0;
        }
        return false;
    }();
    return enabled;
}

static void zt_quantized_matvec(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * w = dst->src[0];
    const int cols = (int) w->ne[0];
    const auto * rows = (const uint8_t *) w->data;
    const float * bias = dst->src[2] ? (const float *) dst->src[2]->data : nullptr;
    float * out = (float *) dst->data;
    const int64_t end = w->ne[1] * (ith + 1) / nth;
    // Replicating this small conversion avoids a team barrier on every matvec.
    // Contiguous, fixed row ranges also avoid inter-worker chunk scheduling.
    alignas(64) uint8_t input[ZT_INPUT_ROW_BYTES];
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(
        (const float *) dst->src[1]->data, input, cols);
#if defined(ZT_X86_FAST_KERNELS)
    if (w->type == GGML_TYPE_Q4_0 && cols % 64 == 0 && cols / 32 <= 128) {
        const int nb = cols / 32;
        zt_yblock_info infos[128];
        zt_prepare_yblock_info(input, nb, infos);
        for (int64_t row = w->ne[1] * ith / nth; row < end; ++row) {
            const float value = zt_dot_q4_0_q8_0_kernel(
                rows + w->nb[1] * row, nb, infos);
            out[row] = bias ? value + bias[row] : value;
        }
        return;
    }
#endif
    const auto dot = ggml_get_type_traits_cpu(w->type)->vec_dot;
    for (int64_t row = w->ne[1] * ith / nth; row < end; ++row) {
        float value;
        dot(cols, &value, 0, rows + w->nb[1] * row, 0, input, 0, 1);
        out[row] = bias ? value + bias[row] : value;
    }
}

// A local depth contributes one position, without RoPE or a mask. Each head
// owns disjoint cache entries: append its K/V and score its query without a
// team barrier between the writes and reads. Keep ggml's original F32 dot
// kernel (including its accumulation order) and the graph's softmax.
static void zt_local_scores(ggml_tensor * dst, int ith, int nth, void *) {
    const float * qkv = (const float *) dst->src[0]->data;
    float * keys = (float *) dst->src[1]->data;
    float * values = (float *) dst->src[2]->data;
    float * scores = (float *) dst->data;
    const int positions = (int) dst->ne[0], heads = (int) dst->ne[2];
    const int64_t width = dst->src[0]->ne[0] / 3;
    const int channels = (int) (width / heads);
    const int64_t capacity = dst->src[2]->ne[0] / width;
    const int depth = positions - 1;
    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    for (int h = ith; h < heads; h += nth) {
        const int64_t offset = (int64_t) h * channels;
        memcpy(keys + depth * width + offset, qkv + width + offset, channels * sizeof(float));
        for (int64_t j = offset; j < offset + channels; ++j) {
            values[j * capacity + depth] = qkv[2 * width + j];
        }
        for (int p = 0; p < positions; ++p) {
            dot(channels, scores + h * positions + p, 0, keys + p * width + offset, 0,
                qkv + offset, 0, 1);
        }
    }
}

static ggml_tensor * zt_linear(ggml_context * c, zt_pack_workspace * ws,
                               ggml_tensor * w, ggml_tensor * x,
                               ggml_tensor * bias = nullptr) {
    if (zt_use_fused_decode() && (w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q8_0) &&
        ggml_get_type_traits_cpu(w->type)->nrows == 1 &&
        ggml_is_matrix(w) && ggml_is_vector(x) && ggml_is_contiguous(x) &&
        x->type == GGML_TYPE_F32 && x->ne[0] == w->ne[0] &&
        ggml_row_size(GGML_TYPE_Q8_0, w->ne[0]) <= ZT_INPUT_ROW_BYTES &&
        (!bias || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                   ggml_is_vector(bias) && bias->ne[0] == w->ne[1]))) {
        ggml_tensor * args[] = { w, x, bias };
        return ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], 1, 1, 1, args, bias ? 3 : 2,
                              zt_quantized_matvec, GGML_N_TASKS_MAX, nullptr);
    }
#if defined(ZT_X86_FAST_KERNELS)
    if (zt_use_fused_decode() && w->type == GGML_TYPE_Q8_0 &&
        ggml_get_type_traits_cpu(w->type)->nrows == 1 &&
        ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_contiguous(x) &&
        x->type == GGML_TYPE_F32 && x->ne[0] == w->ne[0] &&
        x->ne[2] == 1 && x->ne[3] == 1 && x->ne[1] > 1 && x->ne[1] <= 512 &&
        ggml_row_size(GGML_TYPE_Q8_0, w->ne[0]) <= ZT_INPUT_ROW_BYTES &&
        (!bias || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                   ggml_is_vector(bias) && bias->ne[0] == w->ne[1]))) {
        ggml_tensor * args[] = { w, x, bias };
        return ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args,
                              bias ? 3 : 2, zt_quantized_matmul, GGML_N_TASKS_MAX, ws);
    }
#endif
    ggml_tensor * y = ggml_mul_mat(c, w, x);
    return bias ? ggml_add(c, y, bias) : y;
}

// nn.Sequential(Linear, SiLU, Dropout, Linear) — dropout is inference-inert.
static ggml_tensor * zt_feed_forward(ggml_context * c, zt_pack_workspace * ws,
                                     ggml_tensor * x, const zt_ffn & f) {
    x = zt_linear(c, ws, f.up_w, x, f.up_b);
    x = ggml_silu(c, x);
    return zt_linear(c, ws, f.down_w, x, f.down_b);
}

static ggml_tensor * zt_rope(ggml_context * c, ggml_tensor * x, ggml_tensor * pos,
                             int d_head, float theta) {
    // GGML_ROPE_TYPE_NORMAL rotates adjacent pairs (c s c s …), which is what
    // transformer_block._apply_rope does with its x.view(..., half, 2) split.
    // NEOX's half-and-half ordering would be silently wrong here.
    return ggml_rope_ext(c, x, pos, nullptr, d_head, GGML_ROPE_TYPE_NORMAL,
                         0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

// Attention with no KV cache: the whole sequence attends to itself. Used by the
// bidirectional text encoder, where batch 1 means no padding and therefore no
// mask at all.
static ggml_tensor * zt_attn_full(ggml_context * c, zt_pack_workspace * ws,
                                  const zt_attn & w, ggml_tensor * cur,
                                  ggml_tensor * pos, int n_tok, int n_head,
                                  int d_model, float theta) {
    const int d_head = d_model / n_head;

    ggml_tensor * Q = ggml_reshape_3d(c, zt_linear(c, ws, w.q, cur), d_head, n_head, n_tok);
    ggml_tensor * K = ggml_reshape_3d(c, zt_linear(c, ws, w.k, cur), d_head, n_head, n_tok);
    ggml_tensor * V = ggml_reshape_3d(c, zt_linear(c, ws, w.v, cur), d_head, n_head, n_tok);

    Q = zt_rope(c, Q, pos, d_head, theta);
    K = zt_rope(c, K, pos, d_head, theta);

    ggml_tensor * Qp = ggml_permute(c, Q, 0, 2, 1, 3);                // (dh, T, H)
    ggml_tensor * Kp = ggml_permute(c, K, 0, 2, 1, 3);                // (dh, T, H)
    ggml_tensor * kq = ggml_mul_mat(c, Kp, Qp);                       // (T, T, H)
    kq = ggml_soft_max_ext(c, kq, nullptr, 1.0f / sqrtf((float) d_head), 0.0f);

    ggml_tensor * Vt  = ggml_cont(c, ggml_permute(c, V, 1, 2, 0, 3)); // (T, dh, H)
    ggml_tensor * kqv = ggml_mul_mat(c, Vt, kq);                      // (dh, T, H)
    ggml_tensor * out = ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), d_model, n_tok);
    return zt_linear(c, ws, w.o, out);
}

// Self-attention against a persistent KV cache. Appends this call's tokens at
// `kv_head` and attends over the first `n_kv` positions. No mask is needed:
// every cached position is real, and causal order is guaranteed by the order of
// the calls — see zerotts_begin for why the voice block gets away with this too.
static ggml_tensor * zt_attn_cached(ggml_context * c, zt_pack_workspace * ws,
                                    ggml_cgraph * gf,
                                    const zt_attn & w, ggml_tensor * cur,
                                    ggml_tensor * k_cache, ggml_tensor * v_cache,
                                    ggml_tensor * pos, int n_tok, int kv_head, int n_kv,
                                    int n_head, int d_model, int n_ctx, float theta) {
    const int    d_head = d_model / n_head;
    const size_t es     = sizeof(float);

    if (w.qkv) {  // only local, single-position graphs use stacked projections
        ggml_tensor * args[] = { zt_linear(c, ws, w.qkv, cur), k_cache, v_cache };
        ggml_tensor * scores = ggml_custom_4d(c, GGML_TYPE_F32, n_kv, 1, n_head, 1, args, 3,
                                              zt_local_scores, GGML_N_TASKS_MAX, nullptr);
        scores = ggml_soft_max_ext(c, scores, nullptr, 1.0f / sqrtf((float) d_head), 0.0f);
        ggml_tensor * values = ggml_view_3d(c, v_cache, n_kv, d_head, n_head,
                                            es * n_ctx, es * n_ctx * d_head, 0);
        ggml_tensor * out = ggml_cont_2d(c, ggml_mul_mat(c, values, scores), d_model, 1);
        return zt_linear(c, ws, w.o, out);
    }
    ggml_tensor * Q = ggml_reshape_3d(c, zt_linear(c, ws, w.q, cur), d_head, n_head, n_tok);
    ggml_tensor * K = ggml_reshape_3d(c, zt_linear(c, ws, w.k, cur), d_head, n_head, n_tok);
    ggml_tensor * V = zt_linear(c, ws, w.v, cur);

    if (pos) {
        Q = zt_rope(c, Q, pos, d_head, theta);
        K = zt_rope(c, K, pos, d_head, theta);
    }

    // Append. K position-major; V transposed, so the second matmul reads it
    // directly instead of copying the whole cache every frame.
    ggml_tensor * k_dst = ggml_view_1d(c, k_cache, n_tok * d_model, es * d_model * kv_head);
    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_reshape_2d(c, K, d_model, n_tok), k_dst));

    ggml_tensor * v_dst = ggml_view_2d(c, v_cache, n_tok, d_model, es * n_ctx, es * kv_head);
    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_transpose(c, V), v_dst));

    ggml_tensor * Kall = ggml_view_3d(c, k_cache, d_head, n_kv, n_head,
                                      es * d_model, es * d_head, 0);
    ggml_tensor * Vall = ggml_view_3d(c, v_cache, n_kv, d_head, n_head,
                                      es * n_ctx, es * n_ctx * d_head, 0);

    ggml_tensor * Qp = ggml_permute(c, Q, 0, 2, 1, 3);                // (dh, n_tok, H)
    ggml_tensor * kq = ggml_mul_mat(c, Kall, Qp);                     // (n_kv, n_tok, H)
    kq = ggml_soft_max_ext(c, kq, nullptr, 1.0f / sqrtf((float) d_head), 0.0f);

    ggml_tensor * kqv = ggml_mul_mat(c, Vall, kq);                    // (dh, n_tok, H)
    ggml_tensor * out = ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), d_model, n_tok);
    return zt_linear(c, ws, w.o, out);
}

// Cross-attention onto the text, whose K/V were projected once per segment (see
// build_text_graph). That precompute is not just tidiness: the ONNX graph takes
// `text_states` as an input on *every* frame and so re-runs both projections
// over the whole text each time — 9 layers x 2 x L x 768 x 768, which at a
// typical L is the same order of work as the rest of the decoder step.
static ggml_tensor * zt_cross_attn(ggml_context * c, zt_pack_workspace * ws,
                                   const zt_attn & w, ggml_tensor * cur,
                                   ggml_tensor * k_cache, ggml_tensor * v_cache,
                                   ggml_tensor * pos, int n_tok, int n_text,
                                   int n_head, int d_model, int max_text,
                                   bool qk_norm, float qk_eps, float theta) {
    const int    d_head = d_model / n_head;
    const size_t es     = sizeof(float);

    ggml_tensor * Q = ggml_reshape_3d(c, zt_linear(c, ws, w.q, cur), d_head, n_head, n_tok);
    if (qk_norm) {
        // RMS over d_head, per head. RoPE is a rotation and preserves the norm,
        // so normalizing before it matches CrossAttention.qk_norm's "before".
        Q = ggml_rms_norm(c, Q, qk_eps);
    }
    Q = zt_rope(c, Q, pos, d_head, theta);

    ggml_tensor * Kall = ggml_view_3d(c, k_cache, d_head, n_text, n_head,
                                      es * d_model, es * d_head, 0);
    ggml_tensor * Vall = ggml_view_3d(c, v_cache, n_text, d_head, n_head,
                                      es * max_text, es * max_text * d_head, 0);

    ggml_tensor * Qp = ggml_permute(c, Q, 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(c, Kall, Qp);                     // (n_text, n_tok, H)
    kq = ggml_soft_max_ext(c, kq, nullptr, 1.0f / sqrtf((float) d_head), 0.0f);

    ggml_tensor * kqv = ggml_mul_mat(c, Vall, kq);
    ggml_tensor * out = ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), d_model, n_tok);
    return zt_linear(c, ws, w.o, out);
}

// ── loading ─────────────────────────────────────────────────────────────────

namespace {

struct loader {
    gguf_context * gguf = nullptr;
    ggml_context * meta = nullptr;
    zerotts_context * m = nullptr;
    bool ok = true;

    uint32_t u32(const char * k, uint32_t fallback, bool required = true) {
        const int64_t id = gguf_find_key(gguf, k);
        if (id < 0) {
            if (required) { fprintf(stderr, "zerotts: missing key '%s'\n", k); ok = false; }
            return fallback;
        }
        return gguf_get_val_u32(gguf, id);
    }
    float f32(const char * k, float fallback) {
        const int64_t id = gguf_find_key(gguf, k);
        return id < 0 ? fallback : gguf_get_val_f32(gguf, id);
    }
    bool boolean(const char * k, bool fallback) {
        const int64_t id = gguf_find_key(gguf, k);
        return id < 0 ? fallback : gguf_get_val_bool(gguf, id);
    }

    // Tensors are created in the model context as duplicates of the metadata
    // ones; data is filled in afterwards from the file/buffer.
    ggml_tensor * get(const std::string & name) {
        ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
        if (!t) {
            fprintf(stderr, "zerotts: missing tensor '%s'\n", name.c_str());
            ok = false;
            return nullptr;
        }
        ggml_tensor * d = ggml_dup_tensor(m->ctx_w, t);
        ggml_set_name(d, name.c_str());
        return d;
    }

    void norm(zt_norm & n, const std::string & p) {
        n.w = get(p + ".weight");
        n.b = get(p + ".bias");
    }
    void attn(zt_attn & a, const std::string & p) {
        a.q = get(p + "_q.weight");
        a.k = get(p + "_k.weight");
        a.v = get(p + "_v.weight");
        a.o = get(p + "_o.weight");
    }
    void local_attn(zt_attn & a, const std::string & p) {
        const std::string names[] = {p + "_q.weight", p + "_k.weight", p + "_v.weight"};
        const int d = m->hp.d_model;
        ggml_tensor * q = ggml_get_tensor(meta, names[0].c_str());
        if (!zt_use_fused_decode() || !q ||
            (q->type != GGML_TYPE_Q4_0 && q->type != GGML_TYPE_Q8_0)) {
            attn(a, p);
            return;
        }
        for (const auto & name : names) {
            ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
            if (!t || t->type != q->type || !ggml_is_matrix(t) ||
                t->ne[0] != d || t->ne[1] != d) {
                attn(a, p);
                return;
            }
        }
        a.qkv = ggml_new_tensor_2d(m->ctx_w, q->type, d, 3LL * d);
        // The existing file and buffer loaders write into the named views;
        // no extra copy of the matrices is retained or constructed at startup.
        const size_t bytes = ggml_nbytes(q);
        ggml_tensor ** views[] = {&a.q, &a.k, &a.v};
        for (size_t i = 0; i < 3; ++i) {
            *views[i] = ggml_view_2d(m->ctx_w, a.qkv, d, d, q->nb[1], i * bytes);
            ggml_set_name(*views[i], names[i].c_str());
        }
        a.o = get(p + "_o.weight");
    }
    void ffn(zt_ffn & f, const std::string & p) {
        f.up_w   = get(p + ".ffn_up.weight");
        f.up_b   = get(p + ".ffn_up.bias");
        f.down_w = get(p + ".ffn_down.weight");
        f.down_b = get(p + ".ffn_down.bias");
    }
};

} // namespace

static bool zt_load_common(zerotts_context * m, loader & L) {
    zerotts_hparams & hp = m->hp;
    hp.d_model         = (int) L.u32("zerotts.d_model", 768);
    hp.n_heads         = (int) L.u32("zerotts.n_heads", 12);
    hp.n_layers        = (int) L.u32("zerotts.n_layers", 9);
    hp.d_ff            = (int) L.u32("zerotts.d_ff", 3072);
    hp.local_n_layers  = (int) L.u32("zerotts.local_n_layers", 4);
    hp.local_n_heads   = (int) L.u32("zerotts.local_n_heads", 8);
    hp.local_d_ff      = (int) L.u32("zerotts.local_d_ff", 2048);
    hp.n_depth         = (int) L.u32("zerotts.n_depth", 17);
    hp.num_codebooks   = (int) L.u32("zerotts.num_codebooks", 16);
    hp.codebook_size   = (int) L.u32("zerotts.codebook_size", 1024);
    hp.vocab_size      = (int) L.u32("zerotts.vocab_size", 8192);
    hp.n_voice_queries = (int) L.u32("zerotts.n_voice_queries", 10);
    hp.cross_qk_norm   = L.boolean("zerotts.cross_qk_norm", false) ? 1 : 0;
    hp.rope_theta      = L.f32("zerotts.rope_theta", 10000.0f);
    hp.layer_norm_eps  = L.f32("zerotts.layer_norm_eps", 1e-5f);
    hp.qk_norm_eps     = L.f32("zerotts.qk_norm_eps", 1e-6f);
    if (!L.ok) return false;

    // Enough headroom for every tensor's metadata; ggml only stores structs here.
    const size_t n_meta = 4096;
    ggml_init_params ip = { ggml_tensor_overhead() * n_meta, nullptr, /*no_alloc*/ true };
    m->ctx_w = ggml_init(ip);
    if (!m->ctx_w) return false;

    m->text_embed   = L.get("text_embed.weight");
    m->text_ln_f_w  = L.get("text_ln_f.weight");
    m->text_ln_f_b  = L.get("text_ln_f.bias");
    m->ln_f_w       = L.get("ln_f.weight");
    m->ln_f_b       = L.get("ln_f.bias");
    m->depth_embed  = L.get("local.depth_embed");
    m->local_ln_f_w = L.get("local.ln_f.weight");
    m->local_ln_f_b = L.get("local.ln_f.bias");

    m->txt.resize(hp.n_layers);
    m->dec.resize(hp.n_layers);
    for (int i = 0; i < hp.n_layers; i++) {
        const std::string t = "txt." + std::to_string(i);
        L.norm(m->txt[i].n_attn, t + ".norm_attn");
        L.attn(m->txt[i].attn,   t + ".attn");
        L.norm(m->txt[i].n_ffn,  t + ".norm_ffn");
        L.ffn (m->txt[i].ffn,    t);

        const std::string d = "dec." + std::to_string(i);
        L.norm(m->dec[i].n_self,    d + ".norm_self");
        L.attn(m->dec[i].self_a,    d + ".self");
        L.norm(m->dec[i].n_cross,   d + ".norm_cross");
        L.norm(m->dec[i].n_context, d + ".norm_context");
        L.attn(m->dec[i].cross_a,   d + ".cross");
        L.norm(m->dec[i].n_ffn,     d + ".norm_ffn");
        L.ffn (m->dec[i].ffn,       d);
    }

    m->loc.resize(hp.local_n_layers);
    for (int i = 0; i < hp.local_n_layers; i++) {
        const std::string p = "loc." + std::to_string(i);
        L.norm(m->loc[i].n_attn, p + ".norm_attn");
        L.local_attn(m->loc[i].attn, p + ".attn");
        L.norm(m->loc[i].n_ffn,  p + ".norm_ffn");
        L.ffn (m->loc[i].ffn,    p);
    }

    m->audio_embed.resize(hp.num_codebooks);
    m->audio_head.resize(hp.num_codebooks);
    for (int c = 0; c < hp.num_codebooks; c++) {
        m->audio_embed[c] = L.get("audio_embed." + std::to_string(c) + ".weight");
        m->audio_head[c]  = L.get("audio_head."  + std::to_string(c) + ".weight");
    }
    return L.ok;
}

// The depth-embedding table arrives as (1, n_depth, d_model) from torch, which
// in ggml's reversed order is ne = (d_model, n_depth, 1). zt_local_step indexes
// it as a plain (d_model, n_depth) table via nb[1], so check that shape here
// instead of discovering a silently-wrong depth embedding as degraded audio.
static bool zt_check_depth_embed(const zerotts_context * m) {
    const ggml_tensor * t = m->depth_embed;
    if (t && t->ne[0] == m->hp.d_model && t->ne[1] == m->hp.n_depth && t->ne[2] == 1) {
        return true;
    }
    fprintf(stderr, "zerotts: local.depth_embed has an unexpected shape\n");
    return false;
}

static bool zt_alloc_cache(zerotts_context * m) {
    const zerotts_hparams & hp = m->hp;
    m->n_ctx = hp.n_voice_queries + 1 + ZT_MAX_FRAMES;

    const size_t n_tensors = (size_t) hp.n_layers * 4 + (size_t) hp.local_n_layers * 2 + 8;
    ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, /*no_alloc*/ true };
    m->ctx_kv = ggml_init(ip);
    if (!m->ctx_kv) return false;

    auto mk = [&](int64_t n) { return ggml_new_tensor_1d(m->ctx_kv, GGML_TYPE_F32, n); };

    m->kv_k.resize(hp.n_layers); m->kv_v.resize(hp.n_layers);
    m->cx_k.resize(hp.n_layers); m->cx_v.resize(hp.n_layers);
    for (int i = 0; i < hp.n_layers; i++) {
        m->kv_k[i] = mk((int64_t) hp.d_model * m->n_ctx);
        m->kv_v[i] = mk((int64_t) hp.d_model * m->n_ctx);
        m->cx_k[i] = mk((int64_t) hp.d_model * ZT_MAX_TEXT);
        m->cx_v[i] = mk((int64_t) hp.d_model * ZT_MAX_TEXT);
    }
    m->lkv_k.resize(hp.local_n_layers); m->lkv_v.resize(hp.local_n_layers);
    for (int i = 0; i < hp.local_n_layers; i++) {
        m->lkv_k[i] = mk((int64_t) hp.d_model * hp.n_depth);
        m->lkv_v[i] = mk((int64_t) hp.d_model * hp.n_depth);
    }

    m->buf_kv = ggml_backend_alloc_ctx_tensors(m->ctx_kv, m->backend);
    return m->buf_kv != nullptr;
}

// ── local depth transformer graphs ──────────────────────────────────────────

// Build the persistent graph for one local depth. The body mirrors the old
// per-frame build; the only difference is that the result is retained.
static bool zt_build_local_graph(zerotts_context * m, int depth, zt_local_graph & g) {
    const zerotts_hparams & hp = m->hp;

    // Depth-graph node count grows with the local transformer; the 256 floor
    // matches the shipped 4-layer model (139 nodes) and leaves headroom for
    // deeper models without over-allocating the per-depth scratch context.
    const size_t n_nodes = std::max<size_t>(256, 64 + 48 * (size_t) hp.local_n_layers);
    const size_t req_size = ggml_tensor_overhead() * n_nodes +
                            ggml_graph_overhead_custom(n_nodes, false);
    g.mem.resize(req_size);
    ggml_init_params ip = { req_size, g.mem.data(), /*no_alloc*/ true };
    g.ctx = ggml_init(ip);
    if (!g.ctx) return false;
    ggml_context * c = g.ctx;
    g.gf = ggml_new_graph_custom(c, n_nodes, false);

    ggml_tensor * x = nullptr;
    if (depth == 0) {
        g.in_h = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.d_model, 1);
        ggml_set_input(g.in_h);
        x = g.in_h;
    } else {
        g.in_id = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
        ggml_set_input(g.in_id);
        // Depth 1 reads the control token embedding; depth d>=2 reads the
        // previously sampled code from codebook d-2 (see zt_frame_impl).
        ggml_tensor * embed_table =
            (depth == 1) ? m->text_embed : m->audio_embed[depth - 2];
        x = ggml_get_rows(c, embed_table, g.in_id);
    }

    // Learned depth position embedding — the local transformer uses no RoPE.
    ggml_tensor * de = ggml_view_2d(c, m->depth_embed, hp.d_model, 1,
                                    m->depth_embed->nb[1],
                                    (size_t) depth * m->depth_embed->nb[1]);
    x = ggml_add(c, x, de);

    for (int i = 0; i < hp.local_n_layers; i++) {
        const zt_loc_layer & l = m->loc[i];
        ggml_tensor * a = zt_layer_norm(c, x, l.n_attn, hp.layer_norm_eps);
        a = zt_attn_cached(c, &m->pack_ws, g.gf, l.attn, a, m->lkv_k[i], m->lkv_v[i],
                           /*pos*/ nullptr, 1, /*kv_head*/ depth, /*n_kv*/ depth + 1,
                           hp.local_n_heads, hp.d_model, hp.n_depth, hp.rope_theta);
        x = ggml_add(c, x, a);
        ggml_tensor * f = zt_layer_norm(c, x, l.n_ffn, hp.layer_norm_eps);
        x = ggml_add(c, x, zt_feed_forward(c, &m->pack_ws, f, l.ffn));
    }
    ggml_tensor * hid = ggml_norm(c, x, hp.layer_norm_eps);
    hid = ggml_add(c, ggml_mul(c, hid, m->local_ln_f_w), m->local_ln_f_b);

    if (depth == 0) {
        // The control head is tied to the 8192-row embedding table, but only
        // <slot> and <eoa> are ever legal here (export_onnx.py restricts the
        // logits to those two before sampling). Gathering the two rows turns a
        // 8192x768 matvec into a 2x768 one — ~6 MB/frame of reads that the
        // ONNX graph pays and this does not.
        g.in_ctrl_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, 2);
        ggml_set_input(g.in_ctrl_ids);
        ggml_tensor * rows = ggml_get_rows(c, m->text_embed, g.in_ctrl_ids);  // (d, 2)
        g.logits = ggml_mul_mat(c, rows, hid);                                // (2, 1)
    } else {
        g.logits = zt_linear(c, &m->pack_ws, m->audio_head[depth - 1], hid);  // (C, 1)
    }
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);

    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m->backend));
    if (!g.alloc) return false;
    return ggml_gallocr_alloc_graph(g.alloc, g.gf);
}

static bool zt_init_local_graphs(zerotts_context * m) {
    const zerotts_hparams & hp = m->hp;
    // Depth 0 is the control head; depths 1..n_depth-1 each read audio_embed
    // (depth-2) and audio_head (depth-1). The deepest head index is therefore
    // n_depth-2, so n_depth must not exceed num_codebooks + 1 or the graph build
    // would index past the head table.
    if ((int64_t) hp.n_depth > (int64_t) hp.num_codebooks + 1) {
        fprintf(stderr, "zerotts: n_depth %d exceeds num_codebooks %d + 1\n",
                hp.n_depth, hp.num_codebooks);
        return false;
    }
    const int depth_count = std::max(1, hp.n_depth);
    m->local_graphs.clear();
    m->local_graphs.reserve((size_t) depth_count);
    for (int depth = 0; depth < depth_count; depth++) {
        std::unique_ptr<zt_local_graph> graph(new zt_local_graph());
        if (!zt_build_local_graph(m, depth, *graph)) {
            m->local_graphs.clear();
            return false;
        }
        m->local_graphs.push_back(std::move(graph));
    }
    return true;
}

static zerotts_context * zt_finish_init(zerotts_context * m, loader & L,
                                        const uint8_t * blob, FILE * f) {
    if (!zt_load_common(m, L)) { zerotts_free(m); return nullptr; }
    if (!zt_check_depth_embed(m)) { zerotts_free(m); return nullptr; }

    m->buf_w = ggml_backend_alloc_ctx_tensors(m->ctx_w, m->backend);
    if (!m->buf_w) { zerotts_free(m); return nullptr; }

    // Copy weight data in. Both sources are laid out the same way: tensor i's
    // bytes start at the file's data offset plus the tensor's own offset.
    const size_t data_off = gguf_get_data_offset(L.gguf);
    std::vector<uint8_t> tmp;
    for (int64_t i = 0; i < gguf_get_n_tensors(L.gguf); i++) {
        const char * name = gguf_get_tensor_name(L.gguf, i);
        ggml_tensor * dst = ggml_get_tensor(m->ctx_w, name);
        if (!dst) continue;   // not needed by this runtime (e.g. an unused head)
        const size_t off = data_off + gguf_get_tensor_offset(L.gguf, i);
        const size_t n   = ggml_nbytes(dst);
        if (blob) {
            ggml_backend_tensor_set(dst, blob + off, 0, n);
        } else {
            tmp.resize(n);
            if (fseek(f, (long) off, SEEK_SET) != 0 || fread(tmp.data(), 1, n, f) != n) {
                fprintf(stderr, "zerotts: short read on tensor '%s'\n", name);
                zerotts_free(m);
                return nullptr;
            }
            ggml_backend_tensor_set(dst, tmp.data(), 0, n);
        }
    }

    if (!zt_alloc_cache(m)) { zerotts_free(m); return nullptr; }
    if (!zt_init_local_graphs(m)) { zerotts_free(m); return nullptr; }

    m->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m->backend));
    m->h.assign(m->hp.d_model, 0.0f);
    m->seen.assign((size_t) m->hp.num_codebooks * m->hp.codebook_size, 0);
    return m;
}

static int zt_default_threads(int n) {
    if (n > 0) return n;
    const unsigned hc = std::thread::hardware_concurrency();
    return hc ? (int) std::min(hc, 8u) : 4;
}

// ggml creates and destroys a disposable thread pool for every
// ggml_backend_graph_compute when no pool is set: 14 times per frame (one global
// step plus one per depth), each spawning n_threads-1 OS threads. Keep one pool
// alive instead. Without OpenMP this is also what makes the native threadpool
// path usable at all; it measured ~25% faster than disposable pools on four cores.
static bool zt_init_threadpool(zerotts_context * m) {
    struct ggml_threadpool_params params = ggml_threadpool_params_default(m->n_threads);
    m->threadpool = ggml_threadpool_new(&params);
    if (!m->threadpool) return false;
    ggml_backend_cpu_set_threadpool(m->backend, m->threadpool);
    return true;
}

zerotts_context * zerotts_init_from_file(const char * path, int n_threads) {
    auto * m = new zerotts_context();
    m->n_threads = zt_default_threads(n_threads);
    m->backend = ggml_backend_cpu_init();
    if (!m->backend) { delete m; return nullptr; }
    if (!zt_init_threadpool(m)) { zerotts_free(m); return nullptr; }

    loader L;
    L.m = m;
    gguf_init_params gp = { /*no_alloc*/ true, &L.meta };
    L.gguf = gguf_init_from_file(path, gp);
    if (!L.gguf) { fprintf(stderr, "zerotts: cannot open %s\n", path); zerotts_free(m); return nullptr; }

    FILE * f = fopen(path, "rb");
    if (!f) { gguf_free(L.gguf); zerotts_free(m); return nullptr; }
    zerotts_context * out = zt_finish_init(m, L, nullptr, f);
    fclose(f);
    gguf_free(L.gguf);
    ggml_free(L.meta);
    return out;
}

// fmemopen is POSIX-only; MSVC has no equivalent, and the native drivers
// (zerotts-bench / zerotts-quality) load from a path, not a buffer. This entry
// point exists solely for the Emscripten build, so it is compiled out on MSVC.
#if !defined(_MSC_VER)
zerotts_context * zerotts_init_from_buffer(const void * data, size_t size, int n_threads) {
    // gguf has no parse-from-memory entry point, so the buffer is handed to it
    // through an in-memory FILE. The browser build always takes this path: the
    // weights arrive as an ArrayBuffer, and writing 200+ MB to the Emscripten
    // filesystem first would double the peak memory for no reason.
    auto * m = new zerotts_context();
    m->n_threads = zt_default_threads(n_threads);
    m->backend = ggml_backend_cpu_init();
    if (!m->backend) { delete m; return nullptr; }
    if (!zt_init_threadpool(m)) { zerotts_free(m); return nullptr; }

    FILE * f = fmemopen(const_cast<void *>(data), size, "rb");
    if (!f) { zerotts_free(m); return nullptr; }

    loader L;
    L.m = m;
    gguf_init_params gp = { /*no_alloc*/ true, &L.meta };
    L.gguf = gguf_init_from_file_ptr(f, gp);
    if (!L.gguf) { fclose(f); zerotts_free(m); return nullptr; }

    zerotts_context * out = zt_finish_init(m, L, (const uint8_t *) data, nullptr);
    fclose(f);
    gguf_free(L.gguf);
    ggml_free(L.meta);
    return out;
}
#endif

void zerotts_free(zerotts_context * m) {
    if (!m) return;
    // Cached depth graphs own compute buffers that the backend allocated.
    m->local_graphs.clear();
    if (m->alloc)   ggml_gallocr_free(m->alloc);
    if (m->buf_w)   ggml_backend_buffer_free(m->buf_w);
    if (m->buf_kv)  ggml_backend_buffer_free(m->buf_kv);
    if (m->ctx_w)   ggml_free(m->ctx_w);
    if (m->ctx_kv)  ggml_free(m->ctx_kv);
    if (m->threadpool) ggml_threadpool_free(m->threadpool);
    if (m->backend) ggml_backend_free(m->backend);
    delete m;
}

const zerotts_hparams * zerotts_hparams_of(const zerotts_context * m) { return &m->hp; }
int zerotts_max_frames(const zerotts_context *) { return ZT_MAX_FRAMES; }

void zerotts_sampling_defaults(zerotts_sampling * sp) {
    sp->text_temperature         = 1.0f;
    sp->text_topk                = 50;
    sp->audio_temperature        = 0.8f;
    sp->audio_topk               = 25;
    sp->audio_topp               = 0.95f;
    sp->audio_repetition_penalty = 1.2f;
}

void zerotts_timings(const zerotts_context * m, double * text_ms, double * frame_ms,
                     double * advance_ms, int * n_frames) {
    if (text_ms)    *text_ms    = m->t_text;
    if (frame_ms)   *frame_ms   = m->t_frame;
    if (advance_ms) *advance_ms = m->t_advance;
    if (n_frames)   *n_frames   = m->n_frames;
}

void zerotts_debug_hidden(const zerotts_context * m, float * out) {
    memcpy(out, m->h.data(), (size_t) m->hp.d_model * sizeof(float));
}

void zerotts_reset_timings(zerotts_context * m) {
    m->t_text = m->t_frame = m->t_advance = 0;
    m->n_frames = 0;
}

// ── graph scaffolding ───────────────────────────────────────────────────────

static bool zt_compute(zerotts_context * m, scratch & s) {
    if (!ggml_gallocr_alloc_graph(m->alloc, s.gf)) {
        fprintf(stderr, "zerotts: graph allocation failed\n");
        return false;
    }
    ggml_backend_cpu_set_n_threads(m->backend, m->n_threads);
    return ggml_backend_graph_compute(m->backend, s.gf) == GGML_STATUS_SUCCESS;
}

// ── segment setup: text encoder + cross-attention K/V precompute ────────────

static bool zt_run_text(zerotts_context * m, const int32_t * ids, int n_text) {
    const zerotts_hparams & hp = m->hp;
    const int    d_head = hp.d_model / hp.n_heads;
    const size_t es     = sizeof(float);

    scratch s(8192);
    ggml_context * c = s.c;

    ggml_tensor * in_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_text);
    ggml_set_input(in_ids);
    ggml_tensor * in_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_text);
    ggml_set_input(in_pos);

    ggml_tensor * x = ggml_get_rows(c, m->text_embed, in_ids);       // (d, L)

    for (int i = 0; i < hp.n_layers; i++) {
        const zt_txt_layer & l = m->txt[i];
        ggml_tensor * a = zt_layer_norm(c, x, l.n_attn, hp.layer_norm_eps);
        a = zt_attn_full(c, &m->pack_ws, l.attn, a, in_pos, n_text,
                         hp.n_heads, hp.d_model, hp.rope_theta);
        x = ggml_add(c, x, a);
        ggml_tensor * f = zt_layer_norm(c, x, l.n_ffn, hp.layer_norm_eps);
        x = ggml_add(c, x, zt_feed_forward(c, &m->pack_ws, f, l.ffn));
    }
    ggml_tensor * states = ggml_norm(c, x, hp.layer_norm_eps);
    states = ggml_add(c, ggml_mul(c, states, m->text_ln_f_w), m->text_ln_f_b);

    // Project the text once per segment into every decoder layer's cross K/V.
    for (int i = 0; i < hp.n_layers; i++) {
        const zt_dec_layer & l = m->dec[i];
        ggml_tensor * ctxn = zt_layer_norm(c, states, l.n_context, hp.layer_norm_eps);

        ggml_tensor * K = ggml_reshape_3d(c, zt_linear(c, &m->pack_ws, l.cross_a.k, ctxn),
                                          d_head, hp.n_heads, n_text);
        if (hp.cross_qk_norm) K = ggml_rms_norm(c, K, hp.qk_norm_eps);
        K = zt_rope(c, K, in_pos, d_head, hp.rope_theta);
        ggml_tensor * V = zt_linear(c, &m->pack_ws, l.cross_a.v, ctxn);  // (d, L)

        ggml_tensor * k_dst = ggml_view_1d(c, m->cx_k[i], (int64_t) n_text * hp.d_model, 0);
        ggml_build_forward_expand(s.gf,
            ggml_cpy(c, ggml_reshape_2d(c, K, hp.d_model, n_text), k_dst));

        ggml_tensor * v_dst = ggml_view_2d(c, m->cx_v[i], n_text, hp.d_model,
                                           es * ZT_MAX_TEXT, 0);
        ggml_build_forward_expand(s.gf, ggml_cpy(c, ggml_transpose(c, V), v_dst));
    }

    if (!ggml_gallocr_alloc_graph(m->alloc, s.gf)) return false;
    ggml_backend_tensor_set(in_ids, ids, 0, n_text * sizeof(int32_t));
    std::vector<int32_t> pos(n_text);
    std::iota(pos.begin(), pos.end(), 0);
    ggml_backend_tensor_set(in_pos, pos.data(), 0, n_text * sizeof(int32_t));

    ggml_backend_cpu_set_n_threads(m->backend, m->n_threads);
    return ggml_backend_graph_compute(m->backend, s.gf) == GGML_STATUS_SUCCESS;
}

// The [voice] block: V latents, self-attention only. Backbone.init_prefix_cache
// gives these positions a bidirectional mask among themselves and zeroes their
// cross-attention output, which is exactly "run them as their own full-attention
// pass with no cross-attention" — so no mask tensor is built anywhere in this
// runtime. Getting that wrong is invisible: the voice latents would still decode
// to a voice, just not the one in the reference.
static bool zt_run_voice_prefix(zerotts_context * m, const float * voice) {
    const zerotts_hparams & hp = m->hp;
    const int V = hp.n_voice_queries;

    scratch s(2048);
    ggml_context * c = s.c;

    ggml_tensor * in_x = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.d_model, V);
    ggml_set_input(in_x);
    ggml_tensor * in_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, V);
    ggml_set_input(in_pos);

    ggml_tensor * x = in_x;
    for (int i = 0; i < hp.n_layers; i++) {
        const zt_dec_layer & l = m->dec[i];
        ggml_tensor * a = zt_layer_norm(c, x, l.n_self, hp.layer_norm_eps);
        a = zt_attn_cached(c, &m->pack_ws, s.gf, l.self_a, a, m->kv_k[i], m->kv_v[i], in_pos,
                           V, /*kv_head*/ 0, /*n_kv*/ V, hp.n_heads, hp.d_model,
                           m->n_ctx, hp.rope_theta);
        x = ggml_add(c, x, a);
        // no cross-attention: cross_query_mask zeroes it for the voice block
        ggml_tensor * f = zt_layer_norm(c, x, l.n_ffn, hp.layer_norm_eps);
        x = ggml_add(c, x, zt_feed_forward(c, &m->pack_ws, f, l.ffn));
    }
    ggml_build_forward_expand(s.gf, x);

    if (!ggml_gallocr_alloc_graph(m->alloc, s.gf)) return false;
    ggml_backend_tensor_set(in_x, voice, 0, (size_t) hp.d_model * V * sizeof(float));
    std::vector<int32_t> pos(V);
    std::iota(pos.begin(), pos.end(), 0);
    ggml_backend_tensor_set(in_pos, pos.data(), 0, V * sizeof(int32_t));

    ggml_backend_cpu_set_n_threads(m->backend, m->n_threads);
    return ggml_backend_graph_compute(m->backend, s.gf) == GGML_STATUS_SUCCESS;
}

// One global decoder position. `codes` null means the <soa> token (the cold
// start's last position); otherwise the input is <slot> plus the sum of the
// frame's K codebook embeddings, per Backbone._audio_frame_input.
static bool zt_run_decoder_step(zerotts_context * m, const int32_t * codes, int position) {
    const zerotts_hparams & hp = m->hp;

    scratch s(2048);
    ggml_context * c = s.c;

    const int effective_codebooks =
        (m->max_codebooks > 0 && m->max_codebooks < hp.num_codebooks)
            ? m->max_codebooks
            : hp.num_codebooks;
    const int n_ids = codes ? 1 + effective_codebooks : 1;
    ggml_tensor * in_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_ids);
    ggml_set_input(in_ids);
    ggml_tensor * in_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    ggml_set_input(in_pos);

    ggml_tensor * ctrl_id = ggml_view_1d(c, in_ids, 1, 0);
    ggml_tensor * x = ggml_get_rows(c, m->text_embed, ctrl_id);      // (d, 1)
    if (codes) {
        for (int k = 0; k < effective_codebooks; k++) {
            ggml_tensor * id = ggml_view_1d(c, in_ids, 1, (size_t)(1 + k) * sizeof(int32_t));
            x = ggml_add(c, x, ggml_get_rows(c, m->audio_embed[k], id));
        }
    }

    const int kv_head = m->n_kv;
    const int n_kv    = m->n_kv + 1;

    for (int i = 0; i < hp.n_layers; i++) {
        const zt_dec_layer & l = m->dec[i];
        ggml_tensor * a = zt_layer_norm(c, x, l.n_self, hp.layer_norm_eps);
        a = zt_attn_cached(c, &m->pack_ws, s.gf, l.self_a, a, m->kv_k[i], m->kv_v[i], in_pos,
                           1, kv_head, n_kv, hp.n_heads, hp.d_model, m->n_ctx,
                           hp.rope_theta);
        x = ggml_add(c, x, a);

        ggml_tensor * q = zt_layer_norm(c, x, l.n_cross, hp.layer_norm_eps);
        q = zt_cross_attn(c, &m->pack_ws, l.cross_a, q, m->cx_k[i], m->cx_v[i], in_pos, 1,
                          m->n_text, hp.n_heads, hp.d_model, ZT_MAX_TEXT,
                          hp.cross_qk_norm != 0, hp.qk_norm_eps, hp.rope_theta);
        x = ggml_add(c, x, q);

        ggml_tensor * f = zt_layer_norm(c, x, l.n_ffn, hp.layer_norm_eps);
        x = ggml_add(c, x, zt_feed_forward(c, &m->pack_ws, f, l.ffn));
    }

    ggml_tensor * out = ggml_norm(c, x, hp.layer_norm_eps);
    out = ggml_add(c, ggml_mul(c, out, m->ln_f_w), m->ln_f_b);
    ggml_set_output(out);
    ggml_build_forward_expand(s.gf, out);

    if (!ggml_gallocr_alloc_graph(m->alloc, s.gf)) return false;

    std::vector<int32_t> ids(n_ids);
    ids[0] = codes ? SLOT_ID : SOA_ID;
    for (int k = 0; k < n_ids - 1; k++) ids[1 + k] = codes[k];
    ggml_backend_tensor_set(in_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    const int32_t p = position;
    ggml_backend_tensor_set(in_pos, &p, 0, sizeof(p));

    ggml_backend_cpu_set_n_threads(m->backend, m->n_threads);
    if (ggml_backend_graph_compute(m->backend, s.gf) != GGML_STATUS_SUCCESS) return false;

    ggml_backend_tensor_get(out, m->h.data(), 0, (size_t) hp.d_model * sizeof(float));
    m->n_kv += 1;
    return true;
}

// ── local (depth) transformer ───────────────────────────────────────────────

// One depth position of the frame decoder, plus its output head. This is the
// hot loop: n_depth (17) of these per frame, each reading the whole local
// transformer, which is why the local weights dominate the per-frame byte
// count and why quantizing them is where the speedup comes from.
//
// Depth 0 takes the global hidden directly and reads the control head; depths
// 1..K take an embedding lookup and read codebook (depth-1)'s head. No mask:
// depths are generated in order, so the cache is already causal.
//
// The graph itself is built once per model load by zt_build_local_graph; this
// function only feeds its input and evaluates it.
static bool zt_local_step(zerotts_context * m, int depth,
                          const float * hidden_in, int32_t embed_id,
                          float * out_logits) {
    const zerotts_hparams & hp = m->hp;
    const int n_logits = (depth == 0) ? 2 : hp.codebook_size;
    if (depth < 0 || (size_t) depth >= m->local_graphs.size()) return false;
    const zt_local_graph & g = *m->local_graphs[(size_t) depth];

    if (depth == 0) {
        ggml_backend_tensor_set(g.in_h, hidden_in, 0, (size_t) hp.d_model * sizeof(float));
        const int32_t ctrl_ids[2] = { SLOT_ID, EOA_ID };
        ggml_backend_tensor_set(g.in_ctrl_ids, ctrl_ids, 0, sizeof(ctrl_ids));
    } else {
        ggml_backend_tensor_set(g.in_id, &embed_id, 0, sizeof(embed_id));
    }

    ggml_backend_cpu_set_n_threads(m->backend, m->n_threads);
    if (ggml_backend_graph_compute(m->backend, g.gf) != GGML_STATUS_SUCCESS) return false;

    ggml_backend_tensor_get(g.logits, out_logits, 0, (size_t) n_logits * sizeof(float));
    return true;
}

// ── sampling ────────────────────────────────────────────────────────────────

// Port of inference/export_onnx.py::sample_topk_topp_with_random_u — top-k,
// then nucleus, then walk the CDF against an externally supplied uniform.
// Matching it exactly (rather than reaching for a tidier equivalent) is what
// lets the same seed produce the same frame codes here, in the ONNX runtime and
// in PyTorch, which is the only practical way to test a port of this model.
static int32_t zt_sample(const float * logits, int n, float u,
                         float temperature, int topk, float topp) {
    const float t = std::max(temperature, 1e-4f);
    const int   k = std::max(1, std::min(topk, n));

    // Ranks at or beyond k are -inf and contribute nothing, so only the top k
    // are materialized. Ties break towards the lower index, matching a stable
    // descending sort.
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int a, int b) {
                          if (logits[a] != logits[b]) return logits[a] > logits[b];
                          return a < b;
                      });
    order.resize(k);

    std::vector<float> p(k);
    const float top = logits[order[0]] / t;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        p[i] = expf(logits[order[i]] / t - top);
        sum += p[i];
    }
    for (int i = 0; i < k; i++) p[i] /= sum;

    // Nucleus: drop a rank once the mass *before* it already covers topp, so the
    // rank that crosses the threshold is kept.
    const float pp = std::min(std::max(topp, 1e-6f), 1.0f);
    float cum = 0.0f, kept = 0.0f;
    std::vector<float> q(k, 0.0f);
    for (int i = 0; i < k; i++) {
        if (cum <= pp) { q[i] = p[i]; kept += p[i]; }
        cum += p[i];
    }
    if (kept <= 0.0f) { q[0] = 1.0f; kept = 1.0f; }

    const float uu = std::min(std::max(u, 0.0f), 0.999999f);
    float cdf = 0.0f;
    for (int i = 0; i < k; i++) {
        cdf += q[i] / kept;
        if (cdf > uu) return (int32_t) order[i];
    }
    // torch.argmax over an all-zero "first_over" mask returns 0; mirror that
    // rather than inventing a different fallback.
    return (int32_t) order[0];
}

static void zt_apply_repetition_penalty(float * logits, int n,
                                        const uint8_t * seen, float penalty) {
    if (penalty == 1.0f) return;
    for (int i = 0; i < n; i++) {
        if (!seen[i]) continue;
        logits[i] = logits[i] < 0.0f ? logits[i] * penalty : logits[i] / penalty;
    }
}

// ── public API ──────────────────────────────────────────────────────────────

int zerotts_begin(zerotts_context * m, const int32_t * text_ids, int n_text,
                  const float * voice_emb) {
    if (!m || !text_ids || !voice_emb || n_text <= 0) return -1;
    if (n_text > ZT_MAX_TEXT) {
        fprintf(stderr, "zerotts: text of %d tokens exceeds the %d-token cache\n",
                n_text, ZT_MAX_TEXT);
        return -1;
    }

    const double t0 = now_ms();
    m->n_text = n_text;
    m->n_kv   = 0;
    std::fill(m->seen.begin(), m->seen.end(), 0);

    if (!zt_run_text(m, text_ids, n_text)) return -1;
    // The voice block is a bidirectional self-attention pass over a fixed
    // latent: its K/V entries at positions [0, V) depend only on the voice and
    // nothing later in a segment writes them. Streaming TTS starts a new
    // segment for every sentence, so reuse the prefix when the voice is
    // unchanged instead of re-running a whole decoder-layer pass per sentence.
    const size_t voice_size = (size_t) m->hp.n_voice_queries * m->hp.d_model;
    const bool prefix_cached =
        m->prefix_voice.size() == voice_size &&
        memcmp(m->prefix_voice.data(), voice_emb, voice_size * sizeof(float)) == 0;
    if (!prefix_cached) {
        // Drop the old key first: a failed prefix pass can leave partially
        // rewritten K/V entries, so the next begin must recompute even if it
        // asks for the voice this cache used to describe.
        m->prefix_voice.clear();
        if (!zt_run_voice_prefix(m, voice_emb)) return -1;
        m->prefix_voice.assign(voice_emb, voice_emb + voice_size);
    }
    m->n_kv = m->hp.n_voice_queries;

    // <soa> sits at position V and is the first position that cross-attends to
    // the text; its hidden state is what predicts frame 0.
    if (!zt_run_decoder_step(m, nullptr, m->hp.n_voice_queries)) return -1;

    m->t_text += now_ms() - t0;
    return 0;
}

// `forced`, when given, replaces the sampled code in the depth decoder's
// feedback path while out_codes still reports the sampled one — see
// zerotts_frame_forced.
static int zt_frame_impl(zerotts_context * m, bool forbid_eoa, const zerotts_sampling * sp,
                         float ctrl_u, const float * audio_u, const int32_t * forced,
                         int32_t * out_codes, int * out_is_eoa) {
    if (!m || !sp || !audio_u || !out_codes || !out_is_eoa) return -1;
    const zerotts_hparams & hp = m->hp;
    const double t0 = now_ms();

    // depth 0 -> the control channel, restricted to {<slot>, <eoa>}.
    float ctrl[2] = { 0.0f, 0.0f };
    if (!zt_local_step(m, 0, m->h.data(), 0, ctrl)) return -1;
    if (forbid_eoa) ctrl[1] = -INFINITY;
    // Only two candidates exist, so top-k is clamped to 2 and top-p is a no-op.
    const int32_t picked = zt_sample(ctrl, 2, ctrl_u, sp->text_temperature,
                                     std::min(std::max(sp->text_topk, 1), 2), 1.0f);
    *out_is_eoa = (picked == 1) ? 1 : 0;

    // depths 1..K -> the codebooks. Depth 1's input is always <slot>: the audio
    // channels do not see the sampled control token (see _local_generate's
    // docstring and LocalFrameDecodeONNX.forward, which agree on this).
    std::vector<float> logits(hp.codebook_size);
    int32_t       id    = SLOT_ID;
    int effective_codebooks = hp.num_codebooks;
    if (m->max_codebooks > 0 && m->max_codebooks < effective_codebooks) {
        effective_codebooks = m->max_codebooks;
    }
    for (int cbk = 0; cbk < effective_codebooks; cbk++) {
        if (!zt_local_step(m, cbk + 1, nullptr, id, logits.data())) return -1;

        uint8_t * seen_c = m->seen.data() + (size_t) cbk * hp.codebook_size;
        zt_apply_repetition_penalty(logits.data(), hp.codebook_size, seen_c,
                                    sp->audio_repetition_penalty);
        const int32_t code = zt_sample(logits.data(), hp.codebook_size, audio_u[cbk],
                                       sp->audio_temperature, sp->audio_topk,
                                       sp->audio_topp);
        const int32_t fed = forced ? forced[cbk] : code;
        seen_c[fed] = 1;
        out_codes[cbk] = code;

        id = fed;
    }
    for (int cbk = effective_codebooks; cbk < hp.num_codebooks; cbk++) {
        out_codes[cbk] = 0;
    }

    m->t_frame += now_ms() - t0;
    m->n_frames++;
    return 0;
}

int zerotts_frame(zerotts_context * m, bool forbid_eoa, const zerotts_sampling * sp,
                  float ctrl_u, const float * audio_u,
                  int32_t * out_codes, int * out_is_eoa) {
    return zt_frame_impl(m, forbid_eoa, sp, ctrl_u, audio_u, nullptr, out_codes, out_is_eoa);
}

int zerotts_frame_forced(zerotts_context * m, bool forbid_eoa, const zerotts_sampling * sp,
                         float ctrl_u, const float * audio_u, const int32_t * forced,
                         int32_t * out_codes, int * out_is_eoa) {
    return zt_frame_impl(m, forbid_eoa, sp, ctrl_u, audio_u, forced, out_codes, out_is_eoa);
}

int zerotts_advance(zerotts_context * m, const int32_t * codes, int frame_index) {
    if (!m || !codes) return -1;
    const int position = m->hp.n_voice_queries + 1 + frame_index;
    if (position != m->n_kv) {
        // The cache is append-only and the caller owns t; a mismatch means the
        // loop skipped or repeated a frame, which would otherwise show up only
        // as RoPE positions quietly drifting out of step.
        fprintf(stderr, "zerotts: frame %d wants position %d but the cache holds %d\n",
                frame_index, position, m->n_kv);
        return -1;
    }
    if (position >= m->n_ctx) return -1;

    const double t0 = now_ms();
    if (!zt_run_decoder_step(m, codes, position)) return -1;
    m->t_advance += now_ms() - t0;
    return 0;
}

extern "C" {
void zerotts_set_max_codebooks(zerotts_context * m, int max_codebooks) {
    if (m) m->max_codebooks = max_codebooks;
}
}
