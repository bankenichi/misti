// Round L, row 2 of the prefill ledger (attention: +125 ms a 16k prompt against Basalt, ggml-cuda's sparse
// FlashAttention against Basalt's QSA union kernel and its split-D fallback): the QSA layers' prompt attention on
// Basalt's block-union kernel (basalt/src/models/qwen4exp/kernels/qsa_prompt_union.cu, unchanged, target
// ggml-basalt-prompt-union), the kernel Basalt's prompt path runs for 16 query heads over 2 KV heads
// (models/qwen4exp/prefill/qsa.cpp). Eight adjacent queries share one CTA per KV head that walks the union of their
// selected cells in 4-cell blocks; a tile whose union passes 1,280 blocks takes the split-D kernel, per query.
//
// Glue only (this file):
//   - The node: a FLASH_ATTN_EXT whose mask is a TOP_K_MASK over a zero mask (ggml_top_k_mask over ggml_fill 0, the
//     QSA selection), keyed on ops, types and shapes, not on the architecture: head size 256, 8 query heads a KV
//     head, Q F32 rows [query][head][256], K and V rows [cell][kv_head][256] of one type, scale 1/16, no ALiBi, no
//     softcap, no sinks or other extra sources, 17 queries or more (a decode window keeps FlashAttention).
//   - The selection: Basalt's kernel takes each query's cells in ascending order with their count (its `ids` and
//     `steps`). They are built here from TOP_K_MASK's own inputs (the picks, their scores, the member cells of each
//     pick, the extra cells) with TOP_K_MASK's rules (a pick is live when its score is above -inf, cells out of range
//     are skipped), as a bitmap over the cells compacted in order, so a cell kept twice is read once, as the mask
//     keeps it once. The cells are KV slots; the page table is the identity with page size 1, so Basalt's row
//     (page * n_kv_heads + head) * page_size is the slot's row in ggml's K and V views.
//   - The pools: an F16 cache is read in place (Basalt's FP16 mode). A q8_0 cache is read in place too (round M): the
//     same ids and steps go to the fork's q8_0 form of the union and split-D kernels (basalt/glue/qsa_rows_q80.cu,
//     qsarows' kernels: Basalt's union_kernel unchanged, each cell's q8_0 row staged into shared memory and expanded to
//     FP16 there), so nothing is converted and nothing grows with the context. Another quantized cache (q4_0, q4_1,
//     q5_0, q5_1) is still turned into FP16 rows first with ggml-cuda's converter, a whole-cache pass that grows with
//     the context (the pass ggml-cuda's FlashAttention makes for it), so the products see the same FP16 values.
//   - The output: FP32 rows [query][head][256], FLASH_ATTN_EXT's own layout, written by the kernel (the ungated form;
//     the graph's gate and o-projection stay ggml nodes).
// The TOP_K_MASK node still runs (its mask is read by nothing when this path takes the attention).
// Numerics: q rounded to FP16, K and V as FP16 values, Q.K and P.V on FP16 tensor cores with FP32 sums, P rounded to
// FP16, the softmax in the log2 domain with ex2.approx: ggml-cuda's FlashAttention class, another summation order and
// another grouping of queries (a query's bits depend on the other queries of its tile of eight).
// Opt-in: GGML_CUDA_BASALT_ON=qsaunion (basalt-wgemm.cuh).
// Written by an AI agent (Claude Opus 5.5).

#include "basalt-wgemm.cuh"
#include "convert.cuh"

#if defined(GGML_CUDA_BASALT)

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <cmath>
#include <cstring>

// fork (round M): qsarows' q8_0 kernels (basalt/glue/qsa_rows_q80.cu, target ggml-basalt-qsa-rows)
namespace ggml_basalt_glue {
uint64_t qsa_rows_q80_scratch_bytes(int64_t n_q);
bool     qsa_rows_q80_ready();
void     qsa_rows_q80(const float * q, const void * k, long long k_nb1, long long k_nb2, const void * v, long long v_nb1,
                      long long v_nb2, const int32_t * ids, const int32_t * steps, int64_t cap, int64_t n_q,
                      int64_t n_kv_heads, float * attn, void * scratch, void * stream);
}

namespace bk = basalt::kernels;

static constexpr int64_t k_basalt_qsa_min_queries = 17;
static constexpr int64_t k_basalt_qsa_q80_chunk   = 4096; // queries a q8_0 launch sequence (qsarows' bound on the scratch)
static constexpr int     k_basalt_qsa_ids_threads = 256;
static constexpr int64_t k_basalt_qsa_max_cap     = 4*513;           // qsa_prompt_attn_union's bound
static constexpr int64_t k_basalt_qsa_max_cells   = (48*1024 - 256)*8; // the bitmap within 48 KiB of shared memory

// one CTA a query: the cells of its live picks and its extra cells as a bitmap, then compacted in ascending order
static __global__ void __launch_bounds__(k_basalt_qsa_ids_threads) basalt_qsa_ids(
        const int32_t * __restrict__ top_k, int64_t sk0, int64_t sk1,
        const float   * __restrict__ score, int64_t ss0, int64_t ss1,
        const int32_t * __restrict__ blocks, int64_t sb0, int64_t sb1, int n_blk,
        const int32_t * __restrict__ extra, int64_t se0, int64_t se1,
        int n_top, int n_pick, int n_extra, int n_kv, int cap,
        int32_t * __restrict__ ids, int32_t * __restrict__ steps) {
    extern __shared__ unsigned bits[];
    __shared__ int wsum[k_basalt_qsa_ids_threads/32];
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int n_words = (n_kv + 31)/32;

    for (int i = t; i < n_words; i += k_basalt_qsa_ids_threads) {
        bits[i] = 0u;
    }
    __syncthreads();

    // TOP_K_MASK's rules (top-k-mask.cu): one thread a pick or an extra cell
    for (int i = t; i < n_top + n_extra; i += k_basalt_qsa_ids_threads) {
        if (i >= n_top) {
            const int32_t c = extra[(int64_t) (i - n_top)*se0 + (int64_t) q*se1];
            if (c >= 0 && c < n_kv) {
                atomicOr(&bits[c >> 5], 1u << (c & 31));
            }
            continue;
        }
        const int32_t p = top_k[(int64_t) i*sk0 + (int64_t) q*sk1];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[(int64_t) p*ss0 + (int64_t) q*ss1] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                atomicOr(&bits[p >> 5], 1u << (p & 31));
            }
            continue;
        }
        for (int k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[(int64_t) k*sb0 + (int64_t) p*sb1];
            if (c >= 0 && c < n_kv) {
                atomicOr(&bits[c >> 5], 1u << (c & 31));
            }
        }
    }
    __syncthreads();

    // each thread a run of words; an exclusive scan of their counts places its cells
    const int per = (n_words + k_basalt_qsa_ids_threads - 1)/k_basalt_qsa_ids_threads;
    const int w0  = min(t*per, n_words);
    const int w1  = min(w0 + per, n_words);
    int cnt = 0;
    for (int w = w0; w < w1; ++w) {
        cnt += __popc(bits[w]);
    }
    int inc = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) {
            inc += v;
        }
    }
    if (lane == 31) {
        wsum[warp] = inc;
    }
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int i = 0; i < k_basalt_qsa_ids_threads/32; ++i) {
        base  += i < warp ? wsum[i] : 0;
        total += wsum[i];
    }
    int pos = base + inc - cnt;
    int32_t * my = ids + (int64_t) q*cap;
    for (int w = w0; w < w1; ++w) {
        unsigned m = bits[w];
        while (m) {
            const int b = __ffs(m) - 1;
            m &= m - 1;
            if (pos < cap) {
                my[pos] = w*32 + b;
            }
            ++pos;
        }
    }
    if (t == 0) {
        int32_t * sp = steps + (int64_t) q*bk::kStepCount;
        for (int j = 0; j < bk::kStepCount; ++j) {
            sp[j] = 0;
        }
        sp[bk::kStepWidth] = min(total, cap);
    }
}

static __global__ void basalt_qsa_iota(int32_t * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = (int32_t) i;
    }
}

// the node that wrote a tensor, through its views
static const ggml_tensor * basalt_qsa_producer(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) {
        t = t->src[0];
    }
    return t;
}

static bool basalt_qsa_kv_type_ok(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            return true;
        default:
            return false;
    }
}

// K or V: rows [cell][kv_head][256] of one type, the first n_kv cells contiguous from the view's start
static bool basalt_qsa_kv_ok(const ggml_tensor * t, ggml_type type, int64_t n_kv, int64_t n_head_kv) {
    const size_t row = ggml_row_size(type, 256);
    return t->type == type && t->ne[0] == 256 && t->ne[1] == n_kv && t->ne[2] == n_head_kv && t->ne[3] == 1 &&
        t->nb[2] == row && t->nb[1] == row*n_head_kv && ((uintptr_t) t->data & 15) == 0;
}

bool ggml_cuda_basalt_qsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t n_q = Q->ne[1];
    if (n_q < k_basalt_qsa_min_queries || mask == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_basalt_sw_on(cc, GGML_CUDA_BASALT_SW_QSAUNION)) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false;   // sinks, gathered rows, a bias or the exact tail
        }
    }

    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (scale != 1.0f/16.0f || max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }

    // q: F32 rows [query][head][256]; the output the same
    const int64_t n_head    = Q->ne[2];
    const int64_t n_head_kv = K->ne[2];
    if (Q->type != GGML_TYPE_F32 || Q->ne[0] != 256 || Q->ne[3] != 1 || n_head_kv < 1 || n_head != 8*n_head_kv ||
            Q->nb[0] != sizeof(float) || Q->nb[2] != 256*sizeof(float) || Q->nb[1] != (size_t) n_head*256*sizeof(float) ||
            ((uintptr_t) Q->data & 15) != 0) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != 256 || dst->ne[1] != n_head ||
            dst->ne[2] != n_q || dst->ne[3] != 1) {
        return false;
    }

    // K and V: one type, rows [cell][kv_head][256]
    const int64_t n_kv = K->ne[1];
    if (!basalt_qsa_kv_type_ok(K->type) || !basalt_qsa_kv_ok(K, K->type, n_kv, n_head_kv) ||
            !basalt_qsa_kv_ok(V, K->type, n_kv, n_head_kv) || n_kv < 1 || n_kv > k_basalt_qsa_max_cells) {
        return false;
    }
    if (K->type != GGML_TYPE_F16 && ggml_get_to_fp16_cuda(K->type) == nullptr) {
        return false;
    }

    // the mask: a TOP_K_MASK over a zero mask, one row a query
    const ggml_tensor * sel = basalt_qsa_producer(mask);
    if (sel == nullptr || sel->op != GGML_OP_TOP_K_MASK || sel->data != mask->data || sel->ne[0] != n_kv ||
            sel->ne[1] != n_q || sel->ne[2] != 1 || sel->ne[3] != 1 || mask->ne[0] != n_kv) {
        return false;
    }
    const ggml_tensor * keep   = sel->src[0];
    const ggml_tensor * top_k  = sel->src[1];
    const ggml_tensor * score  = sel->src[2];
    const ggml_tensor * blocks = sel->src[3];
    const ggml_tensor * extra  = sel->src[4];
    if (keep == nullptr || keep->op != GGML_OP_FILL || ggml_get_op_params_f32(keep, 0) != 0.0f) {
        return false;
    }
    if (top_k == nullptr || top_k->type != GGML_TYPE_I32 || top_k->ne[1] != n_q || top_k->ne[2] != 1 || top_k->ne[3] != 1) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || score->ne[1] != n_q)) {
        return false;
    }
    if (blocks && blocks->type != GGML_TYPE_I32) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || extra->ne[1] != n_q)) {
        return false;
    }
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const int64_t cap     = n_top*n_blk + n_extra;
    if (cap < 1 || cap > k_basalt_qsa_max_cap) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_basalt_log_once("qsaunion", "qsa union attention runs %s: %lld queries, %lld heads over %lld, %lld cells, "
        "%lld cells a query at most, K/V %s", dst->name, (long long) n_q, (long long) n_head, (long long) n_head_kv,
        (long long) n_kv, (long long) cap, ggml_type_name(K->type));

    // each query's cells in ascending order and their count (Basalt's ids and steps)
    ggml_cuda_pool_alloc<int32_t> ids(ctx.pool(), n_q*cap);
    ggml_cuda_pool_alloc<int32_t> steps(ctx.pool(), n_q*bk::kStepCount);
    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);
    const int    n_words = (int) ((n_kv + 31)/32);
    basalt_qsa_ids<<<(unsigned) n_q, k_basalt_qsa_ids_threads, (size_t) n_words*sizeof(unsigned), stream>>>(
        (const int32_t *) top_k->data, top_k->nb[0]/si, top_k->nb[1]/si,
        score ? (const float *) score->data : nullptr, score ? score->nb[0]/sf : 0, score ? score->nb[1]/sf : 0,
        blocks ? (const int32_t *) blocks->data : nullptr, blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
        (int) n_blk,
        extra ? (const int32_t *) extra->data : nullptr, extra ? extra->nb[0]/si : 0, extra ? extra->nb[1]/si : 0,
        (int) n_top, (int) n_pick, (int) n_extra, (int) n_kv, (int) cap, ids.get(), steps.get());

    // q8_0: read in place by qsarows' q8_0 kernels, no FP16 copy of the cache (round M). They skip a query without a
    // cell, so the output starts at 0 (what FlashAttention writes for a row the mask hides entirely)
    if (K->type == GGML_TYPE_Q8_0 && ggml_basalt_glue::qsa_rows_q80_ready()) {
        ggml_cuda_basalt_log_once("qsaunion-q80", "qsa union attention reads the q8_0 cache in place (qsarows' kernels), "
            "%lld queries, %lld cells", (long long) n_q, (long long) n_kv);
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        const int64_t chunk = std::min(n_q, k_basalt_qsa_q80_chunk);
        const uint64_t sq = ggml_basalt_glue::qsa_rows_q80_scratch_bytes(chunk);
        ggml_cuda_pool_alloc<char> scratch_q(ctx.pool(), sq);
        for (int64_t q0 = 0; q0 < n_q; q0 += chunk) {
            const int64_t nq = std::min(chunk, n_q - q0);
            ggml_basalt_glue::qsa_rows_q80((const float *) ((const char *) Q->data + q0*Q->nb[1]),
                K->data, (long long) K->nb[1], (long long) K->nb[2], V->data, (long long) V->nb[1], (long long) V->nb[2],
                ids.get() + q0*cap, steps.get() + q0*bk::kStepCount, cap, nq, n_head_kv,
                (float *) ((char *) dst->data + q0*dst->nb[2]), scratch_q.get(), stream);
        }
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_basalt_sw_use(GGML_CUDA_BASALT_SW_QSAUNION, n_q);
        return true;
    }

    // the pools: FP16 rows, the cache's own or converted (q4_0, q4_1, q5_0, q5_1: a whole-cache copy)
    const int64_t n_val = n_kv*n_head_kv*256;
    ggml_cuda_pool_alloc<half> k16(ctx.pool());
    ggml_cuda_pool_alloc<half> v16(ctx.pool());
    const void * kp = K->data;
    const void * vp = V->data;
    if (K->type != GGML_TYPE_F16) {
        const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
        to_fp16(K->data, k16.alloc(n_val), n_val, stream);
        to_fp16(V->data, v16.alloc(n_val), n_val, stream);
        kp = k16.get();
        vp = v16.get();
    }

    // the page table: the identity (a cell is its own page, page size 1)
    ggml_cuda_pool_alloc<int32_t> pages(ctx.pool(), n_kv);
    basalt_qsa_iota<<<(unsigned) ((n_kv + 255)/256), 256, 0, stream>>>(pages.get(), n_kv);

    bk::QsaAttnPools pools;
    pools.k_pool     = (const uint16_t *) kp;
    pools.v_pool     = (const uint16_t *) vp;
    pools.page_table = pages.get();
    bk::QsaShapes s;
    s.n_head    = n_head;
    s.n_head_kv = n_head_kv;
    s.head_dim  = 256;
    s.idx_block = 4;    // the union's block of cells
    s.page_size = 1;

    const uint64_t sb = bk::qsa_prompt_union_scratch_bytes(n_q);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), sb);
    if (!bk::qsa_prompt_attn_union((const float *) Q->data, pools, ids.get(), steps.get(), cap, s, (float *) dst->data,
            nullptr, nullptr, n_q, scratch.get(), sb, stream)) {
        return false;   // FlashAttention writes the whole output
    }
    ggml_cuda_basalt_sw_use(GGML_CUDA_BASALT_SW_QSAUNION, n_q);
    return true;
}

#else

bool ggml_cuda_basalt_qsa_attn(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif
