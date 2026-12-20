// Round M of the Basalt port (the prompt read's kernels, docs/development/basalt-port.md): GGML_OP_QSA_SELECT, the QSA
// layers' prompt selection on Basalt's kernels (models/qwen4exp/kernels/qsa_select.cu and qsa_topk_part.cu, target
// ggml-basalt-qsa-select, unchanged): the BF16 block scorer (NInfer's) and the partitioned radix top-k, called as
// Basalt's prefill calls them (models/qwen4exp/prefill/qsa.cpp: windows of queries whose scores stay in L2, 24 MB).
// It replaces the cell-ids graph's chain (build_qsa_ids: a window loop of REPEAT, SUB, ABS, SCALE, ADD, CLAMP, LOG,
// CAST, LIGHTNING_INDEXER, TOP_K, GET_ROWS, SCALE_BIAS, MUL and SET_2D nodes, then the cell gather and the tail).
//
// Glue only (this file):
//   - The step record: Basalt numbers a query's blocks from the start of its sequence. Here the pools of all sequences
//     of the ubatch are numbered together (the token's own are p0 .. p0 + nv - 1), so a query's record counts the
//     blocks before p0 too (n_bid = p0 + nv, n_kv = 4 n_bid + its tail cells, width = min(n_kv, top_k + 3)) and those
//     blocks score -inf before the top-k. With one sequence in the ubatch p0 is 0 and the record is Basalt's.
//   - The cells: Basalt returns block b's cells as 4b + r and the tail's as 4 n_bid + r; the map writes the cache's
//     cells in their place (pool b's r-th member, the tail's entry n_tail - 1 - r), -1 for another sequence's cell, a
//     padded member and the rest of the row. The top-k writes straight into the op's rows (cap n_list >= 2,051).
//   - The mask form (op param 0 = 1): 0 for a cell, -inf for -1, the attention's F16 mask.
// Scratch, from the pool: the steps (16 bytes a token), the scores of one window (24 MB at most, Basalt's bound; at
// least one row), the top-k's candidates (at most 16 MiB; the top-k runs a slice of the window at a time when they do
// not fit) and the dead key (one row of zeros). Nothing is kept between calls.
// Numerics: Basalt's: q and the pooled keys rounded to BF16, FP32 sums, relu per head; a near tie can select another
// block than an FP32 scorer (the CPU reference). A card where the BF16 scorer does not run takes Basalt's 3xTF32 or
// FP32 scorer, as Basalt does.
// Lines: "ggml_cuda_basalt: qsaselect ON on device D: ..." (or "OFF on device D: <reason>") at the first support check
// on a device; "ggml_cuda_basalt: qsaselect: N uses (M queries, W windows, B on the BF16 scorer)" at the 1st, 2nd,
// 4th ... use and "... uses in all ..." at exit. Written by an AI agent (Claude Opus 5.5).

#include "basalt-wgemm.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>

static __global__ void basalt_qsa_select_mask(const int32_t * __restrict__ ids, uint16_t * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ids[i] >= 0 ? (uint16_t) 0x0000 : (uint16_t) 0xfc00; // F16 0 or -inf
    }
}

#if defined(GGML_CUDA_BASALT)

#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

namespace bk = basalt::kernels;

static constexpr int64_t  k_qsa_sel_window_bytes = 24ll << 20;  // Basalt's kWindowScoreBytes (prefill/qsa.cpp)
static constexpr int64_t  k_qsa_sel_max_window   = 4096;        // Basalt's largest window
static constexpr uint64_t k_qsa_sel_topk_bytes   = 16ull << 20; // the top-k's candidates, at most

static std::atomic<unsigned long long> g_qsa_sel_uses{0};
static std::atomic<unsigned long long> g_qsa_sel_queries{0};
static std::atomic<unsigned long long> g_qsa_sel_windows{0};
static std::atomic<unsigned long long> g_qsa_sel_bf16{0};

static void basalt_qsa_sel_totals() {
    fprintf(stderr, "ggml_cuda_basalt: qsaselect: %llu uses in all (%llu queries, %llu windows, %llu on the BF16 scorer)\n",
        g_qsa_sel_uses.load(), g_qsa_sel_queries.load(), g_qsa_sel_windows.load(), g_qsa_sel_bf16.load());
    fflush(stderr);
}

static void basalt_qsa_sel_count(int64_t n_q, int64_t n_win, int64_t n_bf16) {
    static std::once_flag once;
    std::call_once(once, [] { std::atexit(basalt_qsa_sel_totals); });
    const unsigned long long n = g_qsa_sel_uses.fetch_add(1) + 1;
    const unsigned long long q = g_qsa_sel_queries.fetch_add((unsigned long long) n_q) + (unsigned long long) n_q;
    const unsigned long long w = g_qsa_sel_windows.fetch_add((unsigned long long) n_win) + (unsigned long long) n_win;
    const unsigned long long b = g_qsa_sel_bf16.fetch_add((unsigned long long) n_bf16) + (unsigned long long) n_bf16;
    if ((n & (n - 1)) == 0) {
        fprintf(stderr, "ggml_cuda_basalt: qsaselect: %llu uses (%llu queries, %llu windows, %llu on the BF16 scorer)\n",
            n, q, w, b);
        fflush(stderr);
    }
}

// round M, the decode step (LLAMA_QSA_SELECT_DEC): the uses on the pair Basalt's verifier runs, on their own line
static std::atomic<unsigned long long> g_qsa_sel_dec_uses{0};
static std::atomic<unsigned long long> g_qsa_sel_dec_queries{0};

static void basalt_qsa_sel_dec_totals() {
    fprintf(stderr, "ggml_cuda_basalt: qsaseldec: %llu uses in all (%llu queries)\n", g_qsa_sel_dec_uses.load(),
        g_qsa_sel_dec_queries.load());
    fflush(stderr);
}

static void basalt_qsa_sel_dec_count(int64_t n_q) {
    static std::once_flag once;
    std::call_once(once, [] { std::atexit(basalt_qsa_sel_dec_totals); });
    const unsigned long long n = g_qsa_sel_dec_uses.fetch_add(1) + 1;
    const unsigned long long q = g_qsa_sel_dec_queries.fetch_add((unsigned long long) n_q) + (unsigned long long) n_q;
    if ((n & (n - 1)) == 0) {
        fprintf(stderr, "ggml_cuda_basalt: qsaseldec: %llu uses (%llu queries) on the FP32 block scorer and "
            "qsa_block_topk, as Basalt's verifier\n", n, q);
        fflush(stderr);
    }
}

// the token's pools p0 .. n_bid - 1 (the ubatch's numbering) and its tail: the entries up to the last that is a cell
struct basalt_qsa_sel_query {
    int p0;
    int n_bid;
    int n_tail;
};

static __device__ __forceinline__ basalt_qsa_sel_query basalt_qsa_sel_query_of(
        const float * __restrict__ range, const int32_t * __restrict__ tail, int n_tailx, int n_kv, int n_pool, int64_t t) {
    basalt_qsa_sel_query r;
    const int nv = max(0, __float2int_rn(range[2*t + 1]));
    const int p0 = max(0, __float2int_rn(range[2*t + 0] - 0.5f*((float) nv - 1.0f)));
    r.n_bid  = min(p0 + nv, n_pool);
    r.p0     = min(p0, r.n_bid);
    r.n_tail = 0;
    for (int k = 0; k < n_tailx; ++k) {
        const int c = tail[t*n_tailx + k];
        if (c >= 0 && c < n_kv) {
            r.n_tail = k + 1;
        }
    }
    return r;
}

// Basalt's step record of each query (qsa.hpp: pos, n_kv, n_bid, width)
static __global__ void basalt_qsa_sel_steps(
        const float * __restrict__ range, const int32_t * __restrict__ tail, int n_tailx, int n_kv, int n_pool, int kpool,
        int w_max, int n_tokens, int32_t * __restrict__ steps) {
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const basalt_qsa_sel_query qq = basalt_qsa_sel_query_of(range, tail, n_tailx, n_kv, n_pool, t);
    const int n_kv_b = qq.n_bid*kpool + qq.n_tail;
    int32_t * st = steps + (int64_t) t*bk::kStepCount;
    st[bk::kStepPos]   = n_kv_b - 1;
    st[bk::kStepNKv]   = n_kv_b;
    st[bk::kStepNBid]  = qq.n_bid;
    st[bk::kStepWidth] = min(n_kv_b, w_max);
}

// the blocks of the ubatch's other sequences (before p0) score -inf: one CTA a query of the window
static __global__ void basalt_qsa_sel_foreign(
        const float * __restrict__ range, int n_pool, int64_t t0, float * __restrict__ scores, int64_t cols) {
    const int64_t t  = t0 + blockIdx.x;
    const int     nv = max(0, __float2int_rn(range[2*t + 1]));
    // basalt_qsa_sel_query_of's p0: min(p0, min(p0 + nv, n_pool)) = min(p0, n_pool)
    const int     p0 = min(max(0, __float2int_rn(range[2*t + 0] - 0.5f*((float) nv - 1.0f))), n_pool);
    float * row = scores + (int64_t) blockIdx.x*cols;
    for (int b = threadIdx.x; b < p0; b += blockDim.x) {
        row[b] = __int_as_float((int) 0xff800000u);
    }
}

// Basalt's cells (4b + r, the tail's 4 n_bid + r) to the cache's, in place in the op's rows: one CTA a query
static __global__ void basalt_qsa_sel_map(
        const float * __restrict__ range, const int32_t * __restrict__ tail, const int32_t * __restrict__ pidx,
        int n_tailx, int n_kv, int n_pool, int kpool, const int32_t * __restrict__ steps, int32_t * __restrict__ ids,
        int64_t n_list, int64_t t0) {
    const int64_t t = t0 + blockIdx.x;
    const basalt_qsa_sel_query qq = basalt_qsa_sel_query_of(range, tail, n_tailx, n_kv, n_pool, t);
    const int width = steps[t*bk::kStepCount + bk::kStepWidth];
    int32_t       * row = ids + t*n_list;
    const int32_t * tl  = tail + t*n_tailx;
    for (int64_t j = threadIdx.x; j < n_list; j += blockDim.x) {
        int v = -1;
        if (j < width) {
            const int c = row[j];
            const int b = c/kpool;
            const int r = c - b*kpool;
            if (b < qq.n_bid) {
                v = b >= qq.p0 ? pidx[(int64_t) b*kpool + r] : -1;
            } else {
                const int k = qq.n_tail - 1 - r;
                v = k >= 0 && k < n_tailx ? tl[k] : -1;
            }
            if (v < 0 || v >= n_kv) {
                v = -1;
            }
        }
        row[j] = v;
    }
}

// the geometry Basalt's kernels take (the qwen4exp indexer: 4 heads of 128, blocks of 4 cells, 2,048 cells)
static bool basalt_qsa_sel_shape_ok(const ggml_tensor * op) {
    const ggml_tensor * q          = op->src[0];
    const ggml_tensor * pooled     = op->src[1];
    const ggml_tensor * pool_range = op->src[2];
    const ggml_tensor * pool_idxs  = op->src[3];
    const ggml_tensor * tail_idxs  = op->src[4];
    const int64_t top_k = ggml_get_op_params_i32(op, 2);
    return q->type == GGML_TYPE_F32 && ggml_is_contiguous(q) && q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 &&
        pooled->type == GGML_TYPE_F32 && ggml_is_contiguous(pooled) && pooled->ne[0] == 128 &&
        pool_range->type == GGML_TYPE_F32 && ggml_is_contiguous(pool_range) &&
        pool_idxs->type == GGML_TYPE_I32 && ggml_is_contiguous(pool_idxs) && pool_idxs->ne[0] == 4 &&
        pool_idxs->ne[1] < INT32_MAX/8 &&
        tail_idxs->type == GGML_TYPE_I32 && ggml_is_contiguous(tail_idxs) &&
        top_k == 2048 && op->ne[0] >= top_k + 3 && op->ne[0] < INT32_MAX && ggml_is_contiguous(op) &&
        ggml_get_op_params_i32(op, 1) >= 0;
}

// the ON/OFF line, once a device (the op is built only with the context's switch on, so the line means it was asked)
static void basalt_qsa_sel_announce(int device, bool on) {
    static std::mutex mtx;
    static std::set<int> said;
    std::lock_guard<std::mutex> lock(mtx);
    if (!said.insert(device).second) {
        return;
    }
    if (on) {
        fprintf(stderr, "ggml_cuda_basalt: qsaselect ON on device %d: the QSA prompt selection (GGML_OP_QSA_SELECT) on "
            "Basalt's BF16 block scorer and partitioned radix top-k (qsa_select.cu, qsa_topk_part.cu); a decode or verify "
            "window's (LLAMA_QSA_SELECT_DEC) on the FP32 scorer and qsa_block_topk, as Basalt's verifier\n", device);
    } else {
        fprintf(stderr, "ggml_cuda_basalt: qsaselect OFF on device %d: %s\n", device,
            ggml_cuda_basalt_named_off("qsaselect") ? "GGML_CUDA_BASALT_OFF names it" :
            "Basalt's kernels are not built for this device's compute capability");
    }
    fflush(stderr);
}

bool ggml_cuda_basalt_qsa_select_supported(const ggml_tensor * op, int device) {
    if (ggml_get_op_params_i32(op, 0) == 1) {
        return op->src[0]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[0]) && op->type == GGML_TYPE_F16;
    }
    // Basalt's targets built for this device (GGML_CUDA_BASALT_OFF=qsaselect refuses it: the probe then turns the
    // graph's switch off)
    const int  cc = ggml_cuda_info().devices[device].cc;
    const bool on = ggml_cuda_basalt_on(cc, "qsaselect");
    basalt_qsa_sel_announce(device, on);
    return on && basalt_qsa_sel_shape_ok(op);
}

void ggml_cuda_basalt_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    if (ggml_get_op_params_i32(dst, 0) == 1) {
        const int64_t n = ggml_nelements(dst);
        basalt_qsa_select_mask<<<(unsigned) ((n + 255)/256), 256, 0, stream>>>((const int32_t *) dst->src[0]->data,
            (uint16_t *) dst->data, n);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    GGML_ASSERT(basalt_qsa_sel_shape_ok(dst));

    const ggml_tensor * q          = dst->src[0];
    const ggml_tensor * pooled     = dst->src[1];
    const ggml_tensor * pool_range = dst->src[2];
    const ggml_tensor * pool_idxs  = dst->src[3];
    const ggml_tensor * tail_idxs  = dst->src[4];

    const int64_t idx_dim  = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t kpool    = pool_idxs->ne[0];
    const int64_t n_pool   = pool_idxs->ne[1];
    const int64_t n_tailx  = tail_idxs->ne[0];
    const int     n_kv     = ggml_get_op_params_i32(dst, 1);
    const int64_t top_k    = ggml_get_op_params_i32(dst, 2);
    const int64_t n_list   = dst->ne[0];
    if (n_tokens == 0) {
        return;
    }

    bk::QsaShapes s = bk::qsa_real_shapes();
    s.idx_n_head = n_head;
    s.idx_dim    = idx_dim;
    s.idx_block  = kpool;
    s.idx_top_k  = top_k;

    // the scores' rows reach the last pool and the tail block after it (Basalt: the chunk's last query's n_bid + 2,
    // rounded to 64); the scorers launch blocks up to n_pool + 1 and read pooled rows below each query's n_bid only
    const int64_t cols   = (n_pool + 2 + 63)/64*64;
    const int64_t active = n_pool + 1;
    int64_t win = k_qsa_sel_window_bytes/(cols*(int64_t) sizeof(float));
    win = win >= 256 ? win/256*256 : win >= 16 ? win/16*16 : std::max<int64_t>(win, 1);
    win = std::min(std::min(win, k_qsa_sel_max_window), n_tokens);

    uint64_t topk_bytes = bk::qsa_block_topk_part_scratch_bytes(win, active);
    if (topk_bytes > k_qsa_sel_topk_bytes) {
        topk_bytes = std::max<uint64_t>(k_qsa_sel_topk_bytes, bk::qsa_block_topk_part_scratch_bytes(1, active));
    }
    // round M, the decode step (LLAMA_QSA_SELECT_DEC): a decode or verify window (16 queries or fewer; a prompt ubatch
    // has 17 a sequence or more) is one call of the pair Basalt's verifier runs: all its rows at once, no top-k scratch
    const bool dec = n_tokens <= 16;
    if (dec) {
        win        = n_tokens;
        topk_bytes = 0;
    }

    ggml_cuda_pool_alloc<int32_t> steps(ctx.pool(), n_tokens*bk::kStepCount);
    ggml_cuda_pool_alloc<float>   scores(ctx.pool(), win*cols);
    ggml_cuda_pool_alloc<float>   dead(ctx.pool(), idx_dim);
    ggml_cuda_pool_alloc<char>    topk_scratch(ctx.pool());
    if (topk_bytes > 0) {
        topk_scratch.alloc(topk_bytes);
    }
    CUDA_CHECK(cudaMemsetAsync(dead.get(), 0, idx_dim*sizeof(float), stream));

    const float   * range = (const float   *) pool_range->data;
    const int32_t * tail  = (const int32_t *) tail_idxs->data;
    const int32_t * pidx  = (const int32_t *) pool_idxs->data;
    int32_t       * ids   = (int32_t       *) dst->data;

    basalt_qsa_sel_steps<<<(unsigned) ((n_tokens + 255)/256), 256, 0, stream>>>(range, tail, (int) n_tailx, n_kv,
        (int) n_pool, (int) kpool, (int) (top_k + kpool - 1), (int) n_tokens, steps.get());

    // round M, the decode step: as Basalt's verifier calls them (decode/verify/record_qsa.cpp): the FP32 block scorer
    // with no active-block bound and the identity skip, then qsa_block_topk (its thread-block cluster form for calls
    // of up to 16 queries) with the scores' rows as the capacity; the glue's other-sequence blocks and map as above
    if (dec) {
        bk::qsa_block_scores((const float *) pooled->data, idx_dim, dead.get(), (const float *) q->data, steps.get(),
                             n_tokens, cols, s, scores.get(), stream, -1, true);
        basalt_qsa_sel_foreign<<<(unsigned) n_tokens, 256, 0, stream>>>(range, (int) n_pool, 0, scores.get(), cols);
        bk::qsa_block_topk(scores.get(), steps.get(), n_tokens, cols, n_list, s, ids, stream);
        basalt_qsa_sel_map<<<(unsigned) n_tokens, 256, 0, stream>>>(range, tail, pidx, (int) n_tailx, n_kv, (int) n_pool,
            (int) kpool, steps.get(), ids, n_list, 0);
        CUDA_CHECK(cudaGetLastError());
        basalt_qsa_sel_dec_count(n_tokens);
        return;
    }

    int64_t n_win = 0, n_bf16 = 0;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += win) {
        const int64_t nw     = std::min(win, n_tokens - t0);
        const int32_t * st0  = steps.get() + t0*bk::kStepCount;
        const float   * q_w  = (const float *) q->data + t0*n_head*idx_dim;
        int32_t       * ids0 = ids + t0*n_list;
        // the scores in BF16 MMA (NInfer's scorer); a card without it takes the 3xTF32, then the FP32 scorer (Basalt)
        const bool bf = bk::qsa_block_scores_bf16((const float *) pooled->data, idx_dim, dead.get(), q_w, st0, nw, cols, s,
                                                  scores.get(), stream, active);
        if (!bf && !bk::qsa_block_scores_tc((const float *) pooled->data, idx_dim, dead.get(), q_w, st0, nw, cols, s,
                                            scores.get(), stream, active)) {
            bk::qsa_block_scores((const float *) pooled->data, idx_dim, dead.get(), q_w, st0, nw, cols, s, scores.get(),
                                 stream, active, false);
        }
        basalt_qsa_sel_foreign<<<(unsigned) nw, 256, 0, stream>>>(range, (int) n_pool, t0, scores.get(), cols);
        // the partitioned radix select (NInfer's); the same ids from qsa_block_topk where it does not run
        if (!bk::qsa_block_topk_part(scores.get(), st0, nw, cols, n_list, s, ids0, topk_scratch.get(), topk_bytes, stream,
                                     active)) {
            bk::qsa_block_topk(scores.get(), st0, nw, cols, n_list, s, ids0, stream, active);
        }
        basalt_qsa_sel_map<<<(unsigned) nw, 256, 0, stream>>>(range, tail, pidx, (int) n_tailx, n_kv, (int) n_pool,
            (int) kpool, steps.get(), ids, n_list, t0);
        n_win++;
        n_bf16 += bf ? 1 : 0;
    }
    CUDA_CHECK(cudaGetLastError());
    basalt_qsa_sel_count(n_tokens, n_win, n_bf16);
}

#else

bool ggml_cuda_basalt_qsa_select_supported(const ggml_tensor * op, int device) {
    GGML_UNUSED(device);
    if (ggml_get_op_params_i32(op, 0) == 1) {
        return op->src[0]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[0]) && op->type == GGML_TYPE_F16;
    }
    return false;
}

void ggml_cuda_basalt_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_get_op_params_i32(dst, 0) == 1 && "qsa_select: Basalt's kernels are not built");
    const int64_t n = ggml_nelements(dst);
    basalt_qsa_select_mask<<<(unsigned) ((n + 255)/256), 256, 0, ctx.stream()>>>((const int32_t *) dst->src[0]->data,
        (uint16_t *) dst->data, n);
    CUDA_CHECK(cudaGetLastError());
}

#endif
