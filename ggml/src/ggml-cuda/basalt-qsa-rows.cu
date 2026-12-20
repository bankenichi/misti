// Round M of the Basalt port (the prompt read's kernels, docs/development/basalt-port.md): the QSA layers' prompt
// attention in the cell-ids form (LLAMA_QSA_IDS: ggml_flash_attn_ext_rows, one list of cells a query) on Basalt's
// block-union kernel and its split-D fallback (qsa_prompt_union.cu), with the q8_0 K and V cache rows read in place by
// the fork's q8_0 form of those two kernels (basalt/glue/qsa_rows_q80.cu, target ggml-basalt-qsa-rows). Basalt's own
// INT8 mode reads its int8 layout (one FP16 scale per 64 values), not q8_0's 34-byte blocks; converting the cache for it
// (as qsaunion does for the mask form, basalt-qsa.cu) is a pass over every cell that grows with the context.
//
// Glue only (this file):
//   - The node: a FLASH_ATTN_EXT with kv_rows (src[5]) and no other extra source, head size 256, 8 query heads a KV
//     head, Q F32 [256, 1, n_head, n_q] holding rows [query][head][256], K and V q8_0 views [256, n_kv, n_head_kv, 1]
//     with 16-byte aligned rows, scale 1/16, no ALiBi, no softcap, 17 queries or more (a decode or verify window keeps
//     FlashAttention), and a mask whose entries are 0 or -inf by construction: the cell-ids graph's (build_qsa_ids: the
//     F16 cast of the log of a clamp to [0, 1]).
//   - The lists: Basalt's kernels take each query's cells with their count (its `ids` and `steps`) and read the range
//     of the union from the last cell. One warp a query compacts its live entries (a cell in [0, n_kv) whose mask entry
//     is 0) in list order and swaps the largest cell to the end; the union is a bitmap over blocks of 4 cells, so the
//     order is otherwise free. The cells are KV slots; a stage reads slot s of KV head h at s * nb1 + h * nb2.
//   - The output: FP32 rows [query][head][256], FLASH_ATTN_EXT's layout, written by the kernels.
// Scratch: the lists and the unions of at most 4,096 queries a launch sequence (about 43 MiB for lists of 2,304 entries),
// from the pool; nothing scales with the context.
// Numerics: q rounded to FP16, K and V as the FP16 values d * code (one rounding, as ggml-cuda's q8_0 -> FP16
// conversion), Q.K and P.V on FP16 tensor cores with FP32 sums, P rounded to FP16, the softmax in the log2 domain with
// ex2.approx: another summation order than ggml-cuda's FlashAttention (a query's bits depend on the other queries of its
// tile of eight).
// Opt-in: GGML_CUDA_BASALT_ON=qsarows (basalt-wgemm.cuh). A node the switch does not take is named once on stderr with
// the reason. Written by an AI agent (Claude Opus 5.5).

#include "basalt-wgemm.cuh"

#if defined(GGML_CUDA_BASALT)

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstring>
#include <mutex>
#include <set>
#include <string>

namespace ggml_basalt_glue {
uint64_t qsa_rows_q80_scratch_bytes(int64_t n_q);
bool     qsa_rows_q80_ready();
void     qsa_rows_q80(const float * q, const void * k, long long k_nb1, long long k_nb2, const void * v, long long v_nb1,
                      long long v_nb2, const int32_t * ids, const int32_t * steps, int64_t cap, int64_t n_q,
                      int64_t n_kv_heads, float * attn, void * scratch, void * stream);
}

namespace bk = basalt::kernels;

static constexpr int64_t k_qsa_rows_min_queries = 17;
static constexpr int64_t k_qsa_rows_chunk       = 4096; // queries a launch sequence (a multiple of 8, the tile)

// one warp a query: the live entries of its list compacted in order, the largest cell swapped to the end, the count;
// a query without a live entry gets zero rows here (the kernels skip it; FlashAttention writes 0 there)
static __global__ void __launch_bounds__(256) basalt_qsa_rows_lists(
        const int32_t * __restrict__ rows, int64_t rs1, const uint16_t * __restrict__ mask, int64_t ms1,
        int n_list, int n_kv, int n_q, int32_t * __restrict__ ids, int32_t * __restrict__ steps,
        float * __restrict__ attn, int row_floats) {
    const int lane = threadIdx.x & 31;
    const int q    = blockIdx.x*8 + (threadIdx.x >> 5);
    if (q >= n_q) {
        return;
    }
    const int32_t  * r   = rows + (int64_t) q*rs1;
    const uint16_t * m   = mask + (int64_t) q*ms1;
    int32_t        * out = ids  + (int64_t) q*n_list;
    int n = 0, best = -1, best_at = -1;
    for (int i0 = 0; i0 < n_list; i0 += 32) {
        const int i = i0 + lane;
        int  cell = -1;
        bool live = false;
        if (i < n_list) {
            cell = r[i];
            live = cell >= 0 && cell < n_kv && (m[i] & 0x7fffu) == 0; // +0 or -0; -inf (0xfc00) is a dead entry
        }
        const unsigned b = __ballot_sync(0xffffffffu, live);
        if (live) {
            const int at = n + __popc(b & ((1u << lane) - 1u));
            out[at] = cell;
            if (cell > best) {
                best    = cell;
                best_at = at;
            }
        }
        n += __popc(b);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oa = __shfl_xor_sync(0xffffffffu, best_at, o);
        if (ob > best) {
            best    = ob;
            best_at = oa;
        }
    }
    if (n == 0) {
        float4 * o = reinterpret_cast<float4 *>(attn + (int64_t) q*row_floats);
        for (int i = lane; i < row_floats/4; i += 32) {
            o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncwarp();
    if (lane == 0) {
        if (n > 0 && best_at != n - 1) {
            out[best_at] = out[n - 1];
            out[n - 1]   = best;
        }
        int32_t * sp = steps + (int64_t) q*bk::kStepCount;
        for (int j = 0; j < bk::kStepCount; ++j) {
            sp[j] = 0;
        }
        sp[bk::kStepNKv]   = n;
        sp[bk::kStepWidth] = n;
    }
}

// the node that wrote a tensor, through its views
static const ggml_tensor * basalt_qsa_rows_producer(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) {
        t = t->src[0];
    }
    return t;
}

// a mask that holds 0 or -inf only, by the nodes that wrote it
static bool basalt_qsa_rows_mask_binary(const ggml_tensor * mask) {
    const ggml_tensor * t = basalt_qsa_rows_producer(mask);
    if (t == nullptr) {
        return false;
    }
    // the cell-ids graph (build_qsa_ids): the F16 cast of the log of a clamp to [0, 1]
    if (t->op == GGML_OP_CPY && t->src[0] != nullptr && t->src[0]->op == GGML_OP_LOG) {
        const ggml_tensor * c = basalt_qsa_rows_producer(t->src[0]->src[0]);
        return c != nullptr && c->op == GGML_OP_CLAMP && ggml_get_op_params_f32(c, 0) == 0.0f &&
            ggml_get_op_params_f32(c, 1) == 1.0f;
    }
    // the selection op's mask (ggml_qsa_select_mask, LLAMA_QSA_SELECT): 0 or -inf
    if (t->op == GGML_OP_QSA_SELECT && ggml_get_op_params_i32(t, 0) == 1) {
        return true;
    }
    return false;
}

// K or V: q8_0 rows of 256 values [cell][kv_head] the kernels' copies can read (16-byte aligned)
static bool basalt_qsa_rows_kv_ok(const ggml_tensor * t, int64_t n_kv, int64_t n_head_kv) {
    return t->type == GGML_TYPE_Q8_0 && t->ne[0] == 256 && t->ne[1] == n_kv && t->ne[2] == n_head_kv && t->ne[3] == 1 &&
        t->nb[0] == ggml_type_size(GGML_TYPE_Q8_0) && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 &&
        ((uintptr_t) t->data & 15) == 0;
}

// why the switch does not take this node (nullptr: it does)
static const char * basalt_qsa_rows_refusal(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (i != 5 && dst->src[i] != nullptr) {
            return "sinks, a bias or the exact tail";
        }
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (scale != 1.0f/16.0f || max_bias != 0.0f || softcap != 0.0f) {
        return "scale not 1/16, ALiBi or softcap";
    }
    const int64_t n_q       = Q->ne[3];
    const int64_t n_head    = Q->ne[2];
    const int64_t n_head_kv = K->ne[2];
    if (Q->type != GGML_TYPE_F32 || Q->ne[0] != 256 || Q->ne[1] != 1 || n_head_kv < 1 || n_head != 8*n_head_kv ||
            Q->nb[0] != sizeof(float) || Q->nb[2] != 256*sizeof(float) || Q->nb[3] != (size_t) n_head*256*sizeof(float) ||
            ((uintptr_t) Q->data & 15) != 0) {
        return "q is not F32 rows [query][8 * kv_heads][256]";
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != 256 || dst->ne[1] != n_head ||
            dst->ne[2] != 1 || dst->ne[3] != n_q) {
        return "the output is not F32 rows [query][head][256]";
    }
    const int64_t n_kv = K->ne[1];
    if (!basalt_qsa_rows_kv_ok(K, n_kv, n_head_kv) || !basalt_qsa_rows_kv_ok(V, n_kv, n_head_kv) || n_kv >= INT32_MAX) {
        return "K or V is not a q8_0 cache view [256, cells, kv_heads] of 16-byte aligned rows";
    }
    if (rows->type != GGML_TYPE_I32 || rows->ne[1] != n_q || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            rows->nb[0] != sizeof(int32_t) || rows->ne[0] < 1 || rows->ne[0] > INT32_MAX/2) {
        return "kv_rows is not I32 [entries, query]";
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] != rows->ne[0] || mask->ne[1] != 1 || mask->ne[2] != 1 ||
            mask->ne[3] != n_q || mask->nb[0] != sizeof(ggml_fp16_t) || mask->nb[3] % sizeof(ggml_fp16_t) != 0) {
        return "the mask is not F16 [entries, 1, 1, query]";
    }
    if (!basalt_qsa_rows_mask_binary(mask)) {
        return "the mask is not 0 / -inf by construction (not the cell-ids graph's)";
    }
    if (!ggml_basalt_glue::qsa_rows_q80_ready()) {
        return "the kernels' shared memory does not fit this device";
    }
    return nullptr;
}

// a refusal named once a reason, so a job's log shows why a switch that is on has no uses
static void basalt_qsa_rows_refused(const char * why, const ggml_tensor * dst) {
    static std::mutex            mtx;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lock(mtx);
    if (said.insert(why).second) {
        fprintf(stderr, "ggml_cuda_basalt: qsarows: not taken for %s: %s\n", dst->name, why);
        fflush(stderr);
    }
}

bool ggml_cuda_basalt_qsa_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    if (rows == nullptr || mask == nullptr || Q->ne[3] < k_qsa_rows_min_queries) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_basalt_sw_on(cc, GGML_CUDA_BASALT_SW_QSAROWS)) {
        return false;
    }
    if (const char * why = basalt_qsa_rows_refusal(dst)) {
        basalt_qsa_rows_refused(why, dst);
        return false;
    }

    const int64_t n_q       = Q->ne[3];
    const int64_t n_head    = Q->ne[2];
    const int64_t n_head_kv = K->ne[2];
    const int64_t n_kv      = K->ne[1];
    const int64_t n_list    = rows->ne[0];
    const int64_t rs1       = rows->nb[1]/sizeof(int32_t);
    const int64_t ms1       = mask->nb[3]/sizeof(ggml_fp16_t);
    cudaStream_t  stream    = ctx.stream();
    ggml_cuda_basalt_log_once("qsarows", "qsa rows attention runs %s: %lld queries, %lld heads over %lld, %lld cells, "
        "lists of %lld", dst->name, (long long) n_q, (long long) n_head, (long long) n_head_kv, (long long) n_kv,
        (long long) n_list);

    const int64_t chunk = std::min<int64_t>(n_q, k_qsa_rows_chunk);
    ggml_cuda_pool_alloc<int32_t> ids(ctx.pool(), chunk*n_list);
    ggml_cuda_pool_alloc<int32_t> steps(ctx.pool(), chunk*bk::kStepCount);
    const uint64_t sb = ggml_basalt_glue::qsa_rows_q80_scratch_bytes(chunk);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), sb);
    for (int64_t q0 = 0; q0 < n_q; q0 += chunk) {
        const int64_t nq = std::min(chunk, n_q - q0);
        basalt_qsa_rows_lists<<<(unsigned) ((nq + 7)/8), 256, 0, stream>>>(
            (const int32_t *) rows->data + q0*rs1, rs1, (const uint16_t *) mask->data + q0*ms1, ms1,
            (int) n_list, (int) n_kv, (int) nq, ids.get(), steps.get(), (float *) ((char *) dst->data + q0*dst->nb[3]),
            (int) (n_head*256));
        ggml_basalt_glue::qsa_rows_q80((const float *) ((const char *) Q->data + q0*Q->nb[3]),
            K->data, (long long) K->nb[1], (long long) K->nb[2], V->data, (long long) V->nb[1], (long long) V->nb[2],
            ids.get(), steps.get(), n_list, nq, n_head_kv, (float *) ((char *) dst->data + q0*dst->nb[3]),
            scratch.get(), stream);
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_basalt_sw_use(GGML_CUDA_BASALT_SW_QSAROWS, n_q);
    return true;
}

#else

bool ggml_cuda_basalt_qsa_rows(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif
