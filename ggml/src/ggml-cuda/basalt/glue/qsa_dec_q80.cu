// Fork glue (round M of the Basalt port, src/basalt/PORTED.md "Fork additions on Basalt's frame"): Basalt's QSA verify
// attention, the tensor-core kernel its verifier runs for the rows of a decode or verify window of an INT8 cache with 8
// query heads a KV head (src/models/qwen4exp/kernels/qsa_dec_attn_body.inc: verify_attn and verify_attn_merge, called
// by decode/verify/record_qsa.cpp through qsa_dec_attn), reading ggml's q8_0 K and V cache rows in place, for the
// cell-ids form of the fork's QSA layers at decode sizes (ggml_flash_attn_ext_rows of 16 queries or fewer;
// ggml-cuda/basalt-qsa-dec.cu, opt-in qsadec).
//
// What is Basalt's: verify_attn, verify_attn_merge and the helpers above them, copied unchanged but for these lines,
// each marked "fork:":
//   - a row of the span is a KV cell, read at cell * nb1 + kv_head * nb2 of ggml's K and V views (no page table; the
//     glue's lists hold live cells only, so a stage never meets a dead entry before the row's width);
//   - Basalt's INT8 codes with one FP16 scale per 64 values become q8_0 rows (8 blocks of an FP16 scale and 32 int8
//     codes: 272 bytes for 256 values), staged whole with 16-byte copies and expanded by Basalt's exact-code trick
//     (v_expand8) times each block's scale;
//   - the arguments hold ggml's views in place of Basalt's pools, the scratch stride is verify_attn's own (its spans),
//     and the merge writes the plain output (the sigmoid gate and the q8_1 rows of Basalt's merge are the graph's
//     nodes here);
//   - plain launches (Basalt's programmatic dependent launch is not used inside ggml's stream).
// The MMA tiling, the online softmax in the log2 domain, the two warps' combine and the merge's order are Basalt's code
// as written: a row's bits depend on the row alone, not on the window's width or the rows beside it. q8_0 values are
// d * code with d FP16, so the expanded FP16 values are those of ggml-cuda's own q8_0 -> FP16 conversion (one rounding
// of d * code). Written for the fork by an AI agent (Claude Opus 5.5). The kernels' code is Basalt's (MIT, Copyright (c)
// 2026 Jesús Gulfo; see licenses/LICENSE-basalt), written there after NInfer's sparse_gqa compact kernel (Apache-2.0),
// as qsa_dec_attn_body.inc credits.
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>

namespace ggml_basalt_glue {
namespace {

using basalt::kernels::kStepCount;
using basalt::kernels::kStepNKv;
using basalt::kernels::kStepWidth;

// ---- Basalt's (qsa_dec_attn_body.inc), unchanged but for the lines marked fork ----
constexpr int HD = 256;          // head_dim
constexpr int G = 8;             // fork: query heads per KV head, Basalt's Q4_SHAPE.heads / 2 of the Qwen4-MoE copy (16 / 2), the shape verify_attn runs (G == 8)
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// fork: the parts of Basalt's AttnArgs that verify_attn and its merge read, ggml's K and V views in place of the pools
struct AttnArgs {
    const float* q;
    const unsigned char* k;    // fork: q8_0 K rows, cell c of KV head h at c * k_nb1 + h * k_nb2
    long long k_nb1, k_nb2;    // fork
    const unsigned char* v;    // fork: q8_0 V rows, the same
    long long v_nb1, v_nb2;    // fork
    const int32_t* ids;
    const int32_t* steps;
    int n_kv_heads, n_chunks, cap;
    long long stride;          // scratch floats per query
    float* scratch;
    float* attn;
    int n_rows = 0;            // verify_attn without SEG: the rows
};

// ---- verify and batch rows of an INT8 cache on tensor cores (8 query heads per KV head), after NInfer's sparse_gqa compact
// kernel (src/ops/softmax_attention/qsa/sparse_gqa/compact.cuh and cache.cuh, Apache-2.0): the query heads are the MMA's
// eight columns, K . Q^T and V^T . P in fp16 with fp32 accumulation, the INT8 codes expanded to fp16 in shared memory.
// A row's arithmetic is fixed by the row alone: its selection's entries split into spans of VSPAN, a span runs as VT-entry
// tiles with the softmax online, two warps each take 16 entries of every tile, and their two partials combine into the
// span's chunk of the merge.  A block takes up to RP rows of one sequence when all of them select their whole prefix (then they read the same
// cells and share the staged tile), else one row.  So a row's bits depend neither on the window's width nor on its neighbours.
constexpr int VT = 32;               // entries per tile
constexpr int VSPAN = 128;           // entries per span
constexpr int VTPS = VSPAN / VT;     // tiles per span
constexpr int VROW = HD + 8;         // fp16 tile row in halves (528 B): eight ldmatrix rows land in distinct banks
int v_spans(int64_t cap) { return (int) ((cap + VSPAN - 1) / VSPAN); }

constexpr int Q8_ROW = (HD / 32) * 34;   // fork: a q8_0 row of 256 values, 8 blocks of an FP16 scale and 32 codes (272 B)

// STG tiles' INT8 codes in flight, one fp16 tile (K, then V)
template <int STG> struct VSmem {
    alignas(16) unsigned char kc[STG][VT][Q8_ROW];   // fork: q8_0 rows (Basalt: int8_t kc[STG][VT][HD] and the scales ks)
    alignas(16) unsigned char vc[STG][VT][Q8_ROW];   // fork: q8_0 rows (Basalt: vc and vs)
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];                  // pool row of each entry of the span, -1 masked
};
__device__ __forceinline__ void v_wait(int pending) {   // cp.async groups still allowed in flight
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ float v_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// eight INT8 codes times their fp16 group scale, as eight fp16 (NInfer's sparse_gqa_expand): offset-binary bytes become
// the exact halves 1024 + (code + 128), minus 1152 the code, then one rounding of the product
__device__ __forceinline__ uint4 v_expand8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// The two warps' partials of a row combined, warp 1's into warp 0's (aliases the tiles once they are read).
template <int RP> struct VCombine {
    float acc[RP][G][HD];
    float m[RP][G], l[RP][G];
};

// RP rows a block, NW warps (two a row, the rest only stage and expand), STG tiles staged ahead
template <int RP, int NW, int STG>   // fork: no SEG form (Basalt's segment table)
__global__ void __launch_bounds__(32 * NW) verify_attn(AttnArgs a) {
    if constexpr (G == 8) {
        static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(VSmem<STG>) && STG <= 4, "verify_attn: shape");
        extern __shared__ __align__(16) unsigned char smem_raw[];
        VSmem<STG>& sm = *reinterpret_cast<VSmem<STG>*>(smem_raw);
        constexpr int NT = 32 * NW;
        const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
        int first = 0, len = a.n_rows;
        // the packet of RP rows z falls in; it runs as one block when every row selects its whole prefix
        const int leader = first + (z - first) / RP * RP;
        const int pend = min(leader + RP, first + len);
        bool all_prefix = true;
        int max_ids = 0;
        for (int r = leader; r < pend; ++r) {
            const int32_t* st = a.steps + (size_t) r * kStepCount;
            const int w = __ldg(st + kStepWidth);
            all_prefix = all_prefix && w == __ldg(st + kStepNKv);
            max_ids = max(max_ids, w);
        }
        int r0 = leader, nr = pend - leader;
        if (!all_prefix) {
            r0 = z;
            nr = 1;
            max_ids = __ldg(a.steps + (size_t) z * kStepCount + kStepWidth);
        } else if (z != leader) {
            return;
        }
        const int e0 = span * VSPAN;
        if (e0 >= max_ids) return;   // the merge reads only the spans a row's width reaches
        const int ntiles = min(VTPS, (max_ids - e0 + VT - 1) / VT);
        const int32_t* ids = a.ids + (size_t) r0 * a.cap;
        const int g = warp >> 1, w = warp & 1;   // this warp's row of the packet and its 16 entries of each tile
        const bool live = g < nr && g < RP;
        const int row = r0 + (live ? g : 0);
        const int n_ids = __ldg(a.steps + (size_t) row * kStepCount + kStepWidth);
        // the query heads as the B operand (dimensions x heads), fp16
        uint32_t qf[HD / 16][2];
        {
            const float* q = a.q + ((size_t) row * (a.n_kv_heads * G) + kvh * G + gid) * HD + 2 * lid;
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                const float2 x0 = __ldg(reinterpret_cast<const float2*>(q + 16 * k));
                const float2 x1 = __ldg(reinterpret_cast<const float2*>(q + 16 * k + 8));
                qf[k][0] = pack_h2(x0.x, x0.y);
                qf[k][1] = pack_h2(x1.x, x1.y);
            }
        }
        for (int j = t; j < ntiles * VT; j += NT) {
            const int e = e0 + j;
            int r = -1;
            if (e < max_ids) {
                const int cell = all_prefix ? e : __ldg(ids + e);
                r = cell;   // fork: the entry is a KV cell (Basalt: the pool row of its page, through the page table)
            }
            sm.row[j] = r;
        }
        auto stage = [&](int i, bool key) {
            const int* rr = sm.row + i * VT;
            unsigned char(*dst)[Q8_ROW] = key ? sm.kc[i % STG] : sm.vc[i % STG];   // fork: q8_0 rows
            const unsigned char* src = (key ? a.k : a.v) + (long long) kvh * (key ? a.k_nb2 : a.v_nb2);   // fork: the KV head's rows
            const long long nb1 = key ? a.k_nb1 : a.v_nb1;   // fork: a cell's stride
            for (int j = t; j < VT * (Q8_ROW / 16); j += NT) {   // fork: 17 copies of 16 bytes a row (Basalt: HD / 16 codes, then the scales)
                const int c = j / (Q8_ROW / 16), o = j % (Q8_ROW / 16);   // fork
                const long long r = rr[c];
                if (r >= 0) cp_async16(&dst[c][o * 16], src + r * nb1 + o * 16);   // fork: cell r's row
                else *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
            }
        };
        auto expand = [&](int i, bool key) {
            const unsigned char(*src)[Q8_ROW] = key ? sm.kc[i % STG] : sm.vc[i % STG];   // fork: q8_0 rows
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const unsigned char* blk = &src[c][(o / 4) * 34];   // fork: the q8_0 block of these eight values
                const uint16_t* cw = reinterpret_cast<const uint16_t*>(blk + 2 + (o % 4) * 8);   // fork: their codes, 2-byte aligned
                const uint2 packed = make_uint2((unsigned) cw[0] | ((unsigned) cw[1] << 16),
                                                (unsigned) cw[2] | ((unsigned) cw[3] << 16));   // fork
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                    v_expand8(packed, __ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));   // fork: the block's scale
            }
        };
        constexpr float SL2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(head_dim)
        const float NEG = -INFINITY;
        float acc[HD / 16][4];
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};   // heads 2 lid and 2 lid + 1, log2 domain
        __syncthreads();   // the span's rows
        // commit groups K0 V0 K1 V1 ...: tile j's K is group 2 j, its V group 2 j + 1
        const int pro = min(STG, ntiles);
        for (int j = 0; j < pro; ++j) {
            stage(j, true);
            cp_async_commit();
            stage(j, false);
            cp_async_commit();
        }
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int issued = 2 * min(ntiles, STG + i);
            v_wait(issued - (2 * i + 1));
            __syncthreads();
            expand(i, true);
            __syncthreads();
            const bool more = i + STG < ntiles;
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
            uint32_t pb[2] = {0u, 0u};
            float al[2] = {1.0f, 1.0f};
            if (live) {
                // four independent accumulators over the dimensions (k mod 4), added pairwise
                float sq[4][4] = {};
#pragma unroll
                for (int k = 0; k < HD / 16; ++k) {
                    uint32_t af[4];
                    ldsm_x4(af, &sm.tile[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]);
                    mma_16816(sq[k & 3], af, qf[k][0], qf[k][1]);
                }
                float sc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);
                // sc: entries (w*16 + gid, w*16 + gid + 8) x heads (2 lid, 2 lid + 1)
                const int eb = e0 + i * VT + w * 16 + gid;
                const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
                const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
                const float x0 = v0 ? sc[0] * SL2 : NEG, x1 = v0 ? sc[1] * SL2 : NEG;
                const float x2 = v1 ? sc[2] * SL2 : NEG, x3 = v1 ? sc[3] * SL2 : NEG;
                float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
                // a head with no valid entry yet keeps -inf: zero probabilities, scale one
                const float b0 = mn0 == NEG ? 0.0f : mn0, b1 = mn1 == NEG ? 0.0f : mn1;
                al[0] = mn0 == NEG ? 1.0f : v_ex2(m_run[0] - mn0);
                al[1] = mn1 == NEG ? 1.0f : v_ex2(m_run[1] - mn1);
                m_run[0] = mn0;
                m_run[1] = mn1;
                const float p0 = v_ex2(x0 - b0), p1 = v_ex2(x1 - b1), p2 = v_ex2(x2 - b0), p3 = v_ex2(x3 - b1);
                l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
                l_run[1] = fmaf(l_run[1], al[1], p1 + p3);
                // the probabilities as the B operand (entries x heads), NInfer's compact_probabilities exchange
                const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
                const int src = lid * 8 + gid / 2;
                const unsigned sel = (gid & 1) ? 0x7632 : 0x5410;
                pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
                pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
            }
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();   // the K tile read, V's codes here
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
            if (live) {
#pragma unroll
                for (int n = 0; n < HD / 16; ++n) {
                    acc[n][0] *= al[0];
                    acc[n][1] *= al[1];
                    acc[n][2] *= al[0];
                    acc[n][3] *= al[1];
                    uint32_t af[4];
                    ldsm_x4_t(af, &sm.tile[w * 16 + (lane & 7) + (lane >> 4) * 8][n * 16 + ((lane >> 3) & 1) * 8]);
                    mma_16816(acc[n], af, pb[0], pb[1]);
                }
            }
        }
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
        }
        // warp 1's partial into warp 0's: weights from the larger maximum, acc0 * w0 + acc1 * w1
        VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
        __syncthreads();   // every tile read
        if (live && w == 1) {
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                cb.acc[g][2 * lid][16 * n + gid] = acc[n][0];
                cb.acc[g][2 * lid + 1][16 * n + gid] = acc[n][1];
                cb.acc[g][2 * lid][16 * n + gid + 8] = acc[n][2];
                cb.acc[g][2 * lid + 1][16 * n + gid + 8] = acc[n][3];
            }
            if (gid == 0) {
                cb.m[g][2 * lid] = m_run[0]; cb.m[g][2 * lid + 1] = m_run[1];
                cb.l[g][2 * lid] = l_run[0]; cb.l[g][2 * lid + 1] = l_run[1];
            }
        }
        __syncthreads();
        if (!live || w != 0) return;
        float w0[2], w1[2], mc[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float m1 = cb.m[g][2 * lid + j], l1 = cb.l[g][2 * lid + j];
            mc[j] = fmaxf(m_run[j], m1);
            w0[j] = l_run[j] > 0.0f ? v_ex2(m_run[j] - mc[j]) : 0.0f;
            w1[j] = l1 > 0.0f ? v_ex2(m1 - mc[j]) : 0.0f;
            l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
        }
        float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
        float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
        float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
        const int slot = kvh * a.n_chunks + span;
        float* pa = part_acc + (size_t) slot * G * HD;
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            pa[(2 * lid) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid][16 * n + gid], w1[0], acc[n][0] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid + 1][16 * n + gid], w1[1], acc[n][1] * w0[1]);
            pa[(2 * lid) * HD + 16 * n + gid + 8] = fmaf(cb.acc[g][2 * lid][16 * n + gid + 8], w1[0], acc[n][2] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid + 8] =
                fmaf(cb.acc[g][2 * lid + 1][16 * n + gid + 8], w1[1], acc[n][3] * w0[1]);
        }
        if (gid == 0) {
            part_m[slot * G + 2 * lid] = mc[0];
            part_m[slot * G + 2 * lid + 1] = mc[1];
            part_l[slot * G + 2 * lid] = l_run[0];
            part_l[slot * G + 2 * lid + 1] = l_run[1];
        }
    }
}

// One query head of one row: verify_attn's chunks (one a span) in ascending order, in the log2 domain.
__global__ void __launch_bounds__(THREADS) verify_attn_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS];
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
    const int kvh = h / G, hl = h % G;
    float mx = -INFINITY;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl], l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }
    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += THREADS) s_w[c] = s_l[c] > 0.0f ? v_ex2(s_w[c] - M) : 0.0f;
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }
    const int n_head = a.n_kv_heads * G;
    const float o = L > 0.0f ? acc / L : 0.0f;
    a.attn[((size_t) qi * n_head + h) * HD + d] = o;   // fork: no gate here (the graph's nodes gate the output)
}

// The launch shapes (a row's arithmetic is the same in each): a one-row call takes one row a block with six helper warps
// and all four tiles of a span staged at once; a wider call two rows a block (one sequence's whole-prefix rows share
// the tiles), one tile staged ahead.
constexpr int VNW_ONE = 8, VSTG_ONE = 4;
constexpr int VRP_WIDE = 2, VNW_WIDE = 2 * VRP_WIDE, VSTG_WIDE = 1;

// fork: the shared-memory opt-in of both launch shapes, once a device (Basalt: opt_in_merge in its launch)
bool verify_attn_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(verify_attn<1, VNW_ONE, VSTG_ONE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(VSmem<VSTG_ONE>)) != cudaSuccess ||
            cudaFuncSetAttribute(verify_attn<VRP_WIDE, VNW_WIDE, VSTG_WIDE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(VSmem<VSTG_WIDE>)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

void verify_attn_launch(AttnArgs a, int n_rows, cudaStream_t st) {   // fork: no SEG form, no event before the merge
    a.n_chunks = v_spans(a.cap);
    const dim3 grid((unsigned) v_spans(a.cap), (unsigned) a.n_kv_heads, (unsigned) n_rows);
    if (n_rows == 1) {
        constexpr size_t bytes = sizeof(VSmem<VSTG_ONE>);
        verify_attn<1, VNW_ONE, VSTG_ONE><<<grid, dim3(32 * VNW_ONE), bytes, st>>>(a);   // fork: a plain launch (Basalt: launch_pdl)
    } else {
        constexpr size_t bytes = sizeof(VSmem<VSTG_WIDE>);
        verify_attn<VRP_WIDE, VNW_WIDE, VSTG_WIDE><<<grid, dim3(32 * VNW_WIDE), bytes, st>>>(a);   // fork: a plain launch
    }
    const size_t mbytes = (size_t) 2 * a.n_chunks * sizeof(float);
    verify_attn_merge<<<dim3((unsigned) (a.n_kv_heads * G), (unsigned) n_rows), dim3(THREADS), mbytes, st>>>(a);   // fork: a plain launch
}

}  // namespace

// the scratch floats of one query: verify_attn's partials, a span a chunk (Basalt's qsa_decode_attn_scratch_floats
// sizes for its other kernels' chunks too)
uint64_t qsa_dec_q80_scratch_floats(int64_t cap, int64_t n_head) {
    return (uint64_t) v_spans(cap) * (uint64_t) n_head * (HD + 2) + 64;
}

// both launch shapes can run on the current device (their shared-memory opt-in); nothing is launched
bool qsa_dec_q80_ready() {
    return verify_attn_ready();
}

// The attention of n_q queries (F32 rows [query][8 * n_kv_heads][256]) over their cells: ids [n_q][cap] each query's
// live cells in list order, steps [n_q][kStepCount] with the count at kStepWidth (kStepNKv never equal to it: the
// lists are not sequence ranks). K and V q8_0 rows of 256 values at cell * nb1 + head * nb2. scratch: n_q times
// qsa_dec_q80_scratch_floats floats. attn: F32 [n_q][n_head][256].
void qsa_dec_q80(const float* q, const void* k, long long k_nb1, long long k_nb2, const void* v, long long v_nb1,
                 long long v_nb2, const int32_t* ids, const int32_t* steps, int64_t cap, int64_t n_q, int64_t n_kv_heads,
                 float* attn, float* scratch, void* stream) {
    if (n_q <= 0) return;
    AttnArgs a;
    a.q = q;
    a.k = (const unsigned char*) k; a.k_nb1 = k_nb1; a.k_nb2 = k_nb2;
    a.v = (const unsigned char*) v; a.v_nb1 = v_nb1; a.v_nb2 = v_nb2;
    a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) n_kv_heads; a.cap = (int) cap;
    a.n_chunks = v_spans(cap);
    a.stride = (long long) qsa_dec_q80_scratch_floats(cap, n_kv_heads * G);
    a.scratch = scratch; a.attn = attn;
    a.n_rows = (int) n_q;
    verify_attn_launch(a, (int) n_q, (cudaStream_t) stream);
}

}  // namespace ggml_basalt_glue
