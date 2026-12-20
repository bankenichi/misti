// Fork glue (round M of the Basalt port, src/basalt/PORTED.md "Fork additions on Basalt's frame"): Basalt's QSA prompt
// attention, the block-union kernel and its split-D fallback (src/models/qwen4exp/kernels/qsa_prompt_union.cu), reading
// ggml's q8_0 K and V cache rows in place, for the cell-ids form of the fork's QSA layers (ggml_flash_attn_ext_rows;
// ggml-cuda/basalt-qsa-rows.cu, opt-in qsarows).
//
// What is Basalt's: union_kernel and the helpers above it, copied unchanged. union_attn_q80_kernel and
// split_d_q80_kernel are Basalt's union_attn_kernel and split_d_kernel in their ungated FP32 instantiation (GATE false,
// BF false, the INT8 flow: a stage's raw rows land in a packed slot, are expanded to FP16 into the swizzled tile, and
// the V rows land in the slot while QK runs), unchanged but for their staging (each changed line is marked "fork:"):
//   - a stage's rows are KV cells, read at cell * nb1 + head * nb2 of ggml's K and V views (no page table);
//   - Basalt's INT8 codes with one FP16 scale per 64 values become q8_0 rows (8 blocks of an FP16 scale and 32 int8
//     codes: 272 bytes for 256 values), staged whole with 16-byte copies (the union kernel) or a D half (4 blocks, 136
//     bytes) with 8-byte copies (split-D), and expanded with Basalt's exact-code trick times each block's scale.
// The MMA tiling, the online softmax and the split-D merge are Basalt's code as written. q8_0 values are d * code with
// d FP16, so the expanded FP16 values are those of ggml-cuda's own q8_0 -> FP16 conversion (one rounding of d * code).
// Written for the fork by an AI agent (Claude Opus 5.5). The kernels' code is Basalt's (MIT, Copyright (c) 2026 Jesús
// Gulfo; see licenses/LICENSE-basalt), adapted there from NInfer (Apache-2.0), as qsa_prompt_union.cu credits.
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>

namespace ggml_basalt_glue {
namespace {

using basalt::kernels::kStepCount;
using basalt::kernels::kStepWidth;

// ---- Basalt's (qsa_prompt_union.cu), unchanged ----
constexpr int UQ = 8;                 // queries per tile
constexpr int UHEADS = 8;             // query heads per KV head (the MMA's N)
constexpr int UWIN = 32768;           // blocks per bitmap window
constexpr int UWORDS = UWIN / 32;
constexpr int ULIMIT = 1280;          // the default cap: a wider union walks mostly masked keys (split-D instead)
constexpr int UCAP = ULIMIT;          // blocks a tile's union holds: the largest cap
constexpr int UFALLBACK = -1;         // UnionTile::count of a tile left to the split-D kernel

struct UnionBlock {
    int id;
    unsigned membership;   // bit 8 * (cell % 4) + query
};
struct UnionTile {
    int count;
    unsigned live;
    UnionBlock blocks[UCAP];
};

__device__ __forceinline__ int swz(int row, int col) { return col ^ ((row & 7) << 3); }   // halves
__device__ __forceinline__ unsigned saddr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr(dst)), "l"(src));
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(saddr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldsm_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}

// ---- the union of a tile's selections: ascending blocks, a byte of membership per cell ----
__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                    int n_q, int cap, int limit, UnionTile* __restrict__ tiles) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = blockIdx.x * UQ + w;
    const int n = q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* my = ids + (size_t) q * cap;
    UnionTile& tile = tiles[blockIdx.x];
    int hi = n > 0 ? __ldg(my + n - 1) >> 2 : -1;
    if (lane == 0) wmax[w] = hi;
    __syncthreads();
    hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);
    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = (__ldg(my + i) >> 2) - b0;
            if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        // exclusive scan of the words' bit counts: four words a thread
        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = i < nw ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();
        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += i < w ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > limit) {   // uniform across the block
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live = 0u;
            }
            return;
        }
        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < UCAP) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();   // the entries are written (and visible to the block) before their memberships
        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i), b = (cell >> 2) - b0;
            if (b >= 0 && b < UWIN) {
                const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                if (r < UCAP) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
            }
        }
        base += total;
        __syncthreads();
    }
    const unsigned lv = __ballot_sync(0xffffffffu, n > 0);
    if (lane == 0) wsum[w] = lv != 0u;
    __syncthreads();
    if (t == 0) {
        unsigned m = 0;
        for (int i = 0; i < 8; ++i) m |= (unsigned) wsum[i] << i;
        tile.count = min(base, UCAP);
        tile.live = m;
    }
}

// ---- fork: q8_0 rows ----
constexpr int QROW = 272;   // fork: a q8_0 row of 256 values: 8 blocks of an FP16 scale and 32 int8 codes
constexpr int QBLK = 34;    // fork: a q8_0 block's bytes

// fork: 8 values of a q8_0 row from value d (a multiple of 8) as FP16: Basalt's exact-code expansion (codes 1024 +
// (c + 128) - 1152) times the block's FP16 scale, as Basalt's INT8 mode multiplies its per-64 scale
__device__ __forceinline__ uint4 q80_expand8(const uint8_t* row, int d) {
    const uint8_t* blk = row + (d >> 5) * QBLK;
    const __half sc = __ushort_as_half(*reinterpret_cast<const uint16_t*>(blk));
    const uint16_t* cw = reinterpret_cast<const uint16_t*>(blk + 2 + (d & 31));   // 2-byte aligned: a block is 34 bytes
    const uint2 packed = make_uint2((unsigned) cw[0] | ((unsigned) cw[1] << 16), (unsigned) cw[2] | ((unsigned) cw[3] << 16));
    const __half2 sc2 = __halves2half2(sc, sc);
    unsigned out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
        const unsigned bias = 0x64806480u;
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&bias));
        const __half2 v = __hmul2(codes, sc2);
        out[j] = *reinterpret_cast<const unsigned*>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// ---- the attention over a tile's union: one CTA per (tile, KV head), a warp per query (Basalt's union_attn_kernel,
// ungated FP32, INT8 flow) ----
struct UnionSmemQ80 {
    static constexpr int N = 64;   // keys a stage (Basalt's INT8 mode)
    union {
        struct {
            // dec holds the decoded FP16 tile (K, then V); the packed slot behind it the next rows
            alignas(16) uint16_t dec[N * 256];
            alignas(16) uint8_t raw[N * QROW];   // fork: q8_0 rows (Basalt: codes[N * 256] and scales[N * 4])
        } c;
        alignas(16) uint16_t queries[8 * UHEADS * 256];
    };
    int rows[N];   // fork: the stage's cells (Basalt: rows through the page table)
    unsigned mask[N / 4];
};

__global__ void __launch_bounds__(256, 1)
    union_attn_q80_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kb, const uint8_t* __restrict__ vb,
                          long long k_nb1, long long k_nb2, long long v_nb1, long long v_nb2,
                          const UnionTile* __restrict__ tiles, int n_q, int n_kv_heads, float* __restrict__ attn) {
    using S = UnionSmemQ80;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qi = group * UQ + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    // queries: FP16 rows (query, head) swizzled, then B fragments in registers
    for (int i = t; i < UQ * UHEADS * 32; i += 256) {
        const int row = i / 32, d = (i % 32) * 8, qq = group * UQ + row / UHEADS, h = row % UHEADS;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qq < n_q) {
            const size_t at = ((size_t) qq * n_head + head * UHEADS + h) * 256 + d;
            const float4* src = reinterpret_cast<const float4*>(q + at);
            const float4 x = __ldg(src), y = __ldg(src + 1);
            v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
        }
        *reinterpret_cast<uint4*>(s.queries + row * 256 + swz(row, d)) = v;
    }
    __syncthreads();
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    const uint8_t* kh = kb + (size_t) head * (size_t) k_nb2;   // fork: this KV head's rows
    const uint8_t* vh = vb + (size_t) head * (size_t) v_nb2;

    // rows and membership of the stage starting at union key `start`: fetched a stage ahead into registers,
    // published at the stage's turn
    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = start / 4 + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) f.row[r] = id * 4 + r;   // fork: the cell is the row
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    // fork: the stage's q8_0 rows whole into the packed slot (Basalt: codes and scales)
    auto stage = [&](bool key) {
        const uint8_t* base = key ? kh : vh;
        const long long nb1 = key ? k_nb1 : v_nb1;
        for (int i = t; i < N * (QROW / 16); i += 256) {
            const int row = i / (QROW / 16), c = i % (QROW / 16);
            const int cell = s.rows[row];
            uint8_t* dst = s.c.raw + row * QROW + c * 16;
            if (cell >= 0) cp16(dst, base + (size_t) cell * (size_t) nb1 + c * 16);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    };
    // fork: the packed q8_0 rows as FP16 into dec (Basalt: codes times their per-64 scale)
    auto expand = [&]() {
        for (int i = t; i < N * 32; i += 256) {
            const int row = i / 32, d = (i % 32) * 8;
            *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = q80_expand8(s.c.raw + row * QROW, d);
        }
        __syncthreads();
    };

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_commit();
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        __syncthreads();
        expand();        // K decoded
        stage(false);    // V's rows into the packed slot
        cp_commit();
        // a stage none of this warp's query's cells reach leaves its state as it is (alpha 1, p 0): skip its MMAs
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = -INFINITY;
            if (!mine) continue;
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
                mma(score[n], kf, qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j / 2) * 8;
                if (!(s.mask[r / 4] & (1u << (8 * (r % 4) + warp)))) score[n][j] = -INFINITY;
            }
        }
        cp_wait0();
        __syncthreads();   // every warp's QK is done with K; V has arrived
        expand();          // V decoded
        const uint16_t* vs = s.c.dec;
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * N);
        }
        if (!mine) continue;
        // online softmax (log2 domain) over the stage; the columns are heads 2 lid, 2 lid + 1
        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < N / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[n][j]);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[N / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[n][j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                unsigned vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
                mma(acc[n], vf, pf[k][0], pf[k][1]);
            }
        }
    }
    cp_wait0();
    if (live) {
        float inv[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = sum[h];
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
        }
        // acc[n][j]: dim 16 n + gid + 8 (j / 2), head 2 lid + j % 2; lanes of even gid write the pair (dim, dim + 1)
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = acc[n][j] * inv[j % 2];
                const float y = __shfl_xor_sync(0xffffffffu, x, 4);
                if (!(gid & 1)) {
                    const int h = head * UHEADS + lid * 2 + j % 2, d = n * 16 + gid + (j / 2) * 8;
                    const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                    *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
                }
            }
        }
    }
}

// ---- split-D: a tile whose union passed the cap, one CTA per (query, KV head) over the query's own cells (Basalt's
// split_d_kernel, ungated FP32, INT8 flow) ----
struct SplitSmemQ80 {
    static constexpr int N = 64;
    union {
        struct {
            alignas(16) uint16_t dec[N * 256];
            alignas(16) uint8_t raw[N * QROW];   // fork: q8_0 rows (Basalt: codes[N * 256] and scales[N * 4])
        } c;
        alignas(16) uint16_t queries[UHEADS * 256];
        struct {
            alignas(16) float out[4 * UHEADS * 256];
            float mxs[4 * UHEADS], sums[4 * UHEADS];
        } fin;
    };
};
// two CTAs an SM (sm_120: 100 KiB of shared memory an SM, 1 KiB of it reserved per CTA); the ungated kernel has no
// static shared memory
static_assert(sizeof(SplitSmemQ80) <= 50176, "split-D q8_0 shared memory past two CTAs an SM");

__global__ void __launch_bounds__(256, 2)
    split_d_q80_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kb, const uint8_t* __restrict__ vb,
                       long long k_nb1, long long k_nb2, long long v_nb1, long long v_nb2,
                       const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap,
                       const UnionTile* __restrict__ tiles, int n_q, int n_kv_heads, float* __restrict__ attn) {
    using S = SplitSmemQ80;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int qi = blockIdx.x, head = blockIdx.z;
    if (tiles[qi / UQ].count != UFALLBACK) return;
    const int end = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    if (end <= 0) return;
    const int32_t* my = ids + (size_t) qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * UHEADS;

    for (int i = t; i < UHEADS * 32; i += 256) {
        const int h = i / 32, d = (i % 32) * 8;
        const size_t at = ((size_t) qi * n_head + head * UHEADS + h) * 256 + d;
        const float4* src = reinterpret_cast<const float4*>(q + at);
        const float4 x = __ldg(src), y = __ldg(src + 1);
        *reinterpret_cast<uint4*>(s.queries + h * 256 + swz(h, d)) =
            make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
    }
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = lane & 7, d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    const uint8_t* kh = kb + (size_t) head * (size_t) k_nb2;   // fork: this KV head's rows
    const uint8_t* vh = vb + (size_t) head * (size_t) v_nb2;

    // Each sequence-warp pair (warps 2 seq and 2 seq + 1) owns its 16 keys end to end; the stage loop syncs only the
    // pair (a 64-thread named barrier). Both warps hold the pair's rows (lane L: key L % 16).
    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };
    const int first_key = seq * 16;
    // the stage's cells, loaded a stage before they are needed
    constexpr int kNoCell = INT_MIN;   // a key past the end (a stored cell is never this)
    const auto load_cell = [&](int start) {
        const int key = start + first_key + (lane & 15);
        return key < end ? __ldg(my + key) : kNoCell;
    };
    const auto make_row = [&](int cell) { return cell != kNoCell ? cell : -1; };   // fork: the cell is the row
    // fork: each D warp stages its own half of the pair's 16 q8_0 rows (4 blocks, 136 bytes: 17 copies of 8 bytes a
    // row), the half it decodes for K (Basalt: its half's codes and scales)
    auto stage = [&](bool key, int rows) {
        const uint8_t* base = key ? kh : vh;
        const long long nb1 = key ? k_nb1 : v_nb1;
        constexpr int PIECES = QROW / 2 / 8;   // 17
#pragma unroll
        for (int j = 0; j < (16 * PIECES + 31) / 32; ++j) {
            const int i = j * 32 + lane;
            const int k = min(i / PIECES, 15), c = i % PIECES;
            const int r = __shfl_sync(0xffffffffu, rows, k);
            if (i < 16 * PIECES) {
                const int off = slice * (QROW / 2) + c * 8;
                uint8_t* dst = s.c.raw + (first_key + k) * QROW + off;
                if (r >= 0) cp8(dst, base + (size_t) r * (size_t) nb1 + off);
                else *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
            }
        }
    };
    // decodes one D half of the pair's 16 rows (the swizzle stays inside the half; a half is 4 whole q8_0 blocks)
    auto expand = [&](int half) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = first_key + j * 2 + (lane >> 4), d = half * 128 + (lane & 15) * 8;
            *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = q80_expand8(s.c.raw + row * QROW, d);
        }
    };

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;

    int rows = make_row(load_cell(0));
    stage(true, rows);
    cp_commit();
    int a_cell = load_cell(N);
    int c2 = load_cell(2 * N);
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        pair_sync();   // K arrived (and the previous stage's PV is done with the decoded tile)
        expand(slice);   // each D warp decodes the K half it staged and reads
        __syncwarp();   // ... and only then stages V's rows over that half
        stage(false, rows);
        cp_commit();
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned kf[4];
            const int r = first_key + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d = (slice * 8 + k) * 16 + (lane >> 4) * 8;
            ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
            mma(score, kf, qf[k][0], qf[k][1]);
        }
        // the partial logits into this warp's expired K slice
        __syncwarp();
        *reinterpret_cast<float4*>(s.c.dec + (first_key + (lane >> 3)) * 256 + slice * 128 + (lane & 7) * 8) =
            make_float4(score[0], score[1], score[2], score[3]);
        cp_wait0();
        pair_sync();   // QK done with K in both warps, the partner's logits published, V arrived
        {
            const float4 x = *reinterpret_cast<const float4*>(s.c.dec + (first_key + (lane >> 3)) * 256 +
                                                              (slice ^ 1) * 128 + (lane & 7) * 8);
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (start + first_key + gid + (j / 2) * 8 >= end) score[j] = -INFINITY;
        // each D warp decodes V into the partner's half
        __syncwarp();
        expand(slice ^ 1);
        pair_sync();   // V decoded (and the K area's logits read before the next K lands)
        const uint16_t* vs = s.c.dec;
        if (start + N < end) {
            rows = make_row(a_cell);
            stage(true, rows);
            cp_commit();
            a_cell = c2;
            c2 = load_cell(start + 3 * N);
        }
        float m[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[2];
        float ts[2] = {0.0f, 0.0f};
        {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
            unsigned vf[4];
            const int r = first_key + (lane & 7) + (lane >> 4) * 8;
            const int d = (slice * 8 + n) * 16 + ((lane >> 3) & 1) * 8;
            ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
            mma(acc[n], vf, pf[0], pf[1]);
        }
    }
    cp_wait0();
    __syncthreads();
    // the sequence warps' states: unnormalized rows [seq][head][256], the log2 maximum and the sum per head
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (gid == 0 && slice == 0) {
            s.fin.mxs[seq * UHEADS + lid * 2 + h] = l > 0.0f ? smx[h] : -INFINITY;
            s.fin.sums[seq * UHEADS + lid * 2 + h] = l;
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            s.fin.out[(seq * UHEADS + lid * 2 + j % 2) * 256 + (slice * 8 + n) * 16 + gid + (j / 2) * 8] = acc[n][j];
    __syncthreads();
    {
        const int h = warp;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * UHEADS + h]);
        float wt[4], denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * UHEADS + h];
            wt[w] = mw == -INFINITY ? 0.0f : ex2(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * UHEADS + h], denom);
        }
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + lane * 8 + i], a);
            v[i] = a * inv;
        }
        const int hh = head * UHEADS + h;
        const size_t at = ((size_t) qi * n_head + hh) * 256 + lane * 8;
        float4* dst = reinterpret_cast<float4*>(attn + at);
        dst[0] = make_float4(v[0], v[1], v[2], v[3]);
        dst[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
}

// the shared-memory opt-in of a kernel, once a device
bool union_q80_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(union_attn_q80_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(UnionSmemQ80)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
bool split_d_q80_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(split_d_q80_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(SplitSmemQ80)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

}  // namespace

// the scratch of n_q queries: their tiles' unions
uint64_t qsa_rows_q80_scratch_bytes(int64_t n_q) {
    return (uint64_t) ((n_q + UQ - 1) / UQ) * sizeof(UnionTile) + 256;
}

// both attention kernels can launch on the current device (their shared-memory opt-in); nothing is launched
bool qsa_rows_q80_ready() {
    return union_q80_ready() && split_d_q80_ready();
}

// The attention of n_q queries (F32 rows [query][8 * n_kv_heads][256]) over their cells: ids [n_q][cap] the cells of
// each query with the largest last (Basalt's union reads its range from the last), steps [n_q][kStepCount] with the
// count at kStepWidth. K and V q8_0 rows of 256 values at cell * nb1 + head * nb2. attn: F32 [n_q][n_head][256].
void qsa_rows_q80(const float* q, const void* k, long long k_nb1, long long k_nb2, const void* v, long long v_nb1,
                  long long v_nb2, const int32_t* ids, const int32_t* steps, int64_t cap, int64_t n_q,
                  int64_t n_kv_heads, float* attn, void* scratch, void* stream) {
    if (n_q <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    UnionTile* tiles = reinterpret_cast<UnionTile*>(((uintptr_t) scratch + 255) & ~(uintptr_t) 255);
    const int groups = (int) ((n_q + UQ - 1) / UQ);
    union_kernel<<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, ULIMIT, tiles);
    union_attn_q80_kernel<<<dim3((unsigned) groups, (unsigned) n_kv_heads), 256, (int) sizeof(UnionSmemQ80), st>>>(
        q, (const uint8_t*) k, (const uint8_t*) v, k_nb1, k_nb2, v_nb1, v_nb2, tiles, (int) n_q, (int) n_kv_heads, attn);
    split_d_q80_kernel<<<dim3((unsigned) n_q, 1, (unsigned) n_kv_heads), 256, (int) sizeof(SplitSmemQ80), st>>>(
        q, (const uint8_t*) k, (const uint8_t*) v, k_nb1, k_nb2, v_nb1, v_nb2, ids, steps, (int) cap, tiles, (int) n_q,
        (int) n_kv_heads, attn);
}

}  // namespace ggml_basalt_glue
