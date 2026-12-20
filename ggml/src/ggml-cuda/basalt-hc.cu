// Glue (round K, design f of the Basalt port): GGML_OP_HC_MIX on Basalt's hyper-connection read of verify windows.
// Written for the fork; the read is Basalt's, unchanged (basalt/src/models/qwen4exp/kernels/hc_fp8_mix.cu, target
// ggml-basalt-hc-fp8-mix; src/basalt/PORTED.md). See basalt-hc.cuh.

#include "basalt-hc.cuh"
#include "basalt-wgemm.cuh"

#if !defined(GGML_CUDA_BASALT)

bool ggml_cuda_basalt_hc_mix_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_basalt_hc_mix(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("hc read: not built"); }
void ggml_cuda_basalt_hc_forget(const void *, size_t) {}

#else

#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace bk = basalt::kernels;
// glue/qwen4exp_shape.cu: Basalt's shape table (shape.hpp) is C++20 and this file is built as C++17
namespace ggml_basalt_glue {
int  qwen4exp_shape_index(int embd, int lr);
void qwen4exp_set_shape(int index);
}

// Round L, row 3: the prompt's form (ggml_hc_mix_bf16, op param 4 == 1) on Basalt's prompt-chunk kernels
// (basalt/src/models/qwen4exp/prefill/kernels.cu, target ggml-basalt-prefill-kernels): hc_read_f8 (the previous half's
// write, the stream norms, the inject dots and the E4M3 image of the normed rows), the FP8 down product
// (fp8_a8_gemm_f32) and gr_up_mix_f8 (SiLU, the rank vector's E4M3 codes, the up product with the gate and the mean
// in its epilogue). The kernels hold n_embd and the rank as constants of the pack shape they are compiled for: the
// shape whose widths are the op's (shape.hpp: 2048 and 256 for Qwen4-35B-A3B's, 2048 and 320 for Qwen4-MoE's), selected
// before each launch; hc_read_f8 is built for the 2048-wide shapes only.
static int hc_prompt_shape(const ggml_tensor * op) {
    if (op->src[0]->ne[0] != 2048 || op->src[0]->ne[1] != 4) {
        return -1;
    }
    return ggml_basalt_glue::qwen4exp_shape_index((int) op->src[0]->ne[0], (int) op->src[4]->ne[1]);
}

static bool hc_prompt_supported(const ggml_tensor * op, int cc) {
    if (!ggml_cuda_basalt_sw_on(cc, GGML_CUDA_BASALT_SW_HCPROMPT) || hc_prompt_shape(op) < 0 || op->src[8] == nullptr) {
        return false;
    }
    for (int i = 3; i <= 8; ++i) {
        const ggml_tensor * w = op->src[i];
        if (w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer)) {
            return false;
        }
    }
    return true;
}

// the geometry hc_fp8_mix.cu is compiled for (hc_fp8_mix_internal.hpp) and the widest window it reads at once
static constexpr int64_t k_hc_width   = 2048;
static constexpr int64_t k_hc_streams = 4;
static constexpr int64_t k_hc_rank    = 256;
static constexpr int64_t k_hc_window  = 512;

bool ggml_cuda_basalt_hc_mix_supported(const ggml_tensor * op, int cc) {
    if (op->op == GGML_OP_HC_MIX && ggml_get_op_params_i32(op, 4) == 1) {
        return hc_prompt_supported(op, cc);
    }
    if (op->op != GGML_OP_HC_MIX || !ggml_cuda_basalt_on(cc, "hcmix")) {
        return false;
    }
    const ggml_tensor * r      = op->src[0];
    const ggml_tensor * w_norm = op->src[3];
    const ggml_tensor * w_down = op->src[4];
    const ggml_tensor * s_down = op->src[5];
    const ggml_tensor * w_up   = op->src[6];
    const ggml_tensor * s_up   = op->src[7];
    const ggml_tensor * w_inj  = op->src[8];
    // the types, layouts and the shapes' agreement are the op's (ggml_hc_mix); here the compiled shape
    if (r->ne[0] != k_hc_width || r->ne[1] != k_hc_streams || w_down->ne[1] != k_hc_rank) {
        return false;
    }
    // the matrices in device memory: the read's registry keys a matrix by its address, and a matrix in host memory
    // would be copied to a new address for every evaluation
    for (const ggml_tensor * w : { w_norm, w_down, s_down, w_up, s_up, w_inj }) {
        if (w != nullptr && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer)) {
            return false;
        }
    }
    return true;
}

// the row scales in BF16 (round to nearest even), the form Basalt's read takes
static __global__ void hc_scales_to_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t u = __float_as_uint(x[i]);
        u += 0x7fffu + ((u >> 16) & 1u);
        y[i] = (uint16_t) (u >> 16);
    }
}

namespace {
struct hc_copy {
    const void * scales_src; // the F32 row scales the copy was made from
    uint16_t   * bf16;       // [rows] BF16, device
    int64_t      rows;
};
std::mutex                                     g_hc_mu;
std::unordered_map<const void *, hc_copy>      g_hc_copies; // by the E4M3 matrix's address
} // namespace

// the matrix w (E4M3 [rows][K]) with its row scales s registered for the read: once per matrix address, again when the
// scales at that address are another tensor's (a model loaded where another was)
// Returns the BF16 copy of the row scales (the prompt's form reads it directly).
static const uint16_t * hc_register(const ggml_tensor * w, const ggml_tensor * s, cudaStream_t stream) {
    const int64_t rows = w->ne[1];
    std::lock_guard<std::mutex> lock(g_hc_mu);
    hc_copy & c = g_hc_copies[w->data];
    if (c.bf16 != nullptr && c.scales_src == s->data && c.rows == rows) {
        return c.bf16;
    }
    if (c.bf16 == nullptr || c.rows != rows) {
        CUDA_CHECK(ggml_cuda_card_malloc((void **) &c.bf16, (size_t) rows*sizeof(uint16_t), "hc rows"));
    }
    c.scales_src = s->data;
    c.rows       = rows;
    hc_scales_to_bf16<<<(unsigned) ((rows + 255)/256), 256, 0, stream>>>((const float *) s->data, c.bf16, (int) rows);
    CUDA_CHECK(cudaGetLastError());
    bk::hc_fp8_mix_register(w->data, (const std::uint8_t *) w->data, c.bf16);
    return c.bf16;
}

void ggml_cuda_basalt_hc_forget(const void * base, size_t size) {
    const auto inside = [&](const void * p) {
        return (const char *) p >= (const char *) base && (const char *) p < (const char *) base + size;
    };
    std::lock_guard<std::mutex> lock(g_hc_mu);
    for (auto it = g_hc_copies.begin(); it != g_hc_copies.end();) {
        if (inside(it->first) || inside(it->second.scales_src)) {
            // Basalt's registry keeps its entry for this address until hc_register registers the next matrix there
            // (every read registers first), so the copy is not read after this
            CUDA_CHECK(cudaFree(it->second.bf16));
            it = g_hc_copies.erase(it);
        } else {
            ++it;
        }
    }
}

// The prompt's form: the result holds R' in BF16 [T][hc][n_embd] (Basalt's prompt residual), then mixed and inject in
// F32. A chain's first read narrows the F32 residual into it (Basalt's to_bf16); the reads after it run in place on it.
static void hc_prompt_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * r      = dst->src[0];
    const ggml_tensor * bo     = dst->src[1];
    const ggml_tensor * inj    = dst->src[2];
    const ggml_tensor * w_norm = dst->src[3];
    const ggml_tensor * w_down = dst->src[4];
    const ggml_tensor * s_down = dst->src[5];
    const ggml_tensor * w_up   = dst->src[6];
    const ggml_tensor * s_up   = dst->src[7];
    const ggml_tensor * w_inj  = dst->src[8];
    cudaStream_t stream = ctx.stream();

    const int64_t N  = r->ne[0];
    const int64_t H  = r->ne[1];
    const int64_t D  = H*N;
    const int64_t T  = r->ne[2];
    const int64_t LR = w_down->ne[1];
    const float eps  = ggml_get_op_params_f32(dst, 0);

    uint16_t * R       = (uint16_t *) dst->data;
    float    * mixed   = (float *) ((char *) dst->data + (size_t) (T*D)*sizeof(uint16_t));
    float    * inj_out = mixed + T*N;

    // the kernels' vector loads and stores take 16-byte rows
    const void * const ptrs[] = { r->data, bo ? bo->data : nullptr, inj ? inj->data : nullptr, w_norm->data,
                                  w_down->data, w_up->data, w_inj->data, R, mixed, inj_out };
    for (const void * p : ptrs) {
        GGML_ASSERT(((uintptr_t) p & 15) == 0 && "hc prompt read: a tensor is not 16-byte aligned");
    }

    if (r->type == GGML_TYPE_F32) {
        basalt::prefill::to_bf16((const float *) r->data, R, T*D, stream);
    } else {
        GGML_ASSERT(r->data == dst->data && "hc prompt read: a bf16 residual is the result's own plane");
    }
    // the write reads the previous inject logits where the read leaves this half's
    if (inj != nullptr && inj->data != (void *) inj_out) {
        CUDA_CHECK(cudaMemcpyAsync(inj_out, inj->data, (size_t) (T*H)*sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }

    const uint16_t * s_down16 = hc_register(w_down, s_down, stream);
    const uint16_t * s_up16   = hc_register(w_up,   s_up,   stream);

    // the pack shape the kernels are compiled for (hc_prompt_supported found it)
    ggml_basalt_glue::qwen4exp_set_shape(hc_prompt_shape(dst));

    ggml_cuda_pool_alloc<float>   rs(ctx.pool(), T*H);
    ggml_cuda_pool_alloc<uint8_t> xq(ctx.pool(), T*D);
    ggml_cuda_pool_alloc<float>   xs(ctx.pool(), T);
    ggml_cuda_pool_alloc<float>   lo(ctx.pool(), T*LR);
    ggml_cuda_pool_alloc<uint8_t> lq(ctx.pool(), T*LR);
    ggml_cuda_pool_alloc<float>   ls(ctx.pool(), T);

    ggml_cuda_basalt_log_once("hcprompt", "hc prompt read runs %s: %lld tokens, %s, %s write", w_down->name, (long long) T,
        r->type == GGML_TYPE_F32 ? "the chain's first read" : "in place", bo ? "with the previous half's" : "no");

    basalt::prefill::hc_read_f8(R, bo ? (const uint16_t *) bo->data : nullptr, inj_out, (const float *) w_norm->data,
        (const uint16_t *) w_inj->data, eps, rs.get(), xq.get(), xs.get(), T, stream);

    bk::Fp8A8Gemm fg;
    fg.x        = xq.get();
    fg.x_scales = xs.get();
    fg.w        = (const uint8_t *) w_down->data;
    fg.w_scales = s_down16;
    fg.rows     = (int) LR;
    fg.k        = (int) D;
    fg.tokens   = (int) T;
    bk::fp8_a8_gemm_f32(fg, lo.get(), stream);

    basalt::prefill::gr_up_mix_f8(lo.get(), lq.get(), ls.get(), (const uint8_t *) w_up->data, s_up16, R, rs.get(),
        (const float *) w_norm->data, mixed, nullptr, nullptr, T, stream);

    ggml_cuda_basalt_sw_use(GGML_CUDA_BASALT_SW_HCPROMPT, T);
}

void ggml_cuda_basalt_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 4) == 1) {
        hc_prompt_run(ctx, dst);
        return;
    }
    const ggml_tensor * r      = dst->src[0];
    const ggml_tensor * bo     = dst->src[1];
    const ggml_tensor * inj    = dst->src[2];
    const ggml_tensor * w_norm = dst->src[3];
    const ggml_tensor * w_down = dst->src[4];
    const ggml_tensor * s_down = dst->src[5];
    const ggml_tensor * w_up   = dst->src[6];
    const ggml_tensor * s_up   = dst->src[7];
    const ggml_tensor * w_inj  = dst->src[8];
    cudaStream_t stream = ctx.stream();

    const int64_t N = k_hc_width;
    const int64_t H = k_hc_streams;
    const int64_t D = H*N;
    const int64_t T = r->ne[2];
    const float eps = ggml_get_op_params_f32(dst, 0);

    // the read's vector loads and stores take 16-byte rows (ggml's buffers are aligned far beyond that; a view of
    // another tensor's plane starts at a multiple of 16 bytes)
    for (const ggml_tensor * t : { r, bo, inj, w_norm, w_down, w_up, w_inj, (const ggml_tensor *) dst }) {
        GGML_ASSERT((t == nullptr || ((uintptr_t) t->data & 15) == 0) && "hc read: a tensor is not 16-byte aligned");
    }

    hc_register(w_down, s_down, stream);
    hc_register(w_up,   s_up,   stream);

    ggml_cuda_basalt_log_once("hcmix", "hc read runs %s: %lld tokens, %s write, %s inject", w_down->name, (long long) T,
        bo ? "with the previous half's" : "no", w_inj ? "with the" : "no");

    float * out     = (float *) dst->data;
    float * out_mix = out + T*D;
    float * out_inj = out_mix + T*N;

    for (int64_t t0 = 0; t0 < T; t0 += k_hc_window) {
        const int64_t m = std::min(k_hc_window, T - t0);
        bk::HcFusedArgs a;
        a.T          = (int) m;
        a.n_embd     = (int) N;
        a.R          = (const float *) r->data + t0*D;
        a.R_out      = out + t0*D;
        a.apply      = bo != nullptr;
        a.bo_prev    = bo  ? (const float *) bo->data  + t0*N : nullptr;
        a.inj_prev   = inj ? (const float *) inj->data + t0*H : nullptr;
        a.w_norm     = (const float *) w_norm->data;
        // the registry's keys: the E4M3 matrices' addresses
        a.w_down     = (const uint16_t *) w_down->data;
        a.w_up       = (const uint16_t *) w_up->data;
        a.w_inject   = w_inj ? (const uint16_t *) w_inj->data : nullptr;
        a.eps        = eps;
        a.inject_out = w_inj ? out_inj + t0*H : nullptr;
        a.mixed      = out_mix + t0*N;
        const bool ok = bk::hc_fp8_mix_read(a, stream);
        GGML_ASSERT(ok && "hc read: the matrices have no registered copy");
    }
    // the op's inject plane is 0 without an inject matrix (the read does not write it then)
    if (w_inj == nullptr) {
        CUDA_CHECK(cudaMemsetAsync(out_inj, 0, (size_t) (T*H)*sizeof(float), stream));
    }
}

#endif // GGML_CUDA_BASALT
