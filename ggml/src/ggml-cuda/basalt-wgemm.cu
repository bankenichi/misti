// Glue (rounds K1 and K2 of the Basalt port): ggml's MUL_MAT of FP8 E4M3 weights at decode widths on Basalt's
// window_gemm, and at prompt widths on its FP8 prompt GEMM. Written for the fork; the kernels are Basalt's shared layer,
// unchanged (basalt/src/kernels/cuda/window_gemm*.cu, target ggml-basalt-window-gemm; basalt/src/prefill/fp8_gemm.cu,
// target ggml-basalt-prefill-fp8; src/basalt/PORTED.md).

#include "basalt-wgemm.cuh"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

void ggml_cuda_basalt_log_once(const char * name, const char * fmt, ...) {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_BASALT_LOG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!on) {
        return;
    }
    static std::mutex mtx;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lock(mtx);
    if (!said.insert(name).second) {
        return;
    }
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    fprintf(stderr, "ggml_cuda_basalt: %s: %s\n", name, buf);
    fflush(stderr);
}

bool ggml_cuda_basalt_named_off(const char * name) {
    static const std::string off = [] {
        const char * e = std::getenv("GGML_CUDA_BASALT_OFF");
        return std::string(",") + (e ? e : "") + ",";
    }();
    return off.find(",all,") != std::string::npos || off.find(std::string(",") + name + ",") != std::string::npos;
}

bool ggml_cuda_basalt_on(int cc, const char * name) {
#if defined(GGML_CUDA_BASALT) && defined(GGML_CUDA_BASALT_CC_MASK)
    // the compute capabilities Basalt's targets are built for (basalt/CMakeLists.txt): bit 0 12.0, bit 1 12.1
    const bool built = (cc == 1200 && (GGML_CUDA_BASALT_CC_MASK & 1)) || (cc == 1210 && (GGML_CUDA_BASALT_CC_MASK & 2));
    if (!built) {
        return false;
    }
    return !ggml_cuda_basalt_named_off(name);
#else
    GGML_UNUSED(cc);
    GGML_UNUSED(name);
    return false;
#endif
}

// whether GGML_CUDA_BASALT_ON names this mechanism: the variable's one reader
static bool basalt_named_on(const char * name) {
    static const std::string on = [] {
        const char * e = std::getenv("GGML_CUDA_BASALT_ON");
        return std::string(",") + (e ? e : "") + ",";
    }();
    return on.find(std::string(",") + name + ",") != std::string::npos;
}

bool ggml_cuda_basalt_opt_in(int cc, const char * name) {
    return basalt_named_on(name) && ggml_cuda_basalt_on(cc, name);
}

// Round L's switches (basalt-wgemm.cuh): name, what it runs, and the unit of its uses
struct basalt_sw_def {
    const char * name;
    const char * what;
    const char * unit;
};

static const basalt_sw_def k_basalt_sw[GGML_CUDA_BASALT_SW_COUNT] = {
    { "q8prompt", "the I8 projections of 17 columns or more on Basalt's per-32 Q8 prompt GEMM (prefill/q8_gemm.cu), "
                  "dense_sk otherwise", "columns" },
    { "qsaunion", "the QSA attention of 17 queries or more on Basalt's block-union prompt kernel with its split-D "
                  "fallback (qsa_prompt_union.cu), FlashAttention otherwise", "queries" },
    { "hcprompt", "the hyper-connection reads of a prompt (more than 512 tokens) with the residual in BF16 between "
                  "reads, on Basalt's prompt-chunk kernels (hc_read_f8, fp8_a8_gemm_f32, gr_up_mix_f8; "
                  "prefill/kernels.cu); the graph takes it where the context's probe finds it", "tokens" },
    { "qsarows", "the cell-ids QSA attention (ggml_flash_attn_ext_rows) of 17 queries or more on Basalt's block-union "
                 "prompt kernel with its split-D fallback, q8_0 K and V rows read in place (glue/qsa_rows_q80.cu), "
                 "FlashAttention otherwise", "queries" },
    { "qsadec", "the cell-ids QSA attention (ggml_flash_attn_ext_rows) of a decode or verify window (1 to 16 queries) "
                "on Basalt's verify attention (qsa_dec_attn's 8-head tensor-core kernel and its merge), q8_0 K and V "
                "rows read in place (glue/qsa_dec_q80.cu), FlashAttention otherwise", "queries" },
    { "pleprompt", "a prompt's PLE block after its projections (17 tokens or more, one sequence) as one op "
                   "(ggml_internal_ple_post) on Basalt's batch PLE kernels (native_ple_postops_batch's gate_norm, "
                   "rms_gated and conv_residual_batch kernels, glue/ple_batch.cu); the generic nodes otherwise", "tokens" },
    { "gdnreplay", "the GDN layer of a prompt chunk (more than 32 tokens, one sequence) in the replay graph a drafter "
                   "forces (rs_replay): the kept tokens replayed into the state by ggml-cuda's replay kernel, then the "
                   "recurrence, the closing norm and the gate on Basalt's gdn_recurrence (basalt-gdn.cu); the conv, "
                   "the q/k norms and every store (conv window, pending inputs) stay on the generic nodes", "tokens" },
    { "gdnreplaycut", "with gdnreplay: the generic conv input, conv + SiLU and k norm of the replay graph's GDN chain run "
                      "on the tokens the pending stores read only (at least 33, the same kernels and fusions), the q "
                      "norm not at all, where nothing else reads them (Basalt's gdn_recurrence computes its own conv); "
                      "uses count the tokens not computed", "tokens" },
    { "shexpadd", "the gated shared expert added to the routed experts' sum in one launch (MUL [n, T] x [1, T] and the "
                  "ADD that reads it, as Basalt's prompt moe_combine adds the shared expert and its gate inside the "
                  "combine; fusion.cu): the product and the sum rounded as the two nodes round them", "tokens" },
};

static std::atomic<uint64_t> g_basalt_sw_uses[GGML_CUDA_BASALT_SW_COUNT];
static std::atomic<uint64_t> g_basalt_sw_items[GGML_CUDA_BASALT_SW_COUNT];

static void basalt_sw_totals() {
    for (int i = 0; i < GGML_CUDA_BASALT_SW_COUNT; ++i) {
        if (basalt_named_on(k_basalt_sw[i].name)) {
            fprintf(stderr, "ggml_cuda_basalt: %s: %llu uses in all (%llu %s)\n", k_basalt_sw[i].name,
                (unsigned long long) g_basalt_sw_uses[i].load(), (unsigned long long) g_basalt_sw_items[i].load(),
                k_basalt_sw[i].unit);
        }
    }
    fflush(stderr);
}

bool ggml_cuda_basalt_sw_on(int cc, ggml_cuda_basalt_sw sw) {
    return ggml_cuda_basalt_opt_in(cc, k_basalt_sw[sw].name);
}

void ggml_cuda_basalt_sw_use(ggml_cuda_basalt_sw sw, int64_t items) {
    const uint64_t n = g_basalt_sw_uses[sw].fetch_add(1) + 1;
    const uint64_t t = g_basalt_sw_items[sw].fetch_add((uint64_t) items) + (uint64_t) items;
    if ((n & (n - 1)) == 0) {
        fprintf(stderr, "ggml_cuda_basalt: %s: %llu uses (%llu %s)\n", k_basalt_sw[sw].name, (unsigned long long) n,
            (unsigned long long) t, k_basalt_sw[sw].unit);
        fflush(stderr);
    }
}

void ggml_cuda_basalt_sw_announce(int device) {
    static std::mutex mtx;
    static std::set<int> said;
    std::lock_guard<std::mutex> lock(mtx);
    if (!said.insert(device).second) {
        return;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    bool any = false;
    for (int i = 0; i < GGML_CUDA_BASALT_SW_COUNT; ++i) {
        const basalt_sw_def & d = k_basalt_sw[i];
        if (!basalt_named_on(d.name)) {
            continue;
        }
        any = true;
        if (ggml_cuda_basalt_on(cc, d.name)) {
            fprintf(stderr, "ggml_cuda_basalt: %s ON on device %d: %s\n", d.name, device, d.what);
        } else {
            fprintf(stderr, "ggml_cuda_basalt: %s OFF on device %d: %s\n", d.name, device,
                ggml_cuda_basalt_named_off(d.name) ? "GGML_CUDA_BASALT_OFF names it" :
                "Basalt's kernels are not built for this device's compute capability");
        }
    }
    if (any && said.size() == 1) {
        std::atexit(basalt_sw_totals);
    }
    fflush(stderr);
}

#if !defined(GGML_CUDA_BASALT)

bool ggml_cuda_basalt_wgemm_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_basalt_wgemm(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("window_gemm: not built"); }
bool ggml_cuda_basalt_fp8_prompt_supported(const ggml_tensor *, int) { return false; }
bool ggml_cuda_basalt_fp8_prompt(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("fp8 prompt GEMM: not built"); }

#else

#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

namespace wg  = basalt::kernels::wgemm;
namespace f8p = basalt::prefill::fp8;

// a decode window: Basalt's window_gemm takes up to 16 activation rows a group (window_gemm.hpp)
static constexpr int64_t k_basalt_wgemm_max_cols = 16;

bool ggml_cuda_basalt_wgemm_supported(const ggml_tensor * op, int cc) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || a->type != GGML_TYPE_F8_E4M3 || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_cuda_basalt_on(cc, "wgemm")) {
        return false;
    }
    // FP8: K a multiple of 128 (the narrowest K slice), whole tiles of 16 rows, the matrix 2D and row-major
    const int64_t K = a->ne[0], rows = a->ne[1];
    if (K % 128 != 0 || rows % 16 != 0 || a->ne[2] != 1 || a->ne[3] != 1 || !ggml_is_contiguous(a)) {
        return false;
    }
    // FP8 keeps the whole K in each block (no split-K), so the blocks are the 16-row tiles: fewer tiles than SMs leave
    // the card partly idle (a Basalt pack's hc down projection, K 8192 into 256 rows: 16 blocks, 7.2 us against 6.8 us
    // on ggml-cuda's path; the hc up projection, K 256 into 8192 rows: 4.0 us against 16.6 us)
    if (rows/16 < ggml_cuda_info().devices[ggml_cuda_get_device()].nsm) {
        return false;
    }
    // the activations: F32 rows of K values, the columns of a 3D/4D src1 flattened
    const int64_t T = b->ne[1]*b->ne[2]*b->ne[3];
    if (T < 1 || T > k_basalt_wgemm_max_cols || b->nb[0] != sizeof(float) ||
            ((b->ne[2] > 1 || b->ne[3] > 1) && !ggml_is_contiguous(b)) || !ggml_is_contiguous(op)) {
        return false;
    }
    // the weight scale: none, one for the tensor or one per row (F32); no activation scale
    const ggml_tensor * s = ggml_get_src_scale(op, 0);
    if (s != nullptr && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) ||
            (ggml_nelements(s) != 1 && ggml_nelements(s) != rows))) {
        return false;
    }
    return ggml_get_src_scale(op, 1) == nullptr;
}

void ggml_cuda_basalt_wgemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * s = ggml_get_src_scale(dst, 0);
    cudaStream_t stream = ctx.stream();

    const int64_t K    = a->ne[0];
    const int64_t rows = a->ne[1];
    const int     T    = (int) (b->ne[1]*b->ne[2]*b->ne[3]);
    ggml_cuda_basalt_log_once("wgemm", "window_gemm runs FP8 E4M3 %s, K %lld into %lld rows, %d columns", a->name,
        (long long) K, (long long) rows, T);
    // window_gemm reads 16-byte pieces of each weight row (ggml's buffers are aligned far beyond that)
    GGML_ASSERT(((uintptr_t) a->data & 15) == 0 && "window_gemm: FP8 weights not 16-byte aligned");

    // the activations as bf16 rows (window_gemm's pack); rows of src1 are nb[1] apart
    ggml_cuda_pool_alloc<char> act(ctx.pool(), wg::act_bytes(K));
    wg::pack((const float *) b->data, (int64_t) (b->nb[1]/sizeof(float)), K, T, act.get(), stream);

    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K   = K;
    c.n   = 1;
    c.epi = wg::Epilogue::Store;
    wg::Matrix & m = c.m[0];
    m.w    = (const uint8_t *) a->data;
    m.rows = rows;
    m.y    = (float *) dst->data;
    m.ld_y = rows;
    if (s != nullptr) {
        if (ggml_nelements(s) == 1) {
            m.scale = (const float *) s->data;
        } else {
            m.row_scales = (const float *) s->data;
        }
    }
    // FP8 keeps the whole K in each block: no split-K workspace
    wg::gemm(c, act.get(), T, wg::Workspace{}, stream);
}

bool ggml_cuda_basalt_fp8_prompt_supported(const ggml_tensor * op, int cc) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || a->type != GGML_TYPE_F8_E4M3 || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    // on by default: against ggml-cuda's FP8 product (E4M3 activations under one scale for the tensor) the Swift pack's
    // prompt measured a mean KLD of 0.019, the floor of its prompt at the same precision (ggml-cuda alone at ubatch
    // 2,048 or 1,024 against 4,096: 0.019)
    if (!ggml_cuda_basalt_on(cc, "fp8prompt")) {
        return false;
    }
    // whole 128-row tiles, 16-byte weight rows (K a multiple of 64), the matrix 2D and row-major
    const int64_t K = a->ne[0], rows = a->ne[1];
    if (K % 64 != 0 || rows % 128 != 0 || a->ne[2] != 1 || a->ne[3] != 1 || !ggml_is_contiguous(a) ||
            ((uintptr_t) a->data & 15) != 0) {
        return false;
    }
    // a prompt chunk: more columns than window_gemm's; F32 rows of K values, a 3D/4D src1 flattened when contiguous
    const int64_t T = b->ne[1]*b->ne[2]*b->ne[3];
    if (T <= k_basalt_wgemm_max_cols || b->nb[0] != sizeof(float) || ((b->ne[2] > 1 || b->ne[3] > 1) && !ggml_is_contiguous(b)) ||
            !ggml_is_contiguous(op) || ((uintptr_t) op->data & 7) != 0) {
        return false;
    }
    // the activations rounded to 8 bits, as ggml-cuda's FP8 path does: not where the graph asks for more, nor for F32
    // accumulation (ggml-cuda then takes cuBLAS's F32 product)
    const ggml_prec p = ggml_prec_get_src(op, 1);
    if ((p != GGML_PREC_UNDEFINED && p != GGML_PREC_Q8) || ggml_prec_get_acc(op) == GGML_PREC_F32) {
        return false;
    }
    // the weight scale: none, one for the matrix (fp8::gemm's w_scale), or one a row (applied after the product, as
    // ggml-cuda applies a scale its kernel does not fold); no activation scale
    const ggml_tensor * s = ggml_get_src_scale(op, 0);
    if (s != nullptr && (s->type != GGML_TYPE_F32 ||
            (ggml_nelements(s) != 1 && !(ggml_nelements(s) == rows && s->ne[0] == rows && ggml_is_contiguous(s))))) {
        return false;
    }
    return ggml_get_src_scale(op, 1) == nullptr;
}

bool ggml_cuda_basalt_fp8_prompt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * s = ggml_get_src_scale(dst, 0);
    cudaStream_t stream = ctx.stream();

    const int64_t K    = a->ne[0];
    const int64_t rows = a->ne[1];
    const int64_t T    = b->ne[1]*b->ne[2]*b->ne[3];
    const bool folded  = s == nullptr || ggml_nelements(s) == 1;
    ggml_cuda_basalt_log_once("fp8prompt", "fp8 gemm runs FP8 E4M3 %s, K %lld into %lld rows, %lld columns%s", a->name,
        (long long) K, (long long) rows, (long long) T, folded ? "" : ", its row scales applied after");

    // the activations as E4M3 rows with one FP32 scale each (rows of src1 nb[1] apart; contiguous when flattened)
    const int64_t ld = b->ne[2] == 1 && b->ne[3] == 1 ? (int64_t) (b->nb[1]/sizeof(float)) : K;
    ggml_cuda_pool_alloc<char> act(ctx.pool(), f8p::act_bytes(T, K));
    f8p::quantize((const float *) b->data, T, K, ld, act.get(), stream);
    f8p::gemm((const uint8_t *) a->data, rows, K, s != nullptr && folded ? (const float *) s->data : nullptr, act.get(), T,
        dst->data, rows, f8p::Epilogue::Store, stream);
    return folded;
}

#endif // GGML_CUDA_BASALT
