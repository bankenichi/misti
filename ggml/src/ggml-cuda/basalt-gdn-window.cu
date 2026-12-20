// Glue (decode row V1 of the Basalt port): GGML_OP_GDN_COMMIT and GGML_OP_GDN_WINDOW on Basalt's GDN window, commit and
// prompt recurrence. Written for the fork; the kernels are Basalt's, unchanged (basalt/src/kernels/cuda/gdn_window.cu,
// gdn_commit.cu, gdn_prompt.cu, target ggml-basalt-kernels; src/basalt/PORTED.md). See basalt-gdn-window.cuh.

#include "basalt-gdn-window.cuh"
#include "basalt-wgemm.cuh"

#if !defined(GGML_CUDA_BASALT)

bool ggml_cuda_basalt_gdn_window_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_basalt_gdn_commit(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("gdn commit: not built"); }
void ggml_cuda_basalt_gdn_window(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("gdn window: not built"); }

#else

#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace bk = basalt::kernels;

// fork (round M, the decode step): the decode window's use counter (dec_gdn_rec calls and their tokens), at powers of
// two and at exit, so a job can assert the window ran (LLAMA_GDN_BASALT=1 builds it; gdnwindow is on by default)
static std::atomic<unsigned long long> g_gdn_dec_uses{0};
static std::atomic<unsigned long long> g_gdn_dec_tokens{0};

static void basalt_gdn_dec_totals() {
    const unsigned long long n = g_gdn_dec_uses.load();
    if (n > 0) {
        fprintf(stderr, "ggml_cuda_basalt: gdnwindow: %llu uses in all (%llu tokens) on dec_gdn_rec\n", n,
            g_gdn_dec_tokens.load());
        fflush(stderr);
    }
}

static void basalt_gdn_dec_count(int64_t n_tok) {
    static std::once_flag once;
    std::call_once(once, [] { std::atexit(basalt_gdn_dec_totals); });
    const unsigned long long n = g_gdn_dec_uses.fetch_add(1) + 1;
    const unsigned long long t = g_gdn_dec_tokens.fetch_add((unsigned long long) n_tok) + (unsigned long long) n_tok;
    if ((n & (n - 1)) == 0) {
        fprintf(stderr, "ggml_cuda_basalt: gdnwindow: %llu uses (%llu tokens) on dec_gdn_rec\n", n, t);
        fflush(stderr);
    }
}

static constexpr int64_t k_gdn_state = 128;   // Basalt's GDN state size (gdn_window.hpp, gdn_commit.cuh: S)
static constexpr int64_t k_gdn_taps  = 4;     // conv taps
static constexpr int64_t k_gdn_piece = bk::kDecBatchRows;   // the rows dec_gdn_gates takes at once
static constexpr size_t  k_q8_1_block = 36;   // gdn_window.cu's Q81: half2 + 32 codes

namespace {

struct gdn_geom {
    int64_t S, h_k, h_v, C, vd, n_pend, n_s;
};

gdn_geom geom_of(const ggml_tensor * commit) {
    gdn_geom g;
    g.S      = ggml_get_op_params_i32(commit, 0);
    g.h_k    = ggml_get_op_params_i32(commit, 1);
    g.h_v    = ggml_get_op_params_i32(commit, 2);
    g.C      = (2*g.h_k + g.h_v)*g.S;
    g.vd     = g.h_v*g.S;
    g.n_pend = commit->src[1]->ne[0] / (2*g.C + 2*g.h_v);
    g.n_s    = g.S*g.h_v*g.S + (k_gdn_taps - 1)*g.C;
    return g;
}

bool on_device(const ggml_tensor * t) {
    return t == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer);
}

// the pending area of a row: raw qkv [n_pend][C], conv outputs [n_pend][C], gates [n_pend][h_v], betas [n_pend][h_v]
struct pending {
    float * qkv, * h, * gate, * beta;
};

pending pending_of(char * row, const gdn_geom & g) {
    pending p;
    p.qkv  = (float *) row;
    p.h    = p.qkv + g.n_pend*g.C;
    p.gate = p.qkv + 2*g.n_pend*g.C;
    p.beta = p.gate + g.n_pend*g.h_v;
    return p;
}

} // namespace

bool ggml_cuda_basalt_gdn_window_supported(const ggml_tensor * op, int cc) {
    if ((op->op != GGML_OP_GDN_COMMIT && op->op != GGML_OP_GDN_WINDOW) || !ggml_cuda_basalt_on(cc, "gdnwindow")) {
        return false;
    }
    const ggml_tensor * commit = op->op == GGML_OP_GDN_COMMIT ? op : op->src[0];
    const gdn_geom g = geom_of(commit);
    // the commit's blocks and the window's clusters are laid out for state size 128; the commit takes up to 16 rows
    if (g.S != k_gdn_state || g.n_pend < 1 || g.n_pend > bk::kDecMaxT) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (!on_device(commit->src[i])) {
            return false;
        }
    }
    if (op->op == GGML_OP_GDN_COMMIT) {
        return true;
    }
    const int64_t n_embd = op->src[3]->ne[0];
    const int64_t T      = op->src[1]->ne[1];
    if (!bk::dec_gdn_rec_supported((int) n_embd)) {
        return false;
    }
    if (T > bk::kDecMaxT && !bk::gdn_prompt_supported((int) g.S, (int) g.h_k, (int) g.h_v, (int) k_gdn_taps)) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (!on_device(op->src[i])) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_basalt_gdn_commit(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * s     = dst->src[0];
    const ggml_tensor * r     = dst->src[1];
    const ggml_tensor * rep_n = dst->src[2];
    if (rep_n == nullptr) {
        return;
    }
    const gdn_geom g = geom_of(dst);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_basalt_log_once("gdncommit", "gdn_commit_layers commits %s: %lld rows, %lld pending tokens at most",
            dst->name, (long long) s->ne[1], (long long) g.n_pend);

    // one item a block: the state's (value head, 32 columns) items, then the conv history's 128-channel items
    const int blocks = (int) (g.h_v*(g.S/32) + (g.C + 127)/128);
    for (int64_t i = 0; i < s->ne[1]; ++i) {
        const pending p = pending_of((char *) r->data + i*r->nb[1], g);
        bk::GdnCommitLayers a;
        a.state    = (float *) ((char *) s->data + i*s->nb[1]);
        a.qkv      = p.qkv;
        a.h        = p.h;
        a.gate     = p.gate;
        a.beta     = p.beta;
        a.C        = (int) g.C;
        a.h_k      = (int) g.h_k;
        a.h_v      = (int) g.h_v;
        a.n_layers = 1;
        a.n_keep   = (const int32_t *) rep_n->data + i;
        bk::gdn_commit_layers(a, stream, blocks, (int) g.n_pend);
    }
}

void ggml_cuda_basalt_gdn_window(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * commit = dst->src[0];
    const ggml_tensor * qkv    = dst->src[1];
    const ggml_tensor * z      = dst->src[2];
    const ggml_tensor * x      = dst->src[3];
    const ggml_tensor * conv_w = dst->src[4];
    const ggml_tensor * w_a    = dst->src[5];
    const ggml_tensor * w_b    = dst->src[6];
    const ggml_tensor * dt     = dst->src[7];
    const ggml_tensor * ssm_a  = dst->src[8];
    const ggml_tensor * gamma  = dst->src[9];
    const ggml_tensor * s      = commit->src[0];
    const ggml_tensor * r      = commit->src[1];

    const float eps  = ggml_get_op_params_f32(dst, 0);
    const bool  silu = ggml_get_op_params_i32(dst, 1) != 0;
    const bool  keep = ggml_get_op_params_i32(dst, 2) != 0;

    const gdn_geom g = geom_of(commit);
    const int64_t T      = qkv->ne[1];
    const int64_t n_seqs = qkv->ne[2];
    const int64_t n_embd = x->ne[0];
    GGML_ASSERT(!keep || T <= g.n_pend);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_basalt_log_once(T <= bk::kDecMaxT ? "gdnwindow" : "gdnwindowprompt",
            "%s runs %s: %lld tokens a row, %lld rows, %lld value heads, %s gate%s",
            T <= bk::kDecMaxT ? "dec_gdn_rec" : "gdn_recurrence", dst->name, (long long) T, (long long) n_seqs,
            (long long) g.h_v, silu ? "SiLU" : "sigmoid", keep ? ", kept pending" : "");

    bk::DecRecArgs a;
    a.conv_w   = (const float *) conv_w->data;
    a.w_alpha  = (const uint16_t *) w_a->data;
    a.w_beta   = (const uint16_t *) w_b->data;
    a.dt       = (const float *) dt->data;
    a.ssm_a    = (const float *) ssm_a->data;
    a.gamma    = (const float *) gamma->data;
    a.C        = (int) g.C;
    a.n_embd   = (int) n_embd;
    a.h_k      = (int) g.h_k;
    a.h_v      = (int) g.h_v;
    a.eps      = eps;
    a.gate_act = silu ? bk::GdnGate::Silu : bk::GdnGate::Sigmoid;
    // GGML_CUDA_GDN_WINDOW_GGML_FORMS=1 (numerics probe of ledger row V1): the window normalizes q and k as the
    // fork's graph does (rms_norm with eps / S, then 1 / sqrt(S)) and scales its output by ggml's constant, so
    // that only the order of its sums differs from ggml-cuda's GDN
    static const bool ggml_forms = [] {
        const char * e = getenv("GGML_CUDA_GDN_WINDOW_GGML_FORMS");
        return e != nullptr && atoi(e) != 0;
    }();
    if (ggml_forms) {
        const float S_k = (float) g.S;
        a.l2_eps    = eps / S_k;
        a.l2_post   = 1.0f / sqrtf(S_k);
        a.out_scale = 1.0f / sqrtf(S_k);
    }

    if (T <= bk::kDecMaxT) {
        // the window: conv, norms, gates, recurrence and gated norm in one launch from the committed state, which it
        // does not write. Kept: its conv outputs, gates, betas and raw qkv rows go to the row's pending area for the
        // next window's commit. Else they go to scratch, and the state after all T rows (state_out, the commit of all
        // of them) replaces the state.
        ggml_cuda_pool_alloc<char>  yq(ctx.pool(), (size_t) (T*g.vd/32)*k_q8_1_block);
        ggml_cuda_pool_alloc<float> rows(ctx.pool());
        ggml_cuda_pool_alloc<float> state_out(ctx.pool());
        if (!keep) {
            rows.alloc((size_t) (T*(g.C + 2*g.h_v)));
            state_out.alloc((size_t) g.n_s);
        }
        a.yq = yq.get();
        for (int64_t i = 0; i < n_seqs; ++i) {
            float * state = (float *) ((char *) s->data + i*s->nb[1]);
            a.state = state;
            a.qkv   = (const float *) qkv->data + i*T*g.C;
            a.x     = (const float *) x->data + i*T*n_embd;
            a.z     = (const float *) z->data + i*T*g.vd;
            a.y     = (float *) dst->data + i*T*g.vd;
            if (keep) {
                const pending p = pending_of((char *) r->data + i*r->nb[1], g);
                a.h         = p.h;
                a.gate      = p.gate;
                a.beta      = p.beta;
                a.qkv_out   = p.qkv;
                a.state_out = nullptr;
            } else {
                a.h         = rows.get();
                a.gate      = rows.get() + T*g.C;
                a.beta      = a.gate + T*g.h_v;
                a.qkv_out   = nullptr;
                a.state_out = state_out.get();
            }
            bk::dec_gdn_rec(a, (int) T, stream);
            basalt_gdn_dec_count(T);
            if (!keep) {
                CUDA_CHECK(cudaMemcpyAsync(state, state_out.get(), (size_t) g.n_s*sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
        }
        return;
    }

    // a prompt chunk: the gates of up to 256 rows at a time, then the prompt recurrence over them on the state and the
    // conv history in place (the same values as one call: it advances both and runs in 16-token chunks)
    GGML_ASSERT(!keep);
    const int64_t piece = std::min(T, k_gdn_piece);
    ggml_cuda_pool_alloc<float>    gates(ctx.pool(), (size_t) (2*piece*g.h_v));
    ggml_cuda_pool_alloc<char>     work(ctx.pool(), (size_t) bk::gdn_work_bytes(piece, (int) g.h_v));
    ggml_cuda_pool_alloc<uint16_t> y_bf16(ctx.pool(), (size_t) (piece*g.vd));
    for (int64_t i = 0; i < n_seqs; ++i) {
        float * state = (float *) ((char *) s->data + i*s->nb[1]);
        float * hist  = state + g.S*g.h_v*g.S;
        for (int64_t t0 = 0; t0 < T; t0 += piece) {
            const int64_t n  = std::min(piece, T - t0);
            const int64_t ti = i*T + t0;
            a.x = (const float *) x->data + ti*n_embd;
            bk::dec_gdn_gates(a, (int) n, gates.get(), stream);
            bk::gdn_recurrence(state, hist, (const float *) qkv->data + ti*g.C, a.conv_w, gates.get(), gates.get() + n*g.h_v,
                    (const float *) z->data + ti*g.vd, a.gamma, eps, work.get(), y_bf16.get(), nullptr, n, stream,
                    a.gate_act, (float *) dst->data + ti*g.vd, nullptr, nullptr, (int) g.h_v);
        }
    }
}

#endif // GGML_CUDA_BASALT
