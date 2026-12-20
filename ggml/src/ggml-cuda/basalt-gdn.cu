// Glue (round K2, step 4 of the Basalt port): the gated delta-net layer of a prompt chunk on Basalt's prompt kernels.
// Written for the fork; the kernels are Basalt's (basalt/src/kernels/cuda/gdn_prompt.cu, which Basalt adapted from
// ninfer; see src/basalt/PORTED.md). The pattern, its conditions and why the call needs allocation dependencies are in
// basalt-gdn.cuh. Written by an AI agent (Claude Opus 5.5).

#include "basalt-gdn.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || !defined(GGML_CUDA_BASALT)
// Basalt's targets are not built here (basalt/CMakeLists.txt): the chain stays on ggml-cuda's ops
void ggml_cuda_basalt_gdn_add_alloc_deps(ggml_backend_cuda_context &, ggml_cgraph *, ggml_backend_graph_optimize_params *) {}
void ggml_cuda_basalt_gdn_reset(ggml_backend_cuda_context &) {}
bool ggml_cuda_basalt_gdn_begin(ggml_backend_cuda_context &, const ggml_cgraph *, int) { return false; }
bool ggml_cuda_basalt_gdn_take(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
#else

#include "basalt-wgemm.cuh"
#include "graph.cuh"
#include "basalt/kernels/gdn_prompt.hpp"
#include "gated_delta_net.cuh" // fork (round M, gdnreplay): ggml_cuda_gated_delta_net_replay_state
#include "cpy.cuh"              // fork (round M, gdnreplaycut): the generic kernels on the stored tokens
#include "norm.cuh"
#include "scale.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

#include <cmath>
#include <cstring>
#include <initializer_list>

namespace bk = basalt::kernels;

namespace {

// the geometry gdn_prompt.cu takes (gdn_prompt_supported): state size, key heads, conv taps; 32 or 48 value heads
constexpr int64_t kS    = 128;
constexpr int64_t kHK   = 16;
constexpr int64_t kTaps = 4;
// Basalt's decode window holds 32 rows (basalt/include/basalt/dense/model.hpp, kWindow); its prompt chunks are longer
constexpr int64_t kMinTokens = 33;
// the chain's nodes follow its CONCAT within this many graph nodes (about 45 on the Qwen4 and Qwen3.5 graphs)
constexpr int kWindow = 256;

struct chain {
    // the nodes, in graph order (conv_store, state_store and zact may be absent)
    const ggml_tensor * cat = nullptr, * conv_store = nullptr, * conv = nullptr, * silu = nullptr;
    const ggml_tensor * qn = nullptr, * qs = nullptr, * kn = nullptr, * ks = nullptr, * gdn = nullptr;
    const ggml_tensor * state_store = nullptr, * onorm = nullptr, * ogamma = nullptr, * zact = nullptr, * out = nullptr;
    // what the call reads: qkv is the transposed view CONCAT reads ([T][C] rows), z the gate's input
    const ggml_tensor * qkv = nullptr, * hist = nullptr, * conv_w = nullptr, * gate = nullptr, * beta = nullptr;
    const ggml_tensor * state = nullptr, * z = nullptr, * gamma = nullptr;
    // positions in the graph matched: where the graph reads what the call reads at `out`, and the CPYs it writes at `out`
    int i_cat = -1, i_conv_store = -1, i_gdn = -1, i_state_store = -1, i_zread = -1, i_out = -1;
    int64_t T = 0, hv = 0, C = 0;
    float eps = 0.0f;
    bk::GdnGate act = bk::GdnGate::Sigmoid;
    // fork (round M, gdnreplay): the replay graph a drafter forces (build_conv_state_replay, build_recurrent_attn_replay):
    // cat is [window | x] along dim 1 (hist the window [C, 3], qkv x [C, T]), cont the conv input made contiguous; the
    // nodes from cat to the q/k norms and every store but the state's stay on ggml-cuda's ops
    bool replay = false;
    const ggml_tensor * cont = nullptr;
    // fork (round M, gdnreplaycut): the generic conv input, conv + SiLU and k norm on the first n_c tokens only (the
    // pending stores read the first min(T, n_pend)); the q norm not at all. Node positions decide the fusions as
    // ggml_cuda_try_fuse makes them (SSM_CONV + SILU, RMS_NORM + SCALE when adjacent)
    int i_conv = -1, i_silu = -1, i_kn = -1, i_ks = -1;
    bool cut = false;
    int64_t n_c = 0;
};

// the chain being run in this evaluation: recorded at its CONCAT, done at its `out`
struct pending {
    bool  active      = false;
    bool  state_ready = false;   // the GATED_DELTA_NET has put the initial state in Basalt's layout
    chain m;
};

pending & pending_of(ggml_backend_cuda_context & ctx) {
    if (!ctx.basalt_gdn) {
        ctx.basalt_gdn = std::make_shared<pending>();
    }
    return *static_cast<pending *>(ctx.basalt_gdn.get());
}

const ggml_tensor * base_of(const ggml_tensor * t) { return t->view_src ? t->view_src : t; }
size_t offs_of(const ggml_tensor * t) { return t->view_src ? t->view_offs : 0; }

float f32_param(const ggml_tensor * t, int i) {
    float v;
    memcpy(&v, (const char *) t->op_params + i*sizeof(float), sizeof(float));
    return v;
}

bool f32c(const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); }

bool is_unary(const ggml_tensor * t, ggml_unary_op op) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op; }

// t is `of`, or a contiguous view of all of it (a reshape)
bool same_as(const ggml_tensor * t, const ggml_tensor * of) {
    return t == of || (base_of(t) == of && offs_of(t) == 0 && ggml_is_contiguous(t) && ggml_nelements(t) == ggml_nelements(of));
}

// The chain from the CONCAT g->nodes[i], from the ops, shapes and layouts alone (graph_optimize runs before the tensors
// have data). False where a node differs from the pattern in basalt-gdn.cuh.
bool match(const ggml_cgraph * g, int i, chain & m, bool replay_ok) {
    const size_t fs = sizeof(float);
    const ggml_tensor * cat = g->nodes[i];
    if (cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 || cat->ne[2] != 1 || cat->ne[3] != 1 ||
            !ggml_is_contiguous(cat)) {
        return false;
    }
    // fork (round M, gdnreplay): the replay graph's [window | x] along dim 1, channels first
    const bool replay = ggml_get_op_params_i32(cat, 0) == 1;
    if (ggml_get_op_params_i32(cat, 0) != 0 && !(replay && replay_ok)) {
        return false;
    }
    const int64_t C = replay ? cat->ne[0] : cat->ne[1];
    const int64_t W = replay ? cat->ne[1] : cat->ne[0];
    if (W < kTaps - 1 + kMinTokens) {
        return false;
    }
    const int64_t T = W - (kTaps - 1);
    const ggml_tensor * hist = cat->src[0];
    const ggml_tensor * xt   = cat->src[1];
    if (replay) {
        // the window [C, 3] (gathered through the window columns) and x [C, T]: a token's C values contiguous
        if (!f32c(hist) || hist->ne[0] != C || hist->ne[1] != kTaps - 1 || ggml_nelements(hist) != (kTaps - 1)*C ||
                !f32c(xt) || xt->ne[0] != C || xt->ne[1] != T || ggml_nelements(xt) != C*T) {
            return false;
        }
    } else {
    if (!f32c(hist) || hist->ne[0] != kTaps - 1 || hist->ne[1] != C || ggml_nelements(hist) != (kTaps - 1)*C) {
        return false;
    }
    // qkv [C, T] seen through its transpose: a token's C values contiguous, the tokens C values apart
    if (xt->type != GGML_TYPE_F32 || xt->ne[0] != T || xt->ne[1] != C || xt->ne[2] != 1 || xt->ne[3] != 1 ||
            xt->nb[1] != fs || xt->nb[0] != (size_t) C*fs) {
        return false;
    }
    }
    // C = 2 * 16 * 128 (q, k) + hv * 128 (v)
    if (C <= 2*kHK*kS || (C - 2*kHK*kS) % kS != 0) {
        return false;
    }
    const int64_t hv = (C - 2*kHK*kS)/kS;
    if (!bk::gdn_prompt_supported((int) kS, (int) kHK, (int) hv, (int) kTaps)) {
        return false;
    }

    m = chain{};
    m.cat = cat;
    m.i_cat = i;
    m.hist = hist;
    m.qkv = xt;
    m.T = T;
    m.hv = hv;
    m.C = C;
    m.replay = replay;

    const int end = std::min(g->n_nodes, i + kWindow);
    for (int j = i + 1; j < end && m.out == nullptr; ++j) {
        const ggml_tensor * n = g->nodes[j];
        switch (n->op) {
            case GGML_OP_CONT: {
                // the replay graph's conv input: [window | x] transposed and made contiguous, [3 + T, C]
                if (!replay || m.cont || n->src[0] == nullptr || base_of(n->src[0]) != cat) {
                    break;
                }
                if (!f32c(n) || n->ne[0] != W || n->ne[1] != C || n->ne[2] != 1 || n->src[0]->nb[0] != (size_t) C*fs ||
                        n->src[0]->nb[1] != fs || offs_of(n->src[0]) != 0) {
                    return false;
                }
                m.cont = n;
                break;
            }
            case GGML_OP_SSM_CONV: {
                if (n->src[0] != (replay ? m.cont : cat) || n->src[0] == nullptr) {
                    break;
                }
                const ggml_tensor * w = n->src[1];
                if (m.conv || !f32c(w) || w->ne[0] != kTaps || w->ne[1] != C || n->type != GGML_TYPE_F32 ||
                        n->ne[0] != C || n->ne[1] != T || n->ne[2] != 1) {
                    return false;
                }
                m.conv = n;
                m.conv_w = w;
                m.i_conv = j;
                break;
            }
            case GGML_OP_CPY: {
                const ggml_tensor * s = n->src[0];
                const ggml_tensor * d = n->src[1];
                if (base_of(s) == cat && replay) {
                    break; // the replay graph's conv-window store stays on ggml-cuda's ops (the drafter's replay rows)
                } else if (base_of(s) == cat) {
                    // the conv state: the last 3 columns of x into the cell
                    if (m.conv_store || s->ne[0] != kTaps - 1 || s->ne[1] != C || s->ne[2] != 1 || s->ne[3] != 1 ||
                            s->nb[1] != cat->nb[1] || offs_of(s) != (size_t) T*fs || !f32c(d) ||
                            ggml_nelements(d) != (kTaps - 1)*C) {
                        return false;
                    }
                    m.conv_store = n;
                    m.i_conv_store = j;
                } else if (m.gdn && base_of(s) == m.gdn) {
                    // the final state into the cell
                    const int64_t ns = kS*kS*hv;
                    if (m.state_store || offs_of(s) != (size_t) (kS*hv*T)*fs || ggml_nelements(s) != ns ||
                            !ggml_is_contiguous(s) || !f32c(d) || ggml_nelements(d) != ns) {
                        return false;
                    }
                    m.state_store = n;
                    m.i_state_store = j;
                }
                break;
            }
            case GGML_OP_UNARY: {
                if (m.conv && n->src[0] == m.conv) {
                    if (m.silu || !is_unary(n, GGML_UNARY_OP_SILU) || !f32c(n)) {
                        return false;
                    }
                    m.silu = n;
                    m.i_silu = j;
                }
                break;
            }
            case GGML_OP_RMS_NORM: {
                const ggml_tensor * s = n->src[0];
                if (m.silu && base_of(s) == m.silu) {
                    // q (offset 0) or k (after q's 16 heads): [128, 16, T] rows of the conv output
                    if (s->ne[0] != kS || s->ne[1] != kHK || s->ne[2] != T || s->ne[3] != 1 || s->nb[1] != kS*fs ||
                            s->nb[2] != (size_t) C*fs || !f32c(n)) {
                        return false;
                    }
                    if (offs_of(s) == 0 && !m.qn) {
                        m.qn = n;
                    } else if (offs_of(s) == (size_t) (kHK*kS)*fs && !m.kn) {
                        m.kn = n;
                        m.i_kn = j;
                    } else {
                        return false;
                    }
                } else if (m.gdn && base_of(s) == m.gdn) {
                    // the closing norm over the GDN's output rows [128, hv, T]
                    if (m.onorm || offs_of(s) != 0 || s->ne[0] != kS || s->ne[1] != hv || s->ne[2] != T || s->ne[3] != 1 ||
                            s->nb[1] != kS*fs || s->nb[2] != (size_t) (kS*hv)*fs || !f32c(n)) {
                        return false;
                    }
                    m.onorm = n;
                }
                break;
            }
            case GGML_OP_SCALE: {
                const bool q = m.qn && n->src[0] == m.qn;
                const bool k = m.kn && n->src[0] == m.kn;
                if (!q && !k) {
                    break;
                }
                // the L2 norm: rms_norm(x, eps/128) / sqrt(128) = x / sqrt(sum(x^2) + eps)
                if (fabsf(f32_param(n, 0)*sqrtf((float) kS) - 1.0f) > 1e-6f || f32_param(n, 1) != 0.0f || !f32c(n) ||
                        (q && m.qs) || (k && m.ks)) {
                    return false;
                }
                (q ? m.qs : m.ks) = n;
                if (k) {
                    m.i_ks = j;
                }
                break;
            }
            case GGML_OP_GATED_DELTA_NET: {
                if (!m.qs || !m.ks || !same_as(n->src[0], m.qs)) {
                    break;
                }
                const ggml_tensor * v  = n->src[2];
                const ggml_tensor * ga = n->src[3];
                const ggml_tensor * be = n->src[4];
                const ggml_tensor * st = n->src[5];
                // activated scalar gates, K = 1, no replay, rows mode or raw gates, one sequence; in the replay graph
                // upstream's replay inputs, not keep (a prompt chunk: the final state is stored)
                const bool rep_ok = replay ?
                    ggml_gated_delta_net_has_replay(n) && ggml_get_op_params_i32(n, 2) == 0 && n->src[9] != nullptr :
                    ggml_get_op_params_i32(n, 1) == 0 && n->src[6] == nullptr;
                if (m.gdn || !same_as(n->src[1], m.ks) || n->type != GGML_TYPE_F32 ||
                        ggml_get_op_params_i32(n, 0) != 1 || !rep_ok ||
                        ggml_gated_delta_net_is_rows(n) || ggml_gated_delta_net_has_raw_gates(n) ||
                        n->ne[0] != kS*hv || n->ne[1] != T + kS) {
                    return false;
                }
                if (base_of(v) != m.silu || offs_of(v) != (size_t) (2*kHK*kS)*fs || v->ne[0] != kS || v->ne[1] != hv ||
                        v->ne[2] != T || v->ne[3] != 1 || v->nb[1] != kS*fs || v->nb[2] != (size_t) C*fs) {
                    return false;
                }
                if (!f32c(ga) || ga->ne[0] != 1 || ggml_nelements(ga) != hv*T || !f32c(be) || be->ne[0] != 1 ||
                        ggml_nelements(be) != hv*T || !f32c(st) || ggml_nelements(st) != kS*kS*hv) {
                    return false;
                }
                m.gdn = n;
                m.i_gdn = j;
                m.gate = ga;
                m.beta = be;
                m.state = st;
                break;
            }
            case GGML_OP_MUL: {
                if (m.onorm && !m.ogamma && (n->src[0] == m.onorm || n->src[1] == m.onorm)) {
                    const ggml_tensor * w = n->src[0] == m.onorm ? n->src[1] : n->src[0];
                    if (!f32c(w) || w->ne[0] != kS || ggml_nelements(w) != kS || !f32c(n)) {
                        return false;
                    }
                    m.ogamma = n;
                    m.gamma = w;
                } else if (m.ogamma && (n->src[0] == m.ogamma || n->src[1] == m.ogamma)) {
                    const ggml_tensor * a = n->src[0] == m.ogamma ? n->src[1] : n->src[0];
                    if (is_unary(a, GGML_UNARY_OP_SIGMOID)) {
                        m.act = bk::GdnGate::Sigmoid;
                    } else if (is_unary(a, GGML_UNARY_OP_SILU)) {
                        m.act = bk::GdnGate::Silu;
                    } else {
                        return false;
                    }
                    m.zact = a;
                    m.z = a->src[0];
                    m.out = n;
                    m.i_out = j;
                }
                break;
            }
            case GGML_OP_GLU: {
                if (!m.ogamma || (n->src[0] != m.ogamma && n->src[1] != m.ogamma)) {
                    break;
                }
                // silu(z) * the normed rows, as ggml_swiglu_split(z, normed) builds it
                if (n->src[1] != m.ogamma || n->src[0] == nullptr || ggml_get_glu_op(n) != GGML_GLU_OP_SWIGLU ||
                        ggml_get_op_params_i32(n, 1) != 0) {
                    return false;
                }
                m.act = bk::GdnGate::Silu;
                m.z = n->src[0];
                m.out = n;
                m.i_out = j;
                break;
            }
            default:
                break;
        }
    }
    if (!m.conv || !m.silu || !m.qn || !m.qs || !m.kn || !m.ks || !m.gdn || !m.onorm || !m.ogamma || !m.out ||
            (replay && (!m.cont || m.conv_store))) {
        return false;
    }
    // Basalt takes one epsilon: the L2 norms' (rms_norm's eps/128, times 128) must be the closing norm's
    const float eq = f32_param(m.qn, 0)*(float) kS;
    const float ek = f32_param(m.kn, 0)*(float) kS;
    const float eo = f32_param(m.onorm, 0);
    if (!(eo > 0.0f) || eq != ek || fabsf(eq - eo) > 1e-5f*eo) {
        return false;
    }
    m.eps = eo;
    const ggml_tensor * z = m.z;
    if (z->type != GGML_TYPE_F32 || !ggml_is_contiguous(z) || z->ne[0] != kS || z->ne[1] != hv || z->ne[2] != T ||
            z->ne[3] != 1 || !f32c(m.out) || ggml_nelements(m.out) != kS*hv*T) {
        return false;
    }
    // where the graph reads z: at the gate's activation (which may come before the CONCAT), or at `out` (the GLU)
    m.i_zread = m.i_out;
    if (m.zact) {
        m.i_zread = -1;
        for (int j = m.i_out - 1; j >= std::max(0, i - kWindow); --j) {
            if (g->nodes[j] == m.zact) {
                m.i_zread = j;
                break;
            }
        }
        if (m.i_zread < 0) {
            return false;
        }
    }
    return true;
}

// The chain's inner tensors are read by its own nodes only, and none is a graph output.
bool exclusive(const ggml_cgraph * g, const chain & m) {
    // the replay graph (gdnreplay): the nodes up to the q/k norms run on ggml-cuda's ops, so their readers are free
    const ggml_tensor * inner[] = { m.replay ? nullptr : m.cat, m.replay ? nullptr : m.conv, m.replay ? nullptr : m.silu,
                                    m.replay ? nullptr : m.qn, m.replay ? nullptr : m.qs, m.replay ? nullptr : m.kn,
                                    m.replay ? nullptr : m.ks, m.gdn, m.onorm, m.ogamma, m.zact };
    const ggml_tensor * mine[]  = { m.replay ? nullptr : m.cat, m.conv_store, m.replay ? nullptr : m.conv,
                                    m.replay ? nullptr : m.silu, m.replay ? nullptr : m.qn, m.replay ? nullptr : m.qs,
                                    m.replay ? nullptr : m.kn, m.replay ? nullptr : m.ks, m.gdn, m.state_store,
                                    m.onorm, m.ogamma, m.zact, m.out };
    const ggml_tensor * lo = nullptr;
    const ggml_tensor * hi = nullptr;
    for (const ggml_tensor * t : inner) {
        if (t == nullptr) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        lo = lo == nullptr || t < lo ? t : lo;
        hi = hi == nullptr || t > hi ? t : hi;
    }
    for (int j = std::min(m.i_cat, m.i_zread) + 1; j < g->n_nodes; ++j) {
        const ggml_tensor * n = g->nodes[j];
        // a view computes nothing: its readers are checked through it (allocation dependencies are views too)
        if (ggml_cuda_is_view_or_noop(n) || std::find(std::begin(mine), std::end(mine), n) != std::end(mine)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == nullptr) {
                continue;
            }
            const ggml_tensor * b = base_of(n->src[s]);
            if (b >= lo && b <= hi && std::find(std::begin(inner), std::end(inner), b) != std::end(inner)) {
                return false;
            }
        }
    }
    return true;
}

struct span {
    const char * b = nullptr;
    const char * e = nullptr;
};
span span_of(const ggml_tensor * t) {
    const char * b = (const char *) t->data;
    return { b, b + ggml_nbytes(t) };
}
bool overlap(const span & x, const span & y) { return x.b < y.e && y.b < x.e; }

// The call reads qkv, hist, gate, beta and z at `out`, where the graph reads them earlier; it keeps the initial state
// and the recurrence's output in the GDN node's buffer from the GDN to `out`; and it writes the two cells at `out`,
// where the graph writes them earlier. So no node run in between may write any of those, or touch the cells.
bool intact(const ggml_cgraph * g, const chain & m) {
    struct held {
        span s;
        int  from;
    };
    const held reads[] = {
        { span_of(m.qkv),  m.i_cat  },
        { span_of(m.hist), m.i_cat  },
        { span_of(m.gate), m.i_gdn  },
        { span_of(m.beta), m.i_gdn  },
        { span_of(m.z),    m.i_zread },
        { span_of(m.gdn),  m.i_gdn  },
    };
    held cells[2];
    int n_cells = 0;
    if (m.conv_store) {
        cells[n_cells++] = { span_of(m.conv_store->src[1]), m.i_conv_store };
    }
    if (m.state_store) {
        cells[n_cells++] = { span_of(m.state_store->src[1]), m.i_state_store };
    }
    // `out` itself: the closing norm writes it while it reads z and the recurrence's output
    const span o = span_of(m.out);
    for (const held & r : reads) {
        if (r.s.b == nullptr || overlap(o, r.s)) {
            return false;
        }
    }
    const ggml_tensor * mine[] = { m.replay ? nullptr : m.cat, m.conv_store, m.replay ? nullptr : m.conv,
                                   m.replay ? nullptr : m.silu, m.replay ? nullptr : m.qn, m.replay ? nullptr : m.qs,
                                   m.replay ? nullptr : m.kn, m.replay ? nullptr : m.ks, m.gdn, m.state_store,
                                   m.onorm, m.ogamma, m.zact, m.out };
    const int from = std::min(m.i_cat, m.i_zread);
    for (int j = from + 1; j < m.i_out; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                std::find(std::begin(mine), std::end(mine), n) != std::end(mine)) {
            continue;
        }
        const span w = span_of(n);
        for (const held & r : reads) {
            if (j > r.from && overlap(w, r.s)) {
                return false;
            }
        }
        for (int c = 0; c < n_cells; ++c) {
            if (j <= cells[c].from) {
                continue;
            }
            if (overlap(w, cells[c].s)) {
                return false;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (n->src[s] != nullptr && n->src[s]->data != nullptr && overlap(span_of(n->src[s]), cells[c].s)) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool aligned(const ggml_tensor * t) { return t->data != nullptr && ((uintptr_t) t->data & 15) == 0; }

// out[c][r] = in[r][c] of a rows x cols FP32 matrix; in is base, or row ids[0] (row_stride floats apart) of base
__global__ void basalt_gdn_transpose(const float * __restrict__ base, const int32_t * __restrict__ ids, int64_t row_stride,
                                     float * __restrict__ out, int rows, int cols) {
    __shared__ float tile[32][33];
    const float * in = ids != nullptr ? base + (int64_t) ids[0]*row_stride : base;
    const int c0 = blockIdx.x*32;
    const int r0 = blockIdx.y*32;
    for (int k = threadIdx.y; k < 32; k += blockDim.y) {
        const int r = r0 + k;
        const int c = c0 + threadIdx.x;
        if (r < rows && c < cols) {
            tile[k][threadIdx.x] = in[(int64_t) r*cols + c];
        }
    }
    __syncthreads();
    for (int k = threadIdx.y; k < 32; k += blockDim.y) {
        const int c = c0 + k;
        const int r = r0 + threadIdx.x;
        if (r < rows && c < cols) {
            out[(int64_t) c*rows + r] = tile[threadIdx.x][k];
        }
    }
}

void transpose(const float * base, const int32_t * ids, int64_t row_stride, float * out, int rows, int cols,
               cudaStream_t stream) {
    const dim3 grid((cols + 31)/32, (rows + 31)/32);
    basalt_gdn_transpose<<<grid, dim3(32, 8), 0, stream>>>(base, ids, row_stride, out, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

// fork (round M, gdnreplaycut): outside the chain's own nodes and the GDN, the conv input, the conv, SiLU and the q/k
// norms are read only by CPYs of the conv's (v) or the k norm's rows within the first n_c tokens (the pending stores)
bool prefix_readers_only(const ggml_cgraph * g, const chain & m, int64_t n_c) {
    const ggml_tensor * mid[] = { m.cont, m.conv, m.silu, m.qn, m.qs, m.kn, m.ks };
    for (int j = m.i_cat + 1; j < g->n_nodes; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (n == m.gdn || ggml_cuda_is_view_or_noop(n) || std::find(std::begin(mid), std::end(mid), n) != std::end(mid)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * b = base_of(src);
            if (std::find(std::begin(mid), std::end(mid), b) == std::end(mid)) {
                continue;
            }
            if (n->op != GGML_OP_CPY || s != 0 || (b != m.silu && b != m.ks)) {
                return false;
            }
            size_t end = offs_of(src) + sizeof(float);
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                end += (size_t) (src->ne[d] - 1)*src->nb[d];
            }
            const size_t tok = b == m.silu ? b->nb[1] : b->nb[2];
            if (end > (size_t) n_c*tok) {
                return false;
            }
        }
    }
    return true;
}

// Basalt's state, [key][value head][value] in FP32, in the GDN node's own rows for its state (ggml's [head][value][key]
// would go there): written at the GDN from the state the graph gathered, read and written by the call at `out`
float * basalt_state(const chain & m) {
    return (float *) ((char *) m.gdn->data + (size_t) (kS*m.hv*m.T)*sizeof(float));
}

} // namespace

void ggml_cuda_basalt_gdn_add_alloc_deps(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph,
                                         ggml_backend_graph_optimize_params * params) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_basalt_on(cc, "gdnprompt")) {
        return;
    }
    // fork (round M): the replay graph's chains only with GGML_CUDA_BASALT_ON=gdnreplay (opt-in)
    const bool replay_ok = ggml_cuda_basalt_sw_on(cc, GGML_CUDA_BASALT_SW_GDNREPLAY);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        chain m;
        if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !match(cgraph, i, m, replay_ok) || !exclusive(cgraph, m)) {
            continue;
        }
        ggml_tensor * until = const_cast<ggml_tensor *>(m.out);
        for (const ggml_tensor * t : { base_of(m.qkv), base_of(m.hist), base_of(m.gate), base_of(m.beta), base_of(m.z), m.gdn }) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), until);
        }
        i = m.i_out;
    }
}

void ggml_cuda_basalt_gdn_reset(ggml_backend_cuda_context & ctx) {
    if (ctx.basalt_gdn) {
        pending & p = pending_of(ctx);
        p.active = false;
        p.state_ready = false;
    }
}

bool ggml_cuda_basalt_gdn_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_basalt_on(cc, "gdnprompt")) {
        return false;
    }
    pending & p = pending_of(ctx);
    // one chain at a time; none where nodes may run on other streams; none where the decode conv fusion took the CONCAT
    if (p.active || !ctx.stream_context().concurrent_events.empty() || ctx.gdn_conv().gathers.count(cgraph->nodes[i])) {
        return false;
    }
    chain m;
    if (!match(cgraph, i, m, ggml_cuda_basalt_sw_on(cc, GGML_CUDA_BASALT_SW_GDNREPLAY)) || !exclusive(cgraph, m)) {
        return false;
    }
    // 16-byte pieces of qkv, conv_w and the packets (Basalt's cp.async and float4 loads)
    for (const ggml_tensor * t : { m.qkv, m.hist, m.conv_w, m.gate, m.beta, m.state, m.z, m.gamma, m.gdn, m.out }) {
        if (!aligned(t)) {
            return false;
        }
    }
    if ((m.conv_store && m.conv_store->src[1]->data == nullptr) || (m.state_store && m.state_store->src[1]->data == nullptr) ||
            !intact(cgraph, m)) {
        return false;
    }
    if (m.replay && ggml_cuda_basalt_sw_on(cc, GGML_CUDA_BASALT_SW_GDNREPLAYCUT)) {
        // the pending stores read the first min(T, n_pend) tokens; at least 33, so that SSM_CONV takes the same
        // long-token kernel as on all T
        const int64_t n_st = std::min<int64_t>(m.T, ggml_get_op_params_i32(m.gdn, 1));
        const int64_t n_c  = std::min<int64_t>(m.T, std::max<int64_t>(n_st, 33));
        if (n_c < m.T && m.i_conv >= 0 && m.i_silu >= 0 && m.i_kn >= 0 && m.i_ks >= 0 &&
                prefix_readers_only(cgraph, m, n_c)) {
            m.cut = true;
            m.n_c = n_c;
        }
    }
    p.active = true;
    p.state_ready = false;
    p.m = m;
    if (m.replay) {
        ggml_cuda_basalt_log_once("gdnreplay", "gdn_recurrence runs the replay graph's GDN chain from %s to %s: %lld tokens, "
            "%lld value heads, %s gate; the kept tokens replayed by ggml-cuda's replay kernel, the conv and every store on "
            "ggml-cuda's ops", m.cat->name, m.out->name, (long long) m.T, (long long) m.hv,
            m.act == bk::GdnGate::Sigmoid ? "sigmoid" : "SiLU");
        // the CONCAT and the nodes up to the q/k norms run on ggml-cuda's ops
        return false;
    }
    ggml_cuda_basalt_log_once("gdnprompt", "gdn_recurrence runs the GDN chain from %s to %s: %lld tokens, %lld value heads, %s gate",
        m.cat->name, m.out->name, (long long) m.T, (long long) m.hv, m.act == bk::GdnGate::Sigmoid ? "sigmoid" : "SiLU");
    return true;
}

bool ggml_cuda_basalt_gdn_take(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (!ctx.basalt_gdn) {
        return false;
    }
    pending & p = pending_of(ctx);
    if (!p.active) {
        return false;
    }
    const chain & m = p.m;
    cudaStream_t stream = ctx.stream();
    if (node == m.gdn) {
        // the initial state in Basalt's layout, read where the graph reads it (or through the gather a fusion registered
        // for the GDN: ggml_cuda_try_gdn_gather_skip)
        const ggml_cuda_gated_delta_net_gather * gth = ctx.gdn_gathers().find(m.gdn);
        transpose(gth ? gth->base : (const float *) m.state->data, gth ? gth->ids : nullptr, gth ? gth->row_stride : 0,
            basalt_state(m), (int) (kS*m.hv), (int) kS, stream);
        if (m.replay) {
            // fork (round M, gdnreplay): the kept tokens first, by ggml-cuda's replay kernel (the op's own replay-only
            // launch), from the initial state in the op's layout; the result in Basalt's layout as before
            const size_t ns = (size_t) (kS*kS*m.hv);
            ggml_cuda_pool_alloc<float> s_in(ctx.pool(), ns);
            ggml_cuda_pool_alloc<float> s_rep(ctx.pool(), ns);
            transpose(basalt_state(m), nullptr, 0, s_in.get(), (int) kS, (int) (kS*m.hv), stream);
            GGML_ASSERT(ggml_cuda_gated_delta_net_replay_state(ctx, m.gdn, s_in.get(), s_rep.get()) &&
                "gdnreplay: the GDN op has no replay the matcher took");
            transpose(s_rep.get(), nullptr, 0, basalt_state(m), (int) (kS*m.hv), (int) kS, stream);
        }
        p.state_ready = true;
        return true;
    }
    if (node == m.out) {
        GGML_ASSERT(p.state_ready && "basalt gdn: the chain's GATED_DELTA_NET was not reached before its last node");
        const int64_t T  = m.T;
        const int64_t C  = m.C;
        const int     hv = (int) m.hv;
        float * state = basalt_state(m);
        ggml_cuda_pool_alloc<char>  work(ctx.pool(), bk::gdn_work_bytes(T, hv));
        ggml_cuda_pool_alloc<float> hist(ctx.pool(), (size_t) ((kTaps - 1)*C));
        if (m.replay) {
            // the window [C, 3] (channels first) into Basalt's history [C][3]; Basalt's update of it is not stored (the
            // graph's conv-window store wrote the cell)
            transpose((const float *) m.hist->data, nullptr, 0, hist.get(), (int) (kTaps - 1), (int) C, stream);
        } else {
        CUDA_CHECK(cudaMemcpyAsync(hist.get(), m.hist->data, (size_t) ((kTaps - 1)*C)*sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        // the recurrence's output before the norm (BF16 [T][hv][128]) in the GDN node's rows for its own output
        bk::gdn_recurrence(state, hist.get(), (const float *) m.qkv->data, (const float *) m.conv_w->data,
            (const float *) m.gate->data, (const float *) m.beta->data, (const float *) m.z->data,
            (const float *) m.gamma->data, m.eps, work.get(), m.gdn->data, nullptr, T, stream, m.act,
            (float *) m.out->data, nullptr, nullptr, hv);
        if (m.state_store) {
            // back to ggml's [head][value][key]
            transpose(state, nullptr, 0, (float *) m.state_store->src[1]->data, (int) kS, (int) (kS*m.hv), stream);
        }
        if (m.conv_store) {
            // Basalt's history [C][3] is ggml's conv state [3, C]
            CUDA_CHECK(cudaMemcpyAsync(m.conv_store->src[1]->data, hist.get(), (size_t) ((kTaps - 1)*C)*sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (m.replay) {
            ggml_cuda_basalt_sw_use(GGML_CUDA_BASALT_SW_GDNREPLAY, T);
        }
        p.active = false;
        p.state_ready = false;
        return true;
    }
    if (m.replay && m.cut) {
        // fork (round M, gdnreplaycut): ggml-cuda's own kernels and fusions on the first n_c tokens (the tensors cut
        // along tokens; the rows they write are the full run's first rows bit for bit), the q norm not at all
        const int64_t n_c = m.n_c;
        ggml_tensor xin = *m.cont; // the conv input, [3 + n_c, C] contiguous at the start of its own buffer
        xin.ne[0] = (kTaps - 1) + n_c;
        xin.nb[1] = (size_t) xin.ne[0]*sizeof(float);
        xin.nb[2] = xin.nb[1]*(size_t) xin.ne[1];
        xin.nb[3] = xin.nb[2];
        if (node == m.cont) {
            ggml_tensor src = *m.cont->src[0];
            src.ne[0] = xin.ne[0];
            ggml_cuda_cpy(ctx, &src, &xin);
            return true;
        }
        const bool fuse_conv = m.i_silu == m.i_conv + 1;
        ggml_tensor conv = *m.conv;
        conv.ne[1] = n_c;
        conv.src[0] = &xin;
        ggml_tensor silu = *m.silu;
        silu.ne[1] = n_c;
        silu.src[0] = &conv;
        if (node == m.conv) {
            if (fuse_conv) {
                ggml_cuda_op_ssm_conv(ctx, &conv, nullptr, &silu);
            } else {
                ggml_cuda_op_ssm_conv(ctx, &conv);
            }
            ggml_cuda_basalt_sw_use(GGML_CUDA_BASALT_SW_GDNREPLAYCUT, m.T - n_c);
            return true;
        }
        if (node == m.silu) {
            if (!fuse_conv) {
                ggml_cuda_op_silu(ctx, &silu);
            }
            return true;
        }
        if (node == m.qn || node == m.qs) {
            return true; // read by the GDN only
        }
        const bool fuse_k = m.i_ks == m.i_kn + 1;
        ggml_tensor kin = *m.kn->src[0];
        kin.ne[2] = n_c;
        ggml_tensor kn = *m.kn;
        kn.ne[2] = n_c;
        kn.src[0] = &kin;
        ggml_tensor ks = *m.ks;
        ks.ne[2] = n_c;
        ks.src[0] = &kn;
        if (node == m.kn) {
            if (fuse_k) {
                ggml_cuda_op_rms_norm_scale_fused(ctx, &kn, &ks);
            } else {
                ggml_cuda_op_rms_norm(ctx, &kn);
            }
            return true;
        }
        if (node == m.ks) {
            if (!fuse_k) {
                ggml_cuda_op_scale(ctx, &ks);
            }
            return true;
        }
    }
    if (m.replay) {
        // the replay graph: only the state store, the closing norm and the gate are this chain's
        for (const ggml_tensor * t : { m.state_store, m.onorm, m.ogamma, m.zact }) {
            if (t != nullptr && node == t) {
                return true;
            }
        }
        return false;
    }
    for (const ggml_tensor * t : { m.cat, m.conv_store, m.conv, m.silu, m.qn, m.qs, m.kn, m.ks, m.state_store, m.onorm,
                                   m.ogamma, m.zact }) {
        if (t != nullptr && node == t) {
            return true;
        }
    }
    return false;
}

#endif // GGML_CUDA_BASALT
