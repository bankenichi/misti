// fork (round M of the Basalt port, pleprompt): the CPU form of the internal op ggml_internal_ple_post (a prompt's
// PLE block after its projections, the op ggml-cuda runs on Basalt's batch PLE kernels) against a reference in double
// written from qwen4exp's generic nodes (build_ple: the grouped RMS norms, the signed-root gate, the broadcast, the
// normalized rows, the dilated conv over the state and the rows with taps 9, 6, 3 tokens back and this one, SiLU, the
// residual), with eps 1e-6 (Basalt's). Also the rows the graph's conv-state store reads: the state, then the
// normalized rows, token-fastest. Chunks longer and shorter than the history, both of Basalt's hidden sizes.
// Written by an AI agent (Claude Opus 5.5).
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

bool run_case(int64_t N, int64_t T, uint32_t seed) {
    const int64_t H = 4, D = H*N, HIST = 9;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto fill = [&](std::vector<float> & v) { for (float & x : v) x = u(rng); };

    std::vector<float> key(D*T), hid(D*T), val(N*T), st(HIST*D), gk(D), gq(D), gc(D), w32(4*D);
    fill(key); fill(hid); fill(val); fill(st); fill(gk); fill(gq); fill(gc); fill(w32);
    std::vector<ggml_fp16_t> w16(4*D);
    for (int64_t i = 0; i < 4*D; ++i) {
        w16[i]  = ggml_fp32_to_fp16(w32[i]);
        w32[i]  = ggml_fp16_to_fp32(w16[i]); // the reference reads the F16 weights
    }

    ggml_init_params ip = { (size_t) (D*(4*T + 2*T + 9 + HIST + 8)*sizeof(float)) + 64*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_key = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor * t_hid = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, H, T);
    ggml_tensor * t_val = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
    ggml_tensor * t_st  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HIST*D, 1);
    ggml_tensor * t_gk  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, H);
    ggml_tensor * t_gq  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, H);
    ggml_tensor * t_gc  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, H);
    ggml_tensor * t_w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, D);
    memcpy(t_key->data, key.data(), ggml_nbytes(t_key));
    memcpy(t_hid->data, hid.data(), ggml_nbytes(t_hid));
    memcpy(t_val->data, val.data(), ggml_nbytes(t_val));
    memcpy(t_st->data,  st.data(),  ggml_nbytes(t_st));
    memcpy(t_gk->data,  gk.data(),  ggml_nbytes(t_gk));
    memcpy(t_gq->data,  gq.data(),  ggml_nbytes(t_gq));
    memcpy(t_gc->data,  gc.data(),  ggml_nbytes(t_gc));
    memcpy(t_w->data,   w16.data(), ggml_nbytes(t_w));
    ggml_tensor * args[] = { t_key, t_hid, t_val, t_st, t_gk, t_gq, t_gc, t_w };
    ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, D, 2*T + HIST, 1, 1, args, 8, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_ple_post"));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    const float * o = (const float *) out->data;

    // the reference: build_ple's nodes in double
    const double eps = 1e-6;
    std::vector<double> normed(D*T), gate(H*T);
    auto rms = [&](const double * x) { double s = 0; for (int64_t c = 0; c < N; ++c) s += x[c]*x[c]; return 1.0/std::sqrt(s/N + eps); };
    std::vector<double> a(N), b(N), g(N);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t c = 0; c < N; ++c) { a[c] = key[t*D + h*N + c]; b[c] = hid[t*D + h*N + c]; }
            const double sa = rms(a.data()), sb = rms(b.data());
            double s = 0;
            for (int64_t c = 0; c < N; ++c) s += (sa*a[c]*gk[h*N + c])*(sb*b[c]*gq[h*N + c]);
            s /= std::sqrt((double) N);
            const double gt = 1.0/(1.0 + std::exp(-((s > 0) - (s < 0))*std::sqrt(std::max(std::fabs(s), 1e-6))));
            gate[t*H + h] = gt;
            for (int64_t c = 0; c < N; ++c) g[c] = val[t*N + c]*gt;
            const double sg = rms(g.data());
            for (int64_t c = 0; c < N; ++c) normed[t*D + h*N + c] = sg*g[c]*gc[h*N + c];
        }
    }
    double err_h = 0, ref_h = 0, err_p = 0, ref_p = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < D; ++c) {
            double sum = 0;
            for (int64_t k = 0; k < 4; ++k) {
                const int64_t p = t - 9 + 3*k;
                sum += (p >= 0 ? normed[p*D + c] : (double) st[c*HIST + 9 + p])*w32[c*4 + k];
            }
            const double r = hid[t*D + c] + (val[t*N + c % N]*gate[t*H + c/N] + sum/(1.0 + std::exp(-sum)));
            err_h += (o[t*D + c] - r)*(o[t*D + c] - r);
            ref_h += r*r;
        }
    }
    const int64_t W = T + HIST;
    for (int64_t c = 0; c < D; ++c) {
        for (int64_t r = 0; r < W; ++r) {
            const double e = r < HIST ? st[c*HIST + r] : normed[(r - HIST)*D + c];
            const double v = o[D*T + c*W + r];
            err_p += (v - e)*(v - e);
            ref_p += e*e;
        }
    }
    ggml_free(ctx);
    const double nh = err_h/ref_h, np = err_p/ref_p;
    const bool ok = nh < 1e-10 && np < 1e-10;
    printf("n_embd %lld, %lld tokens: streams nmse %.3g, store rows nmse %.3g: %s\n", (long long) N, (long long) T, nh, np,
           ok ? "OK" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = run_case(2048, 40, 1u) && ok;
    ok = run_case(2048, 5, 2u) && ok;
    ok = run_case(2560, 21, 3u) && ok;
    printf("test-ple-post: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
