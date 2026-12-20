// Round M of the Basalt port (the prompt read's PLE block, docs/development/basalt-port.md): the fork's internal op
// ggml_internal_ple_post (a GGML_OP_CUSTOM node with no function, ggml.h "Internal ops") on Basalt's batch PLE kernels
// (glue/ple_batch.cu, target ggml-basalt-ple: native_ple_postops_batch's gate_norm, rms_gated and conv_residual_batch
// kernels, unchanged). The graph (qwen4exp's build_ple) builds the op for a prompt ubatch of one sequence once the key
// and value projections are done, in place of its generic nodes (the grouped norms, the gate, the broadcast, the
// concat with the conv state, IM2COL, the conv product, SiLU and the adds), and only where this device takes it.
//
// The node: src 0 key [4 n_embd, T], 1 hidden (the residual streams, 4 n_embd x T), 2 value [n_embd, T], 3 the conv
// state of the sequence (9 x 4 n_embd, Basalt's history layout), 4-6 the key, query and conv norm weights (4 n_embd
// each), 7 the conv weights F16 [4, 4 n_embd]; all contiguous, n_embd 2048 or 2560. dst F32 [4 n_embd, 2T + 9]: the new
// streams (T columns), then the state and the chunk's normalized rows token-fastest ([channel][9 + T]) for the graph's
// conv-state store. Scratch from the pool: the normalized rows (16 n_embd bytes a token) and the gates (16 bytes a token);
// nothing is kept between calls and nothing grows with the context.
// Opt-in: GGML_CUDA_BASALT_ON=pleprompt (the switch table in basalt-wgemm.cu: its ON line and its uses counter).
// Written by an AI agent (Claude Opus 5.5).

#include "basalt-wgemm.cuh"

#if defined(GGML_CUDA_BASALT)

namespace ggml_basalt_glue {
bool ple_batch(int n_embd, const float * key, const float * hidden_in, float * hidden, const float * value,
               const float * history, const float * gamma_key, const float * gamma_query, const float * gamma_conv,
               const uint16_t * conv_w, float * query_norm, float * gate, float * padded, int T, void * stream);
}

static bool basalt_ple_f32(const ggml_tensor * t, int64_t n) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
}

bool ggml_cuda_basalt_ple_supported(const ggml_tensor * op) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!ggml_cuda_basalt_sw_on(cc, GGML_CUDA_BASALT_SW_PLEPROMPT)) {
        return false;
    }
    const ggml_tensor * key   = op->src[0];
    const ggml_tensor * value = op->src[2];
    if (key == nullptr || value == nullptr) {
        return false;
    }
    const int64_t N = value->ne[0];
    const int64_t D = 4*N;
    const int64_t T = key->ne[1];
    if ((N != 2048 && N != 2560) || T < 1 || T > INT32_MAX/D) {
        return false;
    }
    return basalt_ple_f32(key, D*T) && key->ne[0] == D && basalt_ple_f32(op->src[1], D*T) &&
        basalt_ple_f32(value, N*T) && basalt_ple_f32(op->src[3], 9*D) && basalt_ple_f32(op->src[4], D) &&
        basalt_ple_f32(op->src[5], D) && basalt_ple_f32(op->src[6], D) &&
        op->src[7] != nullptr && op->src[7]->type == GGML_TYPE_F16 && ggml_is_contiguous(op->src[7]) &&
        ggml_nelements(op->src[7]) == 4*D &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && op->ne[0] == D && op->ne[1] == 2*T + 9;
}

void ggml_cuda_basalt_ple(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * key   = dst->src[0];
    const ggml_tensor * value = dst->src[2];
    const int64_t N = value->ne[0];
    const int64_t D = 4*N;
    const int64_t T = key->ne[1];

    ggml_cuda_pool_alloc<float> query_norm(ctx.pool(), D*T);
    ggml_cuda_pool_alloc<float> gate(ctx.pool(), 4*T);
    float * hidden = (float *) dst->data;
    float * padded = hidden + D*T;
    const bool ok = ggml_basalt_glue::ple_batch((int) N, (const float *) key->data, (const float *) dst->src[1]->data,
        hidden, (const float *) value->data, (const float *) dst->src[3]->data, (const float *) dst->src[4]->data,
        (const float *) dst->src[5]->data, (const float *) dst->src[6]->data, (const uint16_t *) dst->src[7]->data,
        query_norm.get(), gate.get(), padded, (int) T, ctx.stream());
    GGML_ASSERT(ok && "pleprompt: a hidden size without a copy of Basalt's kernels");
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_basalt_sw_use(GGML_CUDA_BASALT_SW_PLEPROMPT, T);
}

#else

bool ggml_cuda_basalt_ple_supported(const ggml_tensor *) {
    return false;
}

void ggml_cuda_basalt_ple(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("pleprompt: Basalt's kernels are not built");
}

#endif
