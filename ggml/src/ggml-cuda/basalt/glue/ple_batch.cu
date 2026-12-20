// Round M of the Basalt port (the prompt read's PLE block, switch pleprompt): Basalt's batch PLE kernels
// (src/models/qwen4exp/kernels/native_ple_postops_body.inc: gate_norm_kernel, rms_gated_kernel,
// conv_residual_batch_kernel, copied unchanged into ple_batch_body.inc) launched as Basalt's native_ple_postops_batch
// launches them (prefill/ple.cpp's batched PLE: the key and value projections are GEMMs before it), for the fork's
// internal op ggml_internal_ple_post (ggml-cuda/basalt-ple.cu).
//
// Glue only (this file): the launch, and one kernel Basalt does not have: the fork keeps a sequence's conv history in
// its recurrent state and stores it with the graph's conv-state store (build_conv_state_store), which reads the
// history and the chunk's normalized rows token-fastest ([channel][9 + T], the graph's concat of the state and the
// transposed rows). padded_kernel writes those rows from Basalt's history layout (history[c * 9 + r], the same as the
// fork's state row) and the normalized rows; Basalt's history_batch_kernel, which writes Basalt's own history, is not
// used. Basalt's hidden size copies (2048 and 2560) are kept; the eps is Basalt's (NG_RMS_EPS, kernels/ngram.hpp).
// Written by an AI agent (Claude Opus 5.5); the kernels are Basalt's (MIT), their arithmetic adapted by Basalt from
// llama.cpp (MIT).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ggml_basalt_glue {

static constexpr float NG_RMS_EPS = 1e-6f; // Basalt's (include/basalt/models/qwen4exp/kernels/ngram.hpp)

#define PLE_N 2048
namespace ple_2048 {
namespace {
#include "ple_batch_body.inc"

// glue: the history and the normalized rows token-fastest for the graph's conv-state store, [channel][9 + T]
__global__ void padded_kernel(const float * history, const float * normalized, float * padded, int T) {
    const size_t W = size_t(T) + HISTORY;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(D) * W) return;
    const size_t c = i / W, r = i % W;
    padded[i] = r < HISTORY ? history[c * HISTORY + r] : normalized[(r - HISTORY) * D + c];
}
} // namespace

void run(const float * key, const float * hidden_in, float * hidden, const float * value, const float * history,
         const float * gamma_key, const float * gamma_query, const float * gamma_conv, const uint16_t * conv_w,
         float * query_norm, float * gate, float * padded, int T, cudaStream_t st) {
    const unsigned rows   = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    cudaMemcpyAsync(hidden, hidden_in, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, st);
    // native_ple_postops_batch's launches (its history_batch_kernel replaced by padded_kernel, see above)
    gate_norm_kernel<<<rows, 1024, 0, st>>>(key, hidden_in, gamma_key, gamma_query, gate, 1.0f / std::sqrt(float(N)));
    rms_gated_kernel<<<rows, 1024, 0, st>>>(value, gate, gamma_conv, query_norm);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, conv_w, hidden, value, gate, T);
    const size_t np = size_t(D) * (size_t(T) + HISTORY);
    padded_kernel<<<unsigned((np + 255) / 256), 256, 0, st>>>(history, query_norm, padded, T);
}
} // namespace ple_2048
#undef PLE_N

#define PLE_N 2560
namespace ple_2560 {
namespace {
#include "ple_batch_body.inc"

__global__ void padded_kernel(const float * history, const float * normalized, float * padded, int T) {
    const size_t W = size_t(T) + HISTORY;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(D) * W) return;
    const size_t c = i / W, r = i % W;
    padded[i] = r < HISTORY ? history[c * HISTORY + r] : normalized[(r - HISTORY) * D + c];
}
} // namespace

void run(const float * key, const float * hidden_in, float * hidden, const float * value, const float * history,
         const float * gamma_key, const float * gamma_query, const float * gamma_conv, const uint16_t * conv_w,
         float * query_norm, float * gate, float * padded, int T, cudaStream_t st) {
    const unsigned rows   = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    cudaMemcpyAsync(hidden, hidden_in, size_t(T) * D * sizeof(float), cudaMemcpyDeviceToDevice, st);
    gate_norm_kernel<<<rows, 1024, 0, st>>>(key, hidden_in, gamma_key, gamma_query, gate, 1.0f / std::sqrt(float(N)));
    rms_gated_kernel<<<rows, 1024, 0, st>>>(value, gate, gamma_conv, query_norm);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, conv_w, hidden, value, gate, T);
    const size_t np = size_t(D) * (size_t(T) + HISTORY);
    padded_kernel<<<unsigned((np + 255) / 256), 256, 0, st>>>(history, query_norm, padded, T);
}
} // namespace ple_2560
#undef PLE_N

// The PLE block after its projections for T tokens of one sequence, hidden size n_embd (2048 or 2560), 4 streams:
// key [T][4 n_embd] (the key projection), hidden_in [T][4 n_embd] (the residual streams), value [T][n_embd],
// history [4 n_embd][9] (the conv state), the three norm weights [4][n_embd], the conv weights F16 [4 n_embd][4].
// Writes hidden [T][4 n_embd] and padded [4 n_embd][9 + T]; query_norm [T][4 n_embd] and gate [T][4] are scratch.
// False: a hidden size without a copy, nothing launched.
bool ple_batch(int n_embd, const float * key, const float * hidden_in, float * hidden, const float * value,
               const float * history, const float * gamma_key, const float * gamma_query, const float * gamma_conv,
               const uint16_t * conv_w, float * query_norm, float * gate, float * padded, int T, void * stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (n_embd == 2048) {
        ple_2048::run(key, hidden_in, hidden, value, history, gamma_key, gamma_query, gamma_conv, conv_w, query_norm,
                      gate, padded, T, st);
        return true;
    }
    if (n_embd == 2560) {
        ple_2560::run(key, hidden_in, hidden, value, history, gamma_key, gamma_query, gamma_conv, conv_w, query_norm,
                      gate, padded, T, st);
        return true;
    }
    return false;
}

} // namespace ggml_basalt_glue
