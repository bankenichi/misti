// fork (round M, the prompt read's PLE): lines copied unchanged from Basalt 0.7.2,
// src/models/qwen4exp/kernels/native_ple_postops_body.inc (MIT; its arithmetic adapted by Basalt from llama.cpp, MIT):
// lines 5-10 (the constants and warp_sum) and 60-160 (the batch kernels gate_norm_kernel, rms_gated_kernel and
// conv_residual_batch_kernel with their helpers). Included once per hidden size by ple_batch.cu, inside
// namespace PLE_NS { namespace { ... } }, with PLE_N the hidden size, as Basalt includes its body.
constexpr int N = PLE_N, H = 4, D = N * H, HISTORY = 9;
static_assert(N % 256 == 0 && N <= 3 * 1024 && N <= 8 * 512, "the row kernels hold a row as up to three 1024-thread slots, the gate as eight 512-thread ones");
__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups)
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
// One row's RMS norm factor (the arithmetic of the weighted_rms_norm of native_gr_norm.cu, gamma repeating every H rows):
// at(i) is the row's value at column i
template <class F> __device__ float rms_scale(F&& at, float* sums) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    float partial = 0.0f;
    for (int col = tid; col < N; col += BlockSize) {
        const float value = at(col);
        partial += value * value;
    }
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / N;
    return rsqrtf(mean + NG_RMS_EPS);
}
// the weighted RMS norms of key and hidden and gate_kernel in one pass: a block per (token, group) row; the normalized
// rows stay in shared memory (the gate reads them as gate_kernel's 512 threads would)
__global__ void __launch_bounds__(1024) gate_norm_kernel(const float* __restrict__ key, const float* __restrict__ hidden,
                                                         const float* __restrict__ gamma_key,
                                                         const float* __restrict__ gamma_query, float* __restrict__ gate,
                                                         float scale_in) {
    __shared__ float nk[N], nq[N], sums_k[32], sums_q[32], partials[32];
    const size_t row_offset = size_t(blockIdx.x) * N;
    const float* k = key + row_offset;
    const float* q = hidden + row_offset;
    const float* gk = gamma_key + size_t(blockIdx.x % H) * N;
    const float* gq = gamma_query + size_t(blockIdx.x % H) * N;
    const float sk = rms_scale([&](int c) { return k[c]; }, sums_k);
    const float sq = rms_scale([&](int c) { return q[c]; }, sums_q);
    for (int col = threadIdx.x; col < N; col += 1024) {
        nk[col] = sk * k[col] * gk[col];
        nq[col] = sq * q[col] * gq[col];
    }
    __syncthreads();
    float sum = 0;
    if (threadIdx.x < 512) {   // gate_kernel's 512 threads, eight partial lanes each
        float sums[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = threadIdx.x + j * 512;
            const float p = d < N ? __fmul_rn(nk[d], nq[d]) : 0.0f;
            sums[j] += p;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += sums[j];
    }
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale_in, sum, 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
    }
}
// broadcast_batch_kernel's gated row (value x the group's gate) RMS-normalized, without a gated buffer
__global__ void __launch_bounds__(1024) rms_gated_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                                         const float* __restrict__ gamma, float* __restrict__ output) {
    __shared__ float sums[32];
    const size_t row = blockIdx.x, t = row / H;
    const float* v = value + t * N;
    const float g = gate[row];
    const float* gm = gamma + size_t(blockIdx.x % H) * N;
    const float scale = rms_scale([&](int c) { return __fmul_rn(v[c], g); }, sums);
    for (int col = threadIdx.x; col < N; col += 1024) output[row * N + col] = scale * __fmul_rn(v[col], g) * gm[col];
}
// the dilated conv (taps 9, 6, 3 tokens back and this one) and the residual; a tap before the chunk reads the history
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* value, const float* gate, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    const float gated = __fmul_rn(value[size_t(t) * N + c % N], gate[size_t(t) * H + c / N]);   // broadcast's value
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;             // the token this tap reads (k == 3: this one)
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated, activation));
}
