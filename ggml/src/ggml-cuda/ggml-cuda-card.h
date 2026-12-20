// fork (Basalt port round M): the card the backend works on.
//
// A reserve (GGML_CUDA_CARD_RESERVE_MIB, llama's --vram-reserve-mib) is not part of the card: the backend reports the
// device's total and free memory without it, and every device allocation is checked against what is left, with the
// card's own free memory read from the driver (every process counted). To everything above the backend a 16 GiB
// device with 1 GiB reserved is a 15 GiB card, and one with 10 GiB reserved a 6 GiB card: the reserved memory cannot be
// sized against, mapped or allocated. What other processes take comes out of the card the backend sees, never out of
// the reserve's share.
//
// Included after the CUDA runtime's headers (cudaError_t, cudaMalloc). Written for the fork by an AI agent
// (Claude Fable 5.2).
#pragma once

#include <cstddef>

// `bytes` of the current device, about to be allocated: true when they fit the card. Outside a graph the room hook
// (ggml_backend_cuda_set_alloc_room) runs first, so that an elastic cache gives the memory. False is the card's "out of
// memory": the caller does not allocate.
bool ggml_cuda_card_take(size_t bytes, const char * what);

// the same check without the room hook, for the code that moves the elastic memory itself
bool ggml_cuda_card_fits(size_t bytes, const char * what);

// cudaMalloc on the card
template <typename P>
static inline cudaError_t ggml_cuda_card_malloc(P ptr, size_t size, const char * what) {
    if (!ggml_cuda_card_take(size, what)) {
        return cudaErrorMemoryAllocation;
    }
    return cudaMalloc(ptr, size);
}
