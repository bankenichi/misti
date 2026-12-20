// Glue (round B of the Basalt port): see basalt-elastic.cuh. The extents and their rules are those of Basalt's
// ElasticArray and KvArena (src/core/elastic_array.cpp, src/models/qwen4exp/decode/kv_arena.cpp of Basalt v0.7.2,
// https://github.com/jesdga95/basalt, commit c696074aa19b348df8efcdf2ce5da31f3a61293e; Copyright (c) 2026 Jesús Gulfo,
// MIT License, see licenses/LICENSE-basalt): one physical allocation per map call, zeroed before any stream reads it,
// unmapped whole once the device is idle. Written for the fork by an AI agent (Claude Opus 5.5).
#include "basalt-elastic.cuh"

#if defined(GGML_CUDA_ELASTIC)

#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include "ggml-cuda-card.h"

#include <algorithm>
#include <vector>

struct ggml_cuda_elastic {
    struct extent {
        size_t off, bytes;
        unsigned long long handle;
    };
    int       device   = -1;
    uint8_t * base     = nullptr;
    size_t    reserved = 0;
    size_t    gran     = 0;
    std::vector<extent> extents; // sorted by offset, disjoint
};

size_t ggml_cuda_elastic_granularity(int device) {
    const basalt::core::OnDevice on(device);
    return basalt::core::vmm::supported() ? (size_t) basalt::core::vmm::granularity() : 0;
}

ggml_cuda_elastic * ggml_cuda_elastic_new(int device, size_t bytes) {
    const basalt::core::OnDevice on(device);
    if (!basalt::core::vmm::supported()) {
        return nullptr;
    }
    const size_t g = (size_t) basalt::core::vmm::granularity();
    if (g == 0) {
        return nullptr;
    }
    const size_t res = (std::max<size_t>(bytes, 1) + g - 1) / g * g;
    uint8_t * va = basalt::core::vmm::reserve(res);
    if (va == nullptr) {
        return nullptr;
    }
    ggml_cuda_elastic * e = new ggml_cuda_elastic;
    e->device   = device;
    e->base     = va;
    e->reserved = res;
    e->gran     = g;
    return e;
}

void ggml_cuda_elastic_free(ggml_cuda_elastic * e) {
    if (e == nullptr) {
        return;
    }
    const basalt::core::OnDevice on(e->device);
    if (!e->extents.empty() && cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
    }
    for (const auto & x : e->extents) {
        basalt::core::vmm::unmap(e->base + x.off, x.bytes, x.handle);
    }
    basalt::core::vmm::release_range(e->base, e->reserved);
    delete e;
}

void * ggml_cuda_elastic_base(const ggml_cuda_elastic * e) {
    return e != nullptr ? e->base : nullptr;
}

size_t ggml_cuda_elastic_reserved(const ggml_cuda_elastic * e) {
    return e != nullptr ? e->reserved : 0;
}

size_t ggml_cuda_elastic_mapped(const ggml_cuda_elastic * e) {
    size_t n = 0;
    if (e != nullptr) {
        for (const auto & x : e->extents) {
            n += x.bytes;
        }
    }
    return n;
}

bool ggml_cuda_elastic_map(ggml_cuda_elastic * e, size_t off, size_t bytes, bool * oom) {
    if (oom != nullptr) {
        *oom = false;
    }
    if (e == nullptr || bytes == 0 || off % e->gran != 0 || bytes % e->gran != 0 || off + bytes > e->reserved) {
        return false;
    }
    // the new extent's place in the sorted list, and no overlap with its neighbours
    auto it = std::lower_bound(e->extents.begin(), e->extents.end(), off,
            [](const ggml_cuda_elastic::extent & x, size_t o) { return x.off < o; });
    if ((it != e->extents.end() && it->off < off + bytes) || (it != e->extents.begin() && std::prev(it)->off + std::prev(it)->bytes > off)) {
        return false;
    }
    const basalt::core::OnDevice on(e->device);
    // fork (round M): on the card (ggml-cuda-card.h); what does not fit it is its out of memory, which the manager
    // answers by shrinking (no room hook here: the caller is the one that moves the memory)
    if (!ggml_cuda_card_fits(bytes, "elastic mapping")) {
        if (oom != nullptr) {
            *oom = true;
        }
        return false;
    }
    bool no_memory = false;
    const unsigned long long h = basalt::core::vmm::map(e->base + off, bytes, &no_memory);
    if (h == 0) {
        (void) cudaGetLastError();
        if (oom != nullptr) {
            *oom = no_memory;
        }
        return false;
    }
    // the new bytes are zero before any stream reads them (ggml-cuda's streams do not wait on the legacy one)
    if (cudaMemset(e->base + off, 0, bytes) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaDeviceSynchronize() == cudaSuccess) {
            basalt::core::vmm::unmap(e->base + off, bytes, h);
        } else {
            e->extents.insert(it, { off, bytes, h }); // a reader may still be on it: kept, as Basalt keeps an uncertain extent
        }
        return false;
    }
    e->extents.insert(it, { off, bytes, h });
    return true;
}

size_t ggml_cuda_elastic_unmap(ggml_cuda_elastic * e, size_t off, size_t bytes) {
    if (e == nullptr || bytes == 0) {
        return 0;
    }
    const size_t end = off + std::min(bytes, e->reserved - std::min(off, e->reserved));
    const basalt::core::OnDevice on(e->device);
    bool synced = false;
    size_t freed = 0;
    for (size_t i = 0; i < e->extents.size(); ) {
        const auto & x = e->extents[i];
        if (x.off < off || x.off + x.bytes > end) {
            ++i;
            continue;
        }
        if (!synced) {
            // a reader may still use what would go
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                return freed;
            }
            synced = true;
        }
        if (!basalt::core::vmm::unmap(e->base + x.off, x.bytes, x.handle)) {
            return freed; // its record stays: the range is not reused
        }
        freed += x.bytes;
        e->extents.erase(e->extents.begin() + i);
    }
    return freed;
}

void ggml_cuda_elastic_clear(ggml_cuda_elastic * e, uint8_t value) {
    if (e == nullptr) {
        return;
    }
    const basalt::core::OnDevice on(e->device);
    for (const auto & x : e->extents) {
        if (cudaMemset(e->base + x.off, value, x.bytes) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

#else

// without the driver's virtual memory management (HIP, MUSA, GGML_CUDA_NO_VMM) there is no elastic memory

size_t ggml_cuda_elastic_granularity(int) { return 0; }
ggml_cuda_elastic * ggml_cuda_elastic_new(int, size_t) { return nullptr; }
void   ggml_cuda_elastic_free(ggml_cuda_elastic *) {}
void * ggml_cuda_elastic_base(const ggml_cuda_elastic *) { return nullptr; }
size_t ggml_cuda_elastic_reserved(const ggml_cuda_elastic *) { return 0; }
size_t ggml_cuda_elastic_mapped(const ggml_cuda_elastic *) { return 0; }
bool   ggml_cuda_elastic_map(ggml_cuda_elastic *, size_t, size_t, bool * oom) { if (oom) { *oom = false; } return false; }
size_t ggml_cuda_elastic_unmap(ggml_cuda_elastic *, size_t, size_t) { return 0; }
void   ggml_cuda_elastic_clear(ggml_cuda_elastic *, uint8_t) {}

#endif
