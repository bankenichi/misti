#include "llama-moe-cache.h"
#include "llama-moe-cache-lru.h"
#include "llama-moe-host.h"
#include "llama-moe-profile.h"
#include "llama-moe-tier.h"

#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/src/models/qwen4exp/load/helpers.hpp"

#include "llama-elastic.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

// the residency table and Basalt's loan rules (llama-moe-cache-lru.h), used by name in this file only
using llama_moe::moe_cache_lru;
namespace llama_moe_loan = llama_moe::loan;

namespace {

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

// the bytes of one expert of a host expert tensor; its experts are nb[2] apart, which is more than this when they are
// strided views of expert blobs (the experts of a .basalt pack)
static size_t llama_moe_cache_expert_bytes(const ggml_tensor * t) {
    return ggml_row_size(t->type, t->ne[0])*t->ne[1];
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// Expert blobs, Basalt's native expert layout (Basalt v0.7.2, https://github.com/jesdga95/basalt, commit
// c696074aa19b348df8efcdf2ce5da31f3a61293e, include/basalt/kernels/iq_kernels.hpp: NativeExpertLayout and
// native_expert_stride; MIT, (c) 2026 Jesús Gulfo, licence in licenses/LICENSE-basalt): a slot holds an expert's gate
// rows, up rows and down rows one after another, for a NVFP4 gate followed by the FP32 scale tail {s_gate, s_up,
// s_down, 0}, the slots `stride` bytes apart (the blob rounded up to 16 bytes and whole blocks of each tensor's type).
// Basalt's grouped expert kernel reads such slots in place (ggml-cuda/basalt-experts.cu, which recognises the layout
// from the banks' views); ggml's kernels read the banks as before, as strided views. Written for the fork by an AI agent
// (Claude Opus 5.5). LLAMA_MOE_CACHE_BLOBS=0 keeps one contiguous bank per expert tensor.
struct llama_moe_cache_blob {
    bool   on     = false;
    size_t stride = 0;         // bytes from one slot's blob to the next
    std::vector<size_t> offs;  // the offset of each expert tensor in a blob, in the order of the banks
    size_t tail   = 0;         // the offset of the scale tail, 0: none
    size_t bytes  = 0;         // the blob's bytes, with the tail
};

// the types Basalt's grouped expert kernel takes (is_iq in basalt/src/kernels/cuda/iq_kernels.cu, by ggml type id)
static bool llama_moe_cache_basalt_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4: case GGML_TYPE_Q2_0:
        // the fork's own block types, formats beside Basalt's (ggml-cuda/basalt/glue/fork_fmts.cuh)
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q1_0: case GGML_TYPE_PQ1_0: case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
            return true;
        default:
            return false;
    }
}

// blobs for gate, up and down tensors of types Basalt's kernel takes: separate gate and up tensors, or a merged gate_up
// tensor (fork addition: its gate rows then its up rows per expert, the same bytes as separate gate and up; not NVFP4,
// whose blob tail needs a scale for each half)
static llama_moe_cache_blob llama_moe_cache_blob_layout(const llama_layer & layer, const std::vector<ggml_tensor *> & experts) {
    llama_moe_cache_blob res;
    if (const char * e = getenv("LLAMA_MOE_CACHE_BLOBS"); e != nullptr && strcmp(e, "0") == 0) {
        return res;
    }
    const bool separate = experts.size() == 3 && experts[0] == layer.ffn_gate_exps && experts[1] == layer.ffn_up_exps &&
        experts[2] == layer.ffn_down_exps;
    const bool merged = experts.size() == 2 && experts[0] == layer.ffn_gate_up_exps && experts[1] == layer.ffn_down_exps &&
        experts[0]->type != GGML_TYPE_NVFP4;
    if (!separate && !merged) {
        return res;
    }
    for (const ggml_tensor * t : experts) {
        if (!llama_moe_cache_basalt_type(t->type)) {
            return res;
        }
    }
    size_t off = 0;
    for (const ggml_tensor * t : experts) {
        res.offs.push_back(off);
        off += llama_moe_cache_expert_bytes(t);
    }
    if (experts[0]->type == GGML_TYPE_NVFP4) {
        res.tail = off;
        off += 4*sizeof(float);
    }
    res.bytes = off;
    // the slot stride: whole 16 bytes and whole blocks of each tensor's type. native_expert_stride asks 16 bytes and
    // whole blocks of a Q8_0 or NVFP4 gate; ggml-cuda's expert kernels count nb[2] in blocks of the tensor's type
    // (s02 = nb[2]/ts in mmvq, mmq, mmvf), so every type's block counts here
    size_t unit = 16;
    for (const ggml_tensor * t : experts) {
        unit = std::lcm(unit, ggml_type_size(t->type));
    }
    res.stride = (off + unit - 1)/unit*unit;
    res.on = true;
    return res;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
            if (m.path.empty()) {
                continue; // a region built in memory (the derived tensors of a .basalt pack), not a file
            }
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align = f->read_alignment();
            if (!f->has_direct_io() || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// the admissions of the hosted MoE: a thread uploads the experts that the last hosted graph missed on a second stream of
// the device, so the next graph neither waits on the host for the uploads (from pageable memory they block the caller)
// nor runs behind them on the device. The cache hands the device a filled slot only once its batch is done (until then
// the CPU pool computes that expert), and a batch first waits for the graphs submitted before it, which may still read
// the previous experts of its slots. Basalt fetches the experts it promotes on a side stream in the same way.
struct moe_cache_admitter {
    struct job {
        ggml_tensor * dst;
        size_t        offs;
        const void  * src;
        size_t        size;
    };

    static constexpr int n_events = 8; // events of the graphs before a batch, reused round robin (a late batch then
                                       // waits for a later graph, which is only more conservative)

    ggml_backend_t   compute; // not owned
    ggml_backend_ptr copy;    // a second backend of the same device: its own stream
    std::array<ggml_backend_event_t, n_events> ev_graph{};
    ggml_backend_event_t ev_done = nullptr;

    // Basalt's swap copies in pieces (https://github.com/jesdga95/basalt, v0.7.2, commit
    // c696074aa19b348df8efcdf2ce5da31f3a61293e, MIT, (c) 2026 Jesús Gulfo; licence in licenses/LICENSE-basalt;
    // src/core/expert_tier.cpp ExpertTier::issue and its drain, include/basalt/core/tier_policy.hpp kPieceBytes):
    // "A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most." Basalt issues its pieces in the window's gaps; here
    // the worker keeps at most two pieces of `piece` bytes queued (a piece is issued once the one two back has landed),
    // so the graphs' and the drafts' own copies wait for two pieces at most. 0: a batch's copies queued at once (from
    // pageable memory the driver stages them in chunks of its own). 1 MiB (Basalt's) when the host experts are pinned,
    // 0 otherwise; LLAMA_MOE_ADMIT_PIECE_KIB sets it.
    // Written by an AI agent (Claude Opus 5.5) for the fork's owner.
    size_t piece = 0;
    std::array<ggml_backend_event_t, 2> ev_piece{};
    std::atomic<uint64_t> n_pieces{0}; // statistics

    std::thread worker;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::pair<uint64_t, std::vector<job>>> queue; // batches not yet taken by the worker
    uint64_t n_submitted = 0;            // batches handed to the worker (calling thread)
    std::atomic<uint64_t> n_done{0};     // batches whose uploads are complete, in order
    bool stop = false;

    // statistics, read at exit
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> us_busy{0}; // time the worker spent issuing and waiting for its batches
    uint64_t n_drains = 0;            // calls that waited for the worker (a graph outside the hosted MoE read the slots)

    // nullptr if the device has no events or no second backend; src_pinned: every host expert is pinned
    static std::unique_ptr<moe_cache_admitter> create(ggml_backend_t compute, bool src_pinned) {
        ggml_backend_dev_t dev = ggml_backend_get_device(compute);
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.events) {
            return nullptr;
        }
        auto a = std::make_unique<moe_cache_admitter>();
        a->compute = compute;
        a->copy.reset(ggml_backend_dev_init(dev, nullptr));
        if (!a->copy) {
            return nullptr;
        }
        for (auto & ev : a->ev_graph) {
            ev = ggml_backend_event_new(dev);
        }
        a->ev_done = ggml_backend_event_new(dev);
        for (auto ev : a->ev_graph) {
            if (ev == nullptr) {
                return nullptr; // the destructor frees the others
            }
        }
        if (a->ev_done == nullptr) {
            return nullptr;
        }
        // pieces from pinned experts by default (measured on the card: the whole batches from pinned memory held the
        // drafts' copies back); from pageable memory the driver's staging already splits a copy
        const char * e_piece = getenv("LLAMA_MOE_ADMIT_PIECE_KIB");
        const size_t piece_kib = e_piece != nullptr ? (size_t) std::max(0, atoi(e_piece)) : src_pinned ? (size_t) 1024 : 0;
        if (piece_kib > 0) {
            for (auto & ev : a->ev_piece) {
                ev = ggml_backend_event_new(dev);
            }
            a->piece = a->ev_piece[0] != nullptr && a->ev_piece[1] != nullptr ? piece_kib*1024 : 0;
        }
        a->worker = std::thread([p = a.get()] { p->work(); });
        return a;
    }

    ~moe_cache_admitter() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        if (copy) {
            ggml_backend_synchronize(copy.get());
        }
        for (auto ev : ev_graph) {
            if (ev) {
                ggml_backend_event_free(ev);
            }
        }
        for (auto ev : ev_piece) {
            if (ev) {
                ggml_backend_event_free(ev);
            }
        }
        if (ev_done) {
            ggml_backend_event_free(ev_done);
        }
    }

    // the uploads of one batch, after the graphs submitted to the compute stream so far; returns the batch's number
    uint64_t submit(std::vector<job> && jobs) {
        const uint64_t k = ++n_submitted;
        ggml_backend_event_record(ev_graph[k % n_events], compute);
        {
            std::lock_guard<std::mutex> lock(mutex);
            queue.emplace_back(k, std::move(jobs));
        }
        cv_work.notify_one();
        return k;
    }

    // waits until batch k is complete
    void wait(uint64_t k) {
        if (n_done.load(std::memory_order_acquire) >= k) {
            return;
        }
        n_drains++;
        std::unique_lock<std::mutex> lock(mutex);
        cv_done.wait(lock, [&] { return n_done.load(std::memory_order_acquire) >= k; });
    }

    void work() {
        std::vector<job> jobs;
        for (;;) {
            uint64_t k = 0;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv_work.wait(lock, [&] { return stop || !queue.empty(); });
                if (queue.empty()) {
                    return; // stop, with nothing left: the batches submitted before it are uploaded
                }
                k = queue.front().first;
                jobs = std::move(queue.front().second);
                queue.erase(queue.begin());
            }
            const int64_t t0 = ggml_time_us();
            ggml_backend_event_wait(copy.get(), ev_graph[k % n_events]);
            size_t n = 0;
            uint64_t i_piece = 0; // pieces of this batch issued
            for (const job & j : jobs) {
                if (piece == 0) {
                    ggml_backend_tensor_set_async(copy.get(), j.dst, j.src, j.offs, j.size);
                } else {
                    for (size_t o = 0; o < j.size; o += piece) {
                        if (i_piece >= 2) {
                            ggml_backend_event_synchronize(ev_piece[i_piece % 2]); // the piece two back has landed
                        }
                        ggml_backend_tensor_set_async(copy.get(), j.dst, (const uint8_t *) j.src + o, j.offs + o,
                            std::min(piece, j.size - o));
                        ggml_backend_event_record(ev_piece[i_piece % 2], copy.get());
                        i_piece++;
                    }
                }
                n += j.size;
            }
            n_pieces += i_piece;
            ggml_backend_event_record(ev_done, copy.get());
            ggml_backend_event_synchronize(ev_done);
            bytes   += n;
            us_busy += (uint64_t) (ggml_time_us() - t0);
            {
                std::lock_guard<std::mutex> lock(mutex);
                n_done.store(k, std::memory_order_release);
            }
            cv_done.notify_all();
        }
    }
};

// prefill streaming (--moe-stream): for the ubatches of Basalt's stream-all size or more (2,048 tokens), the experts
// of each cached layer are copied to a ring of cache slots on a second stream, ahead of the layer's matmuls, which read
// them there: the cached experts from their slots (device to device), the others from the host experts.
// The issuer follows Basalt's threaded prefill issue (https://github.com/jesdga95/basalt, v0.7.2, commit
// c696074aa19b348df8efcdf2ce5da31f3a61293e, MIT, (c) 2026 Jesús Gulfo; licence in licenses/LICENSE-basalt;
// src/models/qwen4exp/prefill/stream.cpp): a ring entry is reused once the compute has consumed it (a host counter,
// then a wait on the entry's event), each entry's copies record an event that the compute waits for, the copy stream
// is flushed after each entry, and a counter publishes the entries issued. Changes: an entry is a whole layer (Basalt:
// one expert blob), the ring is n_buf layers of cache slots lent from the LRU (Basalt: a dedicated staging ring), and
// with LLAMA_MOE_STREAM_INPLACE=0 the cached experts are copied into the ring, so that one expert tensor per projection
// serves ggml_mul_mat_id with the selected experts' ids. By default they are read in place, as Basalt does: an entry
// also uploads the layer's slot map (the cached experts' slots, the ring slots of the others), the matmuls take the
// whole banks with the selected experts' slots, and only the uploads go through the ring.
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.
struct moe_cache_streamer {
    int n_buf = 2; // ring entries (layers) in flight (layer-major prompt order: two groups' worth)

    // host experts [src, src + n*src_stride) to slots of a bank, size bytes per expert, dst_stride bytes apart there
    // (0: size, consecutive)
    struct upload {
        ggml_tensor * bank;
        size_t        offs;
        const void  * src;
        size_t        size;
        size_t        n;
        size_t        src_stride;
        size_t        dst_stride = 0;
    };
    // cached experts: n consecutive slots of a bank to n consecutive ring slots
    struct move {
        ggml_tensor * bank;
        int32_t       src;
        int32_t       dst;
        int32_t       n;
    };
    struct job {
        uint64_t ticket = 0;
        int      buf    = 0;
        uint64_t after  = 0;     // the last earlier ticket of buf (0: none), its release frees buf
        bool     fence  = false; // wait for the compute stream at the start of the graph (the ring was just lent)
        std::vector<upload> uploads;
        std::vector<move>   moves;
        std::vector<int32_t> map; // in place: the slot of each expert of the layer, uploaded with the job
    };

    ggml_backend_t   compute; // not owned
    ggml_backend_ptr copy;    // a second backend of the same device: its own stream
    ggml_backend_event_t ev_fence = nullptr;
    std::vector<ggml_backend_event_t> ev_copied;
    std::vector<ggml_backend_event_t> ev_used;
    ggml_context_ptr ctx_views; // the worker's views of the banks

    std::thread worker;
    std::mutex mutex;
    std::condition_variable cv; // jobs queued, tickets issued or released, stop
    std::vector<job> queue;     // jobs not yet taken by the worker, in ticket order
    uint64_t n_tickets = 0;     // tickets handed out (calling thread)
    std::atomic<uint64_t> issued{0};   // the copies of tickets up to this one are queued on the copy stream
    std::atomic<uint64_t> released{0}; // the compute stream has queued the event after the matmuls of tickets up to this one
    bool stop = false;

    // statistics, read at exit
    std::atomic<uint64_t> bytes_up{0};
    std::atomic<uint64_t> bytes_moved{0};
    std::atomic<uint64_t> us_ring{0};  // worker time waiting for a ring entry to be released
    std::atomic<uint64_t> us_issue{0}; // worker time issuing and flushing
    uint64_t us_compute_wait = 0;      // compute thread time waiting for an entry to be issued
    uint64_t n_jobs = 0;
    uint64_t n_graphs = 0;
    uint64_t n_forced = 0;             // graphs that ended before releasing all their entries

    // nullptr if the device has no events or no second backend
    static std::unique_ptr<moe_cache_streamer> create(ggml_backend_t compute, int n_buf) {
        ggml_backend_dev_t dev = ggml_backend_get_device(compute);
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.events) {
            return nullptr;
        }
        auto s = std::make_unique<moe_cache_streamer>();
        s->compute = compute;
        s->n_buf   = n_buf;
        s->ev_copied.assign(n_buf, nullptr);
        s->ev_used.assign(n_buf, nullptr);
        s->copy.reset(ggml_backend_dev_init(dev, nullptr));
        if (!s->copy) {
            return nullptr;
        }
        s->ev_fence = ggml_backend_event_new(dev);
        for (int b = 0; b < n_buf; ++b) {
            s->ev_copied[b] = ggml_backend_event_new(dev);
            s->ev_used[b]   = ggml_backend_event_new(dev);
            if (s->ev_copied[b] == nullptr || s->ev_used[b] == nullptr) {
                return nullptr; // the destructor frees the others
            }
        }
        if (s->ev_fence == nullptr) {
            return nullptr;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        s->ctx_views.reset(ggml_init(params));
        s->worker = std::thread([p = s.get()] { p->work(); });
        return s;
    }

    ~moe_cache_streamer() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        if (copy) {
            ggml_backend_synchronize(copy.get());
        }
        for (auto ev : ev_copied) {
            if (ev) {
                ggml_backend_event_free(ev);
            }
        }
        for (auto ev : ev_used) {
            if (ev) {
                ggml_backend_event_free(ev);
            }
        }
        if (ev_fence) {
            ggml_backend_event_free(ev_fence);
        }
    }

    // the jobs of a graph, in the order of its layers (calling thread)
    void submit(std::vector<job> && jobs) {
        n_jobs += jobs.size();
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (job & j : jobs) {
                queue.push_back(std::move(j));
            }
        }
        cv.notify_all();
    }

    // compute thread, GGML_MOE_HOST_STREAM_WAIT: waits until ticket t is issued; nullptr if the streamer stopped
    ggml_backend_event_t wait_issued(uint64_t t, int buf) {
        if (issued.load(std::memory_order_acquire) < t) {
            const int64_t t0 = ggml_time_us();
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return stop || issued.load(std::memory_order_acquire) >= t; });
            us_compute_wait += (uint64_t) (ggml_time_us() - t0);
            if (issued.load(std::memory_order_acquire) < t) {
                return nullptr;
            }
        }
        return ev_copied[buf];
    }

    // compute thread, GGML_MOE_HOST_STREAM_RECORDED: the event after the matmuls of ticket t is queued
    void release(uint64_t t) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (released.load(std::memory_order_relaxed) < t) {
                released.store(t, std::memory_order_release);
            }
        }
        cv.notify_all();
    }

    // calling thread, before a graph: release the tickets of the last graph that it did not reach (it ended early),
    // after all the work it queued on the compute stream
    void release_all() {
        if (released.load(std::memory_order_acquire) >= n_tickets) {
            return;
        }
        n_forced++;
        for (auto ev : ev_used) {
            ggml_backend_event_record(ev, compute);
        }
        release(n_tickets);
    }

    // calling thread: waits until every ticket is issued and the copy stream is idle, before the ring slots go back
    void drain() {
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return stop || issued.load(std::memory_order_acquire) >= n_tickets; });
        }
        ggml_backend_synchronize(copy.get());
    }

    void work() {
        int prev_buf = -1;
        for (;;) {
            job j;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop || !queue.empty(); });
                if (stop) {
                    return;
                }
                j = std::move(queue.front());
                queue.erase(queue.begin());
            }

            // reuse the ring entry once the compute stream has queued the event after its last reader
            if (j.after > 0 && released.load(std::memory_order_acquire) < j.after) {
                const int64_t t0 = ggml_time_us();
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop || released.load(std::memory_order_acquire) >= j.after; });
                us_ring += (uint64_t) (ggml_time_us() - t0);
                if (stop) {
                    return;
                }
            }

            const int64_t t0 = ggml_time_us();
            ggml_backend_t be = copy.get();
            if (j.after > 0) {
                ggml_backend_event_wait(be, ev_used[j.buf]);
            }
            if (j.fence) {
                ggml_backend_event_wait(be, ev_fence);
            }
            size_t n_up = 0;
            for (const upload & u : j.uploads) {
                const size_t dst_stride = u.dst_stride != 0 ? u.dst_stride : u.size;
                if (u.n == 1 || (u.src_stride == u.size && dst_stride == u.size)) {
                    ggml_backend_tensor_set_async(be, u.bank, u.src, u.offs, u.n*u.size);
                } else {
                    ggml_backend_tensor_set_2d_async(be, u.bank, u.src, u.offs, u.size, u.n, dst_stride, u.src_stride);
                }
                n_up += u.n*u.size;
            }
            size_t n_moved = 0;
            for (const move & m : j.moves) {
                ggml_tensor * bank = m.bank;
                ggml_reset(ctx_views.get());
                ggml_tensor * src = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], m.n, bank->nb[1], bank->nb[2], m.src*bank->nb[2]);
                ggml_tensor * dst = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], m.n, bank->nb[1], bank->nb[2], m.dst*bank->nb[2]);
                ggml_backend_view_init(src);
                ggml_backend_view_init(dst);
                ggml_backend_tensor_copy_async(be, be, src, dst);
                n_moved += ggml_nbytes(src);
            }
            ggml_backend_event_record(ev_copied[j.buf], be);
            {
                std::lock_guard<std::mutex> lock(mutex);
                issued.store(j.ticket, std::memory_order_release);
            }
            cv.notify_all();

            // flush: waiting for the previous entry's copies submits this one's (WDDM batches submissions; Basalt
            // queries the copy stream every 16 blobs); with no entry queued behind it, wait for this entry itself
            bool more = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                more = !queue.empty();
            }
            if (!more) {
                ggml_backend_event_synchronize(ev_copied[j.buf]);
            } else if (prev_buf >= 0) {
                ggml_backend_event_synchronize(ev_copied[prev_buf]);
            }
            prev_buf = j.buf;

            bytes_up    += n_up;
            bytes_moved += n_moved;
            us_issue    += (uint64_t) (ggml_time_us() - t0);
        }
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        // expert blobs (see llama_moe_cache_blob_layout): a slot holds one expert's tensors one after another, in
        // Basalt's native expert layout, and the banks are strided views of blob_bank
        ggml_tensor * blob_bank = nullptr; // I8 [blob.stride, 1, slots]
        llama_moe_cache_blob blob;
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        // hosted MoE admissions: the batch that last filled each slot (0: none), and the last batch of the group
        std::vector<uint64_t> slot_batch;
        uint64_t pending = 0;
        // prefill streaming in place (LLAMA_MOE_STREAM_INPLACE): I32 [1, n_buf*n_expert] on the device, each ring
        // entry's map of the layer's experts to the slots the matmuls read them from
        ggml_tensor * stream_map = nullptr;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<float> tails;           // blobs with a scale tail: {s_gate, s_up, s_down, 0} of each expert
        bool host_blob = false;             // blobs: the host experts are blobs of the same layout (a .basalt pack),
                                            // an expert is one copy of blob.bytes from experts[0]->data + e*nb[2]
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // the lookups of the warm-up statistic, per cached layer
    static constexpr size_t warm_lookups = 256;

    int32_t n_expert_used;
    int32_t n_expert_model;

    llama_moe_profile prof;   // --moe-cache-profile, empty if none (llama-moe-profile.h)
    llama_moe_profile_kind prof_kind = LLAMA_MOE_PROFILE_LEARNED;
    int64_t     n_layer_main  = 0; // the model's layers without the NextN/MTP blocks (a ranking's layer count)
    size_t      n_warm_placed = 0; // experts placed by the warm start
    std::string profile_save; // where the learned profile goes at exit, empty if nowhere
    size_t      n_cached_layers = 0;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    stats stats_warm;  // the first warm_lookups lookups per cached layer of up to 8 tokens: the cold phase of a session
    size_t n_small_lookups = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // hosted MoE (llama-moe-host.h), nullptr if off
    std::unique_ptr<llama_moe_host> host;
    int32_t host_device = -1;
    // the publishes of the last graphs started (a draft's and the target's alternate), in order, by graph: a graph the
    // context reuses unchanged (hosted_reuse) is not scanned again; its nodes are those of its last start
    struct host_scan {
        const ggml_cgraph *  gf = nullptr;
        std::vector<int32_t> list;
        uint64_t             used = 0;
    };
    std::array<host_scan, 4> host_scans;
    uint64_t host_scan_clock = 0;
    bool host_reused = false;      // the next graph started is the context's reused one
    bool host_taken  = false;      // host_served holds the last hosted graph's layers, counted (take_served)
    bool host_last   = false;      // the last graph started had hosted layers
    // LLAMA_MOE_HOSTED_FAST (round K3, D3): the parts of a hosted graph's start that skip work, by bit (all on): 1 the
    // reused graph's scan, 2 the residency of the changed layers only, 4 the tier's ranking made while the host waits on the device
    const int hosted_fast = [] {
        const char * e = getenv("LLAMA_MOE_HOSTED_FAST");
        return e != nullptr ? atoi(e) : 7;
    }();
    std::vector<int32_t> host_res;            // [n_layer][n_expert] residency for the device table
    std::vector<int32_t> res_held;            // [n_layer] cached experts of the layer not yet readable at its last residency
    uint64_t res_done = UINT64_MAX;           // the admitter's batches done at the last residency
    std::vector<llama_moe_host_served> host_served;
    std::unique_ptr<moe_cache_admitter> admit; // nullptr: the admissions upload on the compute stream before the graph
    std::vector<moe_cache_admitter::job> admit_jobs;
    size_t n_res_held = 0;      // residency entries of filled slots held back while their batch uploads (stats)
    size_t n_hosted_graphs = 0; // graphs started with hosted layers (stats)
    size_t n_admit_skipped = 0; // hosted graphs whose misses were not admitted, the admitter's queue being full (stats)
    std::vector<std::pair<void *, size_t>> host_locked; // host expert ranges locked resident for the hosted MoE
    std::vector<std::pair<void *, size_t>> host_pinned; // host expert ranges pinned for the card's copies
    void (*host_unpin)(void *) = nullptr;

    // Basalt's adaptive tier for the hosted MoE (src/models/qwen4exp/serve/tiers.cpp and batch.cpp, a server on one
    // card), on by default since its run on the card (LLAMA_MOE_CACHE_ADAPT=0 keeps the LRU's admission of every miss):
    // each expert's routed entries are counted, and a round swaps the most-routed missed experts for the least-routed
    // resident ones (Basalt's SwapRanker, llama-moe-tier.h) with a gain of 1.5 entries or more, at most tier_base a
    // round (Basalt's swaps for the probed link, four times as many after a saturated round); the counts decay by
    // kTierDecay a round. A round with swaps is followed by two windows without one (Basalt's copy and landing steps);
    // the admitter copies the swaps. A miss takes an empty slot at once (Basalt's server starts with a full cache).
    static constexpr int   kTierSwaps      = 96;    // Basalt's --adapt-swaps default (options.hpp)
    static constexpr int   kTierSwapsFloor = 8;     // its floor on a slow link (qfn_run.cpp)
    static constexpr int   kTierSatRatio   = 2;     // a round ranking kTierSatRatio*base pairs is saturated (qfn_engine.hpp)
    static constexpr int   kTierSatBoost   = 4;     // the round after a saturated one swaps kTierSatBoost*base (engine_local.hpp)
    static constexpr float kTierDecay      = 0.85f; // the usage kept by each round (tiers.cpp, fast_decay)
    std::unique_ptr<llama_moe_tier> tier; // nullptr if off
    int32_t tier_group = -1;
    std::vector<float>   tier_usage; // [n_layer][n_expert] routed entries, decayed each round
    std::vector<float>   tier_usage_saved; // usage_save's copy
    size_t               tier_rows_saved = 0, tier_hit_rows_saved = 0;
    bool                 tier_saved = false;
    std::vector<int32_t> tier_res;   // [n_layer][n_expert] the ranking's residency: slot, -1 if none
    std::vector<int32_t> tier_prof;  // [n_layer][n_expert] the profile's rank (it orders ties), all 0 without a profile
    std::vector<int32_t> tier_free;  // the empty slots
    std::vector<llama_moe_tier_swap> tier_swaps;
    std::vector<std::array<int32_t, 3>> tier_fills; // layer, expert, slot of the window's copies
    int    tier_stage     = 0;     // Basalt's xq_stage: 0 a round may run, 1 and 2 the windows after one with swaps
    bool   tier_saturated = false;
    size_t tier_base      = kTierSwaps;
    double tier_gbps      = 0.0;
    size_t n_tier_rounds = 0, n_tier_sat = 0, n_tier_swaps = 0, n_tier_fills = 0, tier_bytes = 0;
    // Basalt's rank_ahead (tiers.cpp): the next round's ranking, made while the host waits on the device after a hosted
    // graph (hosted_wait); the round takes it if the slot maps it read are unchanged by then
    bool   ahead_ready = false, ahead_sat = false;
    size_t ahead_cap   = 0;
    uint64_t ahead_gen = 0;
    std::vector<llama_moe_tier_swap> ahead_swaps;
    size_t n_tier_ahead = 0;  // rounds that took the ranking made ahead
    size_t n_tier_rows = 0, n_tier_hit_rows = 0; // routed entries of the hosted graphs, and those resident when read

    // prefill streaming (--moe-stream), nullptr if off: each group of the device lends its last n_buf*n_expert slots
    // as a ring of n_buf layers while the graphs of stream_min tokens or more run
    std::unique_ptr<moe_cache_streamer> stream;
    int32_t stream_device = -1;
    int64_t stream_min    = 0;        // the ubatch size from which a graph streams (Basalt's stream-all size)
    ggml_moe_host stream_desc = {};       // the hook of the stream ops
    std::vector<uint64_t> stream_ticket;  // [n_layer] the ticket of each streamed layer of the running graph, 0 if none
    // round M (the card read inside a graph): [n_layer] the lowest cache slot a streamed layer's job reads (its copies
    // from cached slots and, in place, its matmuls), INT32_MAX if none
    std::vector<int32_t>  stream_min_slot;
    std::vector<int32_t>  stream_buf;     // [n_layer] its ring entry
    std::vector<uint64_t> stream_waited;  // [n_layer] the last ticket whose wait the compute stream queued
    std::vector<uint64_t> stream_last; // [stream_n_max] the last ticket of each ring entry
    int stream_n_buf = 2;              // ring entries of the running batch: 2, or 2g in a layer-major batch
    int stream_n_max = 2;              // ring entries the streamer and the slot maps are made for
    int lend_n_buf   = 0;              // the ring entries of the slots lent now (0: none lent)
    std::vector<std::pair<int32_t, int32_t>> stream_list;           // the streamed layers of the graph being started, ring entries
    std::unordered_map<const ggml_tensor *, ggml_tensor *> stream_views; // host experts -> waited ring view, for the layer being built
    std::unordered_map<const ggml_tensor *, llama_moe_cache_scales> stream_scales; // host experts -> their scales for the ring view, on the device
    size_t n_stream_lends = 0;
    // in place (on by default since prefill row 4a; LLAMA_MOE_STREAM_INPLACE=0 copies): the matmuls read the cached
    // experts from their own slots and the uploaded ones from the ring, through each ring entry's slot map, as Basalt's
    // prompt path reads a layer's experts where its tier keeps them; the ring gets no device-to-device copies
    bool stream_inplace = false;
    ggml_context_ptr       stream_map_ctx;
    ggml_backend_buffer_ptr stream_map_buf;

    // layer-major prompt order (Basalt port prefill row 4b, LLAMA_PROMPT_LAYER_MAJOR=g): a batch's pieces run group by
    // group of g layers; the ring has 2g entries, the even groups take the first half and the odd ones the second, so
    // a group's uploads start while the device still runs the group before; the pieces after a group's first read
    // the entries its first one filled, and the residual between groups sits in slots lent below the ring
    int32_t  lm_layers = 0;     // g, 0: off
    bool     lm_on     = false; // a layer-major batch is running
    int32_t  lm_gi     = 0;     // the group of the graph being built and started
    uint32_t lm_k      = 0;     // its piece
    int32_t  lm_ig     = -1;    // the cache group that lends the boundary
    int32_t  lm_extra  = 0;     // its slots lent below the ring for the boundary
    bool     lm_fence  = false; // lm_begin lent the slots: the next jobs wait for the compute stream first
    size_t   n_lm_batches = 0, n_lm_reused = 0;
    ggml_context_ptr lm_ctx;    // the boundary tensor

    // round L piece 3 (LLAMA_PROMPT_LEND, Basalt's prompt loan: serve/loans.cpp, serve/prompt.cpp): a prompt batch's
    // buffers sit in slots lent below the ring, with it, from the streamed group with the most slots, and a layer's
    // experts stay cached besides them (the boundary's rule); after the batch the slots come back and are refilled in
    // Basalt's batches of a loan's return
    bool     pp_on    = false; // a prompt batch holds the loan
    bool     pp_paused = false; // between the batches of one prompt: the slots are back, the refill waits for pp_end
    int32_t  pp_ig    = -1;    // the cache group that lends
    int32_t  pp_extra = 0;     // its slots lent below the ring for the buffers
    size_t   n_pp_lends = 0, n_pp_grown = 0, n_pp_batches = 0, n_pp_refilled = 0;

    // design d, opt-in until its run on the card (LLAMA_MOE_CACHE_LOAN_REFILL=1): before the ring's lend, the experts
    // their layers used lately trade places out of the lent slots, and after the prompt the slots are refilled with the
    // experts the lend took (Basalt's loan rules, moe_cache_lru::trade_before_lend and refill)
    bool loan_refill = false;
    std::vector<llama_moe_loan::RoutedTrade> loan_trades;
    size_t n_loan_traded     = 0;
    size_t n_loan_refilled   = 0;
    size_t loan_refill_bytes = 0;
    size_t n_traded_said     = 0; // n_loan_traded at the last loan-returned line

    // round B of the Basalt port (llama-elastic.h): the one cached group whose banks give way to the elastic KV, in
    // elastic buffers backed by the segments of elastic_arena; the slots below its first backed segment are retired
    int32_t elastic_group = -1;
    size_t  elastic_front = 0;     // the bytes the KV can take (granule-sized segments over them)
    llama_elastic_arena elastic_arena;
    ggml_context_ptr elastic_ctx;                       // the group's banks (their views stay in the device's context)
    std::vector<ggml_backend_buffer_ptr> elastic_bufs;  // one elastic buffer per bank
    std::vector<llama_moe_loan::LentEntry> elastic_evicted; // the experts the KV's segments took, and their slots
    bool   elastic_tier_due    = false; // the link probe and the warm start wait for elastic_settle (the slots' memory)
    bool   elastic_prefill_due = false;
    size_t n_elastic_shrinks = 0, n_elastic_grows = 0, n_elastic_evicted = 0, n_elastic_refilled = 0;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            const char * profile_path, const char * profile_save_path, bool host_op, bool stream_on, size_t elastic_front_bytes,
            int32_t lm_group) :
            n_expert_used(model.hparams.n_expert_used_max()), n_expert_model((int32_t) model.hparams.n_expert),
            n_layer_main(model.hparams.n_layer()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        elastic_front = elastic_front_bytes;
        lm_layers     = std::max<int32_t>(0, lm_group); // the context's decision (llama_context, layer-major)
        init(model, no_alloc, backends, bufts, size);
        if (no_alloc || groups.empty()) {
            return;
        }
        if (host_op) {
            init_host(model);
        }
        if (host) {
            if (elastic_group >= 0) {
                elastic_tier_due = true; // its probe needs backed slots: at elastic_settle
            } else {
                init_tier(); // before the warm start: its probe writes into the empty slots
            }
        }
        if (stream_on) {
            init_stream();
        }
        if (elastic_group >= 0) {
            elastic_init_floor(); // the ring's slots and a layer's experts, backed whatever the room
        }
        for (const group & g : groups) {
            if (g.n_slots > 0) {
                n_cached_layers += g.layers.size();
            }
        }
        if (profile_save_path != nullptr && *profile_save_path != '\0') {
            profile_save = profile_save_path;
        }
        if (profile_path != nullptr && *profile_path != '\0' && load_profile(profile_path)) {
            if (trace != nullptr) {
                LLAMA_LOG_WARN("%s: the MoE cache trace does not record the warm start from the profile\n", __func__);
            }
            std::error_code ec;
            if (prof_kind != LLAMA_MOE_PROFILE_LEARNED && !profile_save.empty() &&
                    std::filesystem::equivalent(profile_path, profile_save, ec) && !ec) {
                LLAMA_LOG_WARN("%s: the MoE cache profile %s is a ranking; saving to the same file replaces it with learned "
                        "frequencies at exit\n", __func__, profile_path);
            }
            if (elastic_group >= 0) {
                elastic_prefill_due = true; // into the slots elastic_settle backs
            } else {
                prefill();
            }
        }
    }

    // blobs: the scale tails of a layer's experts (the weight scale of each tensor: per expert, per tensor or 1), and
    // whether its host experts are already blobs of the same layout with the same tails (a .basalt pack)
    void init_blob_layer(const group & g, layer & l, const std::vector<llama_moe_cache_scales> & scales) {
        const int64_t ne = g.ref[0]->ne[2];
        if (g.blob.tail != 0) {
            l.tails.assign(4*ne, 0.0f);
            for (size_t ip = 0; ip < 3; ++ip) {
                const ggml_tensor        * s = scales[ip][LLAMA_MOE_CACHE_SCALE_WEIGHT];
                const std::vector<float> & v = l.scales[ip][LLAMA_MOE_CACHE_SCALE_WEIGHT];
                float one = 1.0f;
                if (s != nullptr && ggml_nelements(s) == 1) {
                    ggml_backend_tensor_get(s, &one, 0, sizeof(one));
                }
                for (int64_t e = 0; e < ne; ++e) {
                    l.tails[4*e + ip] = (int64_t) v.size() == ne ? v[e] : one;
                }
            }
        }
        const uint8_t * base = (const uint8_t *) l.experts[0]->data;
        bool same = l.experts[0]->nb[2] >= g.blob.bytes;
        for (size_t ip = 0; ip < l.experts.size() && same; ++ip) {
            same = (const uint8_t *) l.experts[ip]->data == base + g.blob.offs[ip] && l.experts[ip]->nb[2] == l.experts[0]->nb[2];
        }
        for (int64_t e = 0; e < ne && same && g.blob.tail != 0; ++e) {
            same = memcmp(base + e*l.experts[0]->nb[2] + g.blob.tail, l.tails.data() + 4*e, 4*sizeof(float)) == 0;
        }
        l.host_blob = same;
    }

    // the host bytes of expert e of layer l in a slot of its group's blobs: emit(src, offset in the blob, size), one
    // piece for a host blob, else one per tensor and the scale tail
    template <typename F>
    static void blob_pieces(const group & g, const layer & l, int64_t e, F && emit) {
        if (l.host_blob) {
            emit((const uint8_t *) l.experts[0]->data + e*l.experts[0]->nb[2], (size_t) 0, g.blob.bytes);
            return;
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w = l.experts[ip];
            emit((const uint8_t *) w->data + e*w->nb[2], g.blob.offs[ip], llama_moe_cache_expert_bytes(w));
        }
        if (g.blob.tail != 0) {
            emit((const uint8_t *) (l.tails.data() + 4*e), g.blob.tail, 4*sizeof(float));
        }
    }

    void init(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
                it->blob = llama_moe_cache_blob_layout(model.layers[il], experts);
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = llama_moe_cache_expert_bytes(experts[ip])*experts[ip]->ne[2] +
                    (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = g.blob.on ? GGML_PAD(g.blob.stride*(n_slots + n_zero + 1), alignment) : 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                if (!g.blob.on) {
                    res += GGML_PAD(llama_moe_cache_expert_bytes(g.ref[ip])*(n_slots + n_zero + 1), alignment);
                }
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + (g.blob.on ? 1 : 0);
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        // round B: the one cached group whose banks give way to the elastic KV, on a device with elastic buffers
        if (elastic_front > 0 && !no_alloc) {
            int32_t ig_e = -1;
            size_t  n_cached = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].n_slots > 0) {
                    n_cached++;
                    ig_e = (int32_t) ig;
                }
            }
            if (n_cached != 1) {
                LLAMA_LOG_WARN("%s: elastic MoE cache: %zu cached groups (expert layouts); the cache gives way to the "
                    "elastic KV with one only, it stays fixed\n", __func__, n_cached);
            } else if (llama_elastic_api::get(devices[groups[ig_e].id].buft) == nullptr) {
                LLAMA_LOG_WARN("%s: elastic MoE cache: the device has no elastic buffers, the cache stays fixed\n", __func__);
            } else {
                elastic_group = ig_e;
            }
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            const int64_t n_rows = g.n_slots + n_zero + 1;
            // round B: the elastic group's storage (the blobs, else the banks) in its own context, for its elastic buffers
            if ((int32_t) ig == elastic_group) {
                elastic_ctx = init_ctx(g.ref.size() + 1);
            }
            ggml_context * ctx_store = (int32_t) ig == elastic_group ? elastic_ctx.get() : ctx;
            if (g.blob.on) {
                // the blobs; each bank below is a view of its tensor in every blob, nb[2] the blob stride
                g.blob_bank = ggml_new_tensor_3d(ctx_store, GGML_TYPE_I8, (int64_t) g.blob.stride, 1, n_rows);
                ggml_format_name(g.blob_bank, "moe_cache.%zu.blobs", ig);
            }
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(g.blob.on ? ctx : ctx_store, t->type, t->ne[0], t->ne[1], n_rows);
                if (g.blob.on) {
                    bank->nb[2]     = g.blob.stride;
                    bank->nb[3]     = g.blob.stride*n_rows;
                    bank->view_src  = g.blob_bank;
                    bank->view_offs = g.blob.offs[ip];
                } else {
                    GGML_ASSERT(bank->nb[2] == llama_moe_cache_expert_bytes(t));
                }
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                if (g.blob.on && !no_alloc) {
                    init_blob_layer(g, l, scales);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // round B: the elastic group's storage first, so that the views of it below find it allocated
        if (elastic_group >= 0) {
            elastic_alloc();
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            bool to_alloc = no_alloc;
            for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr && !to_alloc; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                to_alloc = t->data == nullptr && t->view_src == nullptr;
            }
            if (!to_alloc) {
                // round B: the elastic banks hold all of the device's storage, its context only views of them
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    if (t->view_src != nullptr && t->buffer == nullptr) {
                        GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
                    }
                }
                d.buf_size = 0;
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        // when the mmap'd experts do not fit in the page cache, read the uploaded experts with direct I/O
        // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
        // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
        size_t mapped = 0;
        {
            const auto mappings = model.get_mappings();
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += llama_moe_cache_expert_bytes(t)*t->ne[2];
                            break;
                        }
                    }
                }
            }
        }
        const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
        const size_t mem_avail     = mapped > 0 ? llama_moe_cache_mem_available() : 0;
        bool direct_io = mem_avail > 0 && (double) mapped > 1.2*(double) mem_avail;
        if (env_direct_io != nullptr && *env_direct_io != '\0') {
            direct_io = atoi(env_direct_io) != 0;
        }
        if (mapped > 0 && !no_alloc) {
            LLAMA_LOG_INFO("%s: %.2f GiB of mmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                mapped/1024.0/1024.0/1024.0, mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
        }
        if (direct_io && mapped > 0 && !no_alloc) {
            std::vector<ggml_backend_t> cache_backends;
            for (const device & d : devices) {
                if (d.host_bytes > 0) {
                    cache_backends.push_back(d.backend);
                }
            }
            reader = std::make_unique<moe_cache_reader>(model, cache_backends);
            if (reader->stages.empty()) {
                reader.reset();
            }
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            if (elastic_group >= 0 && groups[elastic_group].id == (int32_t) id) {
                LLAMA_LOG_INFO("%s: elastic MoE cache: %.2f MiB reserved for its slots in %lld segments (granule-sized "
                    "over the first %lld slots, the most the elastic KV can take), %.2f MiB backed so far\n", __func__,
                    elastic_arena.full_bytes()/1048576.0, (long long) elastic_arena.n_seg(),
                    (long long) (elastic_arena.n_seg() > 0 ? elastic_front_slots() : 0), elastic_arena.mapped_bytes()/1048576.0);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the hosted MoE serves the cached layers whose experts the CPU expert pool computes, with the cache on one device
    void init_host(const llama_model & model) {
        int32_t id = -1;
        for (size_t i = 0; i < devices.size(); ++i) {
            if (devices[i].host_bytes == 0) {
                continue;
            }
            if (id >= 0) {
                LLAMA_LOG_WARN("%s: hosted MoE disabled: it supports a MoE cache on one device only\n", __func__);
                return;
            }
            id = (int32_t) i;
        }
        if (id < 0) {
            return;
        }
        std::vector<llama_moe_host_layer> hl(layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || groups[l.ig].n_slots == 0 || groups[l.ig].id != id) {
                continue;
            }
            const llama_layer & ml = model.layers[il];
            bool weight_scales = false;
            bool input_scales  = false;
            for (const ggml_tensor * t : { ml.ffn_gate_up_exps, ml.ffn_gate_exps, ml.ffn_up_exps, ml.ffn_down_exps }) {
                if (t != nullptr) {
                    weight_scales = weight_scales || model.w_scales.get(t) != nullptr;
                    input_scales  = input_scales  || model.w_scales.get_input(t) != nullptr;
                }
            }
            // the pool does not divide the activations by input scales
            if (input_scales || ml.ffn_down_exps == nullptr) {
                continue;
            }
            if (ml.ffn_gate_up_exps != nullptr) {
                hl[il].gate = ml.ffn_gate_up_exps;
            } else if (ml.ffn_gate_exps != nullptr && ml.ffn_up_exps != nullptr) {
                hl[il].gate = ml.ffn_gate_exps;
                hl[il].up   = ml.ffn_up_exps;
            } else {
                continue;
            }
            hl[il].down   = ml.ffn_down_exps;
            hl[il].scaled = weight_scales;
        }
        host = llama_moe_host::create(devices[id].backend, devices[id].buft, hl, n_expert_model, n_expert_used);
        if (!host) {
            return;
        }
        host_device = id;
        host_res.assign(layers.size()*(size_t) n_expert_model, -1);
        res_held.assign(layers.size(), 0);
        lock_host_experts(hl);
        // the direct I/O reader stages its reads for the compute stream, so with it the admissions stay there
        admit = reader ? nullptr : moe_cache_admitter::create(devices[id].backend, !host_pinned.empty() && host_locked.empty());
        if (admit) {
            for (group & g : groups) {
                if (g.id == id) {
                    g.slot_batch.assign(g.n_slots, 0);
                }
            }
        } else {
            LLAMA_LOG_WARN("%s: hosted MoE: the admissions upload on the compute stream (%s)\n", __func__,
                reader ? "direct I/O reads the experts" : "no events or second stream on the device");
        }
    }

    // Basalt's adaptive tier, for one cache on the hosted MoE's device (LLAMA_MOE_CACHE_ADAPT=0: off)
    void init_tier() {
        const char * e = getenv("LLAMA_MOE_CACHE_ADAPT");
        if (e != nullptr && atoi(e) <= 0) {
            return;
        }
        int32_t ig = -1;
        for (size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].n_slots == 0) {
                continue;
            }
            if (ig >= 0 || groups[i].id != host_device) {
                LLAMA_LOG_WARN("%s: the adaptive tier ranks one cache on one device: off\n", __func__);
                return;
            }
            ig = (int32_t) i;
        }
        tier = ig >= 0 ? llama_moe_tier::create() : nullptr;
        if (!tier) {
            return;
        }
        tier_group = ig;
        tier_usage.assign(layers.size()*(size_t) n_expert_model, 0.0f);
        tier_res.assign(tier_usage.size(), -1);
        tier_gbps = probe_h2d_gbps(groups[ig]);
        tier_base = (size_t) basalt::models::qwen4exp::generate::adapt_swaps_for_gbps(tier_gbps, kTierSwaps, kTierSwapsFloor);
        fprintf(stderr, "llama_moe_cache: adaptive tier: at most %zu swaps a round (%.1f GB/s link, probed from %s)\n", tier_base,
            tier_gbps, host_pinned.empty() ? "a host buffer" : "the pinned host experts");
        fflush(stderr);
    }

    // Basalt's PCIe probe (core/card_link.cpp, probe_h2d_gbps): 1 GiB as four bursts of 256 MiB from page-locked host
    // memory, the fastest burst is the link's figure (a disturbance only slows a copy); -1 if it cannot run. Here into
    // the group's slots before the warm start fills them, timed on the host, from the largest range of pinned host
    // experts (the swaps' own source) or else from a buffer of the device's host buffer type (pageable when the driver
    // cannot pin one: then the figure is the pageable copies' own)
    double probe_h2d_gbps(const group & g) const {
        ggml_backend_t backend = devices[g.id].backend;
        ggml_tensor * dst = g.blob.on ? g.blob_bank : g.banks[0];
        const size_t off0 = (size_t) g.lru.n_retired*dst->nb[2]; // round B: the first backed slot
        size_t n = std::min<size_t>((size_t) 256 << 20, (size_t) g.lru.live()*dst->nb[2]); // the slots, not the zero rows
        ggml_backend_buffer_ptr hb;
        const void * h = nullptr;
        if (!host_pinned.empty()) {
            const auto & big = *std::max_element(host_pinned.begin(), host_pinned.end(),
                [](const auto & a, const auto & b) { return a.second < b.second; });
            n = std::min(n, big.second);
            h = big.first;
        } else {
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (hbt == nullptr || n < ((size_t) 16 << 20)) {
                return -1.0;
            }
            hb.reset(ggml_backend_buft_alloc_buffer(hbt, n));
            if (!hb) {
                return -1.0;
            }
            h = ggml_backend_buffer_get_base(hb.get());
            memset(ggml_backend_buffer_get_base(hb.get()), 0, n); // fault the pages in before timing
        }
        if (n < ((size_t) 16 << 20)) {
            return -1.0;
        }
        ggml_backend_tensor_set_async(backend, dst, h, off0, n); // warm-up: the copy engine primed
        ggml_backend_synchronize(backend);
        double best = -1.0;
        for (int b = 0; b < 4; ++b) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_tensor_set_async(backend, dst, h, off0, n);
            ggml_backend_synchronize(backend);
            const int64_t us = ggml_time_us() - t0;
            if (us > 0) {
                best = std::max(best, (double) n/((double) us*1e-6)/1e9);
            }
        }
        return best;
    }

    // the host experts of the hosted layers stay resident while the hosted MoE runs, as Basalt keeps its expert arena
    // (platform::lock_resident): otherwise the first touch of each page by the CPU pool costs a fault in the middle of a
    // token, and the OS may trim the pages again under memory pressure. They are pinned for the card's copies in place
    // when the device can (Basalt pins its RAM expert tier, so the swaps copy by DMA from page-locked memory, and a pinned
    // page is resident as a locked one is); a range the driver refuses is locked resident instead.
    // LLAMA_MOE_HOST_PIN=0: locked resident only, the copies from pageable memory.
    void lock_host_experts(const std::vector<llama_moe_host_layer> & hl) {
        constexpr uintptr_t page = 4096; // whole pages, so that two ranges never share one
        std::vector<std::pair<uint8_t *, uint8_t *>> r;
        for (size_t il = 0; il < hl.size(); ++il) {
            if (!host->layer_ok((int32_t) il)) {
                continue;
            }
            for (const ggml_tensor * t : { hl[il].gate, hl[il].up, hl[il].down }) {
                if (t != nullptr && t->data != nullptr) {
                    const uintptr_t p = (uintptr_t) t->data;
                    const uintptr_t q = p + ggml_nbytes(t); // a strided view spans its experts' blobs
                    r.push_back({ (uint8_t *) (p & ~(page - 1)), (uint8_t *) ((q + page - 1) & ~(page - 1)) });
                }
            }
        }
        std::sort(r.begin(), r.end());
        std::vector<std::pair<uint8_t *, uint8_t *>> merged;
        for (const auto & x : r) {
            if (!merged.empty() && x.first <= merged.back().second) {
                merged.back().second = std::max(merged.back().second, x.second);
            } else {
                merged.push_back(x);
            }
        }
        size_t total = 0;
        for (const auto & x : merged) {
            total += (size_t) (x.second - x.first);
        }
        const size_t avail  = llama_moe_cache_mem_available();
        const size_t margin = 4ull << 30; // left to the rest of the system
        if (avail != 0 && total + margin > avail) {
            LLAMA_LOG_WARN("%s: hosted MoE: the host experts are not locked resident: %.2f GiB of them, %.2f GiB of "
                "memory available\n", __func__, total/1024.0/1024.0/1024.0, avail/1024.0/1024.0/1024.0);
            return;
        }
        static const bool pin_on = [] {
            const char * e = getenv("LLAMA_MOE_HOST_PIN");
            return e == nullptr || atoi(e) != 0;
        }();
        bool (*pin)(void *, size_t) = nullptr;
        if (pin_on) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[host_device].backend));
            pin        = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_pin_host_range");
            host_unpin = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unpin_host_range");
            if (host_unpin == nullptr) {
                pin = nullptr;
            }
        }
        const int64_t t0 = ggml_time_us();
        size_t pinned = 0;
        size_t locked = 0;
        std::string note;
        for (const auto & x : merged) {
            const size_t n = (size_t) (x.second - x.first);
            if (pin != nullptr) {
                if (pin(x.first, n)) {
                    host_pinned.push_back({ x.first, n });
                    pinned += n;
                    continue;
                }
                pin = nullptr; // the driver refused one: the rest locked resident
            }
            const basalt::platform::LockResult lr = basalt::platform::lock_resident(x.first, n);
            if (lr.locked_bytes > 0) {
                host_locked.push_back({ x.first, lr.locked_bytes });
                locked += lr.locked_bytes;
            }
            note = lr.note;
            if (!lr.ok || lr.locked_bytes < n) {
                break; // the rest stays pageable
            }
        }
        if (pinned > 0) {
            // a warning so that it shows at the default verbosity, as the loader's: Windows' Task Manager counts pinned
            // host memory as the process's "Shared GPU memory", which looks like a spill
            LLAMA_LOG_WARN("%s: hosted MoE: %.2f of %.2f GiB of host experts pinned for the device's copies (host "
                "memory; Windows counts it as shared GPU memory, it is not a spill of device memory)\n", __func__,
                pinned/1024.0/1024.0/1024.0, total/1024.0/1024.0/1024.0);
        }
        LLAMA_LOG_INFO("%s: hosted MoE: %.2f GiB pinned and %.2f GiB locked resident of %.2f GiB of host experts in "
            "%.1f s (%zu ranges; last lock: %s)\n", __func__, pinned/1024.0/1024.0/1024.0, locked/1024.0/1024.0/1024.0,
            total/1024.0/1024.0/1024.0, (ggml_time_us() - t0)/1e6, merged.size(), note.empty() ? "none" : note.c_str());
    }

    // --moe-cache-profile (llama-moe-profile.h): a missing file starts cold (the first session of a learned profile),
    // a malformed one is an error
    bool load_profile(const std::string & path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            LLAMA_LOG_WARN("%s: MoE cache profile %s not found, the cache starts empty\n", __func__, path.c_str());
            return false;
        }
        const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        try {
            prof_kind = llama_moe_profile_parse(buf, (int32_t) layers.size(), n_expert_model, n_expert_used, prof);
        } catch (const std::exception & e) {
            prof = {};
            throw std::runtime_error(format("MoE cache profile %s: %s", path.c_str(), e.what()));
        }
        if (prof_kind == LLAMA_MOE_PROFILE_LAYER_ORDER) {
            LLAMA_LOG_WARN("%s: MoE cache profile %s ranks the experts in layer order (no routing information), not used\n", __func__, path.c_str());
            return false;
        }
        LLAMA_LOG_INFO("%s: MoE cache profile %s: %s\n", __func__, path.c_str(), llama_moe_profile_kind_name(prof_kind));
        // a learned file has the model's layers (NextN blocks included), a ranking those without them
        if (prof.n_layer_file != (int64_t) layers.size() && prof.n_layer_file != n_layer_main) {
            LLAMA_LOG_WARN("%s: MoE cache profile %s has %lld layers, the model %zu (%lld without its NextN blocks): it may "
                    "be for another model\n", __func__, path.c_str(), (long long) prof.n_layer_file, layers.size(), (long long) n_layer_main);
        }
        return true;
    }

    // fill each group's slots with the experts the profile uses most, before the first token
    void prefill() {
        const int64_t t_start = ggml_time_us();
        size_t n_placed = 0;
        size_t bytes    = 0;
        for (group & g : groups) {
            if (g.n_slots == 0 || g.ref[0]->ne[2] != prof.n_expert) {
                continue;
            }
            // the empty slots that have memory: all of them at a load; with the elastic order (the cache takes its room
            // last, in passes) the ones the first decodes left empty and the ones each pass backs
            std::vector<int32_t> free_slots;
            for (int32_t s = g.lru.n_retired; s < g.n_slots; ++s) {
                const bool lent = g.lru.n_lent > 0 && s >= g.lru.lent0 && s < g.lru.lent0 + g.lru.n_lent;
                if (g.lru.key_of[s] < 0 && !lent) {
                    free_slots.push_back(s);
                }
            }
            if (free_slots.empty()) {
                continue;
            }
            std::vector<std::pair<float, int32_t>> cand; // share, key
            for (int32_t il : g.layers) {
                const int32_t * sm = g.lru.slot_map[il];
                for (int32_t e = 0; e < prof.n_expert; ++e) {
                    const float p = prof.p[(size_t) il*prof.n_expert + e];
                    if (p > 0.0f && sm != nullptr && sm[e] >= g.n_slots) { // not cached
                        cand.emplace_back(p, g.lru.make_key(il, e));
                    }
                }
            }
            std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            cand.resize(std::min(cand.size(), free_slots.size()));
            // place in order of increasing share (the list order), upload in file order: layer, tensor, expert, so an
            // uncached model file is read forwards instead of in the order of the shares
            std::vector<std::array<int32_t, 3>> ups; // layer, expert, slot
            ups.reserve(cand.size());
            size_t i_free = 0;
            for (auto it = cand.rbegin(); it != cand.rend(); ++it) {
                const int32_t s = free_slots[i_free++];
                if (g.lru.place_at(s, it->second, it->first)) {
                    ups.push_back({ g.lru.key_layer(it->second), g.lru.key_expert(it->second), s });
                }
            }
            std::sort(ups.begin(), ups.end());
            for (size_t i0 = 0; i0 < ups.size(); ) {
                const int32_t il = ups[i0][0];
                size_t i1 = i0;
                while (i1 < ups.size() && ups[i1][0] == il) {
                    ++i1;
                }
                const layer & l = layers[il];
                if (g.blob.on) {
                    for (size_t i = i0; i < i1; ++i) {
                        const int32_t e = ups[i][1];
                        const size_t  s = (size_t) ups[i][2];
                        blob_pieces(g, l, e, [&](const uint8_t * src, size_t offs, size_t size) {
                            ggml_backend_tensor_set(g.blob_bank, src, s*g.blob.stride + offs, size);
                            bytes += size;
                        });
                    }
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t expert_size = llama_moe_cache_expert_bytes(w);
                    for (size_t i = i0; i < i1; ++i) {
                        const int32_t e = ups[i][1];
                        const int32_t s = ups[i][2];
                        if (!g.blob.on) {
                            ggml_backend_tensor_set(g.banks[ip], (const uint8_t *) w->data + e*w->nb[2], s*expert_size, expert_size);
                            bytes += expert_size;
                        }
                        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                            if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                                const int64_t rows = g.scale_rows[ip][k];
                                ggml_backend_tensor_set(scale_bank, l.scales[ip][k].data() + e*rows, s*rows*sizeof(float), rows*sizeof(float));
                            }
                        }
                    }
                }
                i0 = i1;
            }
            n_placed += ups.size();
        }
        n_warm_placed += n_placed;
        if (n_placed == 0 && n_warm_placed > 0) {
            return; // a later settle with no empty slot
        }
        LLAMA_LOG_INFO("%s: MoE cache warm start: %zu experts (%.2f MiB) placed from the profile in %.1f s\n", __func__,
            n_placed, bytes/1024.0/1024.0, (ggml_time_us() - t_start)/1e6);
    }

    // the learned profile: the loaded one, if any, updated with the tokens of this session
    void save_profile() const {
        const int32_t n_layer = (int32_t) layers.size();
        llama_moe_profile out = prof;
        if (out.n_layer != n_layer || out.n_expert != n_expert_model) {
            out.init(n_layer, n_expert_model);
        }
        int64_t n_new = 0; // the most tokens of a layer
        for (int32_t il = 0; il < n_layer; ++il) {
            if (layers[il].ig < 0) {
                continue;
            }
            const moe_cache_lru & lru = groups[layers[il].ig].lru;
            const int64_t n_tok = lru.n_tok.empty() ? 0 : lru.n_tok[il];
            if (n_tok == 0 || lru.n_expert != n_expert_model) {
                continue;
            }
            llama_moe_profile_merge(out, il, n_tok, lru.n_picked.data() + lru.make_key(il, 0));
            n_new = std::max(n_new, n_tok);
        }
        if (n_new == 0) {
            LLAMA_LOG_INFO("%s: no MoE cache lookups in this session, the profile %s is not written\n", __func__, profile_save.c_str());
            return;
        }
        const std::vector<uint8_t> bytes = llama_moe_profile_serialize(out);
        const std::string tmp = profile_save + ".tmp";
        std::error_code ec;
        {
            // closed before the check, so an error of the final flush (a full disk) is seen and the old file is kept
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write((const char *) bytes.data(), (std::streamsize) bytes.size());
            f.close();
            if (f.fail()) {
                LLAMA_LOG_ERROR("%s: failed to write the MoE cache profile %s\n", __func__, tmp.c_str());
                std::filesystem::remove(tmp, ec);
                return;
            }
        }
        std::filesystem::rename(tmp, profile_save, ec);
        if (ec) {
            LLAMA_LOG_ERROR("%s: failed to replace the MoE cache profile %s: %s\n", __func__, profile_save.c_str(), ec.message().c_str());
            std::filesystem::remove(tmp, ec);
            return;
        }
        LLAMA_LOG_INFO("%s: MoE cache profile %s written: the tokens of this session added (up to %lld per layer)\n", __func__,
            profile_save.c_str(), (long long) n_new);
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    // a path outside the hosted MoE reads or refills the slots of g: the admitter's batches into them must be done
    void admit_wait(const group & g) {
        if (admit && g.pending > 0) {
            admit->wait(g.pending);
        }
    }

    // design d: the bytes of slot from (its expert's tensors and scales) copied to slot to, on the compute stream
    void copy_slot(ggml_backend_t backend, const group & g, int32_t from, int32_t to) {
        ggml_context * ctx = ctx_views.get();
        const auto copy = [&](ggml_tensor * t, int64_t ne0, int64_t ne1, size_t nb1, size_t nb2) {
            ggml_reset(ctx);
            ggml_tensor * src = ggml_view_3d(ctx, t, ne0, ne1, 1, nb1, nb2, from*nb2);
            ggml_tensor * dst = ggml_view_3d(ctx, t, ne0, ne1, 1, nb1, nb2, to*nb2);
            ggml_backend_view_init(src);
            ggml_backend_view_init(dst);
            ggml_backend_tensor_copy_async(backend, backend, src, dst);
        };
        if (g.blob.on) {
            const ggml_tensor * b = g.blob_bank;
            copy(g.blob_bank, b->ne[0], b->ne[1], b->nb[1], b->nb[2]);
        } else {
            for (ggml_tensor * bank : g.banks) {
                copy(bank, bank->ne[0], bank->ne[1], bank->nb[1], bank->nb[2]);
            }
        }
        for (const llama_moe_cache_scales & sb : g.scale_banks) {
            for (ggml_tensor * s : sb) {
                if (s != nullptr) {
                    // F32 [rows, slots]: one column of rows per slot
                    copy(s, s->ne[0], 1, s->nb[1], s->nb[1]);
                }
            }
        }
    }

    // the recent routing a loan's trades and refill rank by: with the adaptive tier on, its routed counts and its
    // profile rank (the tier's decode windows run no plan(), so the table's CRF holds only the prompts' routing), else
    // the CRF
    const float * loan_use(const group & g) const {
        return tier && &g == &groups[tier_group] ? tier_usage.data() : nullptr;
    }
    const int32_t * loan_prof(const group & g) const {
        return tier && &g == &groups[tier_group] && !tier_prof.empty() ? tier_prof.data() : nullptr;
    }

    // design d (LLAMA_MOE_CACHE_LOAN_REFILL=1): before a lend of [first, n_slots), the experts there that their layers
    // used lately trade places with less-used ones below (moe_cache_lru::trade_before_lend); their bytes move slot to
    // slot on the compute stream, ahead of the fence that the ring's copies wait for
    void trade_loan(group & g, int32_t first) {
        ggml_backend_t backend = devices[g.id].backend;
        g.lru.trade_before_lend(first, loan_trades, loan_use(g));
        for (const llama_moe_loan::RoutedTrade & t : loan_trades) {
            copy_slot(backend, g, t.from, t.to);
        }
        n_loan_traded += loan_trades.size();
    }

    // design d (LLAMA_MOE_CACHE_LOAN_REFILL=1): after a lend comes back, the experts it took go back into their slots
    // (moe_cache_lru::refill), uploaded in Basalt's batches of a loan's return: through the admitter when the hosted MoE
    // runs (a slot is readable once its batch is done), else on the compute stream ahead of the next graph
    void refill_loan(group & g) {
        const std::vector<llama_moe_loan::LentEntry> back = g.lru.refill(loan_use(g), loan_prof(g));
        ggml_backend_t backend = devices[g.id].backend;
        std::vector<llama_moe_loan::LentEntry> part;
        std::vector<moe_cache_admitter::job> jobs;
        for (size_t i = 0; i < back.size(); ) {
            const size_t end = llama_moe_loan::loan_return_batch_end(i, back.size());
            // the batch by layer and expert, so that consecutive experts in consecutive slots go up together
            part.assign(back.begin() + i, back.begin() + end);
            std::sort(part.begin(), part.end());
            jobs.clear();
            for (size_t j = 0; j < part.size(); ) {
                const int32_t il = g.lru.key_layer(part[j].first);
                fills.clear();
                for (; j < part.size() && g.lru.key_layer(part[j].first) == il; ++j) {
                    fills.push_back({ g.lru.key_expert(part[j].first), part[j].second });
                }
                loan_refill_bytes += upload_fills(backend, layers[il], g, admit ? &jobs : nullptr);
            }
            if (admit && !jobs.empty()) {
                const uint64_t k = admit->submit(std::move(jobs));
                for (const auto & x : part) {
                    g.slot_batch[x.second] = k;
                }
                g.pending = k;
            }
            i = end;
        }
        fills.clear();
        n_loan_refilled += back.size();
    }

    // stops the hosted MoE's server thread and frees its mailbox; it synchronizes the backend, so the context calls this
    // while its backends are alive (the cache itself outlives them)
    void hosted_end() {
        if (stream) {
            const moe_cache_streamer & s = *stream;
            const double ng = s.n_graphs ? (double) s.n_graphs : 1.0;
            const double nj = s.n_jobs   ? (double) s.n_jobs   : 1.0;
            LLAMA_LOG_INFO("llama_moe_cache: prefill streaming: %llu graphs, %llu layers, %llu ring lends, %.2f GiB uploaded, "
                "%.2f GiB from cached slots, %.1f ms per graph waiting for copies, %.2f ms per layer waiting for the ring, "
                "%.2f ms per layer issuing, %llu graphs ended early\n",
                (unsigned long long) s.n_graphs, (unsigned long long) s.n_jobs, (unsigned long long) n_stream_lends,
                s.bytes_up.load()/1073741824.0, s.bytes_moved.load()/1073741824.0, s.us_compute_wait/1e3/ng,
                s.us_ring.load()/1e3/nj, s.us_issue.load()/1e3/nj, (unsigned long long) s.n_forced);
            if (lm_layers > 0) {
                // on stderr, as the context's engagement lines: a job checks them at any log level
                fprintf(stderr, "llama_moe_cache: layer-major prompt order: %zu batches, %zu graphs read the ring "
                    "entries of their group's first piece\n", n_lm_batches, n_lm_reused);
                fflush(stderr);
            }
            stream.reset(); // stops the issuer and finishes its copies before the banks go
        }
        if (host) {
            host->log_stats();
            host.reset();
        }
        if (admit) {
            const uint64_t n = admit->n_submitted;
            LLAMA_LOG_INFO("llama_moe_cache: hosted MoE admissions: %llu batches, %.2f MiB on a second stream, %.1f ms "
                "per batch busy, %llu waits by other paths, %.1f cached experts per graph not yet readable (uploading), "
                "%zu of %zu graphs not admitted (queue full)\n",
                (unsigned long long) n, admit->bytes.load()/1024.0/1024.0, n ? admit->us_busy.load()/1e3/n : 0.0,
                (unsigned long long) admit->n_drains, n_hosted_graphs ? (double) n_res_held/n_hosted_graphs : 0.0,
                n_admit_skipped, n_hosted_graphs);
            admit.reset(); // finishes the batches before the banks go
        }
        if (loan_refill) {
            LLAMA_LOG_INFO("llama_moe_cache: loans: %zu experts traded out of the lent slots, %zu refilled after "
                "(%.2f GiB)\n", n_loan_traded, n_loan_refilled, loan_refill_bytes/1073741824.0);
        }
        for (const auto & [p, n] : host_locked) {
            basalt::platform::unlock_resident(p, n);
        }
        host_locked.clear();
        for (const auto & [p, n] : host_pinned) {
            host_unpin(p); // the copies from them are done: the admitter is gone and the host's reset synchronized
        }
        host_pinned.clear();
    }

    ~impl() {
        log_stats();
        hosted_end(); // a no-op after the context's call; stops the thread before the cache it reads goes
        if (!profile_save.empty()) {
            try {
                save_profile();
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR("%s: MoE cache profile not saved: %s\n", __func__, e.what());
            }
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].lru.live()) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        admit_wait(g);

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        if (bank->nb[2] != llama_moe_cache_expert_bytes(bank) || dst->nb[2] != llama_moe_cache_expert_bytes(dst)) {
            // blobs, or experts strided in the destination: one expert at a time, as 2D views of the same layout
            for (int64_t i = 0; i < n; ++i) {
                ggml_reset(ctx_views.get());
                ggml_tensor * src_view = ggml_view_2d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], bank->nb[1], (slots[e] + i)*bank->nb[2]);
                ggml_tensor * dst_view = ggml_view_2d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  dst->nb[1],  (e + i)*dst->nb[2]);
                ggml_backend_view_init(src_view);
                ggml_backend_view_init(dst_view);
                ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
                stats_copy.bytes += ggml_nbytes(src_view);
            }
            stats_copy.hits += n;
            return n;
        }
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // upload the experts of the fills planned for layer l, consecutive experts going to consecutive slots together
    // out: the uploads are appended there instead (the hosted MoE's admitter runs them); returns the bytes
    size_t upload_fills(ggml_backend_t backend, const layer & l, const group & g, std::vector<moe_cache_admitter::job> * out = nullptr) {
        size_t bytes = 0;
        if (g.blob.on) {
            // blobs: an expert's pieces into its slot's blob (one piece for a host blob)
            for (const auto & f : fills) {
                const size_t slot0 = (size_t) f.slot*g.blob.stride;
                blob_pieces(g, l, f.expert, [&](const uint8_t * src, size_t offs, size_t size) {
                    if (out) {
                        out->push_back({ g.blob_bank, slot0 + offs, src, size });
                    } else if (reader) {
                        uploads.push_back({ g.blob_bank, slot0 + offs, src, size });
                    } else {
                        ggml_backend_tensor_set_async(backend, g.blob_bank, src, slot0 + offs, size);
                    }
                    bytes += size;
                });
            }
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = llama_moe_cache_expert_bytes(w);
            // strided experts (expert blobs) are uploaded one by one; with blobs, the loop uploads only the scales
            const bool contiguous = w->nb[2] == expert_size || g.blob.on;
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (contiguous && i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*w->nb[2];
                if (g.blob.on) {
                    // uploaded above
                } else if (out) {
                    out->push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else if (reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                }
                if (!g.blob.on) {
                    bytes += n*expert_size;
                }
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        const float * scale_src = l.scales[ip][k].data() + fills[i].expert*rows;
                        if (out) {
                            out->push_back({ scale_bank, fills[i].slot*scale_size, scale_src, n*scale_size });
                        } else {
                            ggml_backend_tensor_set_async(backend, scale_bank, scale_src, fills[i].slot*scale_size, n*scale_size);
                        }
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }
        return bytes;
    }

    // the context starts the graph it started last time again, unchanged (llama_context::process_ubatch's reuse)
    void hosted_reuse() {
        host_reused = true;
    }

    // the hosted layers of gf, in order, from its publishes; those of its last start when the context reuses it
    const std::vector<int32_t> & hosted_scan(ggml_cgraph * gf, bool reused) {
        host_scan * hit = nullptr;
        host_scan * old = &host_scans[0];
        for (host_scan & s : host_scans) {
            if (s.gf == gf) {
                hit = &s;
            }
            if (s.used < old->used) {
                old = &s;
            }
        }
        if (hit == nullptr || !reused || !(hosted_fast & 1)) {
            hit = hit != nullptr ? hit : old;
            hit->gf = gf;
            hit->list.clear();
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);
                // op params: mode (0 = publish), layer
                if (node->op == GGML_OP_MOE_HOST && ((const int32_t *) node->op_params)[0] == 0) {
                    hit->list.push_back(((const int32_t *) node->op_params)[1]);
                }
            }
        }
        hit->used = ++host_scan_clock;
        return hit->list;
    }

    // the layers the last hosted graph served, taken once (after a draft's launch, or by the next hosted graph): the
    // adaptive tier counts their routed entries
    void take_served() {
        if (host_taken) {
            return;
        }
        host_taken = true;
        if (!host->wait_idle(host_served)) {
            LLAMA_LOG_WARN("%s: hosted MoE: the last graph failed, its experts are not admitted\n", __func__);
        }
        if (tier) {
            tier_count();
        }
    }

    // the host waits on the device (llama_context::synchronize) after a hosted graph: once the host thread has served
    // its layers, their routed entries are counted and the tier's next round is ranked while the device finishes the
    // graph (its last layers and the output). Basalt ranks it while the host waits on the drafts (rank_ahead, run from
    // the drafts' launch hook in qfn_solo.cpp); the fork's drafts run in another context, without the cache
    void hosted_wait() {
        if (!host || !tier || !host_last || host_taken || !(hosted_fast & 4)) {
            return;
        }
        take_served();
        const group & g = groups[tier_group];
        if (ahead_ready || tier_stage != 0 || g.lru.n_lent > 0 || g.lru.n_filled < g.lru.live()) {
            return; // made already, no round in the next window, or that window fills empty slots before its round
        }
        ahead_cap   = tier_saturated ? tier_base*kTierSatBoost : tier_base;
        ahead_sat   = tier_rank(ahead_cap, ahead_swaps);
        ahead_gen   = g.lru.gen;
        ahead_ready = true;
    }

    // before a graph: the hosted layers of gf, in order, from its publishes
    void hosted_begin(ggml_cgraph * gf) {
        const bool reused = std::exchange(host_reused, false);
        if (!host) {
            return;
        }
        const std::vector<int32_t> & host_list = hosted_scan(gf, reused);
        host_last = !host_list.empty();
        if (host_list.empty()) {
            return;
        }

        // the last hosted graph is served: admit the experts it missed, as the copy callback does for a graph without
        // the hosted MoE (the selected experts are those of the last graph, a token late)
        ggml_backend_t backend = devices[host_device].backend;
        take_served();
        n_hosted_graphs++;
        // LLAMA_MOE_CACHE_STATS=N: the running totals on stderr every N hosted graphs (the server's log keeps stderr;
        // the library's info lines it drops below -lv 4, and a killed server prints no exit statistics)
        static const int stats_every = [] {
            const char * e = getenv("LLAMA_MOE_CACHE_STATS");
            return e != nullptr ? atoi(e) : 0;
        }();
        if (stats_every > 0 && n_hosted_graphs % (size_t) stats_every == 0) {
            print_stats_line();
        }
        // with the admitter, the fills below form its next batch. The queue holds at most two batches (one uploading,
        // one waiting): when graphs miss more than the link uploads per graph, the batches beyond are not admitted. An
        // unbounded queue grew by the difference every token, and the next prompt, whose copies wait for the admitter,
        // waited for all of it (210 s for 15 tokens after a 7,230-token generation on a Q8_0 GGUF)
        const bool admit_full = admit && admit->n_submitted - admit->n_done.load(std::memory_order_acquire) >= 2;
        n_admit_skipped += admit_full;
        const uint64_t batch = admit ? admit->n_submitted + 1 : 0;
        admit_jobs.clear();
        if (tier) {
            tier_window(backend, admit_full, batch);
        }
        static const std::vector<llama_moe_host_served> none;
        for (const llama_moe_host_served & sv : admit_full || tier ? none : host_served) {
            layer & l = layers[sv.il];
            group & g = groups[l.ig];
            const uint32_t share_q = g.lru.n_filled == g.lru.live() - g.lru.n_lent ? cpu_share_q : 0;
            auto n_cpu = [&](size_t n_miss) {
                const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
                l.cpu_acc = acc & 0xffff;
                return (size_t) (acc >> 16);
            };
            size_t n_hit = 0;
            // the device reads no zero slot here: any number of misses may stay on the CPU
            if (!g.lru.plan(sv.il, sv.ids.data(), sv.ids.size(), sv.n_tokens, sv.n_used, 64, n_cpu, fills, cpu, n_hit)) {
                continue;
            }
            const size_t bytes = upload_fills(backend, l, g, admit ? &admit_jobs : nullptr);
            if (admit && !fills.empty()) {
                for (const auto & f : fills) {
                    g.slot_batch[f.slot] = batch;
                }
                g.pending = batch;
            }
            const bool warm = n_small_lookups++ < warm_lookups*n_cached_layers;
            for (stats * st : { &stats_small, warm ? &stats_warm : nullptr }) {
                if (st != nullptr) {
                    st->hits   += n_hit;
                    st->misses += fills.size() + cpu.size();
                    st->cpu    += cpu.size();
                    st->bytes  += bytes;
                }
            }
        }

        if (!admit_jobs.empty()) {
            const uint64_t k = admit->submit(std::move(admit_jobs));
            GGML_ASSERT(k == batch);
            admit_jobs.clear();
        }

        // the residency of the hosted layers: the admissions above can evict the experts of any layer of the group, and
        // a slot whose batch is still uploading is not read by the device yet. A layer is rebuilt when its slot map
        // changed, or when it holds such a slot and a batch landed since; only the rebuilt layers' span is uploaded
        const uint64_t done   = admit ? admit->n_done.load(std::memory_order_acquire) : 0;
        const bool     landed = done != res_done;
        const bool     all    = !(hosted_fast & 2);
        res_done = done;
        int32_t l0 = INT32_MAX, l1 = -1;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!host->layer_ok((int32_t) il)) {
                continue;
            }
            group & g = groups[layers[il].ig];
            if (!all && !g.lru.layer_dirty[il] && !(landed && res_held[il] > 0)) {
                n_res_held += res_held[il];
                continue;
            }
            g.lru.layer_dirty[il] = 0;
            int32_t * res = host_res.data() + il*(size_t) n_expert_model;
            const int32_t * slots = g.lru.slot_map[il];
            int32_t held = 0;
            for (int32_t e = 0; e < n_expert_model; ++e) {
                const int32_t s = slots[e];
                const bool cached = s < g.n_slots;
                const bool ready  = cached && (!admit || g.slot_batch[s] <= done);
                res[e] = ready ? s : -1;
                held += cached && !ready;
            }
            res_held[il] = held;
            n_res_held  += held;
            l0 = std::min(l0, (int32_t) il);
            l1 = (int32_t) il + 1;
        }
        if (l1 > l0) {
            host->set_residency(host_res, l0, l1);
        }
        ahead_ready = false; // a ranking made ahead is for the round of this window only
        host_taken  = false;
        host->arm(host_list);
    }

    // the adaptive tier: expert e of layer il takes slot s of the tier's group, whose expert (if any) leaves the cache;
    // the copy goes into the window's batch
    void tier_place(group & g, int32_t il, int32_t e, int32_t s) {
        const int32_t old = g.lru.key_of[s];
        if (old >= 0) {
            g.lru.slot_map[g.lru.key_layer(old)][g.lru.key_expert(old)] = g.lru.empty;
        } else {
            g.lru.n_filled++;
        }
        g.lru.key_of[s]       = g.lru.make_key(il, e);
        g.lru.slot_map[il][e] = s;
        if (old >= 0) {
            g.lru.touch(g.lru.key_layer(old));
        }
        g.lru.touch(il);
        tier_fills.push_back({ il, e, s });
    }

    // the routed entries of the last hosted graph's layers, counted for the adaptive tier (Basalt's expert_dispatch.cpp
    // counts every entry)
    void tier_count() {
        const int32_t ne = n_expert_model;
        for (const llama_moe_host_served & sv : host_served) {
            const int32_t * res = host_res.data() + (size_t) sv.il*ne; // the residency the graph read
            float * u = tier_usage.data() + (size_t) sv.il*ne;
            for (int32_t e : sv.ids) {
                u[e] += 1.0f;
                n_tier_hit_rows += res[e] >= 0;
            }
            n_tier_rows += sv.ids.size();
        }
    }

    // a round's ranking over the slot maps of the tier's group (Basalt's SwapRanker::across), into swaps; returns
    // whether the round is saturated
    bool tier_rank(size_t cap, std::vector<llama_moe_tier_swap> & swaps) {
        const group & g = groups[tier_group];
        const int32_t ne = n_expert_model;
        std::fill(tier_res.begin(), tier_res.end(), -1);
        for (int32_t il : g.layers) {
            const int32_t * slots = g.lru.slot_map[il];
            for (int32_t e = 0; slots != nullptr && e < ne; ++e) {
                if (slots[e] < g.n_slots) {
                    tier_res[(size_t) il*ne + e] = slots[e];
                }
            }
        }
        if (tier_prof.empty()) {
            tier_init_prof();
        }
        return tier->across((int64_t) layers.size(), ne, tier_usage.data(), tier_res.data(), tier_prof.data(),
            tier_base, cap, tier_base*kTierSatRatio, swaps);
    }

    // the profile's rank of each expert, which orders the ranking's ties (Basalt's prof_rank): by share, then key
    void tier_init_prof() {
        tier_prof.assign(tier_usage.size(), 0);
        if (prof.p.empty() || prof.n_expert != n_expert_model) {
            return;
        }
        std::vector<int32_t> keys;
        for (size_t i = 0; i < tier_prof.size() && i < prof.p.size(); ++i) {
            if (prof.p[i] > 0.0f) {
                keys.push_back((int32_t) i);
            }
        }
        std::sort(keys.begin(), keys.end(), [&](int32_t a, int32_t b) {
            return prof.p[a] != prof.p[b] ? prof.p[a] > prof.p[b] : a < b;
        });
        std::fill(tier_prof.begin(), tier_prof.end(), (int32_t) keys.size());
        for (size_t r = 0; r < keys.size(); ++r) {
            tier_prof[keys[r]] = (int32_t) r;
        }
    }

    // one decode window of the adaptive tier (the last hosted graph is served and its routed entries counted,
    // take_served): its misses take the empty slots, and a round may run (batch.cpp round_begin, tiers.cpp xq_round);
    // the copies join the admitter's next batch
    void tier_window(ggml_backend_t backend, bool admit_full, uint64_t batch) {
        group & g = groups[tier_group];
        tier_fills.clear();
        if (admit_full || g.lru.n_lent > 0) {
            return; // the copies would queue behind a full admitter, or the prompt's ring holds slots: a later window
        }
        if (g.lru.n_filled < g.lru.live()) {
            tier_free.clear();
            for (int32_t s = g.lru.n_retired; s < g.n_slots; ++s) {
                if (g.lru.key_of[s] < 0) {
                    tier_free.push_back(s);
                }
            }
            size_t k = 0;
            for (const llama_moe_host_served & sv : host_served) {
                const int32_t * slots = g.lru.slot_map[sv.il];
                for (size_t i = 0; i < sv.ids.size() && k < tier_free.size(); ++i) {
                    if (slots[sv.ids[i]] >= g.n_slots) {
                        tier_place(g, sv.il, sv.ids[i], tier_free[k++]);
                    }
                }
            }
            n_tier_fills += k;
        }
        // a round runs in a window with no swaps in flight; one with swaps is followed by the window of its copies and
        // that of its landing (Basalt's xq_advance steps; here the admitter's batch, queued now, lands when done)
        if (tier_stage != 0) {
            tier_stage = tier_stage == 1 ? 2 : 0;
        } else {
            // the ranking made while the host waited, if the slot maps it read are unchanged (Basalt's xq_round
            // takes rank_ahead's when its inputs match)
            const size_t cap = tier_saturated ? tier_base*kTierSatBoost : tier_base;
            if (ahead_ready && ahead_gen == g.lru.gen && ahead_cap == cap) {
                tier_swaps.swap(ahead_swaps);
                tier_saturated = ahead_sat;
                n_tier_ahead++;
            } else {
                tier_saturated = tier_rank(cap, tier_swaps);
            }
            ahead_ready = false;
            for (const llama_moe_tier_swap & s : tier_swaps) {
                const int32_t slot = g.lru.slot_map[s.lout][s.out];
                if (slot < g.n_slots) {
                    tier_place(g, s.layer, s.in, slot);
                }
            }
            n_tier_rounds++;
            n_tier_sat   += tier_saturated;
            n_tier_swaps += tier_swaps.size();
            if (!tier_swaps.empty()) {
                tier_stage = 1;
            }
            for (float & v : tier_usage) {
                v *= kTierDecay;
            }
        }
        if (tier_fills.empty()) {
            return;
        }
        // the copies, one layer at a time (upload_fills groups consecutive experts into consecutive slots)
        std::sort(tier_fills.begin(), tier_fills.end());
        for (size_t i0 = 0; i0 < tier_fills.size(); ) {
            const int32_t il = tier_fills[i0][0];
            fills.clear();
            size_t i1 = i0;
            for (; i1 < tier_fills.size() && tier_fills[i1][0] == il; ++i1) {
                fills.push_back({ tier_fills[i1][1], tier_fills[i1][2] });
            }
            tier_bytes += upload_fills(backend, layers[il], g, admit ? &admit_jobs : nullptr);
            i0 = i1;
        }
        if (admit) {
            for (const auto & f : tier_fills) {
                g.slot_batch[f[2]] = batch;
            }
            g.pending = batch;
        }
    }

    // prefill streaming: the experts of a group's layers, and the first slot of its ring
    static int32_t stream_n_expert(const group & g) {
        return (int32_t) g.ref[0]->ne[2];
    }

    int32_t stream_ring0(const group & g) const {
        return g.n_slots - stream_n_buf*stream_n_expert(g);
    }

    // the group keeps at least one layer's worth of slots for generation while its ring is lent
    bool stream_group_ok(const group & g, int32_t device) const {
        return g.id == device && !g.ref.empty() && g.n_slots >= (stream_n_buf + 1)*stream_n_expert(g);
    }

    void init_stream() {
        // the layer-major order is the context's decision (lm_layers, given at construction): its batches lend a ring of
        // 2g layers (two groups, so a group's uploads run while the device computes the one before), every other batch
        // the default two; the streamer and the slot maps are made for the larger
        stream_n_buf = 2;
        stream_n_max = std::max(2, 2*lm_layers);
        if (reader) {
            LLAMA_LOG_WARN("%s: prefill streaming needs the host experts in memory, not read with direct I/O; it is off\n", __func__);
            return;
        }
        for (size_t id = 0; id < devices.size() && !stream; ++id) {
            bool any = false;
            for (const group & g : groups) {
                any = any || stream_group_ok(g, (int32_t) id);
            }
            if (!any) {
                continue;
            }
            stream = moe_cache_streamer::create(devices[id].backend, stream_n_max);
            if (stream) {
                stream_device = (int32_t) id;
            }
        }
        if (!stream) {
            LLAMA_LOG_WARN("%s: prefill streaming needs a device with events and room for %d layers of experts in its "
                "cache plus one; it is off\n", __func__, stream_n_buf);
            return;
        }
        // Basalt's size for one card; the link is not probed here, which Basalt treats as a fast link (the base size)
        stream_min = basalt::models::qwen4exp::generate::stream_all_min_for_gbps(0.0,
            basalt::prefill::Prefill::kStreamAllMinDefault, basalt::prefill::Prefill::kStreamAllMinCap);
        stream_desc.stream      = stream_hook;
        stream_desc.stream_user = this;
        // on stderr as round L's other switch lines: the server's log drops the library's info lines
        if (const char * e = getenv("LLAMA_MOE_CACHE_LOAN_REFILL"); e != nullptr && strcmp(e, "1") == 0) {
            loan_refill = true;
        }
        fprintf(stderr, "%s: the loan's trades and refill (LLAMA_MOE_CACHE_LOAN_REFILL): %s\n", __func__,
            loan_refill ? "ON (before a lend the experts used lately trade places out of its slots, and the slots are "
                          "refilled when the prompt's loan returns)"
                        : "OFF (a ring's lend gives its slots back empty; with LLAMA_PROMPT_LEND the lent prompt "
                          "path refills them, without trades)");
        fflush(stderr);
        if (const char * e = getenv("LLAMA_MOE_STREAM_INPLACE"); e == nullptr || strcmp(e, "0") != 0) {
            init_stream_inplace();
        }
        stream_ticket.assign(layers.size(), 0);
        stream_buf.assign(layers.size(), 0);
        stream_last.assign(stream_n_max, 0);
        if (lm_layers > 0) {
            fprintf(stderr, "llama_moe_cache: layer-major prompt order: groups of %d layers, its batches lend a ring of %d "
                "layers (two groups) and the residual between groups in slots below it; other batches the ring of 2\n",
                lm_layers, stream_n_max);
        }
        stream_waited.assign(layers.size(), 0);
        for (const group & g : groups) {
            if (stream_group_ok(g, stream_device)) {
                LLAMA_LOG_INFO("%s: prefill streaming: %d of the %d slots of a group of %zu layers form a ring of %d layers "
                    "for the ubatches of %lld tokens or more\n", __func__, stream_n_buf*stream_n_expert(g),
                    g.n_slots, g.layers.size(), stream_n_buf, (long long) stream_min);
            }
        }
    }

    // in place: a slot map per ring entry for each streamed group, on the stream's device
    void init_stream_inplace() {
        size_t n = 0;
        for (const group & g : groups) {
            n += stream_group_ok(g, stream_device) ? 1 : 0;
        }
        if (n == 0) {
            return;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        stream_map_ctx.reset(ggml_init(params));
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (stream_group_ok(g, stream_device)) {
                g.stream_map = ggml_new_tensor_2d(stream_map_ctx.get(), GGML_TYPE_I32, 1,
                    (int64_t) stream_n_max*stream_n_expert(g));
                ggml_format_name(g.stream_map, "moe_cache.%zu.stream_map", ig);
            }
        }
        stream_map_buf.reset(ggml_backend_alloc_ctx_tensors(stream_map_ctx.get(), devices[stream_device].backend));
        if (!stream_map_buf) {
            LLAMA_LOG_WARN("%s: prefill streaming in place: no device memory for the slot maps; the ring copies the "
                "cached experts\n", __func__);
            for (group & g : groups) {
                g.stream_map = nullptr;
            }
            return;
        }
        stream_inplace = true;
        // on stderr (engagement: a server's log hides the library's info lines); the kernel side says it read a slot in
        // place with GGML_CUDA_BASALT_LOG=1 ("a4x2prompt-in-place")
        fprintf(stderr, "%s: prefill streaming in place: the matmuls read the cached experts from their slots, the ring "
            "holds only the uploaded ones (LLAMA_MOE_STREAM_INPLACE=0 copies them into the ring)\n", __func__);
        fflush(stderr);
    }

    static void * stream_hook(void * user, int phase, int il) {
        return static_cast<impl *>(user)->stream_phase(phase, il);
    }

    // compute thread, from the stream ops of the running graph
    void * stream_phase(int phase, int il) {
        if (!stream || il < 0 || il >= (int) stream_ticket.size() || stream_ticket[il] == 0) {
            return nullptr;
        }
        const uint64_t t = stream_ticket[il];
        switch (phase) {
            case GGML_MOE_HOST_STREAM_WAIT:
                // one wait per layer: its other projections' waits find the stream ordered already
                if (stream_waited[il] == t) {
                    return nullptr;
                }
                stream_waited[il] = t;
                return stream->wait_issued(t, stream_buf[il]);
            case GGML_MOE_HOST_STREAM_RECORD:
                return stream->ev_used[stream_buf[il]];
            case GGML_MOE_HOST_STREAM_RECORDED:
                stream->release(t);
                return nullptr;
            default:
                return nullptr;
        }
    }

    // the views of layer il's experts in its ring entry, behind their waits, for a ubatch of stream_min tokens or more;
    // returns the ids the matmuls take (the selected experts, or in place their slots), or nullptr if the layer keeps
    // the copy of its host experts by the scheduler
    ggml_tensor * build_stream(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) {
        const int32_t il = layer.il;
        if (!stream || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        // below Basalt's stream-all size the routed experts take today's path and the cache keeps its slots
        if (selected_experts->ne[1] < stream_min && !lm_on) {
            return nullptr;
        }
        const group & gr = groups[layers[il].ig];
        if (!stream_group_ok(gr, stream_device) || selected_experts->ne[1] == 0) {
            return nullptr;
        }

        // the ring entry follows the order of the streamed layers in the graph; a layer computed twice in one graph
        // (loop passes) streams its first pass only
        int n_streamed = 0;
        int32_t last = -1;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
            const ggml_tensor * node = ggml_graph_node(g.gf, i);
            const int32_t * p = (const int32_t *) node->op_params;
            if (node->op != GGML_OP_MOE_HOST || p[0] != 2) { // 2: a stream wait (see ggml_moe_host_stream_wait)
                continue;
            }
            if (p[1] == il) {
                return nullptr;
            }
            if (p[1] != last) {
                n_streamed++;
                last = p[1];
            }
        }
        // layer-major: the group's half of the ring, a layer an entry
        if (lm_on && n_streamed >= lm_layers) {
            return nullptr;
        }
        const int buf = lm_on ? (lm_gi & 1)*lm_layers + n_streamed : n_streamed % stream_n_buf;
        const int32_t ne = stream_n_expert(gr);
        const int32_t rb = stream_ring0(gr) + buf*ne;

        ggml_context * ctx0 = g.ctx0;
        ggml_backend_t backend = devices[gr.id].backend;

        // in place: the matmuls take the selected experts' slots, read from the ring entry's slot map behind its wait
        // (the wait orders the compute stream after the entry's uploads), and the whole banks
        const bool inplace = stream_inplace && gr.stream_map != nullptr;
        ggml_tensor * map_wait = nullptr;
        ggml_tensor * slots    = nullptr;
        ggml_tensor * mm_ids   = selected_experts;
        if (inplace) {
            ggml_tensor * map = ggml_view_2d(ctx0, gr.stream_map, 1, ne, gr.stream_map->nb[1],
                (size_t) buf*ne*gr.stream_map->nb[1]);
            map_wait = ggml_moe_host_stream_wait(ctx0, map, &stream_desc, il, buf);
            ggml_tensor * ids = selected_experts;
            if (!ggml_is_contiguous(ids)) {
                ids = ggml_cont(ctx0, ids);
            }
            ids   = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));
            slots = ggml_get_rows(ctx0, map_wait, ids); // [1, n_expert_used*n_tokens]
            if (!ggml_backend_supports_op(backend, map_wait) || !ggml_backend_supports_op(backend, slots)) {
                return nullptr;
            }
            mm_ids = ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]);
        }

        struct stream_view {
            const ggml_tensor *    w;
            ggml_tensor *          vw;
            llama_moe_cache_scales scales;
        };
        std::vector<stream_view> views;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            const auto it = bindings.find(w);
            if (it == bindings.end() || it->second.il != il || w->ne[2] != ne) {
                return nullptr;
            }
            ggml_tensor * bank = gr.banks[it->second.ip];
            // in place, the whole bank and its scales by slot; else the ring holds the experts in expert order: the
            // matmul reads them with the selected experts, and their scales from the device: the scale banks' columns
            // of the ring slots, which stream_begin fills with the layer's scales in expert order, or the device copy
            // of a per-tensor scale (a scale in a host buffer would start a split of the scheduler at every matmul,
            // between the gate, up and down products)
            ggml_tensor * v = inplace ? it->second.cached :
                ggml_view_3d(ctx0, bank, bank->ne[0], bank->ne[1], ne, bank->nb[1], bank->nb[2], rb*bank->nb[2]);
            llama_moe_cache_scales rs = {};
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                if ((k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? g.get_weight_scale(w) : g.get_input_scale(w)) == nullptr) {
                    continue;
                }
                ggml_tensor * sb = gr.scale_banks[it->second.ip][k];
                rs[k] = sb == nullptr || inplace ? it->second.scales[k] : sb->ne[0] == 1 ?
                    ggml_view_1d(ctx0, sb, ne, rb*sb->nb[1]) :
                    ggml_view_2d(ctx0, sb, sb->ne[0], ne, sb->nb[1], rb*sb->nb[1]);
            }
            ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, w->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
            if (!ggml_backend_supports_op(backend, ggml_mul_mat_id_ext(ctx0, v, b, mm_ids,
                    rs[LLAMA_MOE_CACHE_SCALE_WEIGHT], rs[LLAMA_MOE_CACHE_SCALE_INPUT]))) {
                return nullptr;
            }
            ggml_tensor * vw = inplace ? v : ggml_moe_host_stream_wait(ctx0, v, &stream_desc, il, buf);
            if (!inplace && !ggml_backend_supports_op(backend, vw)) {
                return nullptr;
            }
            views.push_back({ w, vw, rs });
        }
        if (views.empty()) {
            return nullptr;
        }
        if (inplace) {
            ggml_backend_sched_set_tensor_backend(g.sched, map_wait, backend);
            ggml_backend_sched_set_tensor_backend(g.sched, slots, backend);
            g.cb(map_wait, "ffn_moe_stream_map", il);
            g.cb(slots, "ffn_moe_stream_slots", il);
            ggml_build_forward_expand(g.gf, mm_ids);
        }
        for (const auto & sv : views) {
            if (!inplace) {
                ggml_backend_sched_set_tensor_backend(g.sched, sv.vw, backend);
                g.cb(sv.vw, "ffn_moe_stream_wait", il);
                ggml_build_forward_expand(g.gf, sv.vw);
            }
            stream_views[sv.w]  = sv.vw;
            stream_scales[sv.w] = sv.scales;
        }
        return mm_ids;
    }

    // before a graph: lend the rings and queue the copies of the streamed layers of gf, in order; a graph without
    // streamed layers gets the slots back
    void stream_begin(ggml_cgraph * gf) {
        if (!stream) {
            return;
        }
        // the tickets of the last graph that it did not reach
        stream->release_all();

        stream_list.clear();
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            const int32_t * p = (const int32_t *) node->op_params;
            if (node->op == GGML_OP_MOE_HOST && p[0] == 2 && (stream_list.empty() || stream_list.back().first != p[1])) {
                stream_list.emplace_back(p[1], p[2]);
            }
        }
        // layer-major: a piece after the group's first reads the entries the first one filled; their tickets stand
        // (issued and released: the waits find nothing to wait for, the records move the entries' events later)
        if (lm_on && lm_k > 0 && !stream_list.empty()) {
            bool same = true;
            for (const auto & [il, buf] : stream_list) {
                same = same && stream_ticket[il] != 0 && stream_buf[il] == buf;
            }
            if (same) {
                n_lm_reused++;
                return;
            }
        }
        std::fill(stream_ticket.begin(), stream_ticket.end(), 0);

        bool lent = false;
        for (const group & g : groups) {
            lent = lent || g.lru.n_lent > 0;
        }
        // no streamed layers: the slots come back, except inside a layer-major batch (its boundary is in them; a range
        // without host experts, a model with some experts on the device). A ring lent for the other size (a
        // layer-major batch's 2g entries and its boundary, or the default two before one): back as well, then lent
        // again below with a fence, since the copies of one layout's entries are not ordered after the graphs that read
        // the other's
        if (lent && ((stream_list.empty() && !lm_on && !pp_on) || lend_n_buf != stream_n_buf)) {
            stream->drain();
            const size_t n_refilled0 = n_loan_refilled;
            for (group & g : groups) {
                if (g.lru.n_lent > 0) {
                    g.lru.give_back();
                    if (loan_refill) {
                        refill_loan(g);
                    }
                }
            }
            // round L piece 5: the use counter once a prompt's loan comes back (the arm requires it non-zero)
            if (loan_refill && stream_list.empty()) {
                loan_returned_line(n_loan_refilled - n_refilled0);
            }
            lm_ig      = -1;
            lm_extra   = 0;
            lend_n_buf = 0;
        }
        if (stream_list.empty()) {
            return;
        }

        bool fence = false;
        for (const auto & [il, buf] : stream_list) {
            group & g = groups[layers[il].ig];
            if (g.lru.n_lent == 0) {
                // an admission batch still uploading may target the slots lent now, and the ring's copies on the
                // streamer's stream are not ordered after the admitter's: the batch finishes first (it only blocks
                // when one is pending, after the decode graph that queued it)
                admit_wait(g);
                if (loan_refill) {
                    trade_loan(g, stream_ring0(g));
                }
                g.lru.lend(stream_ring0(g), g.n_slots);
                n_stream_lends++;
                lend_n_buf = stream_n_buf;
                fence = true;
            }
        }
        // layer-major: lm_begin lent the slots before this graph
        fence = fence || lm_fence;
        lm_fence = false;
        if (fence) {
            // the lent slots may still be read by the graphs queued before
            ggml_backend_event_record(stream->ev_fence, stream->compute);
        }

        // a slot still uploading in the hosted MoE's admitter is read from the host experts instead
        const uint64_t done = admit ? admit->n_done.load(std::memory_order_acquire) : 0;
        std::vector<moe_cache_streamer::job> jobs;
        jobs.reserve(stream_list.size());
        for (const auto & [il, buf] : stream_list) {
            const layer & l = layers[il];
            const group & g = groups[l.ig];
            moe_cache_streamer::job j;
            j.ticket = ++stream->n_tickets;
            j.buf    = buf;
            j.after  = stream_last[buf];
            j.fence  = fence;
            stream_last[buf]  = j.ticket;
            stream_ticket[il] = j.ticket;
            stream_buf[il]    = buf;

            const int32_t ne = stream_n_expert(g);
            const int32_t rb = stream_ring0(g) + buf*ne;
            const int32_t * slots = g.lru.slot_map[il];
            const auto cached = [&](int32_t e) -> int32_t {
                const int32_t s = slots[e];
                return s < g.n_slots && (!admit || g.slot_batch[s] <= done) ? s : -1;
            };
            if (stream_min_slot.size() < layers.size()) {
                stream_min_slot.assign(layers.size(), INT32_MAX);
            }
            {
                int32_t lo = INT32_MAX;
                for (int32_t e = 0; e < ne; ++e) {
                    const int32_t s = cached(e);
                    lo = s >= 0 ? std::min(lo, s) : lo;
                }
                stream_min_slot[il] = lo;
            }
            // in place: the cached experts stay in their slots, the others go to their ring slots; the map goes up
            // with the entry's copies, ahead of the wait the matmuls' slot lookup is behind
            const bool inplace = stream_inplace && g.stream_map != nullptr;
            if (inplace) {
                j.map.resize(ne);
                for (int32_t e = 0; e < ne; ++e) {
                    const int32_t s = cached(e);
                    j.map[e] = s >= 0 ? s : rb + e;
                }
                const size_t size = (size_t) ne*sizeof(int32_t);
                j.uploads.push_back({ g.stream_map, (size_t) buf*size, j.map.data(), size, 1, size });
            }
            if (g.blob.on) {
                // blobs: runs of host experts into the ring's blobs (one 2D copy per piece), runs of cached experts
                // moved as whole blobs
                const size_t S = g.blob.stride;
                for (int32_t e = 0; e < ne; ) {
                    const int32_t s = cached(e);
                    int32_t n = 1;
                    if (s < 0) {
                        while (e + n < ne && cached(e + n) < 0) {
                            n++;
                        }
                        const size_t dst0 = (size_t) (rb + e)*S;
                        if (l.host_blob) {
                            const ggml_tensor * w = l.experts[0];
                            j.uploads.push_back({ g.blob_bank, dst0, (const uint8_t *) w->data + e*w->nb[2], g.blob.bytes, (size_t) n, w->nb[2], S });
                        } else {
                            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                const ggml_tensor * w = l.experts[ip];
                                j.uploads.push_back({ g.blob_bank, dst0 + g.blob.offs[ip], (const uint8_t *) w->data + e*w->nb[2],
                                    llama_moe_cache_expert_bytes(w), (size_t) n, w->nb[2], S });
                            }
                            if (g.blob.tail != 0) {
                                j.uploads.push_back({ g.blob_bank, dst0 + g.blob.tail, l.tails.data() + 4*e, 4*sizeof(float), (size_t) n,
                                    4*sizeof(float), S });
                            }
                        }
                    } else {
                        while (e + n < ne && cached(e + n) == s + n) {
                            n++;
                        }
                        if (!inplace) {
                            j.moves.push_back({ g.blob_bank, s, rb + e, n });
                        }
                    }
                    e += n;
                }
            }
            for (size_t ip = 0; ip < l.experts.size() && !g.blob.on; ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t es = llama_moe_cache_expert_bytes(w);
                for (int32_t e = 0; e < ne; ) {
                    const int32_t s = cached(e);
                    int32_t n = 1;
                    if (s < 0) {
                        while (e + n < ne && cached(e + n) < 0) {
                            n++;
                        }
                        j.uploads.push_back({ bank, (size_t) (rb + e)*es, (const uint8_t *) w->data + e*w->nb[2], es, (size_t) n, w->nb[2] });
                    } else {
                        while (e + n < ne && cached(e + n) == s + n) {
                            n++;
                        }
                        if (!inplace) {
                            j.moves.push_back({ bank, s, rb + e, n });
                        }
                    }
                    e += n;
                }
            }
            // the layer's scales into the scale banks' columns of the ring slots, in expert order (build_stream's views)
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    ggml_tensor * sb = g.scale_banks[ip][k];
                    const std::vector<float> & v = l.scales[ip][k];
                    if (sb == nullptr || v.empty()) {
                        continue;
                    }
                    const size_t size = (size_t) ne*sb->nb[1];
                    GGML_ASSERT(v.size()*sizeof(float) == size);
                    j.uploads.push_back({ sb, (size_t) rb*sb->nb[1], v.data(), size, 1, size });
                }
            }
            jobs.push_back(std::move(j));
        }
        stream->n_graphs++;
        stream->submit(std::move(jobs));
    }

    // layer-major prompt order: the boundary, lent with the ring from the streamed group with the most slots
    ggml_tensor * lm_begin(int64_t width, int64_t rows, int64_t n_pieces) {
        if (!stream || lm_layers <= 0) {
            return nullptr;
        }
        int32_t ig = -1;
        for (size_t i = 0; i < groups.size(); ++i) {
            if (stream_group_ok(groups[i], stream_device) && (ig < 0 || groups[i].n_slots > groups[ig].n_slots)) {
                ig = (int32_t) i;
            }
        }
        if (ig < 0) {
            return nullptr;
        }
        // the batch's ring: 2g entries (two groups); every group streamed with the default ring must hold it and a layer
        // more, else the batch runs piece by piece with the default ring
        std::vector<bool> ok2(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            ok2[i] = stream_group_ok(groups[i], stream_device);
        }
        stream_n_buf = stream_n_max;
        const auto refuse = [&]() -> ggml_tensor * {
            stream_n_buf = 2;
            return nullptr;
        };
        for (size_t i = 0; i < groups.size(); ++i) {
            if (ok2[i] && !stream_group_ok(groups[i], stream_device)) {
                LLAMA_LOG_WARN("%s: layer-major prompt order: a group of %d slots cannot lend a ring of %d layers and keep "
                    "one; the batch runs piece by piece\n", __func__, groups[i].n_slots, stream_n_max);
                return refuse();
            }
        }
        group & g = groups[ig];
        // the slots' storage: the blobs, else the bank with the largest slots
        ggml_tensor * base = g.blob_bank;
        for (ggml_tensor * b : g.banks) {
            if (base == nullptr || (g.blob_bank == nullptr && b->nb[2] > base->nb[2])) {
                base = b;
            }
        }
        if (base == nullptr || base->buffer == nullptr) {
            return refuse();
        }
        const size_t  S     = base->nb[2];
        const size_t  bytes = (size_t) width*rows*n_pieces*sizeof(float);
        const int32_t extra = (int32_t) ((bytes + S - 1)/S);
        // a layer's worth of slots stays in the cache besides the ring and the boundary (above the slots the elastic KV
        // took, round B)
        if (stream_ring0(g) - extra < g.lru.n_retired + stream_n_expert(g)) {
            LLAMA_LOG_WARN("%s: layer-major prompt order: a boundary of %.1f MiB needs %d slots, the cache has room "
                "for %d below its ring; the batch runs piece by piece\n", __func__, bytes/1048576.0, extra,
                stream_ring0(g) - g.lru.n_retired - stream_n_expert(g));
            return refuse();
        }
        bool lent = false;
        for (const group & gg : groups) {
            lent = lent || gg.lru.n_lent > 0;
        }
        if (lent && (lm_ig != ig || lm_extra < extra || lend_n_buf != stream_n_buf)) {
            // the slots lent now hold no boundary this large (or the default ring): back, then lent again with it
            stream->drain();
            for (group & gg : groups) {
                if (gg.lru.n_lent > 0) {
                    gg.lru.give_back();
                    if (loan_refill) {
                        refill_loan(gg);
                    }
                }
            }
            lm_ig      = -1;
            lm_extra   = 0;
            lend_n_buf = 0;
        }
        if (g.lru.n_lent == 0) {
            admit_wait(g);
            if (loan_refill) {
                trade_loan(g, stream_ring0(g) - extra);
            }
            g.lru.lend(stream_ring0(g) - extra, g.n_slots);
            n_stream_lends++;
            lend_n_buf = stream_n_buf;
            lm_fence = true;
            lm_ig    = ig;
            lm_extra = extra;
            if (n_lm_batches == 0) {
                fprintf(stderr, "llama_moe_cache: layer-major prompt order: a boundary of %.1f MiB takes %d slots below the "
                    "ring's %d, %d slots stay cached\n", bytes/1048576.0, extra, stream_n_buf*stream_n_expert(g),
                    stream_ring0(g) - extra);
            }
        }
        void * addr = (char *) base->data + (size_t) (stream_ring0(g) - lm_extra)*S;
        ggml_tensor * t = lm_ctx ? ggml_get_first_tensor(lm_ctx.get()) : nullptr;
        if (t == nullptr || t->data != addr || t->ne[0] != width || t->ne[1] != rows || t->ne[2] != n_pieces) {
            // a new boundary (the context starts a new generation of graphs, llm_graph_params::lm_gen); else the same
            // tensor, and the graphs of the batch before stay reusable
            ggml_init_params params = {
                /*.mem_size   =*/ ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            lm_ctx.reset(ggml_init(params));
            t = ggml_new_tensor_3d(lm_ctx.get(), GGML_TYPE_F32, width, rows, n_pieces);
            ggml_set_name(t, "lm_boundary");
            if (ggml_backend_tensor_alloc(base->buffer, t, addr) != GGML_STATUS_SUCCESS) {
                lm_ctx.reset();
                return refuse();
            }
        }
        lm_on = true;
        lm_gi = 0;
        lm_k  = 0;
        n_lm_batches++;
        return t;
    }

    // round L piece 3: the group that lends a prompt batch its buffers, and its slots' storage (as lm_begin's)
    int32_t pp_group() const {
        int32_t ig = -1;
        for (size_t i = 0; i < groups.size(); ++i) {
            if (stream_group_ok(groups[i], stream_device) && (ig < 0 || groups[i].n_slots > groups[ig].n_slots)) {
                ig = (int32_t) i;
            }
        }
        return ig;
    }

    static ggml_tensor * slot_store(const group & g) {
        ggml_tensor * base = g.blob_bank;
        for (ggml_tensor * b : g.banks) {
            if (base == nullptr || (g.blob_bank == nullptr && b->nb[2] > base->nb[2])) {
                base = b;
            }
        }
        return base != nullptr && base->buffer != nullptr ? base : nullptr;
    }

    // the bytes a prompt loan is planned on now: the slots below the ring above the retired ones and a layer's experts,
    // less the 128 slots Basalt's loan leaves (plan_lend's k + 128 <= slots; elastic_floor_slots counts them too). pp_lend
    // itself lends up to the layer's experts, so a later chunk of a batch that asks for a little more than the first, or
    // a cut for the card's margin while the batch runs, finds those slots
    size_t pp_lendable() const {
        if (!stream || lm_on) {
            return 0;
        }
        const int32_t ig = pp_group();
        if (ig < 0) {
            return 0;
        }
        const group & g = groups[ig];
        const ggml_tensor * base = slot_store(g);
        if (base == nullptr) {
            return 0;
        }
        const int64_t n = (int64_t) stream_ring0(g) - g.lru.n_retired - stream_n_expert(g) - 128;
        return n > 0 ? (size_t) n*base->nb[2] : 0;
    }

    // a prompt batch's buffers of `bytes`: the slots below the ring, lent with it (the default ring of two); nullptr when
    // the cache cannot lend them and keep a layer's experts. A larger request in the same batch lends more slots below
    // (the allocator frees its buffer before it asks for the larger one); the experts every lend took come back at pp_end
    void * pp_lend(size_t bytes) {
        if (!stream || lm_on) {
            return nullptr;
        }
        const int32_t ig = pp_group();
        if (ig < 0) {
            return nullptr;
        }
        group & g = groups[ig];
        ggml_tensor * base = slot_store(g);
        if (base == nullptr) {
            return nullptr;
        }
        const size_t  S     = base->nb[2];
        const int32_t extra = (int32_t) ((bytes + S - 1)/S);
        if (stream_ring0(g) - extra < g.lru.n_retired + stream_n_expert(g)) {
            return nullptr;
        }
        stream_n_buf = 2;
        bool lent = false;
        for (const group & gg : groups) {
            lent = lent || gg.lru.n_lent > 0;
        }
        std::vector<std::vector<llama_moe_loan::LentEntry>> taken(groups.size());
        if (lent && (pp_ig != ig || pp_extra < extra || lend_n_buf != stream_n_buf)) {
            // the slots lent now hold no buffer this large (or only the ring): back, and lent again below; what the
            // earlier lends took stays listed for the refill
            stream->drain();
            for (size_t i = 0; i < groups.size(); ++i) {
                group & gg = groups[i];
                if (gg.lru.n_lent > 0) {
                    taken[i] = std::move(gg.lru.lent);
                    gg.lru.lent.clear();
                    gg.lru.give_back();
                }
            }
            if (pp_on) {
                n_pp_grown++;
            }
            lm_ig      = -1;
            lm_extra   = 0;
            lend_n_buf = 0;
        }
        if (g.lru.n_lent == 0) {
            // what a paused loan of the same prompt took waits for pp_end's refill: lend() starts its list anew
            for (size_t i = 0; i < groups.size(); ++i) {
                auto & l = groups[i].lru.lent;
                taken[i].insert(taken[i].end(), l.begin(), l.end());
                l.clear();
            }
            admit_wait(g);
            if (loan_refill) {
                trade_loan(g, stream_ring0(g) - extra);
            }
            g.lru.lend(stream_ring0(g) - extra, g.n_slots);
            n_stream_lends++;
            n_pp_lends++;
            lend_n_buf = stream_n_buf;
            lm_fence   = true; // the ring's copies wait for the graphs queued before, which may read these slots
            pp_ig      = ig;
            pp_extra   = extra;
        }
        for (size_t i = 0; i < groups.size(); ++i) {
            auto & l = groups[i].lru.lent;
            l.insert(l.end(), taken[i].begin(), taken[i].end());
        }
        pp_on = true;
        return (char *) base->data + (size_t) (stream_ring0(g) - pp_extra)*S;
    }

    // the prompt batch is over: its slots come back and the experts the lends took are uploaded again, in Basalt's
    // batches of a loan's return (through the admitter when the hosted MoE runs, else on the compute stream ahead of
    // the next graph; either way after the graphs that used the buffers)
    void pp_end() {
        if (!pp_on && !pp_paused) {
            return;
        }
        pp_pause();
        pp_paused = false;
        n_pp_batches++;
        if (!stream) {
            return;
        }
        const size_t r0 = n_loan_refilled;
        for (group & g : groups) {
            // several server slots: a batch that was paused earlier can end while another slot's streamed batch has
            // the slots lent again (pp_pause returned early above, so nothing came back). The entries in `lent` are
            // that lend's then, and its own return refills them; refilling here would put experts into lent slots
            // (moe_cache_lru::refill asserts on it: six slots at once aborted there on 2026-12-20).
            if (!g.lru.lent.empty() && g.lru.n_lent == 0) {
                const size_t n0 = n_loan_refilled;
                refill_loan(g);
                n_pp_refilled += n_loan_refilled - n0;
            }
        }
        // the lent path refills always; LLAMA_MOE_CACHE_LOAN_REFILL's part here is the trades before the lends
        if (loan_refill) {
            loan_returned_line(n_loan_refilled - r0);
        }
    }

    // the use counter of LLAMA_MOE_CACHE_LOAN_REFILL, once a prompt's loan comes back (the job's arms require it
    // non-zero: the refill on the ring's lend, the trades on the lent prompt path)
    void loan_returned_line(size_t refilled) {
        fprintf(stderr, "llama_moe_cache: a prompt's loan returned: %zu experts refilled (%zu in all), %zu traded out "
            "before its lends (%zu in all)\n", refilled, n_loan_refilled, n_loan_traded - n_traded_said, n_loan_traded);
        fflush(stderr);
        n_traded_said = n_loan_traded;
    }

    // a prompt batch is over and the next one of the same prompt may follow: the slots come back empty (the elastic KV
    // can take them, the next batch lends them again) and the experts the lends took wait for pp_end's refill, so a
    // long prompt read in many batches refills once
    void pp_pause() {
        if (!pp_on) {
            return;
        }
        pp_on     = false;
        pp_paused = true;
        if (!stream) {
            return;
        }
        stream->drain();
        for (group & g : groups) {
            if (g.lru.n_lent > 0) {
                g.lru.give_back();
            }
        }
        pp_ig      = -1;
        pp_extra   = 0;
        lm_ig      = -1;
        lm_extra   = 0;
        lend_n_buf = 0;
    }

    ggml_tensor * get_stream_weight(const ggml_tensor * w) const {
        const auto it = stream_views.find(w);
        return it != stream_views.end() ? it->second : nullptr;
    }

    ggml_tensor * get_stream_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = stream_scales.find(w);
        return it != stream_scales.end() ? it->second[kind] : nullptr;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];
        admit_wait(g); // its plan may refill slots that the admitter still uploads into

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.live() - g.lru.n_lent ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        const size_t bytes = upload_fills(backend, l, g);

        const bool small = ids.size() <= (size_t) 8*n_expert_used;
        const bool warm  = small && n_small_lookups++ < warm_lookups*n_cached_layers;
        for (stats * st : { small ? &stats_small : &stats_large, warm ? &stats_warm : nullptr }) {
            if (st != nullptr) {
                st->hits   += n_hit;
                st->misses += fills.size() + cpu.size();
                st->cpu    += cpu.size();
                st->bytes  += bytes;
            }
        }

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    // LLAMA_MOE_CACHE_STATS: one line of running totals on stderr (the hosted graphs' admissions, the cache's slots and
    // the host thread's rows); called between graphs, the host thread idle
    void print_stats_line() const {
        const stats & st = stats_small;
        const size_t n = st.hits + st.misses;
        int32_t slots = 0, filled = 0, lent = 0;
        size_t experts = 0;
        for (const group & g : groups) {
            slots  += g.lru.live();
            filled += g.lru.n_filled;
            lent   += g.lru.n_lent;
            experts += g.layers.size()*(size_t) g.ref[0]->ne[2];
        }
        fprintf(stderr, "moe-cache-stats: %zu hosted graphs; admissions: hits %zu, misses %zu (%zu on the CPU), hit rate "
            "%.2f%%, uploaded %.1f MiB (%.3f MiB a graph), %zu graphs not admitted (queue full), %.1f cached experts a "
            "graph not yet readable; slots %d of %zu experts (%.1f%%), %d filled, %d lent; %s\n",
            n_hosted_graphs, st.hits, st.misses, st.cpu, n ? 100.0*st.hits/n : 0.0, st.bytes/1048576.0,
            n_hosted_graphs ? st.bytes/1048576.0/n_hosted_graphs : 0.0, n_admit_skipped,
            n_hosted_graphs ? (double) n_res_held/n_hosted_graphs : 0.0, slots, experts,
            experts ? 100.0*slots/experts : 0.0, filled, lent, host ? host->stats_str().c_str() : "no host");
        if (tier) {
            fprintf(stderr, "moe-cache-stats: adaptive tier: %zu rounds (%zu saturated), %zu swaps (%.1f a round), %zu empty "
                "slots filled, %.1f MiB uploaded (%.3f MiB a graph), at most %zu swaps a round (%.1f GB/s); %zu of %zu "
                "routed entries resident when read (%.2f%%); %zu rounds ranked while the host waited on the device\n",
                n_tier_rounds, n_tier_sat, n_tier_swaps, n_tier_rounds ? (double) n_tier_swaps/n_tier_rounds : 0.0,
                n_tier_fills, tier_bytes/1048576.0, n_hosted_graphs ? tier_bytes/1048576.0/n_hosted_graphs : 0.0,
                tier_base, tier_gbps, n_tier_hit_rows, n_tier_rows, n_tier_rows ? 100.0*n_tier_hit_rows/n_tier_rows : 0.0,
                n_tier_ahead);
        }
        if (admit) {
            const uint64_t nb = admit->n_done.load(std::memory_order_acquire);
            fprintf(stderr, "moe-cache-stats: admitter: %llu batches done, %.3f ms busy a batch, %llu pieces of %zu KiB\n",
                (unsigned long long) nb, nb ? admit->us_busy.load()/1e3/nb : 0.0,
                (unsigned long long) admit->n_pieces.load(), admit->piece/1024);
        }
        fflush(stderr);
    }

    // ---- round B of the Basalt port (llama-elastic.h): the cache that gives way to the elastic KV

    // the slots of the front the KV can take
    int64_t elastic_front_slots() const {
        size_t rsum = 0;
        for (const auto & b : elastic_arena.banks) {
            rsum += b.row;
        }
        return rsum > 0 ? (int64_t) ((elastic_front + rsum - 1)/rsum) : 0;
    }

    // Basalt's cache_floor_slots: the slots the prompt path's loan takes (the ring, with prefill streaming) and the
    // experts of one layer, then 128 more
    int64_t elastic_floor_slots() const {
        if (elastic_group < 0) {
            return 0;
        }
        const group & g = groups[elastic_group];
        const int64_t ne = stream_n_expert(g);
        const bool ring  = stream && stream_group_ok(g, stream_device);
        return std::min<int64_t>((ring ? (int64_t) (stream_n_buf + 1)*ne : ne) + 128, g.n_slots);
    }

    // the group's storage in elastic buffers: every slot's address range reserved, the segments laid out, the last
    // one backed (it holds the rows past the slots and the padding the device's buffer initializes); the slots below
    // it are retired until elastic_init_floor and elastic_settle back them
    void elastic_alloc() {
        group & g = groups[elastic_group];
        const device & d = devices[g.id];
        size_t gran = 0;
        const llama_elastic_api * api = llama_elastic_api::get(d.buft, &gran);
        GGML_ASSERT(api != nullptr);
        std::vector<ggml_tensor *> store;
        if (g.blob.on) {
            store.push_back(g.blob_bank);
        } else {
            store = g.banks;
        }
        elastic_arena.api     = api;
        elastic_arena.gran    = gran;
        elastic_arena.n_slots = g.n_slots;
        for (ggml_tensor * t : store) {
            ggml_backend_buffer_t buf = api->alloc(d.buft, ggml_backend_buft_get_alloc_size(d.buft, t));
            if (buf == nullptr) {
                throw std::runtime_error("failed to reserve the address range of the elastic MoE cache");
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            elastic_bufs.emplace_back(buf);
            elastic_arena.banks.push_back({ buf, t->nb[2], ggml_backend_buffer_get_size(buf) });
        }
        elastic_arena.layout(elastic_front_slots());
        std::string err;
        if (!elastic_arena.grow(elastic_arena.seg_bytes(elastic_arena.n_seg() - 1), err)) {
            throw std::runtime_error("elastic MoE cache: " + err);
        }
        for (size_t i = 0; i < store.size(); ++i) {
            ggml_backend_buffer_t buf = elastic_bufs[i].get();
            if (ggml_backend_tensor_alloc(buf, store[i], ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("failed to place the elastic MoE cache's banks");
            }
        }
        elastic_sync_lru();
    }

    // the LRU's retired slots follow the backed segments
    void elastic_sync_lru() {
        group & g = groups[elastic_group];
        const int32_t k = (int32_t) (g.n_slots - elastic_arena.live());
        if (k > g.lru.n_retired) {
            const size_t n0 = elastic_evicted.size();
            g.lru.retire(k, elastic_evicted);
            n_elastic_evicted += elastic_evicted.size() - n0;
        } else if (k < g.lru.n_retired) {
            g.lru.restore(k);
        }
    }

    // after init_stream, which sets the floor: backed whatever the room (the floor is the least the cache works with)
    void elastic_init_floor() {
        std::string err;
        if (!elastic_arena.grow_slots(elastic_floor_slots(), err)) {
            throw std::runtime_error("elastic MoE cache: its floor of " + std::to_string(elastic_floor_slots()) +
                " slots: " + err);
        }
        elastic_sync_lru();
    }

    // Basalt's ExpertCache::shrink with what the engine does around it (kv_fit_side): the cache's own copies in flight
    // land, a ring loan reaching below the cut comes back (its slots are the last ones), the experts in the slots that
    // go leave the cache, and the segments go back to the driver
    // round M (the card read inside a graph): how many of the group's first slots nothing still to come in the running
    // graph reads, 0 when that is not known. Read: the slots a loan or the ring holds (a prompt batch's buffers, the
    // streamed layers' entries), the cached slots of every streamed layer whose matmuls are not queued yet (its job's
    // copies and in-place reads, fixed when the graph started), and the slot map of every other layer of the group
    // (a graph that does not stream reads them; a layer outside this graph is counted too). Not known: a layer-major
    // batch (its pieces read the same entries again after their tickets), a graph with hosted layers (the device reads
    // the residency table, a miss the last slot) and an admission batch still uploading (it writes slots)
    int64_t elastic_graph_safe_cut() const {
        if (elastic_group < 0 || lm_on || host_last) {
            return 0;
        }
        if (admit && admit->n_submitted != admit->n_done.load(std::memory_order_acquire)) {
            return 0;
        }
        const group & g = groups[elastic_group];
        int64_t k = g.n_slots;
        if (g.lru.n_lent > 0) {
            k = std::min<int64_t>(k, g.lru.lent0);
        }
        std::vector<char> streamed(layers.size(), 0);
        if (stream && !stream_list.empty()) {
            const uint64_t rel = stream->released.load(std::memory_order_acquire);
            for (const auto & [il, buf] : stream_list) {
                GGML_UNUSED(buf);
                streamed[il] = 1;
                if (layers[il].ig != elastic_group) {
                    continue;
                }
                if (stream_ticket[il] == 0 || stream_ticket[il] > rel) {
                    k = std::min<int64_t>(k, (size_t) il < stream_min_slot.size() ? stream_min_slot[il] : 0);
                }
            }
        }
        const int32_t ne = stream_n_expert(g);
        for (size_t il = 0; il < layers.size(); ++il) {
            if (streamed[il] || layers[il].ig != elastic_group || il >= g.lru.slot_map.size() || g.lru.slot_map[il] == nullptr) {
                continue;
            }
            const int32_t * sm = g.lru.slot_map[il];
            for (int32_t e = 0; e < ne; ++e) {
                if (sm[e] >= 0 && sm[e] < g.n_slots) {
                    k = std::min<int64_t>(k, sm[e]);
                }
            }
        }
        return std::max<int64_t>(k, 0);
    }

    // round M (the card read inside a graph): elastic_shrink between two nodes of a running graph: the cut stops below
    // the slots the graph still reads (elastic_graph_safe_cut), nothing is drained or given back (the streamer's
    // tickets wait for the compute thread, which is here), and the unmapping waits for the device (the nodes queued
    // before it may read the slots that go). `gave`: the bytes unmapped; `safe`: the slots the cut could reach
    bool elastic_shrink_in_graph(int64_t keep, int64_t & gave, int64_t & safe, std::string & err) {
        gave = 0;
        group & g = groups[elastic_group];
        safe = elastic_graph_safe_cut();
        const int64_t mapped = (int64_t) elastic_arena.mapped_bytes();
        const int64_t step   = std::max<int64_t>((int64_t) elastic_arena.gran, 1);
        while (keep < mapped && g.n_slots - elastic_arena.slots_after_shrink(keep) > safe) {
            keep += step;
        }
        if (keep >= mapped) {
            return true;
        }
        const int64_t live_after = elastic_arena.slots_after_shrink(keep);
        if (live_after >= elastic_arena.live()) {
            return true;
        }
        const int32_t k = (int32_t) (g.n_slots - live_after);
        const size_t n0 = elastic_evicted.size();
        g.lru.retire(k, elastic_evicted);
        n_elastic_evicted += elastic_evicted.size() - n0;
        const bool ok = elastic_arena.shrink(keep, err);
        elastic_sync_lru(); // a refused unmap leaves its slots in the cache, empty
        n_elastic_shrinks += ok ? 1 : 0;
        gave = mapped - (int64_t) elastic_arena.mapped_bytes();
        return ok;
    }

    bool elastic_shrink(int64_t keep, std::string & err) {
        group & g = groups[elastic_group];
        const int64_t live_after = elastic_arena.slots_after_shrink(keep);
        if (live_after >= elastic_arena.live()) {
            return true;
        }
        const int32_t k = (int32_t) (g.n_slots - live_after);
        if (pp_on && g.lru.n_lent > 0 && k > g.lru.lent0) {
            // round L piece 3: a prompt batch's buffers are in the lent slots until it ends
            err = "the prompt batch holds the slots the cut needs";
            return false;
        }
        if (stream) {
            stream->release_all();
            stream->drain();
        }
        if (g.lru.n_lent > 0 && k > g.lru.lent0) {
            for (group & gg : groups) {
                if (gg.lru.n_lent > 0) {
                    gg.lru.give_back();
                }
            }
            lm_ig      = -1;
            lm_extra   = 0;
            lend_n_buf = 0;
        }
        admit_wait(g);
        const size_t n0 = elastic_evicted.size();
        g.lru.retire(k, elastic_evicted);
        n_elastic_evicted += elastic_evicted.size() - n0;
        const bool ok = elastic_arena.shrink(keep, err);
        elastic_sync_lru(); // a refused unmap leaves its slots in the cache, empty
        n_elastic_shrinks += ok ? 1 : 0;
        return ok;
    }

    // Basalt's cache_regrow_side: segments mapped again as far as want_bytes allows (a driver refusal stops the growth,
    // it is no error), then the slots back are refilled
    bool elastic_grow(size_t want, std::string & err) {
        GGML_UNUSED(err);
        const int64_t before = elastic_arena.live();
        std::string gerr;
        if (!elastic_arena.grow(want, gerr)) {
            LLAMA_LOG_DEBUG("%s: elastic MoE cache: the regrow stopped: %s\n", __func__, gerr.c_str());
        }
        if (elastic_arena.live() <= before) {
            return true;
        }
        elastic_sync_lru();
        n_elastic_grows++;
        elastic_refill();
        return true;
    }

    // each slot back gets the expert it held, or when that one is cached again (or never was routed) the layer's most
    // routed expert not cached (Basalt's refill: the routing counts of the adaptive tier when it runs, else the decayed
    // CRF); uploaded by layer and expert, through the admitter when the hosted MoE runs (a slot is readable once its
    // batch is done), else on the compute stream ahead of the next graph
    void elastic_refill() {
        group & g = groups[elastic_group];
        ggml_backend_t backend = devices[g.id].backend;
        const int32_t ne = stream_n_expert(g);
        std::vector<llama_moe_loan::LentEntry> keep_out;
        std::vector<llama_moe_loan::LentEntry> put;
        for (const auto & x : elastic_evicted) {
            const int32_t key  = x.first;
            const int32_t slot = x.second;
            if (slot < g.lru.n_retired) {
                keep_out.push_back(x);
                continue;
            }
            const int32_t il = g.lru.key_layer(key);
            const int32_t * sm = g.lru.slot_map[il];
            if (sm == nullptr) {
                continue;
            }
            int32_t pick = sm[g.lru.key_expert(key)] >= g.n_slots ? key : -1;
            if (pick < 0) {
                float best = -1.0f;
                for (int32_t ex = 0; ex < ne; ++ex) {
                    const int32_t j = g.lru.make_key(il, ex);
                    if (sm[ex] < g.n_slots || g.lru.crf[j] < 1.0f) {
                        continue;
                    }
                    const float u = tier ? tier_usage[(size_t) j] : g.lru.decayed_crf(il, j);
                    if (u > best) {
                        best = u;
                        pick = j;
                    }
                }
            }
            if (pick >= 0 && g.lru.put(slot, pick)) {
                put.push_back({ pick, slot });
            }
        }
        elastic_evicted.swap(keep_out);
        std::sort(put.begin(), put.end());
        std::vector<moe_cache_admitter::job> jobs;
        for (size_t j = 0; j < put.size(); ) {
            const int32_t il = g.lru.key_layer(put[j].first);
            fills.clear();
            for (; j < put.size() && g.lru.key_layer(put[j].first) == il; ++j) {
                fills.push_back({ g.lru.key_expert(put[j].first), put[j].second });
            }
            upload_fills(backend, layers[il], g, admit ? &jobs : nullptr);
        }
        fills.clear();
        if (admit && !jobs.empty()) {
            const uint64_t b = admit->submit(std::move(jobs));
            for (const auto & x : put) {
                g.slot_batch[x.second] = b;
            }
            g.pending = b;
        }
        n_elastic_refilled += put.size();
    }

    bool elastic_settle(size_t want, std::string & err) {
        const int64_t t0 = ggml_time_us();
        if (!elastic_grow(want, err)) {
            return false;
        }
        if (elastic_tier_due) {
            elastic_tier_due = false;
            init_tier();
        }
        if (elastic_prefill_due) {
            // at every settle (the manager settles in passes, and again after what a yield made room for): the warm
            // start fills the slots that are empty, the first time all of them
            prefill();
        }
        const group & g = groups[elastic_group];
        fprintf(stderr, "%s: elastic MoE cache: %lld of %d slots backed (%.2f of %.2f MiB) after the compute buffers, "
            "the floor %lld, in %.1f ms\n", __func__, (long long) elastic_arena.live(), g.n_slots,
            elastic_arena.mapped_bytes()/1048576.0, elastic_arena.full_bytes()/1048576.0,
            (long long) elastic_floor_slots(), (ggml_time_us() - t0)/1e3);
        return true;
    }

    void log_stats() const {
        if (elastic_group >= 0) {
            fprintf(stderr, "llama_moe_cache: elastic: %zu shrinks, %zu regrows, %zu experts evicted by the KV, %zu slots "
                "refilled, %lld of %d slots backed at exit\n", n_elastic_shrinks, n_elastic_grows, n_elastic_evicted,
                n_elastic_refilled, (long long) elastic_arena.live(), groups[elastic_group].n_slots);
        }
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (n_cached_layers > 0 && stats_warm.hits + stats_warm.misses > 0) {
            const size_t n = stats_warm.hits + stats_warm.misses;
            LLAMA_LOG_INFO("llama_moe_cache: warm-up (first %zu lookups of each layer, ubatch <= 8): hits = %zu, misses = %zu, hit rate = %.2f%%%s\n",
                warm_lookups, stats_warm.hits, stats_warm.misses, 100.0*stats_warm.hits/n, n_warm_placed > 0 ? ", warm start from a profile" : ", cold start");
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
        const char * profile, const char * profile_save, bool host_op, bool stream, size_t elastic_front, int32_t lm_group) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, profile, profile_save, host_op, stream, elastic_front,
        lm_group)) {
}

bool llama_moe_cache::elastic() const {
    return pimpl->elastic_group >= 0;
}

int64_t llama_moe_cache::elastic_live() const {
    return pimpl->elastic_group >= 0 ? pimpl->elastic_arena.live() : 0;
}

int64_t llama_moe_cache::elastic_slots() const {
    return pimpl->elastic_group >= 0 ? pimpl->groups[pimpl->elastic_group].n_slots : 0;
}

int64_t llama_moe_cache::elastic_floor() const {
    return pimpl->elastic_floor_slots();
}

size_t llama_moe_cache::elastic_mapped() const {
    return pimpl->elastic_group >= 0 ? pimpl->elastic_arena.mapped_bytes() : 0;
}

size_t llama_moe_cache::elastic_full() const {
    return pimpl->elastic_group >= 0 ? pimpl->elastic_arena.full_bytes() : 0;
}

int64_t llama_moe_cache::elastic_slots_after_shrink(int64_t keep_bytes) const {
    return pimpl->elastic_group >= 0 ? pimpl->elastic_arena.slots_after_shrink(keep_bytes) : 0;
}

int64_t llama_moe_cache::elastic_seg_start_below(int64_t pos) const {
    return pimpl->elastic_group >= 0 ? pimpl->elastic_arena.seg_start_below(pos) : -1;
}

bool llama_moe_cache::elastic_shrink(int64_t keep_bytes, std::string & err) {
    return pimpl->elastic_group >= 0 && pimpl->elastic_shrink(keep_bytes, err);
}

bool llama_moe_cache::elastic_shrink_in_graph(int64_t keep_bytes, int64_t & gave, int64_t & safe_slots, std::string & err) {
    gave       = 0;
    safe_slots = 0;
    return pimpl->elastic_group < 0 || pimpl->elastic_shrink_in_graph(keep_bytes, gave, safe_slots, err);
}

bool llama_moe_cache::elastic_grow(size_t want_bytes, std::string & err) {
    return pimpl->elastic_group < 0 || pimpl->elastic_grow(want_bytes, err);
}

bool llama_moe_cache::elastic_settle(size_t want_bytes, std::string & err) {
    return pimpl->elastic_group < 0 || pimpl->elastic_settle(want_bytes, err);
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // the ring views are those of this layer only
    pimpl->stream_views.clear();
    pimpl->stream_scales.clear();

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        // prefill streaming: the matmuls read the layer's experts from a ring of cache slots, in expert order, filled
        // on a second stream (in place: the cached ones from their own slots); otherwise the scheduler copies the
        // host experts for the matmuls
        if (ggml_tensor * ids = pimpl->build_stream(g, layer, selected_experts)) {
            llama_moe_cache_lookup res;
            res.il     = il;
            res.slots  = ids;
            res.stream = true;
            return res;
        }
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    // hosted MoE: the device looks the slots up in its residency table and a host thread computes the misses meanwhile,
    // so the layer needs no split; layers computed twice in one graph (loop passes) keep the slot map, the protocol
    // counts one publish per layer and graph
    llama_moe_host * host = pimpl->host.get();
    const ggml_tensor * x = layer.cur;
    if (host != nullptr && layer.host_ok && cpu_part && host->layer_ok(il) &&
            pimpl->groups[pimpl->layers[il].ig].id == pimpl->host_device &&
            selected_experts->ne[1] <= llama_moe_host::max_tokens && selected_experts->ne[0] <= host->n_used_max() &&
            selected_experts->type == GGML_TYPE_I32 && selected_experts->nb[0] == sizeof(int32_t) &&
            x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(x) && x->ne[0] == host->desc()->n_embd &&
            x->ne[1] == selected_experts->ne[1] && x->ne[2] == 1 && x->ne[3] == 1) {
        bool seen = false;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf) && !seen; ++i) {
            const ggml_tensor * node = ggml_graph_node(g.gf, i);
            seen = node->op == GGML_OP_MOE_HOST && ((const int32_t *) node->op_params)[1] == il;
        }
        if (!seen) {
            ggml_tensor * res = host->res();
            ggml_tensor * row = ggml_view_1d(ctx0, res, res->ne[0], il*res->nb[1]);
            // a miss reads the group's last slot, whose result the gather replaces: with the elastic KV (round B) the
            // first slots may have no memory, the last always has (every shrink keeps the floor, a suffix of the slots)
            const int32_t miss_slot = pimpl->groups[pimpl->layers[il].ig].n_slots - 1;
            ggml_tensor * pub = ggml_moe_host_publish(ctx0, layer.cur, selected_experts, row, host->desc(), il, miss_slot);
            if (ggml_backend_supports_op(pimpl->backend(il), pub)) {
                ggml_backend_sched_set_tensor_backend(g.sched, pub, pimpl->backend(il));
                g.cb(pub, "ffn_moe_publish", il);
                pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
                ggml_build_forward_expand(g.gf, pub);
                // plane 0: the slots
                ggml_tensor * slots = ggml_view_2d(ctx0, pub, pub->ne[0], pub->ne[1], pub->nb[1], 0);
                return { il, slots, nullptr, pub };
            }
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.stream) {
        // prefill streaming: the down matmul is the layer's last read of its ring entry
        experts = ggml_moe_host_stream_done(g.ctx0, experts, &pimpl->stream_desc, lookup.il);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_streamed", lookup.il);
        return experts;
    }
    if (lookup.pub != nullptr) {
        // hosted MoE: the rows of the misses come from the host thread
        if (!ggml_is_contiguous(experts)) {
            experts = ggml_cont(g.ctx0, experts);
        }
        experts = ggml_moe_host_gather(g.ctx0, lookup.pub, experts, pimpl->host->desc(), lookup.il);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_hosted", lookup.il);
        return experts;
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

void llama_moe_cache::hosted_begin(ggml_cgraph * gf) {
    pimpl->hosted_begin(gf);
}

void llama_moe_cache::hosted_reuse() {
    pimpl->hosted_reuse();
}

void llama_moe_cache::hosted_wait() {
    pimpl->hosted_wait();
}

void llama_moe_cache::hosted_cancel() {
    if (pimpl->host) {
        pimpl->host->cancel();
    }
}

void llama_moe_cache::hosted_end() {
    pimpl->hosted_end();
}

void llama_moe_cache::usage_save() {
    pimpl->tier_usage_saved    = pimpl->tier_usage;
    pimpl->tier_rows_saved     = pimpl->n_tier_rows;
    pimpl->tier_hit_rows_saved = pimpl->n_tier_hit_rows;
    pimpl->tier_saved          = true;
}

void llama_moe_cache::usage_restore() {
    if (!pimpl->tier_saved) {
        return;
    }
    pimpl->tier_usage      = pimpl->tier_usage_saved;
    pimpl->n_tier_rows     = pimpl->tier_rows_saved;
    pimpl->n_tier_hit_rows = pimpl->tier_hit_rows_saved;
    pimpl->tier_saved      = false;
}

void llama_moe_cache::stream_begin(ggml_cgraph * gf) {
    pimpl->stream_begin(gf);
}

int64_t llama_moe_cache::lm_stream_min() const {
    return pimpl->stream ? pimpl->stream_min : 0;
}

ggml_tensor * llama_moe_cache::lm_begin(int64_t width, int64_t rows, int64_t n_pieces) {
    return pimpl->lm_begin(width, rows, n_pieces);
}

void llama_moe_cache::lm_piece(int32_t group, uint32_t piece) {
    pimpl->lm_gi = group;
    pimpl->lm_k  = piece;
}

ggml_backend_buffer_type_t llama_moe_cache::pp_buft() const {
    const int32_t ig = pimpl->stream ? pimpl->pp_group() : -1;
    return ig >= 0 ? pimpl->devices[pimpl->groups[ig].id].buft : nullptr;
}

size_t llama_moe_cache::pp_lendable() const {
    return pimpl->pp_lendable();
}

void * llama_moe_cache::pp_lend(size_t bytes) {
    return pimpl->pp_lend(bytes);
}

void llama_moe_cache::pp_end() {
    pimpl->pp_end();
}

void llama_moe_cache::pp_pause() {
    pimpl->pp_pause();
}

void llama_moe_cache::pp_stats(size_t & lends, size_t & grown, size_t & batches, size_t & refilled) const {
    lends    = pimpl->n_pp_lends;
    grown    = pimpl->n_pp_grown;
    batches  = pimpl->n_pp_batches;
    refilled = pimpl->n_pp_refilled;
}

void llama_moe_cache::lm_end() {
    pimpl->lm_on = false;
    pimpl->lm_gi = 0;
    pimpl->lm_k  = 0;
    // the next batch streams with the default ring of two unless it is layer-major too (lm_begin sets 2g again)
    pimpl->stream_n_buf = 2;
}

bool llama_moe_cache::stream_totals(uint64_t & bytes_up, uint64_t & bytes_moved, uint64_t & n_graphs) const {
    if (!pimpl->stream) {
        return false;
    }
    bytes_up    = pimpl->stream->bytes_up.load();
    bytes_moved = pimpl->stream->bytes_moved.load();
    n_graphs    = pimpl->stream->n_graphs;
    return true;
}

ggml_tensor * llama_moe_cache::get_stream_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_stream_scales(w, kind);
}

ggml_tensor * llama_moe_cache::get_stream_weight(const ggml_tensor * w) const {
    return pimpl->get_stream_weight(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t src_offset, size_t dst_offset, size_t size) {
    if (!pimpl->reader) {
        return false;
    }
    pimpl->uploads.push_back({ dst, dst_offset, (const uint8_t *) w->data + src_offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->elastic_group >= 0) {
        res[pimpl->devices[pimpl->groups[pimpl->elastic_group].id].buft] += pimpl->elastic_arena.mapped_bytes();
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}
