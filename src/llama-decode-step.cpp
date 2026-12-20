// Round M of the Basalt port (the decode step), see llama-decode-step.h. Written for the fork by an AI agent
// (Claude Opus 5.5).

#include "llama-decode-step.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

struct decode_grid_state {
    uint32_t cells = 0;      // 0: off
    const char * why = "";   // the OFF reason

    std::atomic<uint64_t> n_uses  {0};
    std::atomic<uint64_t> n_wider {0}; // uses padded past the base pad
    std::atomic<uint64_t> n_steps {0};
    std::atomic<uint64_t> n_pool  {0}; // uses on a k-pool count

    // the last KV length per cache (a target's KV, its indexer cache, a drafter's KV, ...)
    std::mutex mtx;
    struct last { const void * owner; uint32_t n_kv; };
    last lasts[16] = {};
    int  n_lasts   = 0;
};

decode_grid_state & grid_state() {
    static decode_grid_state * st = [] {
        auto * s = new decode_grid_state();
        const char * e = getenv("LLAMA_DECODE_KV_GRID");
        if (e == nullptr || *e == '\0') {
            s->why = "LLAMA_DECODE_KV_GRID unset: the 256-cell pad";
        } else {
            const long v = atol(e);
            if (v <= 256) {
                s->why = "LLAMA_DECODE_KV_GRID <= 256: the 256-cell pad";
            } else {
                s->cells = (uint32_t) GGML_PAD((uint64_t) std::min<long>(v, 1L << 24), 256);
            }
        }
        return s;
    }();
    return *st;
}

bool is_pow2(uint64_t n) {
    return n != 0 && (n & (n - 1)) == 0;
}

}

uint32_t llama_decode_kv_grid(uint32_t n_tokens) {
    const auto & st = grid_state();
    return n_tokens > 0 && n_tokens <= LLAMA_DECODE_KV_GRID_TOKENS ? st.cells : 0;
}

uint32_t llama_decode_kv_grid_pad(uint32_t n, uint32_t g_min, uint32_t g_max, uint32_t cap) {
    if (g_max == 0 || g_min == 0) {
        return n;
    }
    uint32_t g = g_min;
    while (g < g_max && 2ull*g <= n / LLAMA_DECODE_KV_GRID_FRACTION) {
        g *= 2;
    }
    g = std::min(g, g_max); // g_max (the switch's cells, a multiple of 256) need not be a power of two
    const uint64_t p = ((uint64_t) n + g - 1) / g * g;
    return std::max<uint32_t>(n, (uint32_t) std::min<uint64_t>(p, cap));
}

void llama_decode_kv_grid_count(const void * owner, uint32_t n_kv, bool wider, bool pool) {
    auto & st = grid_state();
    st.n_uses.fetch_add(1, std::memory_order_relaxed);
    if (wider) {
        st.n_wider.fetch_add(1, std::memory_order_relaxed);
    }
    if (pool && is_pow2(st.n_pool.fetch_add(1, std::memory_order_relaxed) + 1)) {
        llama_decode_step_report(false);
    }

    bool step = false;
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        int i = 0;
        while (i < st.n_lasts && st.lasts[i].owner != owner) {
            ++i;
        }
        if (i == st.n_lasts) {
            if (st.n_lasts < (int) (sizeof(st.lasts)/sizeof(st.lasts[0]))) {
                st.lasts[st.n_lasts++] = { owner, n_kv };
            }
            step = true;
        } else if (st.lasts[i].n_kv != n_kv) {
            st.lasts[i].n_kv = n_kv;
            step = true;
        }
    }
    if (step) {
        const uint64_t n = st.n_steps.fetch_add(1, std::memory_order_relaxed) + 1;
        if (is_pow2(n)) {
            llama_decode_step_report(false);
        }
    }
}

void llama_decode_step_announce() {
    static std::once_flag once;
    std::call_once(once, [] {
        const auto & st = grid_state();
        // stderr: a server's log hides the library's info lines
        if (st.cells > 0) {
            fprintf(stderr, "llama_decode_step: KV grid: ON (at most %u cells: the KV lengths of a ubatch of up to %u "
                "tokens padded to the largest power-of-two multiple of 256 within 1/%u of the length, not to 256)\n",
                st.cells, LLAMA_DECODE_KV_GRID_TOKENS, LLAMA_DECODE_KV_GRID_FRACTION);
        } else {
            fprintf(stderr, "llama_decode_step: KV grid: OFF (%s)\n", st.why);
        }
        fflush(stderr);
    });
}

void llama_decode_step_report(bool at_exit) {
    const auto & st = grid_state();
    if (st.cells == 0) {
        return;
    }
    // the counters are the process's: the first context's destructor prints them
    static std::atomic<bool> exit_done {false};
    if (at_exit && exit_done.exchange(true)) {
        return;
    }
    fprintf(stderr, "llama_decode_step: KV grid: %llu uses, %llu wider than the base pad, %llu steps, %llu on a k-pool "
        "count%s\n", (unsigned long long) st.n_uses.load(), (unsigned long long) st.n_wider.load(),
        (unsigned long long) st.n_steps.load(), (unsigned long long) st.n_pool.load(), at_exit ? " (at exit)" : "");
    fflush(stderr);
}
