// fork (round M of the Basalt port): the inputs of ggml_qsa_select as the qwen4exp graph builds them
// (llama_memory_hybrid_idx_context::set_input_kpool with LLAMA_QSA_IDS), for tests: the ubatch's sequences, their pools
// numbered together, each token among the newest cells of its sequence. Queries and pooled keys are integers in
// [-2, 2], so a scorer that rounds them to BF16 sums them exactly and the selection does not depend on the scorer.
// Used by tests/test-qsa-select.cpp and tests/test-backend-ops.cpp. Written by an AI agent (Claude Opus 5.5).
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

struct qsa_select_problem {
    int64_t idx_dim = 128, n_head = 4, kpool = 4, top_k = 2048, n_list = 2304;
    int64_t n_kv = 0, n_pool = 0, n_pool_real = 0, n_tokens = 0;
    std::vector<float>   q;          // [idx_dim, n_head, n_tokens]
    std::vector<float>   pooled;     // [idx_dim, n_pool]
    std::vector<float>   range;      // [2, n_tokens]
    std::vector<int32_t> pool_idxs;  // [kpool, n_pool]
    std::vector<int32_t> tail_idxs;  // [kpool - 1, n_tokens]
};

// seq_cells: the cells of each sequence of the ubatch; tok: its newest `tok` cells are the ubatch's tokens, the
// sequences' tokens interleaved; hole: every 5th token whose tail has 3 cells misses the middle one (a position without
// a cell, which set_input_kpool writes as n_kv)
inline qsa_select_problem qsa_select_make(const std::vector<int64_t> & seq_cells, int64_t tok, uint32_t seed, bool hole) {
    qsa_select_problem p;
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> val(-2, 2);

    const int64_t n_cells = std::accumulate(seq_cells.begin(), seq_cells.end(), (int64_t) 0);
    p.n_kv = n_cells + 37; // a few slots no sequence holds

    // each sequence's cells, by rank, in slots of a shuffled cache
    std::vector<int32_t> slot(p.n_kv);
    std::iota(slot.begin(), slot.end(), 0);
    std::shuffle(slot.begin(), slot.end(), gen);
    std::vector<int64_t> cell0(seq_cells.size()), pool0(seq_cells.size());
    for (size_t s = 0, c = 0, b = 0; s < seq_cells.size(); ++s) {
        cell0[s] = (int64_t) c;
        pool0[s] = (int64_t) b;
        c += seq_cells[s];
        b += seq_cells[s]/p.kpool;
    }
    auto cell_of = [&](size_t s, int64_t rank) { return slot[cell0[s] + rank]; };

    p.n_pool_real = 0;
    for (const int64_t n : seq_cells) {
        p.n_pool_real += n/p.kpool;
    }
    p.n_pool = std::max<int64_t>(64, (p.n_pool_real + 1 + 63)/64*64);
    p.pool_idxs.assign(p.kpool*p.n_pool, (int32_t) p.n_kv);
    for (size_t s = 0; s < seq_cells.size(); ++s) {
        for (int64_t j = 0; j < seq_cells[s]/p.kpool; ++j) {
            for (int64_t k = 0; k < p.kpool; ++k) {
                p.pool_idxs[(pool0[s] + j)*p.kpool + k] = cell_of(s, j*p.kpool + k);
            }
        }
    }
    p.pooled.resize(p.idx_dim*p.n_pool);
    for (float & v : p.pooled) {
        v = (float) val(gen);
    }

    p.n_tokens = tok*(int64_t) seq_cells.size();
    p.range.resize(2*p.n_tokens);
    p.tail_idxs.assign((p.kpool - 1)*p.n_tokens, (int32_t) p.n_kv);
    for (int64_t i = 0, t = 0; i < tok; ++i) {
        for (size_t s = 0; s < seq_cells.size(); ++s, ++t) {
            const int64_t rank = seq_cells[s] - tok + i;
            const int64_t nv   = (rank + 1)/p.kpool;
            const int64_t nt   = (rank + 1)%p.kpool;
            p.range[2*t + 0] = (float) pool0[s] + 0.5f*((float) nv - 1.0f);
            p.range[2*t + 1] = (float) nv;
            for (int64_t k = 0; k < nt; ++k) {
                p.tail_idxs[t*(p.kpool - 1) + k] = cell_of(s, rank - k);
            }
            if (hole && nt == 3 && t % 5 == 2) {
                p.tail_idxs[t*(p.kpool - 1) + 1] = (int32_t) p.n_kv;
            }
        }
    }
    p.q.resize(p.idx_dim*p.n_head*p.n_tokens);
    for (float & v : p.q) {
        v = (float) val(gen);
    }
    return p;
}
