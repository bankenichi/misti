// fork (round M of the Basalt port): ggml_qsa_select, Basalt's QSA prompt selection, on the CPU backend against a
// brute force written from Basalt's rule (models/qwen4exp/kernels/qsa_topk_part.cu) in the token's own numbering:
// only its own pools are scored (exactly, in integers), its width is min(own cells, top_k + 3), the best
// ceil((width - tail)/4) blocks are kept (ties to the lower block) and the worst kept one gives its first cells, then
// the tail. The op numbers the pools of all sequences of the ubatch together and scores the others' -inf; both must
// give the same cells in the same order (the op's -1 entries left out). The kept cells are also held against the cell-ids
// chain's rule (build_qsa_ids: the top 512 whole blocks and the tail): the chain's cells are all kept, and the op adds
// at most 3 cells, all of one block. The mask form: 0 for a cell, -inf for -1.
// Written by an AI agent (Claude Opus 5.5).
#include "ggml.h"
#include "ggml-cpu.h"

#include "test-qsa-select-problem.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

namespace {

// the token's own pools and tail, as set_input_kpool describes them
struct token_view {
    int64_t p0, nv, n_tail;
};

token_view view_of(const qsa_select_problem & p, int64_t t) {
    token_view v;
    v.nv = (int64_t) std::lrint(p.range[2*t + 1]);
    v.p0 = (int64_t) std::lrint(p.range[2*t + 0] - 0.5*((double) v.nv - 1.0));
    v.n_tail = 0;
    for (int64_t k = 0; k < p.kpool - 1; ++k) {
        const int32_t c = p.tail_idxs[t*(p.kpool - 1) + k];
        if (c >= 0 && c < p.n_kv) {
            v.n_tail = k + 1;
        }
    }
    return v;
}

int64_t score_of(const qsa_select_problem & p, int64_t t, int64_t b) {
    int64_t s = 0;
    for (int64_t h = 0; h < p.n_head; ++h) {
        int64_t d = 0;
        for (int64_t i = 0; i < p.idx_dim; ++i) {
            d += (int64_t) p.q[(t*p.n_head + h)*p.idx_dim + i]*(int64_t) p.pooled[b*p.idx_dim + i];
        }
        s += d > 0 ? d : 0;
    }
    return s;
}

int32_t live(const qsa_select_problem & p, int32_t c) {
    return c >= 0 && c < p.n_kv ? c : -1;
}

// Basalt's rule in the token's own numbering: the cells in order, -1 where a cell is none
std::vector<int32_t> brute(const qsa_select_problem & p, int64_t t, std::vector<int32_t> * chain) {
    const token_view v = view_of(p, t);
    const int64_t n_own = v.nv*p.kpool + v.n_tail;
    const int64_t width = std::min(n_own, p.top_k + p.kpool - 1);
    std::vector<int64_t> blocks; // own block j, all of it unless it is `last`
    int64_t last = -1, last_cells = p.kpool;

    std::vector<std::pair<int64_t, int64_t>> ranked; // (score, j), best first, ties to the lower j
    for (int64_t j = 0; j < v.nv; ++j) {
        ranked.push_back({ score_of(p, t, v.p0 + j), j });
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (n_own <= width) {
        for (int64_t j = 0; j < v.nv; ++j) {
            blocks.push_back(j);
        }
    } else {
        const int64_t from_complete = width - v.n_tail;
        const int64_t K = (from_complete + p.kpool - 1)/p.kpool;
        last_cells = from_complete - (K - 1)*p.kpool;
        for (int64_t i = 0; i < K; ++i) {
            blocks.push_back(ranked[i].second);
        }
        last = ranked[K - 1].second;
        std::sort(blocks.begin(), blocks.end());
    }
    std::vector<int32_t> out;
    for (const int64_t j : blocks) {
        const int64_t nc = j == last ? last_cells : p.kpool;
        for (int64_t k = 0; k < nc; ++k) {
            out.push_back(live(p, p.pool_idxs[(v.p0 + j)*p.kpool + k]));
        }
    }
    for (int64_t r = 0; r < v.n_tail; ++r) {
        out.push_back(live(p, p.tail_idxs[t*(p.kpool - 1) + (v.n_tail - 1 - r)]));
    }
    // the chain's rule: the top min(nv, top_k/kpool) whole blocks and the tail
    if (chain != nullptr) {
        chain->clear();
        const int64_t n_top = std::min<int64_t>(v.nv, p.top_k/p.kpool);
        for (int64_t i = 0; i < n_top; ++i) {
            for (int64_t k = 0; k < p.kpool; ++k) {
                chain->push_back(live(p, p.pool_idxs[(v.p0 + ranked[i].second)*p.kpool + k]));
            }
        }
        for (int64_t k = 0; k < p.kpool - 1; ++k) {
            chain->push_back(live(p, p.tail_idxs[t*(p.kpool - 1) + k]));
        }
    }
    return out;
}

std::vector<int32_t> drop_none(const int32_t * row, int64_t n) {
    std::vector<int32_t> out;
    for (int64_t j = 0; j < n; ++j) {
        if (row[j] >= 0) {
            out.push_back(row[j]);
        }
    }
    return out;
}

// the pool (in the ubatch's numbering) holding a cell, from the pool lists
int64_t pool_of(const qsa_select_problem & p, int32_t c) {
    for (int64_t b = 0; b < p.n_pool_real; ++b) {
        for (int64_t k = 0; k < p.kpool; ++k) {
            if (p.pool_idxs[b*p.kpool + k] == c) {
                return b;
            }
        }
    }
    return -1;
}

bool run(const char * name, const std::vector<int64_t> & seq_cells, int64_t tok, uint32_t seed, int n_threads) {
    const qsa_select_problem p = qsa_select_make(seq_cells, tok, seed, true);

    const size_t mem = 64*ggml_tensor_overhead() + ggml_graph_overhead() +
        (p.q.size() + p.pooled.size() + p.range.size() + p.pool_idxs.size() + p.tail_idxs.size())*4 +
        (size_t) p.n_list*p.n_tokens*(4 + 2) + (1 << 20);
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.idx_dim, p.n_head, p.n_tokens);
    ggml_tensor * pooled = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.idx_dim, 1, p.n_pool);
    ggml_tensor * range  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, p.n_tokens);
    ggml_tensor * pidx   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.kpool, p.n_pool);
    ggml_tensor * tail   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.kpool - 1, p.n_tokens);
    memcpy(q->data, p.q.data(), ggml_nbytes(q));
    memcpy(pooled->data, p.pooled.data(), ggml_nbytes(pooled));
    memcpy(range->data, p.range.data(), ggml_nbytes(range));
    memcpy(pidx->data, p.pool_idxs.data(), ggml_nbytes(pidx));
    memcpy(tail->data, p.tail_idxs.data(), ggml_nbytes(tail));

    ggml_tensor * ids  = ggml_qsa_select(ctx, q, pooled, range, pidx, tail, (int) p.n_kv, (int) p.top_k, (int) p.n_list);
    ggml_tensor * mask = ggml_qsa_select_mask(ctx, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mask);
    if (ggml_graph_compute_with_ctx(ctx, gf, n_threads) != GGML_STATUS_SUCCESS) {
        printf("%s: compute failed\n", name);
        ggml_free(ctx);
        return false;
    }

    int64_t bad_rule = 0, bad_chain = 0, bad_mask = 0, n_partial = 0, n_cells = 0;
    std::vector<int32_t> chain;
    for (int64_t t = 0; t < p.n_tokens; ++t) {
        const int32_t * row = (const int32_t *) ((const char *) ids->data + t*ids->nb[1]);
        const std::vector<int32_t> got  = drop_none(row, p.n_list);
        std::vector<int32_t>       want = brute(p, t, &chain);
        want.erase(std::remove(want.begin(), want.end(), -1), want.end());
        n_cells += (int64_t) got.size();
        if (got != want) {
            if (bad_rule++ < 3) {
                printf("%s: token %lld: %zu cells, the rule gives %zu\n", name, (long long) t, got.size(), want.size());
            }
        }
        // the chain's cells are all kept; the op's others (at most 3) lie in one block
        const std::set<int32_t> got_set(got.begin(), got.end());
        std::set<int32_t> extra = got_set;
        bool covered = true;
        for (const int32_t c : chain) {
            if (c >= 0) {
                covered &= got_set.count(c) > 0;
                extra.erase(c);
            }
        }
        std::set<int64_t> extra_pools;
        for (const int32_t c : extra) {
            extra_pools.insert(pool_of(p, c));
        }
        if (!covered || extra.size() > 3 || extra_pools.size() > 1 || extra_pools.count(-1) > 0) {
            if (bad_chain++ < 3) {
                printf("%s: token %lld: the chain's cells %s, %zu more in %zu pools\n", name, (long long) t,
                    covered ? "kept" : "NOT all kept", extra.size(), extra_pools.size());
            }
        }
        n_partial += extra.empty() ? 0 : 1;
        // the mask
        const ggml_fp16_t * m = (const ggml_fp16_t *) ((const char *) mask->data + t*mask->nb[3]);
        for (int64_t j = 0; j < p.n_list; ++j) {
            const float f = ggml_fp16_to_fp32(m[j]);
            bad_mask += row[j] >= 0 ? f != 0.0f : !(std::isinf(f) && f < 0.0f);
        }
    }
    const bool ok = bad_rule == 0 && bad_chain == 0 && bad_mask == 0;
    printf("%s: %lld tokens, %lld sequences, %lld pools, %lld cells kept, %lld tokens with a partial block: "
        "rule %lld bad, chain %lld bad, mask %lld bad: %s\n", name, (long long) p.n_tokens, (long long) seq_cells.size(),
        (long long) p.n_pool_real, (long long) n_cells, (long long) n_partial, (long long) bad_rule, (long long) bad_chain,
        (long long) bad_mask, ok ? "OK" : "FAIL");
    ggml_free(ctx);
    return ok;
}

} // namespace

int main() {
    const int n_threads = 4;
    bool ok = true;
    ok &= run("one sequence past the top-k", { 9001 }, 40, 0x51e1u, n_threads);
    ok &= run("two sequences", { 3001, 1801 }, 24, 0x51e2u, n_threads);
    ok &= run("a short sequence (all cells)", { 1201 }, 17, 0x51e3u, n_threads);
    ok &= run("three sequences", { 2600, 8193, 400 }, 21, 0x51e4u, n_threads);
    ok &= run("one sequence past a top-k partition", { 70001 }, 33, 0x51e5u, n_threads);
    // fork (round M, the decode step): decode and verify windows, the op LLAMA_QSA_SELECT_DEC builds
    ok &= run("a decode token past the top-k", { 9001 }, 1, 0x51e6u, n_threads);
    ok &= run("a verify window past a top-k partition", { 70001 }, 16, 0x51e7u, n_threads);
    ok &= run("two sequences' decode tokens", { 3001, 8193 }, 1, 0x51e8u, n_threads);
    ok &= run("a short sequence's verify window (all cells)", { 1201 }, 8, 0x51e9u, n_threads);
    printf("%s\n", ok ? "test-qsa-select: OK" : "test-qsa-select: FAIL");
    return ok ? 0 : 1;
}
