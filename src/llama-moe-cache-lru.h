#pragma once

// the MoE cache's residency table (one per group of layers), out of llama-moe-cache.cpp so that the CPU tests
// (tests/test-moe-cache-loan.cpp) can drive it without a model or a device

#include "ggml.h"

// Basalt's rules for a prompt's loan of cache slots (src/basalt/PORTED.md, round K, design d)
#include "basalt/src/models/qwen4exp/serve/loan_moves.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// in a namespace of its own (review of round K, M10): the includers say which names they use
namespace llama_moe {

namespace loan = basalt::models::qwen4exp::serve;

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert
    int32_t lent0    = 0;         // prefill streaming: slots [lent0, lent0 + n_lent) are lent out (see lend)
    int32_t n_lent   = 0;
    int32_t n_retired = 0;        // round B (llama-elastic.h): slots [0, n_retired) have no memory, the elastic KV took it

    // the entries (key, slot) the last lend() took out of the cache, for refill()
    std::vector<loan::LentEntry> lent;

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    // for the learned profile (--moe-cache-profile-save): tokens of the layer's lookups and tokens that selected the
    // expert, so a share is per token as in a ranking and in steady_crf (a lookup of T tokens advances the clock by T)
    std::vector<int64_t> n_tok;    // [n_layer]
    std::vector<int64_t> n_picked; // [n_layer*n_expert]

    // the layers whose slot map changed since the hosted MoE's last residency (it rebuilds and uploads only those), and
    // a count of the changes (a ranking made ahead is taken only if the maps it read are unchanged); a miss sent to a
    // zero slot is not a change: its residency stays "not cached"
    std::vector<uint8_t> layer_dirty; // [n_layer]
    uint64_t gen = 0;

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        n_tok.assign(n_layer, 0);
        n_picked.assign((size_t) n_layer*n_expert, 0);
        seen.assign(n_expert, 0);
        layer_dirty.assign(n_layer, 1);
        gen++;
    }

    // the slot map of layer il changed
    void touch(int32_t il) {
        layer_dirty[il] = 1;
        gen++;
    }

    // the CRF that an expert selected with probability p by each lookup converges to
    static float steady_crf(float p) {
        return p/(1.0f - std::exp2(-1.0f/crf_half_life));
    }

    // a warm start: put key in the next empty slot with the CRF its profile frequency p predicts, as if used at clock 0
    // call in order of increasing p, so the most used experts end at the most recently used end of their lists
    int32_t place(int32_t key, float p) {
        GGML_ASSERT(n_retired + n_filled < n_slots);
        const int32_t s = n_retired + n_filled++;
        GGML_ASSERT(key_of[s] < 0);
        crf[key]      = std::max(1.0f, steady_crf(p));
        last_use[key] = 0;
        key_of[s]     = key;
        slot_map[key_layer(key)][key_expert(key)] = s;
        touch(key_layer(key));
        move(s, class_of(key));
        return s;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // take slot s out of its list, so that victim() never picks it
    void unlink(int32_t s) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = -1;
    }

    // prefill streaming: lend slots [s0, s1) out of the cache; their experts leave it and victim() skips the slots
    void lend(int32_t s0, int32_t s1) {
        GGML_ASSERT(n_lent == 0 && n_retired <= s0 && s0 <= s1 && s1 <= n_slots);
        lent.clear();
        for (int32_t s = s0; s < s1; ++s) {
            if (key_of[s] >= 0) {
                lent.push_back({ key_of[s], s });
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                touch(key_layer(key_of[s]));
                key_of[s] = -1;
                n_filled--;
            }
            unlink(s);
        }
        lent0  = s0;
        n_lent = s1 - s0;
    }

    // the lent slots come back empty, at the least recently used end of list 0, so the next misses fill them first
    void give_back() {
        for (int32_t s = lent0 + n_lent - 1; s >= lent0; --s) {
            prev[s] = -1;
            next[s] = head[0];
            if (head[0] >= 0) {
                prev[head[0]] = s;
            } else {
                tail[0] = s;
            }
            head[0]    = s;
            list_of[s] = 0;
        }
        n_lent = 0;
    }

    // the slots that can hold an expert now
    int32_t live() const {
        return n_slots - n_retired;
    }

    // round B: the first k slots lose their memory to the elastic KV; their experts leave the cache (out gets each
    // entry, for restore's refill) and victim() never picks the slots
    void retire(int32_t k, std::vector<loan::LentEntry> & out) {
        // a loan out holds the last slots: the retired ones stay below it
        GGML_ASSERT(n_retired <= k && k <= n_slots && (n_lent == 0 || k <= lent0));
        for (int32_t s = n_retired; s < k; ++s) {
            if (key_of[s] >= 0) {
                out.push_back({ key_of[s], s });
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                touch(key_layer(key_of[s]));
                key_of[s] = -1;
                n_filled--;
            }
            unlink(s);
        }
        n_retired = k;
    }

    // round B: slots [k, n_retired) have memory again; they come back empty at the least recently used end of list 0,
    // so the next misses (or the caller's refill) fill them first
    void restore(int32_t k) {
        GGML_ASSERT(0 <= k && k <= n_retired);
        for (int32_t s = n_retired - 1; s >= k; --s) {
            prev[s] = -1;
            next[s] = head[0];
            if (head[0] >= 0) {
                prev[head[0]] = s;
            } else {
                tail[0] = s;
            }
            head[0]    = s;
            list_of[s] = 0;
        }
        n_retired = k;
    }

    // round B: an empty slot s gets key (the regrow's refill: the expert the slot held, or another one); false if the
    // expert is cached already or the slot is not empty
    bool put(int32_t s, int32_t key) {
        int32_t * sm = slot_map[key_layer(key)];
        if (s < n_retired || s >= n_slots || key_of[s] >= 0 || sm == nullptr || sm[key_expert(key)] < n_slots) {
            return false;
        }
        key_of[s] = key;
        sm[key_expert(key)] = s;
        touch(key_layer(key));
        n_filled++;
        move(s, class_of(key));
        return true;
    }

    // a warm start into a cache in use (the elastic order backs most slots after the first decodes ran on the floor's):
    // the empty slot s gets key with at least the CRF its profile frequency p predicts; false as in put
    bool place_at(int32_t s, int32_t key, float p) {
        const int32_t * sm = slot_map[key_layer(key)];
        if (s < n_retired || s >= n_slots || key_of[s] >= 0 || sm == nullptr || sm[key_expert(key)] < n_slots) {
            return false;
        }
        crf[key]      = std::max(crf[key], std::max(1.0f, steady_crf(p)));
        last_use[key] = std::max<int64_t>(last_use[key], 0);
        return put(s, key);
    }

    // design d, before lend(first, n_slots): the experts in [first, n_slots) that their layers used lately trade places
    // with less-used experts of the same layer below first (Basalt's plan_routed_trades, one layer at a time, with the
    // decayed CRF as the recent routing, or the caller's use_of [n_layer*n_expert] when given: the adaptive tier's
    // routed counts, as its decode windows run no plan() and the CRF holds only the prompts' routing; every expert has
    // its copy in host memory, and no loan is out). The table takes the trades at once: the caller copies each hot
    // expert's bytes from slot `from` to slot `to` before the lend. The cold expert needs no copy, its new slot is lent
    // and refill() brings it back after the prompt.
    void trade_before_lend(int32_t first, std::vector<loan::RoutedTrade> & out, const float * use_of = nullptr) {
        GGML_ASSERT(n_lent == 0 && 0 <= first && first <= n_slots);
        out.clear();
        std::vector<float>   use(n_expert);
        std::vector<int32_t> slot(n_expert);
        const std::vector<uint8_t> in_ram(n_expert, 1);
        for (int32_t il = 0; il < (int32_t) slot_map.size(); ++il) {
            int32_t * sm = slot_map[il];
            if (sm == nullptr) {
                continue;
            }
            bool any = false;
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t key = make_key(il, e);
                slot[e] = sm[e] < n_slots ? sm[e] : -1;
                use[e]  = use_of != nullptr ? use_of[key] : last_use[key] >= 0 ? decayed_crf(il, key) : 0.0f;
                any = any || slot[e] >= first;
            }
            if (!any) {
                continue;
            }
            const size_t n0 = out.size();
            loan::plan_routed_trades(use.data(), slot.data(), in_ram.data(), nullptr, n_expert, first, out);
            for (size_t i = n0; i < out.size(); ++i) {
                const loan::RoutedTrade & t = out[i];
                const int32_t kh = make_key(il, t.hot);
                const int32_t kc = make_key(il, t.cold);
                key_of[t.to]   = kh;
                key_of[t.from] = kc;
                sm[t.hot]  = t.to;
                sm[t.cold] = t.from;
                touch(il);
                move(t.to,   class_of(kh));
                move(t.from, class_of(kc));
            }
        }
    }

    // design d, after give_back(): the entries the last lend() took go back into their slots, in Basalt's order for a
    // loan's return (order_loan_return: the routing histogram, then the profile rank; the fork ranks by the decayed
    // CRF, or by the caller's use_of and then prof [n_layer*n_expert] when given: the adaptive tier's routed counts and
    // its profile rank, see trade_before_lend; so the most used experts come back first). An entry whose expert entered
    // another slot during the loan, or whose slot holds an expert again, is skipped. Returns the entries put back, in
    // that order, for the caller's uploads: in batches of loan::kLoanReturnBatch, each slot readable once its batch has
    // landed, as Basalt publishes a loan's return.
    std::vector<loan::LentEntry> refill(const float * use_of = nullptr, const int32_t * prof = nullptr) {
        GGML_ASSERT(n_lent == 0);
        std::vector<loan::LentEntry> entries;
        entries.swap(lent);
        if (entries.empty()) {
            return entries;
        }
        std::vector<std::pair<float, int32_t>> by_use;
        by_use.reserve(entries.size());
        for (const auto & x : entries) {
            const float u = use_of != nullptr ? use_of[x.first] : decayed_crf(key_layer(x.first), x.first);
            by_use.emplace_back(u, x.first);
        }
        std::sort(by_use.begin(), by_use.end(), [&](const auto & a, const auto & b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            const int32_t pa = prof != nullptr ? prof[a.second] : 0;
            const int32_t pb = prof != nullptr ? prof[b.second] : 0;
            return pa != pb ? pa < pb : a.second < b.second;
        });
        std::vector<int32_t> rank(crf.size(), INT32_MAX);
        for (size_t i = 0; i < by_use.size(); ++i) {
            rank[by_use[i].second] = (int32_t) i;
        }
        loan::order_loan_return(entries, {}, rank);

        size_t kept = 0;
        for (const auto & x : entries) {
            const int32_t key = x.first;
            const int32_t s   = x.second;
            int32_t * sm = slot_map[key_layer(key)];
            if (s < n_retired || s >= n_slots || key_of[s] >= 0 || sm == nullptr || sm[key_expert(key)] < n_slots) {
                continue; // retired meanwhile (round B), refilled, or cached elsewhere
            }
            key_of[s] = key;
            sm[key_expert(key)] = s;
            touch(key_layer(key));
            n_filled++;
            move(s, class_of(key));
            entries[kept++] = x;
        }
        entries.resize(kept);
        return entries;
    }

    // Basalt's cache_slots_for (serve/loans.cpp) for slots of one size: the slots that need bytes take
    static int64_t slots_for_bytes(uint64_t need, uint64_t slot_bytes) {
        GGML_ASSERT(slot_bytes > 0);
        return need == 0 ? 0 : (int64_t) ((need - 1)/slot_bytes + 1);
    }

    // design d, the size of a loan (Basalt's QfnEngine::loan_plan, serve/memory.cpp, without its auto mode): the largest
    // chunk from chunk_full down, halved on the 256-token grid, whose slots_for(chunk) slots leave at least min_live of
    // the live slots in the cache (Basalt keeps 128). Returns the loan's first slot (it lends [first, live)) and sets
    // chunk; -1 and chunk 0 when not even 256 tokens fit, where Basalt lends what it can and leaves the refusal to its
    // caller.
    template <typename F>
    static int32_t loan_first(int64_t & chunk, int64_t chunk_full, int32_t live, int32_t min_live, F && slots_for) {
        const auto fits = [&](int64_t c) {
            const int64_t k = slots_for(c);
            return k > 0 && k + min_live <= live;
        };
        int64_t c = chunk_full;
        while (c > 256 && !fits(c)) {
            c = std::max<int64_t>(256, c/2/256*256);
        }
        if (!fits(c)) {
            chunk = 0;
            return -1;
        }
        chunk = c;
        return (int32_t) (live - slots_for(c));
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    // a CRF below 1 is class 0: the experts the adaptive tier places (its decode windows run no plan(), so their CRF
    // stays 0, whose log2 is -inf) reach the loan's refill and trades, which read the class list at this index
    int class_of(int32_t key) const {
        return crf[key] >= 1.0f ? std::min(n_class - 1, (int) std::log2(crf[key])) : 0;
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) (n_slots - n_lent - n_retired)) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        n_tok[il] += n_tokens;
        for (size_t i = 0; i < n_ids; ++i) {
            n_picked[make_key(il, ids[i])]++;
        }
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                touch(key_layer(key_of[s]));
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            touch(il);
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

} // namespace llama_moe
