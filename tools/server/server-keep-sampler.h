// Round M of the Basalt port (the decode step): LLAMA_SERVER_KEEP_SAMPLER=1. Basalt's server keeps a session's verify
// graphs from one request to the next (src/models/qwen4exp/decode/verify/capture.cpp recaptures a window's graph only
// when its session changes). Here a backend-sampled request made a new sampler chain and attached it to the target
// context (llama_set_sampler), and the slot's reset detached it again: each attach and detach asks the context for a
// scheduler reserve, which drops every kept graph (the verify graphs of LLAMA_SHAPE_GRAPHS), and the new chain's
// pointer fails the reuse check of every graph that samples. With the switch, a request whose sampling parameters
// equal the slot's last request's (no grammar, no reasoning budget: their samplers hold state a reset does not
// rebuild) keeps the slot's sampler, reset as the start of every request resets it; the slot's reset leaves it
// attached, and llama_set_sampler takes the same chain again without a reserve. Written for the fork by an AI agent
// (Claude Opus 5.5).
#pragma once

#include "common.h"
#include "llama.h"
#include "sampling.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// the switch, read once (server_slot's reset reads it too)
inline bool server_keep_sampler_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_KEEP_SAMPLER");
        return e != nullptr && *e != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
}

struct server_keep_sampler {
    struct last_t {
        const common_sampler * smpl = nullptr; // the sampler made for the slot's last request, attached when backend
        common_params_sampling params;
        bool backend = false;
    };
    std::vector<last_t> last;
    uint64_t n_kept = 0;
    uint64_t n_made = 0;

    void init(size_t n_slots) {
        last.assign(n_slots, {});
        // stderr: the job's checks read the library's lines and the server's in one stream
        if (server_keep_sampler_on()) {
            fprintf(stderr, "server: keep sampler: ON (a request with the slot's last sampling keeps its backend "
                "sampler, reset; no reserve)\n");
        } else {
            fprintf(stderr, "server: keep sampler: OFF (LLAMA_SERVER_KEEP_SAMPLER unset)\n");
        }
        fflush(stderr);
    }

    static bool same_bias(const std::vector<llama_logit_bias> & a, const std::vector<llama_logit_bias> & b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].token != b[i].token || memcmp(&a[i].bias, &b[i].bias, sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    }

    // the parameters a sampler without grammar and reasoning budget is made from (common_sampler_init)
    static bool same(const common_params_sampling & a, const common_params_sampling & b) {
        auto feq = [](float x, float y) { return memcmp(&x, &y, sizeof(float)) == 0; };
        return a.seed == b.seed && a.n_prev == b.n_prev && a.n_probs == b.n_probs && a.min_keep == b.min_keep &&
            a.top_k == b.top_k && feq(a.top_p, b.top_p) && feq(a.min_p, b.min_p) &&
            feq(a.xtc_probability, b.xtc_probability) && feq(a.xtc_threshold, b.xtc_threshold) &&
            feq(a.typ_p, b.typ_p) && feq(a.temp, b.temp) && feq(a.dynatemp_range, b.dynatemp_range) &&
            feq(a.dynatemp_exponent, b.dynatemp_exponent) && a.penalty_last_n == b.penalty_last_n &&
            feq(a.penalty_repeat, b.penalty_repeat) && feq(a.penalty_freq, b.penalty_freq) &&
            feq(a.penalty_present, b.penalty_present) && feq(a.dry_multiplier, b.dry_multiplier) &&
            feq(a.dry_base, b.dry_base) && a.dry_allowed_length == b.dry_allowed_length &&
            a.dry_penalty_last_n == b.dry_penalty_last_n && feq(a.adaptive_target, b.adaptive_target) &&
            feq(a.adaptive_decay, b.adaptive_decay) && a.mirostat == b.mirostat &&
            feq(a.top_n_sigma, b.top_n_sigma) && feq(a.mirostat_tau, b.mirostat_tau) &&
            feq(a.mirostat_eta, b.mirostat_eta) && a.ignore_eos == b.ignore_eos && a.no_perf == b.no_perf &&
            a.dry_sequence_breakers == b.dry_sequence_breakers && a.samplers == b.samplers &&
            a.preserved_tokens == b.preserved_tokens && same_bias(a.logit_bias, b.logit_bias) &&
            same_bias(a.logit_bias_eog, b.logit_bias_eog) && a.backend_sampling == b.backend_sampling;
    }

    // a sampler a reset brings back to what common_sampler_init makes: no grammar, no reasoning budget, and a seed
    // that a reset draws again (the chain's dist reseeds from it; the sampler's own draw generator is not reseeded,
    // which only a fixed seed with a non-greedy chain could tell)
    static bool resettable(const common_params_sampling & p) {
        const bool rbudget = !p.reasoning_budget_start.empty() && !p.reasoning_budget_end.empty() &&
            (p.grammar_lazy || p.reasoning_budget_tokens >= 0 || p.reasoning_control);
        return common_grammar_value(p.grammar).empty() && !p.grammar_lazy && p.grammar_triggers.empty() &&
            !rbudget && (p.seed == LLAMA_DEFAULT_SEED || p.temp <= 0.0f);
    }

    // whether slot `id` keeps `smpl` for a request with `p` that would sample on the backend
    bool keep(size_t id, const common_sampler * smpl, const common_params_sampling & p, bool backend) const {
        if (!server_keep_sampler_on() || id >= last.size() || smpl == nullptr || !backend) {
            return false;
        }
        const auto & l = last[id];
        return l.smpl == smpl && l.backend && resettable(p) && same(l.params, p);
    }

    // before the slot's sampler is freed: the context must not hold it
    void drop(llama_context * ctx, size_t id) {
        if (server_keep_sampler_on() && id < last.size()) {
            llama_set_sampler(ctx, (llama_seq_id) id, nullptr);
            last[id] = {};
        }
    }

    // after the slot's sampler is set up for a request: kept, or made (and attached when backend)
    void done(size_t id, const common_sampler * smpl, const common_params_sampling & p, bool backend, bool kept) {
        if (!server_keep_sampler_on() || id >= last.size()) {
            return;
        }
        if (kept) {
            n_kept++;
        } else {
            n_made++;
            last[id].smpl    = smpl;
            last[id].params  = p;
            last[id].backend = backend;
        }
        fprintf(stderr, "server: keep sampler: slot %zu %s (%llu kept, %llu made)\n", id, kept ? "kept" : "made",
            (unsigned long long) n_kept, (unsigned long long) n_made);
        fflush(stderr);
    }
};
