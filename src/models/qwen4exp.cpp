#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-host-rows.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <unordered_set>

// the beta and alpha matrices of a GDN layer, views of the merged one where the loader merged them (beta rows first)
static std::pair<ggml_tensor *, ggml_tensor *> qwen4exp_gdn_beta_alpha(ggml_context * ctx, const llama_layer & layer, int64_t h_v) {
    ggml_tensor * cat = layer.ssm_beta_alpha_cat;
    if (cat == nullptr) {
        return { layer.ssm_beta, layer.ssm_alpha };
    }
    return { ggml_view_2d(ctx, cat, cat->ne[0], h_v, cat->nb[1], 0),
             ggml_view_2d(ctx, cat, cat->ne[0], h_v, cat->nb[1], h_v*cat->nb[1]) };
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        // TENSOR_READ_STREAM: build_inp_ple() stages the rows of a streamed table (--lazy-mode stream)
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY | TENSOR_READ_STREAM);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        // binary-factor experts replace the expert matrices when the file has them; this lambda also loads the
        // MTP block (the draft head), whose feed-forward runs through the same build_moe_ffn
        if (!create_tensor_factored_exps(layer, il, n_embd, n_ff_exp, n_expert, flags)) {
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);
        }

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
        // optional draft vocabulary: the output head's rows of the K tokens the head may propose (Basalt's
        // mtp/draft_vocab), with their vocabulary ids; the same tensors as qwen35's trimmed draft head
        if (const ggml_tensor * dh = ml.get_tensor_meta(tn(LLM_TENSOR_NEXTN_DRAFT_HEAD, "weight", il).str().c_str())) {
            const int64_t n_draft_vocab = dh->ne[1];
            nextn.draft_head     = create_tensor(tn(LLM_TENSOR_NEXTN_DRAFT_HEAD,     "weight", il), { n_embd, n_draft_vocab }, mtp_flags);
            nextn.draft_head_ids = create_tensor(tn(LLM_TENSOR_NEXTN_DRAFT_HEAD_IDS, "weight", il), { n_draft_vocab },         mtp_flags);
            if (nextn.draft_head_ids && nextn.draft_head_ids->type != GGML_TYPE_I32) {
                throw std::runtime_error(format("%s must be I32", nextn.draft_head_ids->name));
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    if (x->type != GGML_TYPE_F32) {
        x = ggml_cast(ctx0, x, GGML_TYPE_F32); // the BF16 chain's residual (build_hc_mix_fused)
    }

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    if (residual->type != GGML_TYPE_F32) {
        residual = ggml_cast(ctx0, residual, GGML_TYPE_F32); // the BF16 chain's residual (build_hc_mix_fused)
    }

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

bool llama_model_qwen4exp::graph::hc_mix_fusable(
        const ggml_tensor * w_norm,
        const ggml_tensor * w_down,
        const ggml_tensor * w_up,
        const ggml_tensor * w_inject,
        const ggml_tensor * w_down_inject,
        int                 il) const {
    if (!cparams.fused_hc_mix || w_down_inject != nullptr) {
        return false;
    }
    // GPU layers only: the CPU implementation is the reference, a CPU-only run keeps the unfused ops
    ggml_backend_dev_t dev = il >= 0 ? model.dev_layer(il) : model.dev_output();
    if (dev == nullptr || (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU &&
                           ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU)) {
        return false;
    }
    // the op reads 8-bit products with F32 row scales, a BF16 inject matrix, and no adapter or rotation on them
    if (w_norm->type != GGML_TYPE_F32 || w_down->type != GGML_TYPE_F8_E4M3 || w_up->type != GGML_TYPE_F8_E4M3 ||
        (w_inject != nullptr && w_inject->type != GGML_TYPE_BF16)) {
        return false;
    }
    for (const ggml_tensor * w : { w_down, w_up }) {
        const ggml_tensor * s = get_weight_scale(w);
        if (s == nullptr || s->type != GGML_TYPE_F32 || get_input_scale(w) != nullptr) {
            return false;
        }
    }
    for (const ggml_tensor * w : { w_down, w_up, w_inject }) {
        if (w == nullptr) {
            continue;
        }
        if (hdmd != nullptr && hdmd->rot.find(w) != hdmd->rot.end()) {
            return false;
        }
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(const_cast<ggml_tensor *>(w)) != nullptr) {
                return false;
            }
        }
    }
    return true;
}

llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix_fused(
        ggml_tensor *& res_hc,
        hc_pending   & pend,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        int            il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = res_hc->ne[2];

    // fork (round L, row 3): a prompt's read takes Basalt's prompt-chunk form, the residual in BF16 between reads and
    // each read in place on the result of the one before (the BF16 plane of a chain's first result); the decode
    // window (512 tokens or fewer) and the head keep the F32 form
    const bool bf16 = cparams.fused_hc_mix_bf16 && il >= 0 && w_inject != nullptr && nt > 512;

    ggml_tensor * bo = pend.bo;
    if (bo != nullptr && bf16 && bo->type != GGML_TYPE_BF16) {
        bo = ggml_cast(ctx0, bo, GGML_TYPE_BF16);
    } else if (bo != nullptr && !ggml_is_contiguous(bo)) {
        bo = ggml_cont(ctx0, bo);
    }
    ggml_tensor * inj = pend.inject;
    if (inj != nullptr && !ggml_is_contiguous(inj)) {
        inj = ggml_cont(ctx0, inj);
    }
    ggml_tensor * r = res_hc;
    if (r->type != GGML_TYPE_F32 && !(bf16 && r->type == GGML_TYPE_BF16 && r->view_offs == 0 && hc_plane_in_place(r))) {
        r = ggml_cast(ctx0, r, GGML_TYPE_F32); // a chain's plane read by the F32 form starts over from F32
    } else if (!ggml_is_contiguous(r)) {
        r = ggml_cont(ctx0, r);
    }

    if (bf16) {
        ggml_tensor * out = ggml_hc_mix_bf16(ctx0, r, bo, inj, w_norm,
                w_down, get_weight_scale(w_down), w_up, get_weight_scale(w_up), w_inject, hparams.f_norm_rms_eps);
        res->add_fused_node({LLM_FUSED_OP_HC_MIX_BF16, out, il});
        cb(out, "hc_read", il);

        res_hc = ggml_hc_mix_res(ctx0, out);
        ggml_tensor * mixed  = ggml_hc_mix_mixed(ctx0, out);
        ggml_tensor * inject = ggml_hc_mix_inject(ctx0, out);
        cb(mixed, "hc_mixed", il);

        pend = {};
        return { mixed, inject };
    }

    ggml_tensor * out = ggml_hc_mix(ctx0, r, bo, inj, w_norm,
            w_down, get_weight_scale(w_down), w_up, get_weight_scale(w_up), w_inject, hparams.f_norm_rms_eps);
    if (il >= 0) {
        res->add_fused_node({LLM_FUSED_OP_HC_MIX, out, il});
    }
    cb(out, "hc_read", il);

    const size_t es = ggml_element_size(out);
    res_hc = ggml_view_3d(ctx0, out, n_embd, hc, nt, n_embd*es, n_embd*hc*es, 0);
    ggml_tensor * mixed  = ggml_view_2d(ctx0, out, n_embd, nt, n_embd*es, nt*hc*n_embd*es);
    ggml_tensor * inject = ggml_view_2d(ctx0, out, hc, nt, hc*es, nt*(hc*n_embd + n_embd)*es);
    cb(mixed, "hc_mixed", il);

    pend = {};

    // without an inject matrix the plane is 0, a plain residual add once the write applies
    return { mixed, inject };
}

bool llama_model_qwen4exp::graph::hc_plane_in_place(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src;
    // op param 4 of GGML_OP_HC_MIX: 1 for the BF16 form (ggml_hc_mix_bf16)
    return base != nullptr && base->op == GGML_OP_HC_MIX && base->op_params[4] == 1;
}

void llama_model_qwen4exp::graph::hc_flush(ggml_tensor *& res_hc, hc_pending & pend, int il) {
    if (res_hc->type != GGML_TYPE_F32) {
        // the BF16 chain ends: whatever reads the streams next reads F32
        res_hc = ggml_cast(ctx0, res_hc, GGML_TYPE_F32);
    }
    if (pend.bo == nullptr) {
        return;
    }
    const int64_t hc = hparams.dsv4_hc_mult;
    res_hc = build_hc_combine(res_hc, pend.bo, ggml_scale(ctx0, pend.inject, 1.0f / (float) hc), il);
    pend = {};
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    // fork (layer-major prompt order): this graph's layers [il0, il1); a range after the first reads the residual from
    // its piece of the boundary, one before the last writes it there and ends without the head
    const int  il0     = il_begin;
    const int  il1     = il_end < 0 ? n_layer : std::min<int>(il_end, n_layer);
    const bool lm_head = il1 == n_layer;
    GGML_ASSERT((il0 == 0 && lm_head) || lm_boundary != nullptr);
    GGML_ASSERT(il0 < il1);

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // the per-layer embeddings' input only in a graph whose layers hold the PLE layer (layer-major: one range of the
    // stack). Its n-gram ids are the piece's tokens and the ones before them, read from the cells by position: group 0
    // placed every piece before a later range runs, and a piece's replay keeps its own state of the conv history
    bool range_has_ple = false;
    for (int il = il0; il < il1 && !range_has_ple; ++il) {
        range_has_ple = hparams.is_ple(il);
    }
    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0 && range_has_ple) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        if (ple_emb != nullptr) {
            ggml_build_forward_expand(gf, ple_emb);
        }
    }

    ggml_tensor * inpL = nullptr;
    if (il0 == 0) {
        inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);
        ggml_build_forward_expand(gf, inpL);
    }

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = lm_head ? build_inp_out_ids() : nullptr;

    // layer-major: the piece's rows of the boundary, [n_embd, hc, n_tokens]
    ggml_tensor * lm_rows = lm_boundary == nullptr ? nullptr :
        ggml_view_3d(ctx0, lm_boundary, n_embd, hc, n_tokens, n_embd*ggml_element_size(lm_boundary), lm_boundary->nb[1],
            (size_t) lm_piece*lm_boundary->nb[2]);
    GGML_ASSERT(lm_rows == nullptr || n_embd*hc == lm_boundary->ne[0]);

    // the wide residual starts as hc identical copies of the embedding (layer-major: the residual the groups before left)
    ggml_tensor * res_hc = il0 > 0 ? lm_rows : ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    // the fused read folds a half's write into the next read; the write is pending in between
    hc_pending pend;

    for (int il = il0; il < il1; ++il) {
        const auto & layer = model.layers[il];

        const bool tap_layer = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (tap_layer && !cparams.embeddings_layer_inp_block) {
            hc_flush(res_hc, pend, il - 1);
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            hc_flush(res_hc, pend, il - 1);
            if (ple_emb == nullptr && ple_defer_hi != nullptr) {
                ple_emb = build_ple_defer(res_hc); // deferred: the device has run the layers before it
            }
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        const bool fuse_attn = hc_mix_fusable(layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        const bool fuse_ffn  = hc_mix_fusable(layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);

        if (!fuse_attn) {
            hc_flush(res_hc, pend, il - 1);
        }
        hc_mix attn_mix = fuse_attn
            ? build_hc_mix_fused(res_hc, pend, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                    layer.hc_attn_inject, il)
            : build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                    layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer && cparams.embeddings_layer_inp_block) {
            // block input: what the layer's attention reads (the RadixArk / SGLang DFlash2 tap of target layer il - 1);
            // a plane of the BF16 chain is overwritten by the next read, so the tap copies it first
            ggml_tensor * tap = cur;
            if (hc_plane_in_place(tap)) {
                tap = ggml_cont(ctx0, tap);
                ggml_build_forward_expand(gf, tap);
            }
            res->t_layer_inp[il] = tap;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        hc_mix ffn_mix;
        if (fuse_attn && fuse_ffn) {
            // the attention half's write goes into the FFN half's read (its inject stays raw)
            pend = { cur, attn_mix.inject };
            ffn_mix = build_hc_mix_fused(res_hc, pend, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                    layer.hc_ffn_inject, il);
        } else {
            ggml_tensor * inject = fuse_attn ? ggml_scale(ctx0, attn_mix.inject, 1.0f / (float) hc) : attn_mix.inject;
            res_hc = build_hc_combine(res_hc, cur, inject, il);
            ffn_mix = fuse_ffn
                ? build_hc_mix_fused(res_hc, pend, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                        layer.hc_ffn_inject, il)
                : build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                        layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
        }
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        if (fuse_ffn) {
            // the next read takes this write, unless something needs the streams first
            pend = { cur, ffn_mix.inject };
        } else {
            res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
        }

        // every hc stream of every token (project mode: h -= |d| (h . v) v per stream)
        if (pend.bo != nullptr && cvec != nullptr && cvec->tensor_for(il) != nullptr) {
            hc_flush(res_hc, pend, il);
        }
        if (pend.bo == nullptr) {
            res_hc = build_cvec(res_hc, il, hc);
            cb(res_hc, "l_last", il);
        }
    }

    hc_flush(res_hc, pend, il1 - 1);

    if (!lm_head) {
        // layer-major: the residual goes to the piece's rows of the boundary for the next group; no head, no outputs
        ggml_tensor * out = ggml_cpy(ctx0, res_hc, lm_rows);
        cb(out, "lm_boundary_out", il1 - 1);
        ggml_build_forward_expand(gf, out);
        lm_expand_inputs();
        return;
    }
    if (il0 > 0) {
        lm_expand_inputs();
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = hc_mix_fusable(model.hc_head_norm, model.hc_head_down, model.hc_head_up, nullptr, nullptr, -1)
        ? build_hc_mix_fused(res_hc, pend, model.hc_head_norm, model.hc_head_down, model.hc_head_up, nullptr, -1)
        : build_hc_mix(res_hc, model.hc_head_norm, model.hc_head_down, model.hc_head_up, nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    static const bool draft_head_off = getenv("LLAMA_MTP_DRAFT_HEAD_OFF") != nullptr;
    if (layer.nextn.draft_head && layer.nextn.draft_head_ids && !draft_head_off) {
        // logits for the draft vocabulary only, scattered into a full-vocabulary row of -inf: the head reads K rows
        // of the output head instead of n_vocab, and the target still verifies every draft, so only the set of
        // tokens the head can propose changes
        const int64_t n_k   = layer.nextn.draft_head->ne[1];
        const int64_t n_out = cur->ne[1];
        const int64_t n_voc = model.output->ne[1];
        ggml_tensor * lk   = build_lora_mm(layer.nextn.draft_head, cur); // [K, n_out]
        ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_voc, n_out), -INFINITY);
        full = ggml_set_rows(ctx0, full, ggml_reshape_3d(ctx0, lk, 1, n_k, n_out),
                             ggml_reshape_2d(ctx0, layer.nextn.draft_head_ids, n_k, 1));
        cur = ggml_reshape_2d(ctx0, full, n_voc, n_out);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, pool_range, new_pool_store);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= (pool_mask ? pool_mask->ne[1] : pool_range->ne[1]) == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens], or null with pool_range
    ggml_tensor * pool_range    = nullptr; // F32 [2, n_tokens] (LLAMA_QSA_IDS): each token's visible pools, centre and count
    ggml_tensor * pool_ix       = nullptr; // F32 [n_pool] (LLAMA_QSA_IDS): 0 .. n_pool - 1, built once for the QSA layers
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    ggml_tensor * new_pool_store = nullptr; // I64 [n_new] (fork, LLAMA_QSA_POOLED_STORE): each new pooled key's store row

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    // Basalt's form (LLAMA_QSA_IDS): each token's visible range of pools, not a mask row of n_pool entries
    ggml_tensor * pool_vis = nullptr;
    if (cparams.qsa_ids) {
        inp->pool_range = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 2, n_tokens);
        pool_vis = inp->pool_range;
    } else {
        inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        pool_vis = inp->pool_mask;
    }
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(pool_vis);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, pool_vis);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    if (cparams.qsa_ids) {
        // the pools' indices as a cumulative sum: the meta backend cannot split an arange, which has no source
        inp->pool_ix = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0,
                ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_pool), 1.0f)), 1.0f, -1.0f);
    }

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    // fork (round M, the decode step, LLAMA_QSA_POOLED_STORE): the same pooled keys' rows in Basalt's pooled-key store
    if (mctx_hyb->get_pstore_mode() > 0) {
        inp->new_pool_store = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
        ggml_set_input(inp->new_pool_store);
    }
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il,
        ggml_tensor **                          rows_mask) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    ggml_tensor * pooled = nullptr;
    // fork (round M, the decode step, LLAMA_QSA_POOLED_STORE): Basalt's pooled-only store, idx_pooled: the fresh keys
    // also go to their pool's row (the one sequence's pool index), and the layer reads rows 0 .. n_pool - 1 in place, as
    // Basalt's qsa_block_scores reads pooled + b*stride; no gather. The padded pools read rows no pool of this ubatch
    // owns, finite, and invisible as the gather's dummy rows are. Mode 1 stores the q8_0 values the gather reads (a
    // round trip through the rep rows' type), mode 2 Basalt's unrounded FP32
    if (ggml_tensor * ps = inp_kpool->new_pool_store != nullptr ? mctx_hyb->get_pstore(il) : nullptr) {
        GGML_ASSERT(ps->ne[0] == idx_dim && ps->ne[1] >= n_pool);
        ggml_tensor * pv = pooled_new;
        if (mctx_hyb->get_pstore_mode() == 1 && kpool_cache.pooled_type() != GGML_TYPE_F32) {
            pv = ggml_cpy(ctx0, pv, ggml_new_tensor_2d(ctx0, kpool_cache.pooled_type(), idx_dim, n_new));
            pv = ggml_cpy(ctx0, pv, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_new));
        }
        ggml_tensor * w = ggml_set_rows(ctx0, ps, pv, inp_kpool->new_pool_store);
        ggml_build_forward_expand(gf, w);
        pooled = ggml_view_2d(ctx0, w, idx_dim, n_pool, ps->nb[1], 0);
        res->qsa_pstore_layers++;
    } else {
        pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    }
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    if (cparams.qsa_ids) {
        GGML_ASSERT(rows_mask != nullptr && inp_kpool->pool_range != nullptr && inp_kpool->pool_ix != nullptr);
        return build_qsa_ids(inp_kpool, q, pooled, il, rows_mask);
    }

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Basalt's QSA form (round L piece 4, LLAMA_QSA_IDS; models/qwen4exp/prefill/qsa.cpp and decode/verify/record_qsa.cpp):
// the indexer scores a window of queries at a time and the top blocks of each query become its cells' ids, which its
// attention reads (Basalt's sel_ids and steps; here ggml_flash_attn_ext_rows, one list a token). Basalt's window is 256
// queries, doubled up to 4,096 while its scores fit the room the chunk's other stages take; here 256 doubled while the
// window's scores and mask rows fit 64 KiB a token of the ubatch. The selection is TOP_K_MASK's: the same picks, a pick
// live when its score is finite, a cell live unless it is the n_kv sentinel; dead slots and the padding to 256 are -1.
// No tensor has n_kv x n_tokens entries: the visible range of each token (pool_range) replaces its pool mask row.
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_ids(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           q,        // [idx_dim, n_idx_h, n_tokens]
        ggml_tensor *           pooled,   // [idx_dim, 1, n_pool]
        int                     il,
        ggml_tensor **          rows_mask) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_kv    = inp_kpool->n_kv;
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    // fork (round M, LLAMA_QSA_SELECT): a prompt ubatch's selection as one op on Basalt's kernels (ggml_qsa_select): the
    // indexer's scores, the top-k, the cells and the tail of every token in one node, then its mask. Basalt's rule: the
    // worst kept block may give only its first cells, so a list holds up to top_k + kpool - 1 cells besides the tail's
    // rounding (the chain below keeps whole blocks). A cache of fewer pools than the top-k takes keeps the chain, and so
    // does a decode or verify window (under 17 tokens a sequence) unless LLAMA_QSA_SELECT_DEC (round M, the decode step:
    // the same op on the kernels Basalt's verifier runs) and 16 tokens in all, the calls the card runs on that pair (a
    // window of several sequences with more keeps the chain); LLAMA_QSA_IDS_SORT applies to the chain only.
    const bool qsa_dec_win = n_tokens < 17*(int64_t) std::max<uint32_t>(1u, ubatch.n_seqs_unq);
    if ((qsa_dec_win ? cparams.qsa_select_dec && n_tokens <= 16 : cparams.qsa_select) &&
            (int64_t) inp_kpool->n_sel == (int64_t) hparams.indexer_top_k + kpool - 1) {
        const int64_t n_list = GGML_PAD((int64_t) inp_kpool->n_sel, 256);
        ggml_tensor * q_c = ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q);
        ggml_tensor * ids = ggml_qsa_select(ctx0, q_c, pooled, inp_kpool->pool_range, inp_kpool->pool_idxs,
                inp_kpool->tail_idxs, (int) n_kv, (int) hparams.indexer_top_k, (int) n_list); // [n_list, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_QSA_SELECT, ids, il});
        if (qsa_dec_win) {
            res->qsa_select_dec_layers++;
        } else {
            res->qsa_select_layers++;
        }
        cb(ids, "indexer_sel_ids", il);
        *rows_mask = ggml_qsa_select_mask(ctx0, ids); // [n_list, 1, 1, n_tokens]
        cb(*rows_mask, "kq_mask_qsa_rows", il);
        return ids;
    }

    // the window: 256 queries (all of a shorter ubatch), doubled up to 4,096 while it fits the chunk's budget
    int64_t win = std::min<int64_t>(n_tokens, 256);
    {
        const int64_t per_query = n_pool*(int64_t) (sizeof(float)*2 + sizeof(ggml_fp16_t)); // scores, mask chain, mask
        const int64_t budget    = n_tokens*(int64_t) (64*1024);
        while (2*win <= std::min<int64_t>(n_tokens, 4096) && 2*win*per_query <= budget) {
            win *= 2;
        }
        if (cparams.qsa_ids_window > 0) {
            win = std::min<int64_t>(n_tokens, cparams.qsa_ids_window);
        }
    }

    // every head weighted 1/sqrt(head_dim), as in build_qsa_sel
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));

    // the picks of all windows, -1 for a dead pick; written window by window in place
    ggml_tensor * picks = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_top_pool, n_tokens), -1.0f);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += win) {
        const int64_t nw = std::min(win, n_tokens - t0);

        // the window's pool mask from each query's range: |ix - centre| <= (nv - 1)/2 <=> 2(nv/2 - |ix - centre|) >= 1
        ggml_tensor * range  = ggml_view_2d(ctx0, inp_kpool->pool_range, 2, nw, inp_kpool->pool_range->nb[1],
                                            t0*inp_kpool->pool_range->nb[1]);
        ggml_tensor * centre = ggml_view_2d(ctx0, range, 1, nw, range->nb[1], 0);
        ggml_tensor * count  = ggml_view_2d(ctx0, range, 1, nw, range->nb[1], sizeof(float));
        // one F32 [n_pool, nw] buffer for the chain (in place), then the F16 mask
        ggml_tensor * vis = ggml_repeat_4d(ctx0, inp_kpool->pool_ix, n_pool, nw, 1, 1);
        vis = ggml_sub_inplace(ctx0, vis, centre);
        vis = ggml_abs_inplace(ctx0, vis);
        vis = ggml_scale_inplace(ctx0, vis, -2.0f);
        vis = ggml_add_inplace(ctx0, vis, count);
        vis = ggml_clamp_inplace(ctx0, vis, 0.0f, 1.0f);
        vis = ggml_log_inplace(ctx0, vis);
        ggml_tensor * mask_w = ggml_cast(ctx0, vis, GGML_TYPE_F16); // [n_pool, nw], 0 or -inf
        cb(mask_w, "indexer_pool_mask_w", il);

        ggml_tensor * q_w = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, nw, q->nb[1], q->nb[2], t0*q->nb[2]);
        ggml_tensor * w_w = ggml_view_2d(ctx0, weights, n_idx_h, nw, weights->nb[1], t0*weights->nb[1]);
        ggml_tensor * score_w = ggml_lightning_indexer(ctx0, q_w, pooled, w_w, mask_w); // [n_pool, nw]
        cb(score_w, "indexer_score_w", il);

        ggml_tensor * top_w = ggml_top_k(ctx0, score_w, n_top_pool); // [n_top_pool, nw], unordered
        cb(top_w, "indexer_top_k_w", il);

        // a pick is live when its score is finite (a visible score is a rectified sum >= 0, an invisible one -inf)
        ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score_w, 1, n_pool, nw), top_w); // [1, n_top_pool, nw]
        ggml_tensor * live = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
        live = ggml_reshape_2d(ctx0, live, n_top_pool, nw);

        // the pick + 1 where live, 0 where dead, then - 1
        ggml_tensor * pick_w = ggml_scale_bias(ctx0, ggml_cast(ctx0, top_w, GGML_TYPE_F32), 1.0f, 1.0f);
        pick_w = ggml_scale_bias(ctx0, ggml_mul(ctx0, pick_w, live), 1.0f, -1.0f);

        picks = ggml_set_2d_inplace(ctx0, picks, pick_w, picks->nb[1], t0*picks->nb[1]);
    }
    cb(picks, "indexer_picks", il);

    // the member cells of the live picks: a dead pick reads pool 0 and keeps no cell
    ggml_tensor * live_p = ggml_clamp(ctx0, ggml_scale_bias(ctx0, picks, 1.0f, 1.0f), 0.0f, 1.0f); // [n_top_pool, n_tokens]
    ggml_tensor * pick_i = ggml_cast(ctx0, ggml_clamp(ctx0, picks, 0.0f, (float) (n_pool - 1)), GGML_TYPE_I32);
    ggml_tensor * cells  = ggml_get_rows(ctx0, inp_kpool->pool_idxs, ggml_reshape_1d(ctx0, pick_i, n_top_pool*n_tokens));
    cells = ggml_reshape_3d(ctx0, ggml_cast(ctx0, cells, GGML_TYPE_F32), kpool, n_top_pool, n_tokens);

    // a cell is live in a live pick unless it is the n_kv sentinel (a padded pool)
    ggml_tensor * live_c = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, live_p, 1, n_top_pool, n_tokens), kpool, n_top_pool, n_tokens, 1);
    live_c = ggml_mul(ctx0, live_c, ggml_clamp(ctx0, ggml_scale_bias(ctx0, cells, -1.0f, (float) n_kv), 0.0f, 1.0f));
    ggml_tensor * rows_p = ggml_mul(ctx0, ggml_scale_bias(ctx0, cells, 1.0f, 1.0f), live_c); // cell + 1, or 0
    rows_p = ggml_reshape_2d(ctx0, rows_p, kpool*n_top_pool, n_tokens);

    // the tail: live unless the n_kv sentinel
    ggml_tensor * tail   = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32); // [kpool - 1, n_tokens]
    ggml_tensor * live_t = ggml_clamp(ctx0, ggml_scale_bias(ctx0, tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * rows_t = ggml_mul(ctx0, ggml_scale_bias(ctx0, tail, 1.0f, 1.0f), live_t);

    // cell + 1 or 0, padded with 0 to a multiple of 256 (the K/V rows FlashAttention takes whole 256-row tiles)
    ggml_tensor * rows1 = ggml_concat(ctx0, rows_p, rows_t, 0); // [n_sel, n_tokens]
    const int64_t n_sel  = rows1->ne[0];
    const int64_t n_list = GGML_PAD(n_sel, 256);
    GGML_ASSERT(n_sel == inp_kpool->n_sel);
    if (n_list > n_sel) {
        rows1 = ggml_pad(ctx0, rows1, (int) (n_list - n_sel), 0, 0, 0);
    }

    // a test's ascending lists (LLAMA_QSA_IDS_SORT): the cells in the mask path's order, so the attention sums in the
    // same order (the CPU loop then matches the mask path's bit for bit); a dead slot sorts last as 2^24
    if (cparams.qsa_ids_sort) {
        const float big = 16777216.0f;
        GGML_ASSERT((float) n_kv + 1.0f < big);
        ggml_tensor * key = ggml_add(ctx0, rows1, ggml_scale_bias(ctx0, ggml_clamp(ctx0, rows1, 0.0f, 1.0f), -big, big));
        ggml_tensor * ord = ggml_argsort(ctx0, key, GGML_SORT_ORDER_ASC); // [n_list, n_tokens]
        key   = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, key, 1, n_list, n_tokens), ord);
        key   = ggml_reshape_2d(ctx0, key, n_list, n_tokens);
        rows1 = ggml_mul(ctx0, key, ggml_clamp(ctx0, ggml_scale_bias(ctx0, key, -1.0f, big), 0.0f, 1.0f));
    }

    // the mask: 0 for a cell, -inf for a dead slot or the padding; the ids: the cell, -1 for those
    ggml_tensor * mask = ggml_cast(ctx0, ggml_log(ctx0, ggml_clamp(ctx0, rows1, 0.0f, 1.0f)), GGML_TYPE_F16);
    *rows_mask = ggml_reshape_4d(ctx0, mask, n_list, 1, 1, n_tokens);
    cb(*rows_mask, "kq_mask_qsa_rows", il);

    ggml_tensor * ids = ggml_cast(ctx0, ggml_scale_bias(ctx0, rows1, 1.0f, -1.0f), GGML_TYPE_I32); // [n_list, n_tokens]
    cb(ids, "indexer_sel_ids", il);

    return ids;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il,
        ggml_tensor *             rows_mask) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));

        // exact KV tail (docs/development/kv-exact-tail.md): the F16 copies of the same rows
        if (mctx_cur->has_tail()) {
            ggml_build_forward_expand(gf, mctx_cur->cpy_tail_k(ctx0, k_cur, inp->self_tail_idxs, il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_tail_v(ctx0, v_cur, inp->self_tail_idxs, il));
        }
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // Basalt's form (LLAMA_QSA_IDS): sel is each token's list of cell ids, rows_mask its 0 / -inf row; the attention
    // reads the listed cells only (one stream, no exact tail: the context turns the switch off for those at load)
    if (rows_mask != nullptr) {
        GGML_ASSERT(!mctx_cur->has_tail() && k->ne[3] == 1);
        GGML_ASSERT(sel->type == GGML_TYPE_I32 && sel->ne[1] == q->ne[2] && rows_mask->ne[0] == sel->ne[0]);

        ggml_tensor * cur = build_attn_mha(q, k, v, rows_mask, sel, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cb(cur, "kqv_out", il);
        res->qsa_ids_layers++;

        if (inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
        }

        return cur;
    }

    // with an exact tail, a selected cell inside the window is read from its slot: the selection gets one column per
    // slot after the cell columns (the sparse bound n_sel still holds, every selected cell stays visible once)
    ggml_tensor * k_tail = nullptr;
    ggml_tensor * v_tail = nullptr;
    int64_t n_cols = k->ne[2];
    if (mctx_cur->has_tail()) {
        GGML_ASSERT(sel->ne[0] == k->ne[2]);
        sel    = inp->build_tail_mask(ctx0, sel);
        k_tail = mctx_cur->get_tail_k(ctx0, il);
        v_tail = mctx_cur->get_tail_v(ctx0, il);
        n_cols += k_tail->ne[2];
    }

    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];
    GGML_ASSERT(sel->ne[0] == n_cols && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    ggml_tensor * cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il,
            nullptr, nullptr, k_tail, v_tail);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    // with LLAMA_QSA_IDS, sel is the cells' ids and rows_mask their mask (build_qsa_ids)
    ggml_tensor * rows_mask = nullptr;
    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il, &rows_mask) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il, rows_mask);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    if (cparams.gdn_basalt) {
        // Basalt's GDN window (decode row V1 of the Basalt port; llama_model::gdn_basalt_supported): the rows in Basalt's
        // layout, the last window's accepted tokens committed first, then the window over the new tokens between the
        // projections (conv, norms, gates, recurrence and gated norm in the op)
        GGML_ASSERT((loras == nullptr || loras->empty()) && "Basalt's GDN window computes alpha and beta itself: no LoRA");
        const int64_t C = head_k_dim*num_k_heads*2 + head_v_dim*num_v_heads;

        ggml_tensor * s_all = mctx_cur->get_s_l(il);
        ggml_tensor * r_all = mctx_cur->get_r_l(il);
        GGML_ASSERT(s_all->ne[0] == head_v_dim*head_v_dim*num_v_heads + 3*C);

        ggml_tensor * sv = build_rs(inp, s_all, s_all->ne[0], n_seqs);
        ggml_tensor * rv = build_rs(inp, r_all, r_all->ne[0], n_seqs);

        // the commit before the projections: the window reads the state as soon as it starts, before its programmatic
        // wait on the kernel launched just before it
        ggml_tensor * st = ggml_gdn_commit(ctx0, sv, rv, inp->has_rep ? inp->rep_n : nullptr,
                (int) head_k_dim, (int) num_k_heads, (int) num_v_heads);
        cb(st, "gdn_commit", il);
        ggml_build_forward_expand(gf, st);

        auto qkvz = build_qkvz(cur, il);
        ggml_tensor * qkv = qkvz.first;
        ggml_tensor * z   = qkvz.second;
        if (!ggml_is_contiguous(qkv)) {
            qkv = ggml_reshape_3d(ctx0, ggml_cont(ctx0, qkv), C, n_seq_tokens, n_seqs);
        }
        if (!ggml_is_contiguous(z)) {
            z = ggml_cont(ctx0, z);
        }
        ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);

        const auto [wb, wa] = qwen4exp_gdn_beta_alpha(ctx0, model.layers[il], num_v_heads);
        const bool keep = cparams.rs_replay && n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;

        ggml_tensor * y = ggml_gdn_window(ctx0, st, qkv, z, x, model.layers[il].ssm_conv1d, wa, wb,
                model.layers[il].ssm_dt, model.layers[il].ssm_a, model.layers[il].ssm_norm, hparams.f_norm_rms_eps,
                /*silu_gate =*/ false, keep);
        cb(y, "gdn_window", il);

        cur = build_lora_mm(model.layers[il].ssm_out, y);
        cb(cur, "linear_attn_out", il);

        return cur;
    }

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        // a graph of as many tokens makes the same choice of deferral
        return n_rows == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    // the deferred rows: the inputs the device did not take are withdrawn
    void compute_failed() override {
        if (defer != nullptr) {
            defer->cancel(sched);
        }
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens], nullptr when deferred
    int64_t       n_rows = 0;       // ple_n_heads * n_tokens

    // Basalt's deferred PLE gather: the rows go to this worker instead (rows is not made)
    llama_host_rows *    defer = nullptr;
    ggml_backend_sched_t sched = nullptr;

    // a streamed table (--lazy-mode stream): this graph's rows, read from the file in set_input(); the graph gathers
    // from stage.tensor, and rows[] then indexes the stage
    std::unique_ptr<llama_stream_stage> stage;

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

// the table rows of every token of ubatch: idx[i*n_heads + h]; prev: each token's n_gram - 1 predecessors, oldest
// first, LLAMA_TOKEN_NULL where missing (get_prev_tokens). set_input() and the read ahead of the next ubatch hash alike.
static void qwen4exp_ple_rows(const llama_hparams & hparams, const llama_ubatch & ub, const std::vector<llama_token> & prev,
                              std::vector<int32_t> & idx) {
    const llama_ubatch * ubatch = &ub;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx.resize(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }
}

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < (int64_t) ubatch->n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // fork (round L piece 3, B): with LLAMA_HOST_TIMING, a prompt-sized input's parts on stderr every 8 calls
    static const bool pt_on = [] {
        const char * e = getenv("LLAMA_HOST_TIMING");
        return e != nullptr && atoi(e) != 0;
    }();
    struct pt_acc { int64_t n = 0, tok = 0, prev = 0, rows = 0, read = 0, set = 0; };
    static pt_acc pt;
    const bool pt_this = pt_on && ubatch->n_tokens > 64;
    int64_t pt_t = pt_this ? ggml_time_us() : 0;
    const auto pt_lap = [&](int64_t & acc) {
        if (pt_this) {
            const int64_t t = ggml_time_us();
            acc += t - pt_t;
            pt_t = t;
        }
    };

    // fork (round M, decode speed): with LLAMA_HOST_TIMING, a decode/verify input's parts (16 tokens or fewer) on stderr
    // every 256 calls: whether its rows went to the deferred gather's worker (LLAMA_PLE_DEFER) or were read here, and
    // the time of each part. The 512k job's stack arm spent 0.95 ms a verify ubatch in this input, its default arm
    // 0.015 ms: a read here (llama_prefetch_rows of a lazy table's rows, --lazy-mode auto maps a table over 4 GiB and
    // reads its rows on demand) is the suspect this line confirms or clears
    struct pd_acc { int64_t n = 0, n_defer = 0, n_need = 0, us[6] = {0, 0, 0, 0, 0, 0}; };
    static pd_acc pd;
    const bool pd_this = pt_on && ubatch->n_tokens <= 16;
    int64_t pd_t = pd_this ? ggml_time_us() : 0;
    const auto pd_lap = [&](int k) {
        if (pd_this) {
            const int64_t t = ggml_time_us();
            pd.us[k] += t - pd_t;
            pd_t = t;
        }
    };
    struct pd_end {
        bool on;
        ~pd_end() {
            if (!on || ++pd.n % 256 != 0) {
                return;
            }
            const double n = (double) pd.n;
            fprintf(stderr, "qwen4exp: PLE decode input (LLAMA_HOST_TIMING): %lld inputs of up to 16 tokens, %lld to the "
                "deferred gather, %.1f rows a input read here; ms each: predecessors %.3f, rows %.3f, unread list %.3f, "
                "hand-off %.3f, table read %.3f, row upload %.3f\n", (long long) pd.n, (long long) pd.n_defer,
                pd.n_need / n, pd.us[0] / n / 1e3, pd.us[1] / n / 1e3, pd.us[2] / n / 1e3, pd.us[3] / n / 1e3,
                pd.us[4] / n / 1e3, pd.us[5] / n / 1e3);
            fflush(stderr);
        }
    };
    pd_end pd_e { pd_this };

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, hparams.ple_ngram_size - 1, prev);
    pt_lap(pt.prev);
    pd_lap(0);

    std::vector<int32_t> idx;
    qwen4exp_ple_rows(hparams, *ubatch, prev, idx);
    pt_lap(pt.rows);
    pd_lap(1);

    struct pt_end {
        bool on; const int64_t & t; const int64_t n_tok;
        ~pt_end() {
            if (!on) {
                return;
            }
            pt.set += ggml_time_us() - t;
            pt.n++;
            pt.tok += n_tok;
            if (pt.n % 8 == 0) {
                const double n = (double) pt.n;
                fprintf(stderr, "qwen4exp: PLE input (LLAMA_HOST_TIMING): %lld inputs of more than 64 tokens, %.0f "
                    "tokens each; ms each: predecessors %.2f, rows %.2f, table read %.2f, the rest %.2f\n",
                    (long long) pt.n, pt.tok / n, pt.prev / n / 1e3, pt.rows / n / 1e3, pt.read / n / 1e3,
                    pt.set / n / 1e3);
                fflush(stderr);
            }
        }
    };
    pt_end pt_e { pt_this, pt_t, (int64_t) ubatch->n_tokens };

    if (defer != nullptr) {
        // gathered by the worker while the scheduler launches the graph; rows a draft already read for in the
        // background are not read again
        std::vector<int32_t> need = model.can_prefetch.count(model.per_layer_tok_embd)
            ? static_cast<const llama_model_qwen4exp &>(model).take_unread(idx) : std::vector<int32_t>();
        pd_lap(2);
        if (pd_this) {
            pd.n_defer++;
        }
        defer->submit(idx.data(), idx.size(), std::move(need));
        pd_lap(3);
        return;
    }

    if (stage) {
        stage->gather(model.stream_of(model.per_layer_tok_embd), idx.data(), idx.size());
    } else {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            // rows a draft already read for in the background (llama_prefetch_tokens) are not waited on again: a read
            // still running is waited on by the gather's page fault instead
            const std::vector<int32_t> need = static_cast<const llama_model_qwen4exp &>(model).take_unread(idx);
            pd_lap(2);
            if (pd_this) {
                pd.n_need += (int64_t) need.size();
            }
            llama_prefetch_rows(ple, need.data(), need.size());
        }
    }
    pt_lap(pt.read);
    pd_lap(4);

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
    pd_lap(5);
}

// prev of a ubatch whose tokens are not in the KV cells yet (a lookup there finds the cell before): the predecessors
// that are the ubatch's own tokens are taken from it. False for a ubatch set_input() would reject.
static bool qwen4exp_own_prev(const llama_ubatch & next, uint32_t n_prev, std::vector<llama_token> & prev) {
    if (n_prev > 0) {
        const auto key = [](llama_seq_id s, llama_pos p) { return ((uint64_t) (uint32_t) s << 32) | (uint32_t) p; };
        std::unordered_map<uint64_t, llama_token> own;
        own.reserve(next.n_tokens);
        for (uint32_t i = 0; i < next.n_tokens; ++i) {
            if (next.n_seq_id[i] != 1) {
                return false; // set_input() rejects such a ubatch
            }
            own[key(next.seq_id[i][0], next.pos[i])] = next.token[i];
        }
        for (uint32_t i = 0; i < next.n_tokens; ++i) {
            for (uint32_t j = 0; j < n_prev; ++j) {
                const auto f = own.find(key(next.seq_id[i][0], next.pos[i] - (llama_pos) (n_prev - j)));
                if (f != own.end()) {
                    prev[(size_t) i*n_prev + j] = f->second;
                }
            }
        }
    }

    return true;
}

void llama_model_qwen4exp::prefetch_streamed(const llama_ubatch & next, const llama_memory_context_i * mctx) const {
    const auto it = streamed.find(per_layer_tok_embd);
    if (hparams.ple_n_heads == 0 || hparams.ple_ngram_size < 1 || it == streamed.end() || !it->second) {
        return; // no streamed table, or a model loaded without allocations (no stream)
    }
    if (!it->second->prefetch_enabled()) {
        return; // no cache, or reading ahead switched off: nothing to predict for
    }
    // an embedding (image) ubatch resolves predecessors by its order, not by position: not predicted
    if (!next.token || next.is_mixed()) {
        return;
    }
    const auto * mhyb = dynamic_cast<const llama_memory_hybrid_context *>(mctx);
    if (mhyb == nullptr) {
        return;
    }
    const uint32_t n_prev = (uint32_t) hparams.ple_ngram_size - 1;

    // predecessors before the ubatch come from the KV cells, which hold every ubatch up to the current one
    std::vector<llama_token> prev;
    mhyb->get_attn()->get_prev_tokens(next, n_prev, prev);
    if (!qwen4exp_own_prev(next, n_prev, prev)) {
        return;
    }

    std::vector<int32_t> idx;
    qwen4exp_ple_rows(hparams, next, prev, idx);
    it->second->prefetch_rows(idx.data(), idx.size());
}

// Basalt's draft-time PLE prefetch (src/models/qwen4exp/decode/mtp/draft.cpp, prefetch_ple: the anchor's rows once the
// draft graph is launched, each draft's once the next step is), on llama.cpp's mmap'd or streamed table
void llama_model_qwen4exp::prefetch_next(const llama_ubatch & next, const llama_kv_cache * kv, uint32_t i_first) const {
    if (hparams.ple_n_heads == 0 || hparams.ple_ngram_size < 1 || per_layer_tok_embd == nullptr || kv == nullptr ||
            !next.token || next.is_mixed() || i_first >= next.n_tokens) {
        return;
    }
    const auto it = streamed.find(per_layer_tok_embd);
    const bool stream = it != streamed.end() && it->second && it->second->prefetch_enabled();
    if (!stream && !can_prefetch.count(per_layer_tok_embd)) {
        return; // the table is resident (or on a device): nothing to read
    }
    const uint32_t n_prev = (uint32_t) hparams.ple_ngram_size - 1;

    // predecessors before `next` come from the cells; its own tokens are not in them
    std::vector<llama_token> prev;
    kv->get_prev_tokens(next, n_prev, prev);
    if (!qwen4exp_own_prev(next, n_prev, prev)) {
        return;
    }

    std::vector<int32_t> idx;
    qwen4exp_ple_rows(hparams, next, prev, idx);
    const size_t off = (size_t) i_first * hparams.ple_n_heads;
    if (stream) {
        it->second->prefetch_rows(idx.data() + off, idx.size() - off);
    } else {
        const uint64_t ticket = llama_prefetch_rows_async(per_layer_tok_embd, idx.data() + off, idx.size() - off);
        std::lock_guard<std::mutex> lock(pf_mutex);
        for (size_t k = off; k < idx.size(); ++k) {
            // a row listed again keeps its first read (0: a read that was not started)
            auto [e, fresh] = pf_rows.try_emplace(idx[k], ticket);
            if (!fresh && (e->second == 0 || (ticket != 0 && ticket < e->second))) {
                e->second = ticket;
            }
        }
    }
}

std::vector<int32_t> llama_model_qwen4exp::take_unread(const std::vector<int32_t> & idx) const {
    std::lock_guard<std::mutex> lock(pf_mutex);
    if (pf_rows.empty()) {
        return idx;
    }
    // a row still queued for the background thread is asked for here, so its read starts beside the others (a set of
    // the rows read: a prompt's read-ahead lists tens of thousands, round L piece 3)
    // fork (round M): looked up by row; the list a prompt's read-ahead leaves (tens of thousands of rows) is not walked
    // and hashed again for each verify
    const uint64_t done = llama_prefetch_async_done();
    std::vector<int32_t> need;
    need.reserve(idx.size());
    for (const int32_t r : idx) {
        const auto e = pf_rows.find(r);
        if (e == pf_rows.end() || e->second == 0 || e->second > done) {
            need.push_back(r);
        }
    }
    // the entries of rows this input did not ask for stay listed: the server lists the next prompt batch's rows before
    // this batch decodes (round L review N2); a list never taken (a request that ended first) goes past 1M rows
    for (const int32_t r : idx) {
        pf_rows.erase(r);
    }
    if (pf_rows.size() > (1u << 20)) {
        pf_rows.clear();
    }
    return need;
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());
    ple_inp->n_rows = n_heads * n_tokens;

    // Basalt's deferred PLE gather (decode/verify/batch_execution.cpp, run_slot_segs): a verify's rows are gathered
    // while its graph is launched, and the graph waits for them before the PLE layer (build_ple_defer). Here a worker
    // reads them through the mapping (llama-host-rows.h). Small ubatches only: a prompt's thousands of rows are read by
    // the CPU split's threads. On since its run on the card; LLAMA_PLE_DEFER=0 turns it off.
    static const bool defer_on = [] {
        const char * e = getenv("LLAMA_PLE_DEFER");
        return e == nullptr || atoi(e) != 0;
    }();
    constexpr int64_t defer_max_tokens = 16;
    if (defer_on && n_tokens <= defer_max_tokens && !model.is_streamed(model.per_layer_tok_embd) && sched != nullptr) {
        int il_ple = -1;
        for (int il = 0; il < n_layer && il_ple < 0; ++il) {
            il_ple = hparams.is_ple(il) ? il : -1;
        }
        ggml_backend_dev_t dev = il_ple >= 0 ? model.dev_layer(il_ple) : nullptr;
        ggml_backend_t backend = nullptr;
        for (int i = 0; dev != nullptr && i < ggml_backend_sched_get_n_backends(sched) && backend == nullptr; ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            backend = ggml_backend_get_device(b) == dev ? b : nullptr;
        }
        llama_host_rows * defer = backend != nullptr
            ? static_cast<const llama_model_qwen4exp &>(model).ple_defer(sched, dev) : nullptr;
        // the device must run the wait (a probe, not in the graph)
        ggml_tensor * probe = defer != nullptr && ple_inp->n_rows <= defer->max_rows()
            ? ggml_host_input_copy(ctx0, nullptr, defer->desc(), hparams.ple_head_dim * n_heads, n_tokens) : nullptr;
        if (probe != nullptr && ggml_backend_supports_op(backend, probe)) {
            ple_inp->defer = defer;
            ple_inp->sched = sched;
            ple_defer_hi      = defer->desc();
            ple_defer_backend = backend;
            res->add_input(std::move(ple_inp));
            return nullptr;
        }
    }

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;

    // a streamed table is not in memory: the graph gathers from a stage of this ubatch's rows, a host buffer marked as
    // weights like the mapped table's, so the gather runs where and as it runs from the mapped table (bit-identical)
    ggml_tensor * table = model.per_layer_tok_embd;
    if (model.is_streamed(table)) {
        ple_inp->stage = std::make_unique<llama_stream_stage>();
        ple_inp->stage->init(table, n_heads * n_tokens, llama_model::stage_buft());
        table = ple_inp->stage->tensor;
    }
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, table, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

// the rows build_inp_ple deferred: the device waits for the worker's hand-off once `after` is computed and copies
// them (Basalt's wait_flag_ge and copy_from_mapped before the PLE layer), then scales them as build_inp_ple does
ggml_tensor * llama_model_qwen4exp::graph::build_ple_defer(ggml_tensor * after) {
    GGML_ASSERT(ple_defer_hi != nullptr && ple_defer_backend != nullptr);
    ggml_tensor * emb = ggml_host_input_copy(ctx0, after, ple_defer_hi, hparams.ple_head_dim * hparams.ple_n_heads, n_tokens);
    ggml_backend_sched_set_tensor_backend(sched, emb, ple_defer_backend);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    cb(emb, "ple_embd", -1);

    return emb;
}

// Basalt's GDN window (decode row V1 of the Basalt port, glue): the two ops on placeholder activations of each window
// length the graph builds them for (one token, the pending tokens, a prompt chunk), asked of every GDN layer's device
bool llama_model_qwen4exp::gdn_basalt_supported(const llama_cparams & cparams) const {
    const auto no = [](const char * why) {
        LLAMA_LOG_WARN("%s: Basalt's GDN window is not used: %s\n", __func__, why);
        return false;
    };
    if (cparams.n_rs_seq > 0 && !cparams.rs_replay) {
        return no("the rollback keeps state snapshots");
    }
    if (cparams.n_rs_seq + 1 > 16) {
        return no("more than 16 pending tokens");
    }
    if (!cparams.offload_kqv) {
        return no("the recurrent states are in host memory");
    }
    const int64_t S   = hparams.ssm_d_state;
    const int64_t h_k = hparams.ssm_n_group;
    const int64_t h_v = hparams.ssm_dt_rank;
    if (hparams.ssm_d_conv != 4 || S <= 0 || h_k <= 0 || h_v % h_k != 0 || S*h_v != (int64_t) hparams.ssm_d_inner) {
        return no("the GDN geometry");
    }
    const int64_t C      = (2*h_k + h_v)*S;
    const int64_t n_pend = cparams.n_rs_seq + 1;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_recr(il)) {
            continue;
        }
        const llama_layer & layer = layers[il];
        ggml_init_params ip = { 32*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx_ptr { ggml_init(ip) };
        ggml_context * ctx = ctx_ptr.get();

        const auto [wb, wa] = qwen4exp_gdn_beta_alpha(ctx, layer, h_v);
        for (const ggml_tensor * w : { wa, wb }) {
            if (w == nullptr || w->type != GGML_TYPE_BF16) {
                return no("the alpha and beta matrices are not BF16");
            }
        }
        for (const ggml_tensor * w : { layer.ssm_conv1d, layer.ssm_dt, layer.ssm_a, layer.ssm_norm }) {
            if (w == nullptr || w->type != GGML_TYPE_F32) {
                return no("the conv weights, dt, A or the norm are not F32");
            }
        }
        if (ggml_nelements(layer.ssm_norm) != S) {
            return no("the gated norm's weights are not one row of the state size");
        }

        ggml_backend_dev_t dev = dev_layer(il);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*S*h_v + 3*C, 1);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pend*(2*C + 2*h_v), 1);
        ggml_tensor * c = ggml_gdn_commit(ctx, s, r, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1), (int) S, (int) h_k, (int) h_v);
        if (!ggml_backend_dev_supports_op(dev, c)) {
            return no("the commit is not supported on a GDN layer's device");
        }
        for (const int64_t T : { (int64_t) 1, n_pend, (int64_t) 512 }) {
            const bool keep = cparams.rs_replay && T >= 2 && T <= n_pend;
            ggml_tensor * w = ggml_gdn_window(ctx, c,
                    ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, 1),
                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h_v*S, T),
                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd, T),
                    layer.ssm_conv1d, wa, wb, layer.ssm_dt, layer.ssm_a, layer.ssm_norm, hparams.f_norm_rms_eps, false, keep);
            if (!ggml_backend_dev_supports_op(dev, w)) {
                return no("the window is not supported on a GDN layer's device");
            }
        }
    }
    return true;
}

llama_host_rows * llama_model_qwen4exp::ple_defer(ggml_backend_sched_t sched, ggml_backend_dev_t dev) const {
    std::lock_guard<std::mutex> lock(ple_defer_mutex);
    if (!ple_defer_tried) {
        ple_defer_tried = true;
        std::string why;
        constexpr int64_t max_tokens = 16; // build_inp_ple's defer_max_tokens
        ple_defer_rows = llama_host_rows::create(dev, per_layer_tok_embd, (int64_t) hparams.ple_n_heads * max_tokens, why);
        if (ple_defer_rows) {
            LLAMA_LOG_INFO("%s: the PLE rows of ubatches of up to %d tokens are gathered while their graph is launched\n",
                    __func__, (int) max_tokens);
        } else {
            LLAMA_LOG_WARN("%s: the PLE rows are gathered before the graph is launched: %s\n", __func__, why.c_str());
        }
    }
    if (!ple_defer_rows || !ple_defer_rows->bind(sched)) {
        return nullptr;
    }
    return ple_defer_rows.get();
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // fork (round M, pleprompt): a prompt ubatch of one sequence (17 tokens or more) runs the rest of the block as one
    // internal op (ggml_internal_ple_post) on Basalt's batch PLE kernels where the layer's GPU device takes it
    // (ggml-cuda: GGML_CUDA_BASALT_ON=pleprompt); it writes the new streams, then the state and the chunk's normalized
    // rows for the conv-state store. The generic nodes below otherwise.
    {
        ggml_tensor * conv_states_all = inp->mctx->get_p_l(il);
        const ggml_tensor * wc = model.layers[il].ple_conv1d;
        const int64_t n_hist_p = (hparams.ple_conv_kernel - 1) * hparams.ple_ngram_size;
        // fork: with rs_replay (a drafter) the row is [window | pending] channels first (build_conv_state_replay)
        const bool    replay   = cparams.rs_replay;
        const int64_t n_rows_p = replay ? n_hist_p + (int64_t) cparams.n_rs_seq + 1 : n_hist_p;
        ggml_tensor * win_cols = !replay ? nullptr :
            (inp->rep_cols_r && n_hist_p == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p);
        if (n_tokens >= 17 && ubatch.n_seqs == 1 && hc == 4 && hparams.ple_conv_kernel == 4 &&
                hparams.ple_ngram_size == 3 && (n_embd == 2048 || n_embd == 2560) &&
                (!replay || (win_cols != nullptr && win_cols->ne[0] == n_hist_p && n_hist_p <= inp->n_conv)) &&
                hidden->type == GGML_TYPE_F32 && conv_states_all->ne[0] == n_rows_p * hc_dim &&
                ggml_nelements(wc) == 4 * hc_dim && sched != nullptr) {
            ggml_backend_dev_t dev = model.dev_layer(il);
            ggml_backend_t backend = nullptr;
            for (int i = 0; dev != nullptr && i < ggml_backend_sched_get_n_backends(sched) && backend == nullptr; ++i) {
                ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                backend = ggml_backend_get_device(b) == dev ? b : nullptr;
            }
            if (backend != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                auto it = rs_rows.find(conv_states_all);
                if (it == rs_rows.end()) {
                    it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, conv_states_all->ne[0], 1)).first;
                }
                // the conv state in Basalt's history layout ([channel][9]): the row itself, or with replay the window
                // after the kept tokens (rep_cols), gathered channels first as build_conv_state_replay does, transposed
                ggml_tensor * state = it->second;
                if (replay) {
                    ggml_tensor * hist = ggml_reshape_3d(ctx0, it->second, hc_dim, n_rows_p, 1);
                    ggml_tensor * win  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, hist, win_cols), hc_dim, n_hist_p);
                    state = ggml_cont(ctx0, ggml_transpose(ctx0, win));
                }
                ggml_tensor * w16 = wc->type == GGML_TYPE_F16 ? const_cast<ggml_tensor *>(wc) :
                    ggml_cast(ctx0, const_cast<ggml_tensor *>(wc), GGML_TYPE_F16);
                ggml_tensor * args[8] = {
                    ggml_is_contiguous(key)    ? key    : ggml_cont(ctx0, key),
                    ggml_is_contiguous(hidden) ? hidden : ggml_cont(ctx0, hidden),
                    ggml_is_contiguous(value)  ? value  : ggml_cont(ctx0, value),
                    state,
                    model.layers[il].ple_norm_key, model.layers[il].ple_norm_query, model.layers[il].ple_norm_conv,
                    w16,
                };
                ggml_tensor * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, hc_dim, 2 * n_tokens + n_hist_p, 1, 1, args, 8,
                        nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_ple_post"));
                if (ggml_backend_supports_op(backend, out)) {
                    cb(out, "ple_post", il);
                    const size_t fs = sizeof(float);
                    if (!replay) {
                        ggml_tensor * padded = ggml_view_3d(ctx0, out, n_hist_p + n_tokens, hc_dim, 1,
                                (n_hist_p + n_tokens) * fs, (n_hist_p + n_tokens) * hc_dim * fs, n_tokens * hc_dim * fs);
                        build_conv_state_store(inp, conv_states_all, padded, n_hist_p, 0);
                    } else {
                        // build_conv_state_replay's store: the last n_dst columns of [window | x] into the cell's row,
                        // channels first, here read from the op's rows ([channel][9 + T]) through a transposed view
                        const int64_t n_dst = n_tokens >= 2 && n_tokens <= (int64_t) cparams.n_rs_seq + 1 ?
                            n_hist_p + n_tokens : n_hist_p;
                        ggml_tensor * rows = ggml_view_2d(ctx0, out, n_dst, hc_dim, (n_hist_p + n_tokens) * fs,
                                n_tokens * hc_dim * fs + (n_hist_p + n_tokens - n_dst) * fs);
                        ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, hc_dim, n_rows_p,
                                conv_states_all->ne[1]);
                        ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, hc_dim, n_dst, 1, hist_all->nb[1],
                                hist_all->nb[2], inp->mctx->get_head() * hist_all->nb[2]);
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_transpose(ctx0, rows), hist_dst));
                    }
                    return ggml_view_3d(ctx0, out, n_embd, hc, n_tokens, n_embd * fs, hc_dim * fs, 0);
                }
            }
        }
    }

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
