#include "llama-context.h"
#include "llama-decode-step.h" // fork (round M): the decode step's switches

#include "ggml.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp" // Basalt's context rows (draft_ctx_rows_*)

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <unordered_map>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
    bool quiet = false; // fork: a refusal is the default (an opt-in device switch), logged at INFO
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

// fork (round L piece 4, LLAMA_QSA_IDS): the QSA layers' attention over each token's selected cells is a FlashAttention
// over K/V rows, one list a token
static const llm_fused_op_probe llm_fused_op_qsa_ids_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "QSA attention over the selected cells",
    /*.n_tokens_per_seq =*/ 1,
};

// fork (round M, LLAMA_QSA_SELECT): the graph builds the selection op for ubatches of 17 tokens a sequence or more (a
// decode or verify window keeps the generic chain), so the probe reserves 17 a sequence
static const llm_fused_op_probe llm_fused_op_qsa_select_probe = {
    /*.op               =*/ LLM_FUSED_OP_QSA_SELECT,
    /*.name             =*/ "QSA selection op",
    /*.n_tokens_per_seq =*/ 17,
};

// fork (round M, the decode step, LLAMA_QSA_SELECT_DEC): the same op for a decode or verify window (under 17 tokens a
// sequence), so the probe reserves one a sequence
static const llm_fused_op_probe llm_fused_op_qsa_select_dec_probe = {
    /*.op               =*/ LLM_FUSED_OP_QSA_SELECT,
    /*.name             =*/ "QSA decode selection op",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_hc_mix_probe = {
    /*.op               =*/ LLM_FUSED_OP_HC_MIX,
    /*.name             =*/ "fused hyper-connection read",
    /*.n_tokens_per_seq =*/ 1,
};

// fork: the graph builds the BF16 form only for reads of more than 512 tokens, so the probe reserves 513 a sequence; the
// device takes it only with its switch on (ggml-cuda: GGML_CUDA_BASALT_ON=hcprompt), so a refusal is the default
static const llm_fused_op_probe llm_fused_op_hc_mix_bf16_probe = {
    /*.op               =*/ LLM_FUSED_OP_HC_MIX_BF16,
    /*.name             =*/ "fused hyper-connection read of a prompt with a BF16 residual",
    /*.n_tokens_per_seq =*/ 513,
    /*.quiet            =*/ true,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;

    cparams.kv_tail = params.kv_tail > 0 ? (uint32_t) params.kv_tail : 0;
    cparams.kv_head = params.kv_head > 0 ? (uint32_t) params.kv_head : 0;
    cparams.kv_tail_reserve = params.kv_tail_reserve >= 0 ? (uint32_t) params.kv_tail_reserve :
        std::max<uint32_t>(64, cparams.kv_tail/8);

    // the exact tail is a quality option of a model's own cache: draft heads (MTP contexts, DFlash, DSpark, EAGLE3,
    // Gemma assistant drafts) do not get one, even when they are created from the same parameters
    if (cparams.kv_tail > 0) {
        const bool draft = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP ||
            model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_DSPARK ||
            model.arch == LLM_ARCH_GEMMA4_ASSISTANT;
        if (draft) {
            LLAMA_LOG_INFO("%s: kv tail: not applied to a draft context\n", __func__);
            cparams.kv_tail = 0;
        }
    }

    // Basalt's QSA form (round L piece 4): each token attends its selected cells by their ids, the indexer scores in
    // token windows, so no QSA tensor grows with cells times tokens. Opt-in (LLAMA_QSA_IDS=1); decided before the graph
    // node budget. The FlashAttention over the K/V rows is checked against the devices in resolve_fused_ops, the ON/OFF
    // line follows there
    if (!hparams.vocab_only) {
        const char * e = getenv("LLAMA_QSA_IDS");
        if (e != nullptr && atoi(e) != 0) {
            const bool has_qsa = model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_kpool > 0;
            const char * off = !has_qsa ? "the model has no QSA layers of the qwen4exp graph" :
                               cparams.kv_tail > 0 ? "the exact KV tail reads its slots through the mask" : nullptr;
            cparams.qsa_ids = off == nullptr;
            qsa_ids_off     = off != nullptr ? off : "";
            if (const char * w = getenv("LLAMA_QSA_IDS_WINDOW")) {
                cparams.qsa_ids_window = (uint32_t) std::max(0, atoi(w));
            }
            if (const char * s = getenv("LLAMA_QSA_IDS_SORT")) {
                cparams.qsa_ids_sort = atoi(s) != 0;
                if (cparams.qsa_ids_sort && off == nullptr) {
                    fprintf(stderr, "llama_context: QSA selected-cell attention: ascending cell lists (LLAMA_QSA_IDS_SORT, a test)\n");
                }
            }
            if (off != nullptr) {
                fprintf(stderr, "llama_context: QSA selected-cell attention OFF (%s)\n", off);
                fflush(stderr);
            }
        } else if (model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_kpool > 0) {
            // the OFF line where the switch applies (round L review M1)
            fprintf(stderr, "llama_context: QSA selected-cell attention OFF (LLAMA_QSA_IDS unset: the mask path)\n");
            fflush(stderr);
        }
        // fork (round M): a prompt ubatch's selection as one op on Basalt's kernels (LLAMA_QSA_SELECT=1), on the cell-ids
        // path only; checked against the devices in resolve_fused_ops, where the ON line follows
        if (model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_kpool > 0) {
            const char * es = getenv("LLAMA_QSA_SELECT");
            if (es != nullptr && atoi(es) != 0) {
                cparams.qsa_select = cparams.qsa_ids;
                if (!cparams.qsa_ids) {
                    qsa_select_off = "the cell-ids path is off (LLAMA_QSA_IDS)";
                    fprintf(stderr, "llama_context: QSA selection op OFF (%s)\n", qsa_select_off.c_str());
                    fflush(stderr);
                }
            } else {
                fprintf(stderr, "llama_context: QSA selection op OFF (LLAMA_QSA_SELECT unset: the generic chain)\n");
                fflush(stderr);
            }
        }
        // fork (round M, the decode step): a decode or verify window's selection as the same op on the kernels Basalt's
        // verifier runs (LLAMA_QSA_SELECT_DEC=1), on the cell-ids path only; the ON line follows in resolve_fused_ops
        if (model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_kpool > 0) {
            const char * ed = getenv("LLAMA_QSA_SELECT_DEC");
            if (ed != nullptr && atoi(ed) != 0) {
                cparams.qsa_select_dec = cparams.qsa_ids;
                if (!cparams.qsa_ids) {
                    qsa_select_dec_off = "the cell-ids path is off (LLAMA_QSA_IDS)";
                    fprintf(stderr, "llama_context: QSA decode selection op OFF (%s)\n", qsa_select_dec_off.c_str());
                    fflush(stderr);
                }
            } else {
                fprintf(stderr, "llama_context: QSA decode selection op OFF (LLAMA_QSA_SELECT_DEC unset: the generic "
                        "chain)\n");
                fflush(stderr);
            }
        }
        // fork (round M, the decode step): Basalt's pooled-only indexer store (LLAMA_QSA_POOLED_STORE=1: the q8_0 values
        // the gather reads; =2: Basalt's unrounded FP32), allocated once the memory exists; the ON line follows there
        if (model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_kpool > 0) {
            const char * ep = getenv("LLAMA_QSA_POOLED_STORE");
            qsa_pstore_mode = ep == nullptr ? 0 : (strcmp(ep, "f32") == 0 ? 2 : atoi(ep));
            if (qsa_pstore_mode < 0 || qsa_pstore_mode > 2) {
                fprintf(stderr, "llama_context: QSA pooled-key store OFF (LLAMA_QSA_POOLED_STORE=%s: not 1, 2 or f32)\n", ep);
                qsa_pstore_mode = 0;
            } else if (qsa_pstore_mode == 0) {
                fprintf(stderr, "llama_context: QSA pooled-key store OFF (LLAMA_QSA_POOLED_STORE unset: the q8_0 "
                        "pooled-key gather)\n");
            }
            fflush(stderr);
        }
    }
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_DSPARK) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    // the Hadamard transforms this context's graphs consult: the model's own, plus the target's when the model
    // borrows its token embeddings or output head through ctx_other (those tensors keep the target's folding)
    hdmd = model.hdmd;
    if (cparams.ctx_other) {
        // transforms are keyed by tensor pointer, so borrowed target tensors stay distinct
        const auto & other = cparams.ctx_other->get_model();
        hdmd.rot.insert(other.hdmd.rot.begin(), other.hdmd.rot.end());
        hdmd.inv.insert(other.hdmd.inv.begin(), other.hdmd.inv.end());
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the hyper-connection models build the fused read (and only on GPU layers), skip the probe for the others
    cparams.fused_hc_mix = true;
    cparams.auto_fhcm    = hparams.dsv4_hc_mult > 0;

    // fork: a prompt's reads with the residual in BF16; only the main context builds prompts of that size, and a
    // context that does not probe never builds the form
    cparams.auto_fhcmb        = hparams.dsv4_hc_mult > 0 && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    cparams.fused_hc_mix_bf16 = cparams.auto_fhcmb;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    // fork (LLAMA_QSA_IDS): a cell id indexes one stream's K/V view, and the rows op takes a single stream; the rows
    // op is a FlashAttention op (an automatic flash attention setting is checked in resolve_fused_ops)
    if (cparams.qsa_ids && (!cparams.flash_attn || (!cparams.kv_unified && cparams.n_seq_max > 1))) {
        cparams.qsa_ids = false;
        qsa_ids_off     = !cparams.flash_attn ? "flash attention is off" :
                          "the cache has a K/V stream per sequence (use --kv-unified)";
        fprintf(stderr, "llama_context: QSA selected-cell attention OFF (%s)\n", qsa_ids_off.c_str());
        fflush(stderr);
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.moe_host_op         = params.moe_host_op;
    cparams.moe_stream          = params.moe_stream;
    cparams.kv_elastic          = params.kv_elastic;
    cparams.vram_reserve_mib    = params.vram_reserve_mib >= 0 ? params.vram_reserve_mib : (int32_t) LLAMA_ELASTIC_RESERVE_MIB;
    cparams.ubatch_fit_cells    = params.ubatch_fit_cells;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    if (const char * e = getenv("LLAMA_MTP_SHAPE_GRAPHS"); e != nullptr) {
        mtp_shape_graphs = atoi(e) != 0;  // fork (round K3, D3): see mtp_shape_graphs
    }

    // fork (round L): LLAMA_SHAPE_GRAPHS=draft,verify, see shape_graphs_draft. On stderr: a server's log keeps it
    if (const char * e = getenv("LLAMA_SHAPE_GRAPHS"); e != nullptr && *e != '\0') {
        const std::string v = e;
        const bool dflash = model.arch == LLM_ARCH_DFLASH;
        const bool mtp    = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
        if (v.find("draft") != std::string::npos) {
            shape_graphs_draft = dflash && !graph_reuse_disable;
            fprintf(stderr, "llama_context: shape graphs: draft %s\n", shape_graphs_draft ?
                "ON (a DFlash drafter's decodes of up to 16 rows: one graph per row count and kind)" :
                dflash ? "OFF (graph reuse is disabled)" : "OFF (not a DFlash drafter's context)");
        }
        if (v.find("verify") != std::string::npos) {
            shape_graphs_verify = !dflash && !mtp && !graph_reuse_disable;
            fprintf(stderr, "llama_context: shape graphs: verify %s\n", shape_graphs_verify ?
                "ON (decode calls of up to 8 tokens: one graph per row count)" :
                dflash || mtp ? "OFF (a drafter's context)" : "OFF (graph reuse is disabled)");
        }
    } else if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        // the OFF line where the switch applies (round L review M1): a DFlash drafter's decodes, a target's verify
        fprintf(stderr, "llama_context: shape graphs: %s OFF (LLAMA_SHAPE_GRAPHS unset)\n",
            model.arch == LLM_ARCH_DFLASH ? "draft" : "verify");
        fflush(stderr);
    }
    llama_decode_step_announce(); // fork (round M): LLAMA_DECODE_KV_GRID's ON / OFF line, once

    // fork (round L piece 3): LLAMA_PROMPT_LEND=1 (the expert cache lends a prompt batch its buffers) or =host (the CPU
    // check: the context lends), see pp_lend_on; decided at the first reserve, when the MoE cache exists (pp_setup)
    if (const char * e = getenv("LLAMA_PROMPT_LEND"); e != nullptr && *e != '\0' && strcmp(e, "0") != 0) {
        pp_lend_on   = true;
        pp_lend_host = strcmp(e, "host") == 0;
    }

    // fork (round L piece 3, B): LLAMA_PLE_AHEAD=1, see ple_ahead; only a model whose table is read from the mapping
    if (const char * e = getenv("LLAMA_PLE_AHEAD"); e != nullptr && atoi(e) != 0) {
        const bool can = model.per_layer_tok_embd != nullptr && model.can_prefetch.count(model.per_layer_tok_embd) > 0;
        ple_ahead = can;
        fprintf(stderr, "llama_context: PLE read-ahead: %s\n", can ?
            "ON (a prompt batch's next ubatch, and the next prompt batch from the server, read in the background)" :
            "OFF (the model has no per-layer table read from its mapping)");
        fflush(stderr);
    } else if (model.per_layer_tok_embd != nullptr && model.can_prefetch.count(model.per_layer_tok_embd) > 0) {
        // the OFF line where the switch applies (round L review M1)
        fprintf(stderr, "llama_context: PLE read-ahead: OFF (LLAMA_PLE_AHEAD unset)\n");
        fflush(stderr);
    }

    // fork (round L piece 3): LLAMA_PROMPT_BATCH_LINE=1 prints a line for each prompt batch above 64 tokens (see
    // pb_line in decode); a measurement's output, off by default (round L review S1)
    if (const char * e = getenv("LLAMA_PROMPT_BATCH_LINE"); e != nullptr && atoi(e) != 0) {
        pb_line_on = true;
        fprintf(stderr, "llama_context: prompt batch lines: ON (LLAMA_PROMPT_BATCH_LINE)\n");
        fflush(stderr);
    }

    // fork (layer-major prompt order, Basalt port prefill row 4b): asked with LLAMA_PROMPT_LAYER_MAJOR=g (layers a
    // group); decided once the memory exists, before the MoE cache is made (which is told the decision), see lm_prefix
    if (const char * e = getenv("LLAMA_PROMPT_LAYER_MAJOR"); e != nullptr && atoi(e) > 0) {
        lm_asked = atoi(e);
    }
    if (const char * e = getenv("LLAMA_PROMPT_LAYER_MAJOR_CHECK"); e != nullptr && atoi(e) != 0) {
        lm_check = true; // the bit-exactness check without a streamed cache, see lm_check
    }

    if (const char * e = getenv("LLAMA_HOST_TIMING"); e != nullptr && atoi(e) != 0) {
        host_t.on = true;
        host_t.every = atoi(e) > 1 ? atoi(e) : 0; // N > 1: the running totals every N decodes too (a decode loop)
        host_t.mtp   = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // Basalt's GDN window (decode row V1 of the Basalt port): opt-in (LLAMA_GDN_BASALT=1), its KLD is above the floor.
    // The recurrent memory's rows follow it, so it is decided here, before the memory is made
    if (!hparams.vocab_only) {
        const char * e = getenv("LLAMA_GDN_BASALT");
        if (e != nullptr && atoi(e) != 0) {
            cparams.gdn_basalt = model.gdn_basalt_supported(cparams);
            // on stderr (engagement: a server's log hides the library's info lines)
            fprintf(stderr, "%s: gdn_basalt            = %s\n", __func__, cparams.gdn_basalt ? "true" : "false (not supported here)");
            fflush(stderr);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        // round B of the Basalt port (llama-elastic.h): the KV caches made now keep their tensors in elastic buffers
        std::unique_ptr<llama_elastic_request> ereq;
        if (cparams.kv_elastic && !model.no_alloc()) {
            if (cparams.kv_tail > 0) {
                LLAMA_LOG_WARN("%s: elastic KV: not with --kv-tail (the tail's slots follow the cells), the KV stays whole\n", __func__);
            } else if (cparams.training) {
                LLAMA_LOG_WARN("%s: elastic KV: not when training, the KV stays whole\n", __func__);
            } else {
                // LLAMA_ELASTIC_KV_FLOOR (cells) is for tests (grows within a short run); the default is Basalt's
                // solo session's, LLAMA_ELASTIC_KV_SLOTS=1 takes its server's (round L piece 5: pooled slots, 4,096
                // cells at start and a grow of 4,096, the figures of the owner's long run)
                const char * es = getenv("LLAMA_ELASTIC_KV_SLOTS");
                elastic_slots = es != nullptr && atoi(es) != 0;
                int64_t floor = elastic_slots ? LLAMA_ELASTIC_KV_FLOOR_SLOTS : LLAMA_ELASTIC_KV_FLOOR;
                if (const char * e = getenv("LLAMA_ELASTIC_KV_FLOOR"); e != nullptr && atoll(e) > 0) {
                    floor = atoll(e);
                }
                // on stderr as round L's other switch lines: the server's log drops the library's info lines
                fprintf(stderr, "%s: elastic KV: Basalt's server figures (LLAMA_ELASTIC_KV_SLOTS): %s\n", __func__,
                    elastic_slots ? "ON (pooled slots: 4096 cells at start, a grow of 4096)"
                                  : "OFF (a solo session's: 32768 cells at start, a grow of 16384)");
                fflush(stderr);
                ereq = std::make_unique<llama_elastic_request>(floor);
            }
        }

        memory.reset(model.create_memory(params_mem, cparams));

        // fork (round M, the decode step, LLAMA_QSA_POOLED_STORE): see llama_memory_hybrid_idx::pstore_enable
        if (qsa_pstore_mode > 0) {
            auto * mh = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
            const char * why = mh == nullptr ? "the memory has no k-pool indexer cache" : nullptr;
            const size_t bytes = mh != nullptr ? mh->pstore_enable(cparams.n_ubatch, hparams.indexer_head_size,
                    qsa_pstore_mode, &why) : 0;
            if (bytes > 0) {
                fprintf(stderr, "llama_context: QSA pooled-key store ON (Basalt's pooled-only indexer store, idx_pooled: "
                        "%u QSA layers, %.1f MiB, %u pool rows + %u scratch rows of %u F32 each; the QSA layers read "
                        "the pooled keys in place, no pooled-key gather; values: %s)\n", mh->pstore_layers(),
                        bytes/1048576.0, mh->pstore_rows_real(), mh->pstore_scratch(), (unsigned) hparams.indexer_head_size,
                        qsa_pstore_mode == 1 ? "the q8_0 values the gather reads" : "Basalt's unrounded FP32");
            } else {
                fprintf(stderr, "llama_context: QSA pooled-key store OFF (%s)\n", why != nullptr ? why : "?");
                qsa_pstore_mode = 0;
            }
            fflush(stderr);
        }

        if (ereq) {
            for (const auto & why : ereq->refused) {
                LLAMA_LOG_WARN("%s: elastic KV: %s\n", __func__, why.c_str());
            }
            // a draft context (cparams.ctx_other) on the target's card whose caches hold as many cells as the target's
            // (an MTP head's own KV and indexer): they join the target's manager, so they grow, are trimmed and take the
            // MoE cache's slots with the target's cells (one manager per card, as Basalt's one KV budget). The caller's
            // ctx_other, not cparams': an MTP context drops cparams.ctx_other (it owns the target's positions), and alone
            // its KV had no cache to take VRAM from, so its grow was refused and the draft turned off
            const std::shared_ptr<llama_elastic_kv> peer = params.ctx_other != nullptr ? params.ctx_other->elastic_kv : nullptr;
            bool join = peer != nullptr && !ereq->caches.empty();
            for (llama_kv_cache * kv : ereq->caches) {
                join = join && (int64_t) kv->get_size() >= peer->max_cells &&
                    ggml_backend_buft_get_device(ggml_backend_buffer_get_type(kv->get_elastic()->arrays[0].buf.get())) == peer->dev;
            }
            if (ereq->caches.empty()) {
                LLAMA_LOG_WARN("%s: elastic KV: no cache of this model can be elastic, the KV stays whole\n", __func__);
            } else if (join) {
                const int64_t c = peer->cells();
                for (llama_kv_cache * kv : ereq->caches) {
                    std::string err;
                    kv->get_elastic()->extent_cells = peer->step;
                    if (!kv->get_elastic()->map(c, err)) {
                        throw std::runtime_error("elastic KV: the draft's cache cannot back the target's " + std::to_string(c) +
                            " cells: " + err);
                    }
                    kv->set_elastic_mgr(peer.get());
                    peer->kvs.push_back(kv);
                }
                elastic_peer   = peer;
                elastic_joined = ereq->caches;
                LLAMA_LOG_INFO("%s: elastic KV: the draft's %zu caches move with the target's cells (%lld backed)\n", __func__,
                    ereq->caches.size(), (long long) c);
            } else {
                auto mgr = std::make_shared<llama_elastic_kv>();
                mgr->kvs     = ereq->caches;
                mgr->floor   = ereq->floor;
                // round M: the reserve is the backend's (the card is the device without it); the manager keeps a margin
                // free on that card
                llama_vram_reserve_set(cparams.vram_reserve_mib);
                mgr->card_reserve = (int64_t) cparams.vram_reserve_mib << 20;
                if (const char * e = getenv("LLAMA_ELASTIC_MARGIN_MIB"); e != nullptr && atoll(e) >= 0) {
                    mgr->margin_base = atoll(e) << 20;
                }
                mgr->reserve = mgr->margin_base;
                if (const char * e = getenv("LLAMA_ELASTIC_PROMPT_MARGIN_MIB"); e != nullptr && atoll(e) >= 0) {
                    mgr->prompt_extra = atoll(e) << 20;
                }
                // round M (decode speed): the guard on a decode call reads, cuts once or takes a slice back
                // (llama_elastic_kv::decode_guard); =0: the round-M guard (whole regrow on the first decode call)
                if (const char * e = getenv("LLAMA_ELASTIC_DECODE_SLICES"); e != nullptr) {
                    mgr->decode_slices = atoi(e) != 0;
                }
                if (const char * e = getenv("LLAMA_ELASTIC_REGROW_SLICE_MIB"); e != nullptr && atoll(e) > 0) {
                    mgr->slice_bytes = atoll(e) << 20;
                }
                if (const char * e = getenv("LLAMA_ELASTIC_DECODE_SLACK_MIB"); e != nullptr && atoll(e) >= 0) {
                    mgr->decode_slack = atoll(e) << 20;
                }
                if (const char * e = getenv("LLAMA_ELASTIC_SLICE_WHOLE"); e != nullptr) {
                    mgr->slice_whole = atoi(e) != 0;
                    std::fprintf(stderr, "llama_context: LLAMA_ELASTIC_SLICE_WHOLE: %s\n", mgr->slice_whole ? "ON (a segment "
                        "longer than a slice goes whole on a decode call)" : "OFF (a segment longer than a slice waits for "
                        "the idle guard: no decode call maps more than a slice)");
                }
                std::fprintf(stderr, "llama_context: decode-call guard (LLAMA_ELASTIC_DECODE_SLICES): %s\n", mgr->decode_slices ?
                    format("ON (after a prompt the cache takes its room back in slices of at most %lld MiB, one a "
                        "decode call; below the margin one cut with %lld MiB to spare, read again at the next call)",
                        (long long) (mgr->slice_bytes >> 20), (long long) (mgr->decode_slack >> 20)).c_str() :
                    "OFF (the whole regrow on the first decode call after a prompt)");
                std::fflush(stderr);
                // LLAMA_ELASTIC_KV_STEP (cells) is for tests as well; the default is Basalt's
                if (elastic_slots) {
                    mgr->step = LLAMA_ELASTIC_KV_GROW_SLOTS;
                }
                if (const char * e = getenv("LLAMA_ELASTIC_KV_STEP"); e != nullptr && atoll(e) > 0) {
                    mgr->step = atoll(e);
                }
                llama_kv_arena * ar0 = mgr->kvs[0]->get_elastic();
                ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(ar0->arrays[0].buf.get());
                mgr->dev = ggml_backend_buft_get_device(buft);
                mgr->in_graph = (uint64_t (*)()) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(mgr->dev),
                    "ggml_backend_cuda_card_in_graph");
                llama_elastic_api::get(buft, &mgr->gran);
                mgr->max_cells = INT64_MAX;
                for (llama_kv_cache * kv : mgr->kvs) {
                    mgr->max_cells = std::min<int64_t>(mgr->max_cells, std::min<int64_t>(kv->get_elastic()->max_cells(), kv->get_size()));
                    if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(kv->get_elastic()->arrays[0].buf.get())) != mgr->dev) {
                        throw std::runtime_error("elastic KV: the caches of the model are on different devices");
                    }
                    kv->set_elastic_mgr(mgr.get());
                    kv->get_elastic()->extent_cells = mgr->step; // a release gives back what a grow step took
                }
                // only a cache that gives its slots waits for the work in flight; a grow without one never drains
                mgr->drain = [this]() {
                    if (sched) {
                        ggml_backend_sched_synchronize(sched.get());
                    }
                };
                elastic_kv = std::move(mgr);
            }
            ereq.reset();
        }

        // exact KV tail (docs/development/kv-exact-tail.md): refused at start-up when the cache cannot take it, never
        // run without it
        if (cparams.kv_tail > 0) {
            if (cparams.training) {
                throw std::runtime_error("--kv-tail is not supported for training");
            }
            if (!cparams.flash_attn) {
                throw std::runtime_error("--kv-tail needs flash attention (-fa on)");
            }
            // tensor parallelism splits the KV cache along the head axis (llama_meta_device_get_split_state), the
            // tail buffers and the tail sources of the FlashAttention op have no split rule
            if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
                throw std::runtime_error("--kv-tail is not supported with --split-mode tensor (use the layer or row "
                        "split modes, or no --kv-tail)");
            }
            llama_kv_cache * kv = memory ? memory->get_kv_tail_cache() : nullptr;
            if (!kv) {
                throw std::runtime_error("--kv-tail is not supported for this model's cache (sliding-window, DSA, MSA "
                        "and DSV4 caches and models without an attention KV cache are not supported in this version)");
            }
            std::string err;
            if (!kv->tail_enable(cparams.kv_tail, cparams.kv_head, cparams.kv_tail_reserve, cparams.n_ubatch, err)) {
                throw std::runtime_error("--kv-tail is not supported for this model's cache: " + err);
            }
            // the tail mask has one column per cell plus one per slot; the per-sequence cell lists of kv_rows
            // attention (ggml_flash_attn_ext_rows) are not combined with it
            cparams.fused_kv_rows = false;
            cparams.auto_fkvr     = false;
        }

        if (params.path_kv_mean_center != nullptr) {
            // collect every standard llama_kv_cache the memory module keeps for attention
            // layers. hybrid (recurrent + attention) models keep one for their attention
            // sublayers; SWA variants keep a base/SWA pair. bias tensors are matched by
            // model layer id, so layers absent from a given cache are simply skipped.
            std::vector<llama_kv_cache *> kvs;
            if (auto * kv = dynamic_cast<llama_kv_cache *>(memory.get())) {
                kvs.push_back(kv);
            } else if (auto * kv_iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get())) {
                kvs.push_back(kv_iswa->get_base());
                kvs.push_back(kv_iswa->get_swa());
            } else if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
                kvs.push_back(hyb->get_mem_attn());
            } else if (auto * hyb_iswa = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get())) {
                kvs.push_back(hyb_iswa->get_mem_attn()->get_base());
                kvs.push_back(hyb_iswa->get_mem_attn()->get_swa());
            }
            if (kvs.empty()) {
                throw std::runtime_error("path_kv_mean_center is only supported for standard KV caches "
                        "(not recurrent-only or MLA/DSA memory types)");
            }
            for (auto * kv : kvs) {
                if (!kv->load_kv_mean_center(params.path_kv_mean_center)) {
                    throw std::runtime_error("failed to load K-cache mean-centering bias file");
                }
            }
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // layer-major prompt order: on for a target context whose model's graph builds layer ranges and whose memory
        // replays a batch, with the MoE cache's prefill streaming (the order exists so that a streamed expert goes up
        // once a batch). The one owner of the decision: the cache is told it and sizes its ring by it. One line on
        // stderr either way (a server's log hides the library's info lines)
        if (lm_asked > 0) {
            const char * off = nullptr;
            if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
                off = "not a target context";
            } else if (!model.supports_layer_range()) {
                off = "the model's graph does not build layer ranges (llama_model::supports_layer_range)";
            } else if (!memory || !memory->supports_replay()) {
                off = "the memory cannot replay a batch (llama_memory_i::supports_replay)";
            } else if (!lm_check && (cparams.moe_cache_size == 0 || !cparams.moe_stream)) {
                off = "no MoE cache with prefill streaming (--moe-cache-mib, --moe-stream)";
            } else if (lm_asked >= (int32_t) model.hparams.n_layer()) {
                off = "a group would hold every layer";
            }
            lm_group = off == nullptr ? lm_asked : 0;
            if (off == nullptr) {
                fprintf(stderr, "llama_context: layer-major prompt order ON: groups of %d layers for the prompt batches "
                    "of several ubatches (LLAMA_PROMPT_LAYER_MAJOR)%s\n", lm_group, lm_check ? "; check mode "
                    "(LLAMA_PROMPT_LAYER_MAJOR_CHECK): without a streamed MoE cache the boundary is the context's own, "
                    "for the logits test only" : "");
            } else {
                fprintf(stderr, "llama_context: layer-major prompt order OFF (LLAMA_PROMPT_LAYER_MAJOR=%d): %s\n",
                    lm_asked, off);
            }
            fflush(stderr);
        }

        if (cparams.moe_cache_size > 0) {
            // round B (llama-elastic.h): with an elastic KV, the cache's first slots are what the KV can take: its
            // unbacked cells and the reserve, in granules (Basalt's kv_tail_bytes; a solo session has no window headroom)
            size_t elastic_front = 0;
            if (elastic_kv) {
                const int64_t g = (int64_t) std::max<size_t>(elastic_kv->gran, 1);
                const int64_t unbacked = (int64_t) elastic_kv->bytes_for(elastic_kv->max_cells) - (int64_t) elastic_kv->mapped_bytes();
                if (unbacked > 0) {
                    // round M: and what the cache gives besides the KV, in granules as well: the margin and a prompt's,
                    // the pools and graphs allocated after the settle (1 GiB), and what other programs may take of the
                    // card (as much as the reserve again). Past the front a cut takes a whole segment of about 1 GiB
                    const int64_t besides = std::max<int64_t>(elastic_kv->reserve, 0) + elastic_kv->prompt_extra +
                        (1024ll << 20) + std::max<int64_t>(elastic_kv->card_reserve, 0);
                    elastic_front = (size_t) ((unbacked + besides + g - 1)/g*g);
                }
            }
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share,
                params.moe_cache_profile, params.moe_cache_profile_save, cparams.moe_host_op, cparams.moe_stream, elastic_front,
                lm_group);
            if (elastic_kv && moe_cache->elastic()) {
                elastic_kv->cache = moe_cache.get();
            }
        } else if (cparams.moe_host_op || cparams.moe_stream) {
            LLAMA_LOG_WARN("%s: the hosted MoE op and prefill streaming need the MoE cache (moe_cache_size): ignored\n", __func__);
        }

        // --ubatch-fit-cells (the single configuration): the one owner of the switch. ON: the graphs are reserved for a
        // full ubatch at ub_fit cells and for the ubatch of a batch over all the cells at all of them (sched_reserve);
        // decode runs a batch over more cells in smaller ubatches (ubatch_fit_tokens)
        if (cparams.ubatch_fit_cells > 0) {
            const uint32_t n_cells = memory ? memory->n_kv_bound(cparams.n_ctx) : 0;
            std::string why;
            if (n_cells == 0) {
                why = "the memory cannot bound the cells of a graph";
            } else if (!cparams.causal_attn) {
                why = "non-causal attention runs a batch in one ubatch";
            } else if (cparams.ubatch_fit_cells >= n_cells) {
                why = format("the KV has %u cells, within the %u", n_cells, cparams.ubatch_fit_cells);
            }
            if (why.empty()) {
                ub_fit = cparams.ubatch_fit_cells;
                memory->set_reserve_cells(ub_fit);
                fprintf(stderr, "llama_context: ubatch fit ON: the compute buffers hold a %u-token ubatch at %u cells and a "
                        "%u-token one at all %u; a batch over %u cells runs in smaller ubatches (--ubatch-fit-cells)\n",
                        cparams.n_ubatch, ub_fit, ubatch_fit_tokens(n_cells), n_cells, ub_fit);
            } else {
                fprintf(stderr, "llama_context: ubatch fit OFF (--ubatch-fit-cells %u): %s\n", cparams.ubatch_fit_cells, why.c_str());
            }
            fflush(stderr);
        }

        sched_reserve();

        // round B: after the compute buffers, the expert cache takes the VRAM above the reserve (its warm start follows)
        // round M (LLAMA_ELASTIC_ALLOC_ROOM=1): Basalt's order, the cache takes the room last: at the caller's final
        // settle (llama_vram_settle_final, which the server calls after its load's last allocation), not here
        if (elastic_kv) {
            alloc_room_init();
            if (alloc_room.on) {
                elastic_kv->hold = true;
            } else {
                std::string err;
                if (!elastic_kv->settle(err)) {
                    throw std::runtime_error(err);
                }
            }
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }

        if (cparams.kv_tail > 0) {
            // not reached through llama_init_from_model today (and so not covered by any test): a tail needs a
            // quantized V cache, which turns flash attention on without the automatic check; kept for callers that
            // construct the context with FA on auto
            if (!cparams.flash_attn) {
                if (!fa_tail_off_reason.empty()) {
                    throw std::runtime_error("--kv-tail needs flash attention, which the automatic check turned off: " +
                            fa_tail_off_reason + " (the CPU and CUDA backends have FlashAttention with an exact tail)");
                }
                throw std::runtime_error("--kv-tail needs flash attention, which the automatic check turned off here "
                        "(the backend of a layer has no FlashAttention for this model; -fa on to force it)");
            }
            // a FlashAttention op with a tail that the device holding the cache does not take (for example a head size
            // the CUDA tail passes have no combine kernel for) would be scheduled on the CPU and read the cache across
            // the bus at every step: refused instead of running that way silently. Whether a backend takes the op can
            // depend on the number of queries (its kernel choice), so the graphs of a prompt ubatch and of a few smaller
            // batches (decode, speculative verification widths) are split, without allocating, and checked: the
            // scheduler's assignments are read right after the split (ggml_backend_sched_reserve resets them, so the
            // graphs reserved above cannot be inspected any more)
            std::string err;
            {
                llama_memory_context_ptr mctx = memory->init_full();
                if (!mctx) {
                    throw std::runtime_error("failed to initialize memory module");
                }
                const uint32_t n_ub = std::min(cparams.n_ctx, cparams.n_ubatch);
                // one sequence and all of them; with a stream per sequence, a graph always spans every stream
                for (const uint32_t n_seqs : { cparams.kv_unified ? 1u : cparams.n_seq_max, cparams.n_seq_max }) {
                    for (const uint32_t n_per_seq : { 1u, 2u, 3u, 8u, 16u, 64u, n_ub/n_seqs }) {
                        if (!err.empty() || n_per_seq == 0 || n_per_seq*n_seqs > n_ub) {
                            continue;
                        }
                        if (!graph_reserve(n_per_seq*n_seqs, n_seqs, n_seqs, mctx.get(), true)) {
                            throw std::runtime_error("failed to reserve a graph for the --kv-tail device check");
                        }
                        err = tail_fa_on_cpu();
                    }
                    if (n_seqs == cparams.n_seq_max) {
                        break; // the second entry would repeat the same graphs
                    }
                }
            }
            if (!err.empty()) {
                throw std::runtime_error("--kv-tail is not supported for this model on " + err);
            }
            // every attention read of the cache in the reserved graphs must have read the tail as well
            if (!memory->get_kv_tail_cache()->tail_check_reads(err)) {
                throw std::runtime_error("--kv-tail is not supported for this model's attention: " + err);
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    if (host_t.on && (host_t.n_ubatch > 0 || host_t.n_ubatch1 > 0)) {
        host_t.report();
    }
    if (cparams.qsa_ids) {
        qsa_ids_report(" (at exit)");
    }
    if (cparams.qsa_select) {
        qsa_select_report(" (at exit)");
    }
    if (cparams.qsa_select_dec) {
        qsa_select_dec_report(" (at exit)");
    }
    if (qsa_pstore_mode > 0) {
        qsa_pstore_report(" (at exit)");
    }
    for (int w = 0; w < 2; ++w) {
        if ((w == 0 ? shape_graphs_draft : shape_graphs_verify)) {
            shape_graphs_report(w, true);
        }
    }
    if (pp_lend_on) {
        pp_report(true);
    }
    if (ple_ahead) {
        ple_ahead_report(true);
    }
    llama_decode_step_report(true); // fork (round M)
    if (lm_group > 0) {
        // stderr: a server's log hides the library's info lines
        uint64_t skipped = 0;
        for (uint64_t n : lm_skipped) {
            skipped += n;
        }
        fprintf(stderr, "llama_context: layer-major prompt order: %llu batches, %llu graphs before their last group, "
            "%llu batches of several pieces ran piece by piece\n", (unsigned long long) lm_batches,
            (unsigned long long) lm_graphs, (unsigned long long) skipped);
        fflush(stderr);
    }
    if (ub_fit > 0) {
        fprintf(stderr, "llama_context: ubatch fit: %llu batches ran in smaller ubatches, the smallest %u tokens\n",
            (unsigned long long) ub_fit_batches, ub_fit_min);
        fflush(stderr);
    }
    for (auto & ev : nextn_ev) {
        if (ev) {
            ggml_backend_event_free(ev);
            ev = nullptr;
        }
    }
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // round L piece 3: the prompt scheduler goes before its lending buffer type (a loan held now needs no refill)
    pp_e = {};
    if (pp_buft != nullptr) {
        ggml_backend_lend_buft_free(pp_buft);
        pp_buft = nullptr;
    }

    if (auto peer = elastic_peer.lock()) {
        for (llama_kv_cache * kv : elastic_joined) {
            peer->kvs.erase(std::remove(peer->kvs.begin(), peer->kvs.end(), kv), peer->kvs.end());
            kv->set_elastic_mgr(nullptr);
        }
    }
    if (alloc_room.on && alloc_room.set_room != nullptr) {
        alloc_room.set_room(nullptr, nullptr);
        alloc_room.report();
        alloc_room.on = false;
    }
    if (alloc_room.gmgr != nullptr && alloc_room.set_check != nullptr) {
        alloc_room.set_check(nullptr, nullptr, 0);
        alloc_room.graph_report();
        alloc_room.graph_on = false;
        alloc_room.gmgr     = nullptr;
    }
    if (elastic_kv) {
        elastic_kv->log_stats();
    }

    // the hosted MoE synchronizes its backend when it stops, and the members free the backends before the cache
    if (moe_cache) {
        moe_cache->hosted_end();
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

// a FLASH_ATTN_EXT with the exact KV tail: ggml_flash_attn_ext_add_tail stores the tail in src[8] and src[9]
// (src[6] and src[7] are upstream's indexed bias)
static bool llama_fa_has_tail(const ggml_tensor * fa) {
    return fa->op == GGML_OP_FLASH_ATTN_EXT && fa->src[8] != nullptr;
}

std::string llama_context::tail_fa_on_cpu() const {
    const llama_kv_cache * kv = memory ? memory->get_kv_tail_cache() : nullptr;
    for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
        if (node.op != LLM_FUSED_OP_FLASH_ATTN || !llama_fa_has_tail(node.tensor)) {
            continue;
        }
        ggml_backend_t     be  = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
        ggml_backend_dev_t dev = be ? ggml_backend_get_device(be) : nullptr;
        // the split replaces the sources a backend has to copy in (here the cache views) by copies of its own, so where
        // the cache lives is read from the cache
        const ggml_tensor * q  = node.tensor->src[0];
        const ggml_tensor * k  = node.tensor->src[1];
        const ggml_tensor * v  = node.tensor->src[2];
        ggml_backend_buffer_t kbuf = kv ? kv->layer_k_buffer(node.il) : nullptr;
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && kbuf && !ggml_backend_buffer_is_host(kbuf)) {
            return format("%s: FlashAttention with the exact tail is not available there for layer %d (K %s with head "
                    "size %" PRId64 ", V %s with head size %" PRId64 ", %" PRId64 " queries per sequence) and would run on "
                    "the CPU", ggml_backend_buffer_name(kbuf), node.il, ggml_type_name(k->type), k->ne[0],
                    ggml_type_name(v->type), v->ne[0], q->ne[1]);
        }
    }
    return "";
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                llama_log_internal(probe.quiet ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_WARN, "%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                if (probe.op == LLM_FUSED_OP_FLASH_ATTN && llama_fa_has_tail(node.tensor)) {
                    fa_tail_off_reason = format("layer %d's FlashAttention with the exact tail (head size %" PRId64 ", V %s) "
                            "is not available on %s and was assigned to %s", node.il, node.tensor->src[2]->ne[0],
                            ggml_type_name(node.tensor->src[2]->type),
                            device_layer ? ggml_backend_dev_name(device_layer) : "none",
                            device_fused ? ggml_backend_dev_name(device_fused) : "none");
                }
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            llama_log_internal(probe.quiet ? GGML_LOG_LEVEL_INFO : GGML_LOG_LEVEL_WARN, "%s: %s not supported, set to disabled\n",
                    func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // fork: Basalt's QSA form, once (LLAMA_QSA_IDS); its probe graph has the selected-cell attention in every QSA layer
    if (cparams.qsa_ids && !qsa_ids_resolved) {
        qsa_ids_resolved = true;
        if (!cparams.flash_attn) {
            cparams.qsa_ids = false;
            qsa_ids_off     = "flash attention is off";
        } else {
            resolve(llm_fused_op_qsa_ids_probe, cparams.qsa_ids);
            if (!cparams.qsa_ids) {
                qsa_ids_off = "a device does not run FlashAttention over the K/V rows, see above";
            }
        }
        fprintf(stderr, "llama_context: QSA selected-cell attention %s%s%s\n", cparams.qsa_ids ? "ON" : "OFF (",
                cparams.qsa_ids ? " (each token's selected cells by id, the indexer's scores in token windows)" :
                qsa_ids_off.c_str(), cparams.qsa_ids ? "" : ")");
        fflush(stderr);
    }

    // fork (round M, LLAMA_QSA_SELECT): the selection op, once, after the cell-ids path it builds on
    if (cparams.qsa_select && !qsa_select_resolved) {
        qsa_select_resolved = true;
        const uint32_t n_probe = llm_fused_op_qsa_select_probe.n_tokens_per_seq*n_seqs;
        if (!cparams.qsa_ids) {
            cparams.qsa_select = false;
            qsa_select_off     = "the cell-ids path is off: " + qsa_ids_off;
        } else if (n_probe > cparams.n_ubatch) {
            cparams.qsa_select = false;
            qsa_select_off     = format("a ubatch of %u tokens is below the op's %u a sequence", cparams.n_ubatch,
                                        llm_fused_op_qsa_select_probe.n_tokens_per_seq);
        } else {
            resolve(llm_fused_op_qsa_select_probe, cparams.qsa_select);
            if (!cparams.qsa_select) {
                qsa_select_off = "a device does not run ggml_qsa_select, see above";
            }
        }
        if (cparams.qsa_select) {
            fprintf(stderr, "llama_context: QSA selection op ON (a prompt ubatch's QSA selection, 17 tokens a sequence or "
                    "more, as one ggml_qsa_select on Basalt's kernels; decode and verify windows keep the generic chain)\n");
        } else {
            fprintf(stderr, "llama_context: QSA selection op OFF (%s)\n", qsa_select_off.c_str());
        }
        fflush(stderr);
    }

    // fork (round M, the decode step, LLAMA_QSA_SELECT_DEC): the decode form, once, after the cell-ids path
    if (cparams.qsa_select_dec && !qsa_select_dec_resolved) {
        qsa_select_dec_resolved = true;
        if (!cparams.qsa_ids) {
            cparams.qsa_select_dec = false;
            qsa_select_dec_off     = "the cell-ids path is off: " + qsa_ids_off;
        } else {
            resolve(llm_fused_op_qsa_select_dec_probe, cparams.qsa_select_dec);
            if (!cparams.qsa_select_dec) {
                qsa_select_dec_off = "a device does not run ggml_qsa_select, see above";
            }
        }
        if (cparams.qsa_select_dec) {
            fprintf(stderr, "llama_context: QSA decode selection op ON (a decode or verify window's QSA selection, under "
                    "17 tokens a sequence, as one ggml_qsa_select on the kernels Basalt's verifier runs; Basalt's rule: the "
                    "worst kept block may give only its first cells)\n");
        } else {
            fprintf(stderr, "llama_context: QSA decode selection op OFF (%s)\n", qsa_select_dec_off.c_str());
        }
        fflush(stderr);
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    // before the HC probes: a layer that takes the fused read builds no HC pre op
    if (cparams.auto_fhcm) {
        resolve(llm_fused_op_hc_mix_probe, cparams.fused_hc_mix);
        cparams.auto_fhcm = false;
    }

    // fork: the BF16 form is a form of the fused read, built only for reads of more than 512 tokens a ubatch can hold
    if (cparams.auto_fhcmb) {
        const uint32_t n_probe = llm_fused_op_hc_mix_bf16_probe.n_tokens_per_seq*n_seqs;
        if (!cparams.fused_hc_mix) {
            cparams.fused_hc_mix_bf16 = false;
        } else if (n_probe > cparams.n_ubatch) {
            cparams.fused_hc_mix_bf16 = false;
            LLAMA_LOG_INFO("%s: %s off: a ubatch of %u tokens takes the decode form\n", func,
                    llm_fused_op_hc_mix_bf16_probe.name, cparams.n_ubatch);
        } else {
            resolve(llm_fused_op_hc_mix_bf16_probe, cparams.fused_hc_mix_bf16);
        }
        cparams.auto_fhcmb = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

// LLAMA_GRAPH_MEM_REPORT=1 (fork diagnostic): what fills a backend's compute buffer in the reserved prompt graph. The
// buffer's tensors (the nodes' own outputs and the graph inputs placed on the backend) are counted live from their
// first write (inputs: the start) to their last reader (never read: the end), as ggml-alloc frees them; the peak and
// the largest tensors live at it are logged. In-place reuse is not modelled, so the peak is an upper bound.
static void llama_graph_mem_report(ggml_cgraph * gf, ggml_backend_sched_t sched, ggml_backend_t backend, uint32_t n_tokens,
                                   bool fallback) {
    const int n = ggml_graph_n_nodes(gf);
    struct span { int birth; int last; size_t bytes; };
    std::unordered_map<const ggml_tensor *, span> spans;
    const auto base_of = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    const auto counted = [&](const ggml_tensor * t) {
        if (t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false; // weights, caches and other buffers of their own
        }
        return t->op != GGML_OP_NONE || (t->flags & GGML_TENSOR_FLAG_INPUT);
    };
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        // a node the scheduler left unassigned (a reserve without a split of its own, as on a CPU-only build) counts
        // for the last backend, the fallback
        const ggml_backend_t nb = ggml_backend_sched_get_tensor_backend(sched, node);
        if (nb != backend && !(nb == nullptr && fallback)) {
            continue;
        }
        const ggml_tensor * b = base_of(node);
        if (counted(b) && !spans.count(b)) {
            spans[b] = { b->op == GGML_OP_NONE ? 0 : i, -1, ggml_nbytes(b) };
        }
        for (int j = 0; j < GGML_MAX_SRC && node->src[j]; ++j) {
            const ggml_tensor * s = base_of(node->src[j]);
            if (!counted(s)) {
                continue;
            }
            auto it = spans.find(s);
            if (it == spans.end()) {
                it = spans.emplace(s, span{ s->op == GGML_OP_NONE ? 0 : i, -1, ggml_nbytes(s) }).first;
            }
            it->second.last = std::max(it->second.last, i);
        }
    }
    std::vector<int64_t> delta(n + 1, 0);
    for (auto & [t, s] : spans) {
        if (s.last < 0) {
            s.last = n - 1; // never read: a graph output
        }
        delta[s.birth] += (int64_t) s.bytes;
        delta[s.last + 1] -= (int64_t) s.bytes;
    }
    int64_t live = 0, peak = 0;
    int i_peak = 0;
    for (int i = 0; i < n; ++i) {
        live += delta[i];
        if (live > peak) {
            peak = live;
            i_peak = i;
        }
    }
    std::vector<std::pair<size_t, const ggml_tensor *>> at_peak;
    for (const auto & [t, s] : spans) {
        if (s.birth <= i_peak && i_peak <= s.last) {
            at_peak.emplace_back(s.bytes, t);
        }
    }
    std::sort(at_peak.begin(), at_peak.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    const ggml_tensor * pn = ggml_graph_node(gf, i_peak);
    LLAMA_LOG_WARN("%s: %s, %u tokens: peak %.1f MiB (%.1f KiB a token) at node %d of %d, '%s' (%s); %zu tensors live\n",
            __func__, ggml_backend_name(backend), n_tokens, peak / 1048576.0, peak / 1024.0 / std::max<uint32_t>(n_tokens, 1),
            i_peak, n, pn->name, ggml_op_desc(pn), at_peak.size());
    for (size_t k = 0; k < at_peak.size() && k < 16; ++k) {
        const ggml_tensor * t = at_peak[k].second;
        const span & s = spans.at(t);
        LLAMA_LOG_WARN("%s:   %8.1f MiB  %-32s %-12s %-5s [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "] nodes %d-%d\n",
                __func__, at_peak[k].first / 1048576.0, t->name, ggml_op_desc(t), ggml_type_name(t->type),
                t->ne[0], t->ne[1], t->ne[2], t->ne[3], s.birth, s.last);
    }
    // LLAMA_GRAPH_MEM_REPORT=2: the largest tensors anywhere in the graph, live at the peak or not (the cells x tokens
    // tensors of a prompt graph show by a dimension of the reserve's cells)
    static const int level = [] { const char * e = getenv("LLAMA_GRAPH_MEM_REPORT"); return e ? atoi(e) : 0; }();
    if (level >= 2) {
        std::vector<std::pair<size_t, const ggml_tensor *>> all;
        for (const auto & [t, s] : spans) {
            all.emplace_back(s.bytes, t);
        }
        std::sort(all.begin(), all.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        LLAMA_LOG_WARN("%s: %s, %u tokens: the largest of the %zu tensors in the graph\n", __func__, ggml_backend_name(backend),
                n_tokens, all.size());
        for (size_t k = 0; k < all.size() && k < 32; ++k) {
            const ggml_tensor * t = all[k].second;
            const span & s = spans.at(t);
            LLAMA_LOG_WARN("%s:   %8.1f MiB  %-32s %-12s %-5s [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "] nodes %d-%d\n",
                    __func__, all[k].first / 1048576.0, t->name, ggml_op_desc(t), ggml_type_name(t->type),
                    t->ne[0], t->ne[1], t->ne[2], t->ne[3], s.birth, s.last);
        }
    }
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
    // fork: process_ubatch waits for the batched upload of the last graph's inputs before it writes them again
    ggml_backend_sched_set_deferred_host_uploads(sched.get(), true);

    sched_params_cur = params;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    mtp_chain_cache.clear();  // ARC-LAB: built under the old settings

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    // round L piece 3: the prompt scheduler's graphs (pp_setup) are reserved with this result as well
    gf_res_reserve->set_max_nodes(pp_lend_on ? std::max<size_t>(max_nodes, graph_max_nodes(cparams.n_batch)) : max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;

        if (const char * e = getenv("LLAMA_GRAPH_MEM_REPORT"); e != nullptr && atoi(e) != 0) {
            for (auto * backend : backend_ptrs) {
                llama_graph_mem_report(gf, sched.get(), backend, n_tokens, backend == backend_ptrs.back());
            }
        }
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // --ubatch-fit-cells: the other corner, the ubatch a batch over all the cells runs in, at all of them. A graph in
    // between spans fewer cells than this one and fewer tokens than the first, at most the same cells x tokens
    if (ub_fit > 0 && memory) {
        const uint32_t n_cells    = memory->n_kv_bound(cparams.n_ctx);
        const uint32_t n_tok_all  = std::max(n_seqs, std::min(n_tokens, ubatch_fit_tokens(n_cells)));
        memory->set_reserve_cells(0);
        llama_memory_context_ptr mctx_all = memory->init_full();
        memory->set_reserve_cells(ub_fit);
        if (!mctx_all) {
            throw std::runtime_error("failed to initialize memory module");
        }
        const uint32_t n_out_all = std::min(n_tok_all, cparams.n_outputs_max);
        if (model.no_alloc()) {
            std::vector<size_t> sizes(backend_buf_exp_size.size(), 0);
            if (!graph_reserve(n_tok_all, n_seqs, n_out_all, mctx_all.get(), true, sizes.data())) {
                throw std::runtime_error("failed to size the compute buffers of a ubatch at all cells");
            }
            for (size_t i = 0; i < sizes.size(); ++i) {
                backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes[i]);
            }
        } else if (!graph_reserve(n_tok_all, n_seqs, n_out_all, mctx_all.get())) {
            throw std::runtime_error("failed to allocate the compute buffers of a ubatch at all cells");
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    // round L piece 3 (LLAMA_PROMPT_LEND): the prompt scheduler and its buffers' line, over all cells as above
    pp_setup(mctx.get());

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

// ARC-LAB: LLAMA_SYNC_TRIM bit mask (default all on with a SYCL device, else 0; 0 = upstream behaviour): 1 = skip a context synchronize when the
// context queued nothing since its last one, 2 = KV-cache rotation matrices kept on the device (llama-kv-cache.cpp)
bool llama_sycl_present() {
    static const bool v = [] {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("SYCL");
        return reg != nullptr && ggml_backend_reg_dev_count(reg) > 0;
    }();
    return v;
}

int llama_sync_trim() {
    static const int v = [] {
        const char * e = getenv("LLAMA_SYNC_TRIM");
        return e ? atoi(e) : (llama_sycl_present() ? 3 : 0);
    }();
    return v;
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    // ARC-LAB: LLAMA_SYNC_TRIM bit 1 (default on with SYCL): every getter (logits, sampled tokens, nextn rows, ...) synchronizes,
    // and the device's one in-order queue is shared by all contexts. With nothing queued by this context since its
    // last synchronize, its results are already complete: skip the device wait.
    if ((llama_sync_trim() & 1) && !sync_pending && !cparams.pipeline_parallel) {
        return;
    }
    sync_pending = false;

    // fork (round K3, D3): the hosted MoE's tier ranks its next round while the device finishes a hosted graph
    if (moe_cache) {
        moe_cache->hosted_wait();
    }

    const int64_t t_sy0 = host_t.on ? ggml_time_us() : 0; // LLAMA_HOST_TIMING (round K3, D3): the device wait

    ggml_backend_sched_synchronize(sched.get());

    if (host_t.on) {
        host_t.n_sync++;
        host_t.sync_ms += (ggml_time_us() - t_sy0) / 1000.0;
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        for (auto & [key, e] : mtp_chain_cache) {
            e.active = nullptr;  // fork (round K3, D3): the per-shape graphs too
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

static bool llama_mtp_prefill_lean() {
    static const bool v = [] { const char * e = getenv("LLAMA_MTP_PREFILL_LEAN"); return e && atoi(e) != 0; }();
    return v;
}

const float * llama_context::get_embeddings_nextn_gen_data(int64_t gen) {
    if (gen == nextn_gen) {
        synchronize();
        return nextn_cur;
    }
    if (gen == nextn_gen - 1 && nextn_prev != nullptr) {
        const int k = (int) (gen & 1);
        if (nextn_ev[k] && nextn_ev_set[k]) {
            ggml_backend_event_synchronize(nextn_ev[k]);
        } else {
            synchronize();
        }
        return nextn_prev;
    }
    return nullptr;
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

uint32_t llama_context::get_n_capture() const {
    return cparams.n_capture_layers;
}

float * llama_context::get_embeddings_capture() {
    output_reorder();

    return embd_capture.data;
}

float * llama_context::get_embeddings_capture_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_capture.data == nullptr) {
            throw std::runtime_error("no capture embeddings");
        }

        const uint32_t n_cap  = cparams.n_capture_layers;
        const uint32_t n_embd = model.hparams.n_embd;
        const uint32_t row    = n_cap * n_embd;  // width of one concatenated row

        // capture rows always follow the masked (output-row) layout, mirroring the
        // pre-norm masked path: the buffer holds one row per output position.
        const int64_t j = output_resolve_row(i);
        if (j < 0 || (size_t) (j + 1) * row > embd_capture.size) {
            throw std::runtime_error(format("out of range [0, %zu)", embd_capture.size / row));
        }
        return embd_capture.data + (size_t) j * row;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid capture embeddings id %d, reason: %s\n", __func__, i, err.what());
        return nullptr;
    }
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    if (cparams.embeddings_layer_inp[lid] == enable) {
        return;
    }

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_block(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_block != value) {
        // the graphs capture another tensor
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_block = value;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

// fork (round K3, D3): the rows decoding these tokens will gather, read in the background (llama_model::prefetch_next)
void llama_context::prefetch_tokens(llama_seq_id seq_id, llama_pos pos, const llama_token * tokens, int32_t n_tokens,
                                    int32_t i_first) {
    if (!memory || tokens == nullptr || n_tokens <= 0 || i_first < 0 || i_first >= n_tokens) {
        return;
    }
    std::vector<llama_token>    tok(tokens, tokens + n_tokens);
    std::vector<llama_pos>      pos_v(n_tokens);
    std::vector<int32_t>        n_seq_id(n_tokens, 1);
    std::vector<llama_seq_id>   sid(1, seq_id);
    std::vector<llama_seq_id *> seq_ids(n_tokens, sid.data());
    for (int32_t i = 0; i < n_tokens; ++i) {
        pos_v[i] = pos + i;
    }
    llama_ubatch ub = {};
    ub.n_tokens     = (uint32_t) n_tokens;
    ub.n_seq_tokens = (uint32_t) n_tokens;
    ub.n_seqs       = 1;
    ub.n_seqs_unq   = 1;
    ub.n_pos        = 1;
    ub.token        = tok.data();
    ub.pos          = pos_v.data();
    ub.n_seq_id     = n_seq_id.data();
    ub.seq_id       = seq_ids.data();
    ub.seq_id_unq   = sid.data();
    model.prefetch_next(ub, memory->get_kv_tail_cache(), (uint32_t) i_first);
}

void llama_context::prefetch_prompt(llama_seq_id seq_id, llama_pos pos, const llama_token * tokens, int32_t n_tokens,
                                    int32_t i_first) {
    if (!ple_ahead || tokens == nullptr || n_tokens <= i_first) {
        return;
    }
    prefetch_tokens(seq_id, pos, tokens, n_tokens, i_first);
    const int64_t u = ++ple_ahead_n[1];
    if ((u & (u - 1)) == 0) {
        ple_ahead_report(false);
    }
}

void llama_context::ple_ahead_report(bool at_exit) const {
    fprintf(stderr, "llama_context: PLE read-ahead: %lld next ubatches, %lld next prompt batches read ahead%s\n",
        (long long) ple_ahead_n[0], (long long) ple_ahead_n[1], at_exit ? " (at exit)" : "");
    fflush(stderr);
}

// ARC-LAB: chained MTP drafts (independent implementation of the technique described by llamADALL). The draft loop in
// common/speculative.cpp decodes the NextN head once per drafted token, with a host round trip in between. A chain
// decode runs all steps in one graph (qwen35 graph_mtp::build_chain): step j+1 takes step j's argmax token and output
// state on the device. Bit 0: the chain graph applies to this context; bit 1: the head has a trimmed draft vocabulary,
// so in-graph tokens can be looked up in a small device copy of their token_embd rows.
int32_t llama_context::mtp_chain_support() const {
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || model.arch != LLM_ARCH_QWEN35 || model.hparams.n_layer_nextn != 1 ||
        cparams.nextn_layer_offset != 0 || !cparams.flash_attn || !cparams.embeddings_nextn_masked) {
        return 0;
    }
    // per-step K/V views and index slices assume one plain KV cache with a non-transposed V; the chain's steps read no
    // exact tail (fork, 2026-12-13)
    const auto * kv = dynamic_cast<const llama_kv_cache *>(memory.get());
    if (kv == nullptr || kv->get_v_trans() || kv->has_tail()) {
        return 0;
    }
    // fork (2026-12-13): the chain builds Q/K/V per step from separate weights (build_qkv's fused views span the whole
    // ubatch), and maps its argmax to tokens only through a draft head's ids, not a d2t vocabulary map
    if (model.layers[model.hparams.n_layer()].wqkv != nullptr || model.d2t != nullptr) {
        return 0;
    }
    // the chain slices one mask over the whole cache; kv_rows masks (ggml_flash_attn_ext_rows) are laid out per cell list
    if (cparams.fused_kv_rows) {
        if (!mtp_chain_rows_logged) {
            mtp_chain_rows_logged = true;
            LLAMA_LOG_INFO("%s: chained MTP drafts are not available: the unified KV cache attends through kv_rows "
                    "(a non-unified cache or LLAMA_KV_ROWS_DISABLE=1 allows them)\n", __func__);
        }
        return 0;
    }
    const auto & layer = model.layers[model.hparams.n_layer()];
    // same condition as graph_mtp's draft-head branch
    const bool draft_head = layer.nextn.draft_head && layer.nextn.draft_head_ids && !layer.nextn.shared_head_head &&
                            getenv("LLAMA_MTP_DRAFT_HEAD_OFF") == nullptr;
    return 1 | (draft_head ? 2 : 0);
}

void llama_context::set_mtp_chain(uint32_t n_steps) {
    cparams.mtp_chain_n = n_steps;
    if (n_steps == 0) {
        return;  // keeps the last chain's ids readable
    }
    mtp_chain_n_out = 0;
    mtp_chain_top_k_out = 0;

    if (mtp_chain_embd_tried) {
        return;
    }
    mtp_chain_embd_tried = true;

    if ((mtp_chain_support() & 2) == 0) {
        LLAMA_LOG_INFO("%s: MTP chain: no draft head, in-graph tokens use the host token_embd lookup\n", __func__);
        return;
    }

    const auto &  layer = model.layers[model.hparams.n_layer()];
    ggml_tensor * ids   = layer.nextn.draft_head_ids;
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_n_dims(ids) == 1);
    mtp_chain_vocab.resize(ids->ne[0]);
    ggml_backend_tensor_get(ids, mtp_chain_vocab.data(), 0, ggml_nbytes(ids));

    const char * env_gpu = getenv("LLAMA_MTP_CHAIN_GPU_EMBD");
    if (env_gpu && atoi(env_gpu) == 0) {
        LLAMA_LOG_INFO("%s: MTP chain: LLAMA_MTP_CHAIN_GPU_EMBD=0, in-graph tokens use the host token_embd lookup\n", __func__);
        return;
    }

    ggml_tensor *            src = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
    const ggml_backend_dev_t dev = model.dev_layer(model.hparams.n_layer());
    if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ||
        (src->type != GGML_TYPE_PTQ1_0 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_F32)) {
        LLAMA_LOG_INFO("%s: MTP chain: no device copy of token_embd (%s), host lookups\n", __func__, ggml_type_name(src->type));
        return;
    }

    const int64_t n_rows = ids->ne[0];
    const size_t  row    = ggml_row_size(src->type, src->ne[0]);
    GGML_ASSERT(src->nb[1] == row);

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    mtp_chain_ctx.reset(ggml_init(ip));
    ggml_tensor * t = ggml_new_tensor_2d(mtp_chain_ctx.get(), src->type, src->ne[0], n_rows);
    ggml_set_name(t, "mtp_chain_embd");
    mtp_chain_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mtp_chain_ctx.get(), ggml_backend_dev_buffer_type(dev)));
    if (!mtp_chain_buf) {
        LLAMA_LOG_WARN("%s: MTP chain: could not allocate the device token_embd copy, host lookups\n", __func__);
        mtp_chain_ctx.reset();
        return;
    }
    // a weight to the scheduler: ops reading it run on its device (no copy of the table per graph)
    ggml_backend_buffer_set_usage(mtp_chain_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // row k of the copy = token_embd row of draft-head index k, bytes unchanged (same quantization, same latent basis)
    std::vector<uint8_t> staging((size_t) n_rows * row);
    for (int64_t k = 0; k < n_rows; ++k) {
        const int32_t id = mtp_chain_vocab[k];
        GGML_ASSERT(id >= 0 && id < src->ne[1]);
        ggml_backend_tensor_get(src, staging.data() + (size_t) k * row, (size_t) id * src->nb[1], row);
    }
    ggml_backend_tensor_set(t, staging.data(), 0, staging.size());
    mtp_chain_embd = t;

    LLAMA_LOG_INFO("%s: MTP chain: %lld draft-vocab token_embd rows (%s, %.1f MiB) on %s\n", __func__, (long long) n_rows,
            ggml_type_name(src->type), staging.size() / 1048576.0, ggml_backend_dev_name(dev));
}

llama_context::mtp_chain_entry * llama_context::mtp_chain_entry_for(uint32_t n_tokens, bool plain, uint32_t kind) {
    // fork (Basalt port design e): the top-k output is part of the shape; round K3, D3: a plain draft decode's entry
    // (mtp_shape_graphs) is keyed by its row count alone, apart from the chains; round L: and by its kind
    // (LLAMA_SHAPE_GRAPHS: a drafter's input and outputs, a verify window)
    const uint64_t key = plain ? ((uint64_t) 1 << 63) | ((uint64_t) kind << 40) | n_tokens :
            ((uint64_t) cparams.mtp_chain_top_k << 48) | ((uint64_t) cparams.mtp_chain_n << 32) | n_tokens;
    auto it = mtp_chain_cache.find(key);
    if (it != mtp_chain_cache.end()) {
        return &it->second;
    }
    // shapes are catch-up rows (1..n_max+1) + steps: a handful in practice; a drafter's two kinds of up to 16 rows
    if (mtp_chain_cache.size() >= (shape_graphs_draft || shape_graphs_verify ? 40u : 16u)) {
        synchronize();
        mtp_chain_cache.clear();
    }
    const size_t max_nodes = graph_max_nodes();
    mtp_chain_entry e;
    e.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false,
                                         cparams.op_offload));
    if (plain) {
        // the plain decode's scheduler is set up as sched_new() sets up the context's own
        ggml_backend_sched_set_copy_callback(e.sched.get(), sched_copy_experts, this);
        ggml_backend_sched_set_realloc_callback(e.sched.get(), sched_graph_realloc, this);
        ggml_backend_sched_set_deferred_host_uploads(e.sched.get(), true);
    }
    for (auto & res : e.res) { res.reset(new llm_graph_result(max_nodes)); }
    return &(mtp_chain_cache[key] = std::move(e));
}

void llama_context::shape_graphs_report(int which, bool at_exit) const {
    // stderr: a server's log hides the library's info lines; the uses at the 1st, 2nd, 4th ... so that a server ended
    // with TerminateProcess still shows them
    size_t entries = 0;
    for (const auto & [key, e] : mtp_chain_cache) {
        entries += (key >> 63) != 0 && ((key >> 40) & (which == 0 ? 7u : 8u)) != 0;
    }
    fprintf(stderr, "llama_context: shape graphs: %s: %lld uses, %lld on the entry's graph as it was, %zu entries%s\n",
        which == 0 ? "draft" : "verify", (long long) shape_uses[which], (long long) shape_reused[which], entries,
        at_exit ? " (at exit)" : "");
}

// round L piece 3 (LLAMA_PROMPT_LEND): the lending buffer type's lender and the CPU check's wrapper
void * llama_context::pp_lend_cb(void * user_data, size_t size) {
    return static_cast<llama_context *>(user_data)->pp_lend_bytes(size);
}

static ggml_backend_buffer_t llama_pp_wrap_host(ggml_backend_buffer_type_t /*buft*/, void * ptr, size_t size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

void * llama_context::pp_lend_bytes(size_t size) {
    pp_asks++;
    pp_bytes_max = std::max(pp_bytes_max, size);
    void * p = nullptr;
    if (pp_lend_host) {
        // the allocator frees its buffer before it asks for a larger one
        if (pp_host_size < size) {
            pp_host.reset(new uint8_t[size + 256]);
            pp_host_size = size;
        }
        p = (void *) (((uintptr_t) pp_host.get() + 255) & ~(uintptr_t) 255);
    } else if (moe_cache) {
        p = moe_cache->pp_lend(size);
    }
    if (p != nullptr) {
        pp_held = true;
    } else if (pp_batch && !pp_lend_host) {
        // round M: a planned chunk has no buffers but the loan's (a device allocation of their size would stand beside
        // the cache, on a card the cache has filled): the allocation fails and decode() runs the batch again
        pp_short++;
        pp_refused = true;
        fprintf(stderr, "llama_context: prompt on lent buffers: the cache could not lend %.1f MiB to a chunk of the "
            "batch (it lends %.1f MiB now): nothing is allocated in their place, the batch runs again\n",
            size / 1048576.0, moe_cache ? moe_cache->pp_lendable() / 1048576.0 : 0.0);
        fflush(stderr);
        return GGML_BACKEND_LEND_NONE;
    } else if (pp_short++ == 0) {
        fprintf(stderr, "llama_context: prompt on lent buffers: the cache could not lend %.1f MiB, the buffers are "
            "allocated (the first such request; counted at exit)\n", size / 1048576.0);
        fflush(stderr);
    }
    return p;
}

uint32_t llama_context::pp_plan(uint32_t n_tokens_all, uint32_t n_outputs_all) const {
    // Basalt's plan_lend: the largest chunk on the 256-token grid whose buffers the loan holds, up to the batch
    const double   avail = pp_lend_host ? 1e30 : moe_cache ? (double) moe_cache->pp_lendable() : 0.0;
    const uint32_t top   = std::min<uint32_t>(cparams.n_batch, GGML_PAD(n_tokens_all, 256u)) / 256u * 256u;
    for (uint32_t t = top; t > cparams.n_ubatch; t -= 256u) {
        if (pp_a + pp_b*t + pp_c*std::min(t, n_outputs_all) <= avail) {
            return t;
        }
    }
    return 0;
}

void llama_context::pp_setup(const llama_memory_context_i * mctx) {
    pp_return();
    pp_e = {};
    if (!pp_lend_on) {
        // the OFF line where the cache could lend (round L review M1)
        if (!pp_said && moe_cache && moe_cache->pp_buft() != nullptr && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
                model.arch != LLM_ARCH_DFLASH) {
            pp_said = true;
            fprintf(stderr, "llama_context: prompt on lent buffers: OFF (LLAMA_PROMPT_LEND unset)\n");
            fflush(stderr);
        }
        return;
    }
    const char * why = nullptr;
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || model.arch == LLM_ARCH_DFLASH) {
        why = "a drafter's context";
    } else if (cparams.embeddings || !cparams.causal_attn) {
        why = "embeddings or non-causal attention";
    } else if (cparams.kv_tail > 0) {
        why = "the exact KV tail sizes its rows by n_ubatch";
    } else if (lm_group > 0) {
        why = "the layer-major prompt order is on (its pieces are the ubatches)";
    } else if (cparams.n_batch/256u < cparams.n_ubatch/256u + 2u) {
        why = "n_batch is not 512 or more above n_ubatch";
    } else if (!memory || mctx == nullptr) {
        why = "the context has no memory";
    }
    ggml_backend_wrap_fn wrap = nullptr;
    if (why == nullptr) {
        pp_base = nullptr;
        if (pp_lend_host) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                if (backend_ptrs[i] == backend_cpu) {
                    pp_base = backend_buft[i];
                }
            }
            wrap = llama_pp_wrap_host;
            why  = pp_base == nullptr ? "no CPU backend" : nullptr;
        } else {
            pp_base = moe_cache ? moe_cache->pp_buft() : nullptr;
            ggml_backend_dev_t dev = pp_base ? ggml_backend_buft_get_device(pp_base) : nullptr;
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            wrap = reg ? (ggml_backend_wrap_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_from_device_ptr") : nullptr;
            why  = pp_base == nullptr ? "the MoE cache does not stream prompts" :
                   wrap    == nullptr ? "the device's backend cannot wrap lent memory" : nullptr;
        }
    }
    int ib = -1;
    for (size_t i = 0; why == nullptr && i < backend_buft.size(); ++i) {
        if (backend_buft[i] == pp_base) {
            ib = (int) i;
        }
    }
    if (why == nullptr && ib < 0) {
        why = "the lending device's buffer type is not a compute buffer type of this context";
    }
    if (why != nullptr) {
        pp_lend_on = false;
        fprintf(stderr, "llama_context: prompt on lent buffers: OFF (%s)\n", why);
        fflush(stderr);
        return;
    }
    if (pp_buft == nullptr) {
        pp_buft = ggml_backend_lend_buft_new(pp_base, pp_lend_cb, wrap, this);
    }
    std::vector<ggml_backend_buffer_type_t> bufts = backend_buft;
    bufts[ib] = pp_buft;
    const uint32_t cap       = cparams.n_batch;
    const size_t   max_nodes = graph_max_nodes(cap);
    pp_e.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), bufts.data(), backend_ptrs.size(), max_nodes, false,
                                            cparams.op_offload));
    // set up as sched_new() sets up the context's own
    ggml_backend_sched_set_copy_callback(pp_e.sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(pp_e.sched.get(), sched_graph_realloc, this);
    ggml_backend_sched_set_deferred_host_uploads(pp_e.sched.get(), true);
    for (auto & res : pp_e.res) {
        res.reset(new llm_graph_result(max_nodes));
    }

    // the line of the lent buffer's bytes: two chunk sizes with one output and the first with all it may have, measured
    // (not allocated) over all cells
    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t t1     = (cparams.n_ubatch/256u + 1u)*256u;
    const uint32_t t2     = cap/256u*256u;
    const uint32_t o2     = std::min(t1, cparams.n_outputs_max);
    std::vector<size_t> s11(backend_ptrs.size(), 0), s21(backend_ptrs.size(), 0), s12(backend_ptrs.size(), 0);
    const uint32_t save_inp = n_input_tensors;
    std::swap(sched,              pp_e.sched);
    std::swap(gf_res_prev,        pp_e.res);
    std::swap(gf_res_prev_active, pp_e.active);
    graph_reserve(t1, n_seqs, 1, mctx, true, s11.data());
    graph_reserve(t2, n_seqs, 1, mctx, true, s21.data());
    if (o2 > 1) {
        graph_reserve(t1, n_seqs, o2, mctx, true, s12.data());
    } else {
        s12 = s11;
    }
    std::swap(sched,              pp_e.sched);
    std::swap(gf_res_prev,        pp_e.res);
    std::swap(gf_res_prev_active, pp_e.active);
    n_input_tensors = save_inp;
    pp_b = ((double) s21[ib] - (double) s11[ib]) / (t2 - t1);
    pp_c = o2 > 1 ? ((double) s12[ib] - (double) s11[ib]) / (o2 - 1) : 0.0;
    pp_a = (double) s11[ib] - pp_b*t1 - pp_c;
    if (!pp_said) {
        pp_said = true;
        fprintf(stderr, "llama_context: prompt on lent buffers: ON (%s; a prompt batch above n_ubatch %u runs in chunks "
            "of up to %u tokens on the 256-token grid; %s buffer %.1f MiB + %.4f MiB a token + %.4f MiB an output, "
            "measured over %u cells: %.1f MiB at %u tokens)\n",
            pp_lend_host ? "the CPU check: the context lends" : "the MoE cache lends its slots below the ring",
            cparams.n_ubatch, cap, ggml_backend_buft_name(pp_base), pp_a / 1048576.0, pp_b / 1048576.0,
            pp_c / 1048576.0, cparams.n_ctx, s21[ib] / 1048576.0, t2);
        fflush(stderr);
    }
}

void llama_context::pp_batch_end() {
    if (!pp_batch) {
        return;
    }
    pp_batch = false;
    // the buffers go (the loan's memory, or the CPU check's): no graph on them is reused after, and the next batch's
    // first allocation takes them again where the cache lends them then
    ggml_backend_sched_release_buffers(pp_e.sched.get(), pp_buft);
    pp_e.active = nullptr;
    if (!pp_lend_host && moe_cache) {
        moe_cache->pp_pause();
    }
    pp_batches++;
    if ((pp_batches & (pp_batches - 1)) == 0) {
        pp_report(false);
    }
}

void llama_context::pp_return() {
    if (!pp_held) {
        return;
    }
    pp_held = false;
    pp_returns++;
    if (!pp_lend_host && moe_cache) {
        moe_cache->pp_end();
    }
    // the counter line at the 1st, 2nd, 4th, ... return too: the batches' line came before a prompt's return, and a
    // server stopped by a signal prints no line at exit (the 512k job's lent arm read 0 returns)
    if ((pp_returns & (pp_returns - 1)) == 0) {
        pp_report(false);
    }
}

void llama_context::pp_report(bool at_exit) const {
    size_t lends = 0, grown = 0, ended = 0, refilled = 0;
    if (moe_cache && !pp_lend_host) {
        moe_cache->pp_stats(lends, grown, ended, refilled);
    }
    fprintf(stderr, "llama_context: prompt on lent buffers: %lld chunks (%lld tokens, the largest %u) in %lld batches, "
        "%lld prompts' loans returned; %lld buffer requests, the largest %.1f MiB, %lld not lent, %lld batches run "
        "again; the cache: %zu lends, %zu grown in a batch, %zu loans ended, %zu experts refilled%s\n",
        (long long) pp_chunks, (long long) pp_tokens, pp_chunk_max, (long long) pp_batches, (long long) pp_returns,
        (long long) pp_asks, pp_bytes_max / 1048576.0, (long long) pp_short, (long long) pp_agains, lends, grown, ended,
        refilled, at_exit ? " (at exit)" : "");
    fflush(stderr);
}

void llama_context::host_timing::report() const {
    const double nu = n_ubatch > 0 ? n_ubatch : 1;
    const double nd = n_decode > 0 ? n_decode : 1;
    // the buckets as process_ubatch takes them: "graph reset and build" is the result's and the scheduler's reset and
    // the graph build (nothing when the graph is reused); "reuse check or allocation" is can_reuse for a reused graph,
    // else the scheduler's allocation. On stderr: the server's log keeps it at any -lv (the library's info lines go
    // only at -lv 4)
    const char * who = mtp ? "draft" : "target";
    const auto why = [](const std::map<std::string, int> & m) {
        std::string s;
        for (const auto & [k, v] : m) {
            s += (s.empty() ? "" : ", ") + k + " " + std::to_string(v);
        }
        return s.empty() ? std::string("-") : s;
    };
    fprintf(stderr, "llama_context: host timing (LLAMA_HOST_TIMING): %d ubatches of more than one token in %d decodes; "
        "per decode: batch preparation %.3f ms; per ubatch: graph reset and build %.3f ms (%d reused), reuse check or "
        "allocation %.3f ms, inputs %.3f ms, compute call %.3f ms, outputs %.3f ms (%s context; not reused: %s)\n",
        n_ubatch, n_decode, prep_ms/nd, build_ms/nu, n_reused, alloc_ms/nu, set_ms/nu, compute_ms/nu, out_ms/nu, who,
        why(miss).c_str());
    // round K3, D3: the decodes of one token, and the device waits of all decodes
    const double nu1 = n_ubatch1 > 0 ? n_ubatch1 : 1;
    const double nd1 = n_decode1 > 0 ? n_decode1 : 1;
    const double ns  = n_sync > 0 ? n_sync : 1;
    fprintf(stderr, "llama_context: host timing (LLAMA_HOST_TIMING): %d decodes of one token (%s context); per decode: "
        "batch preparation %.3f ms, graph reset and build %.3f ms (%d reused; not reused: %s), reuse check or allocation "
        "%.3f ms, inputs %.3f ms, compute call %.3f ms, outputs %.3f ms; %d device waits in synchronize, %.3f ms each, "
        "%.3f ms in all\n",
        n_decode1, who, prep1_ms/nd1, build1_ms/nu1, n_reused1, why(miss1).c_str(), alloc1_ms/nu1, set1_ms/nu1,
        compute1_ms/nu1, out1_ms/nu1, n_sync, sync_ms/ns, sync_ms);
    // the batched graphs' compute call, and their inputs by class (the five largest)
    std::vector<std::pair<double, std::string>> by;
    for (const auto & [k, v] : set_by) {
        by.emplace_back(v, k);
    }
    std::sort(by.begin(), by.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    std::string inputs;
    for (size_t i = 0; i < by.size() && i < 5; ++i) {
        inputs += format("%s%s %.3f", i == 0 ? "" : ", ", by[i].second.c_str(), by[i].first / nu);
    }
    const double ng = n_graphs > 0 ? n_graphs : 1;
    fprintf(stderr, "llama_context: host timing (LLAMA_HOST_TIMING): %s context, batched graphs: compute call = MoE "
        "cache begin %.3f ms + scheduler %.3f ms (%.1f splits) a graph; inputs a ubatch of more than one token (ms): %s\n",
        who, moe_ms/ng, sched_ms/ng, n_splits/ng, inputs.empty() ? "-" : inputs.c_str());
    // fork (round M): the decode step's parts outside the buckets above (the memory's apply, the guard) and a verify's
    // inputs alone (the classes above mix them with a prompt's)
    {
        std::vector<std::pair<double, std::string>> byd;
        for (const auto & [k, v] : set_by_dec) {
            byd.emplace_back(v, k);
        }
        std::sort(byd.begin(), byd.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        const double nv = n_dec > 0 ? n_dec : 1;
        std::string vin;
        for (size_t i = 0; i < byd.size() && i < 6; ++i) {
            vin += format("%s%s %.3f", i == 0 ? "" : ", ", byd[i].second.c_str(), byd[i].first / nv);
        }
        const double ng1 = n_guard > 0 ? n_guard : 1;
        fprintf(stderr, "llama_context: host timing (LLAMA_HOST_TIMING): %s context, decode step: %d ubatches of 2-16 "
            "tokens: memory apply %.3f ms, upload wait %.3f ms, inputs (ms): %s; %d of one token: memory apply %.3f ms; "
            "guard and regrow %.3f ms a call of up to 16 tokens (%d calls, max %.3f ms)\n",
            who, n_dec, apply_dec_ms/nv, upwait_dec_ms/nv, vin.empty() ? "-" : vin.c_str(), n_ubatch1,
            apply1_ms/nu1, guard_ms/ng1, n_guard, guard_max_ms);
    }
    fflush(stderr);
}

void llama_context::mtp_chain_reuse_stats::report() {
    std::string why;
    for (const auto & [k, v] : miss) {
        why += (why.empty() ? "" : ", ") + k + " " + std::to_string(v);
    }
    fprintf(stderr, "mtp-chain-decode: %d chain decodes, graph reused %d, rebuilt %d (%s); per decode: reuse check or "
            "build+alloc %.3f ms, set_inputs %.3f ms, compute submit %.3f ms\n", n, reused, n - reused,
            why.empty() ? "-" : why.c_str(), build_ms / n, set_ms / n, compute_ms / n);
    n = reused = 0;
    build_ms = set_ms = compute_ms = 0;
    miss.clear();
}

const int32_t * llama_context::get_mtp_chain_ids() {
    synchronize();

    if (mtp_chain_n_out == 0) {
        return nullptr;
    }
    auto & tok = mtp_chain_tok;
    tok.resize(mtp_chain_n_out);
    for (uint32_t s = 0; s < mtp_chain_n_out; ++s) {
        const int32_t v = mtp_chain_out[s];
        if (mtp_chain_vocab.empty()) {
            tok[s] = v;
        } else {
            tok[s] = v >= 0 && v < (int32_t) mtp_chain_vocab.size() ? mtp_chain_vocab[v] : -1;
        }
    }
    return tok.data();
}

// fork (Basalt port design e): the chain graph also outputs each step's k highest logits, so the draft driver can cut
// the chain where p_min or the cumulative rule would have stopped the one-decode-per-draft loop
void llama_context::set_mtp_chain_top_k(uint32_t k) {
    cparams.mtp_chain_top_k = k;
}

const float * llama_context::get_mtp_chain_top(int32_t * k_out) {
    synchronize();

    if (mtp_chain_n_out == 0 || mtp_chain_top_k_out == 0) {
        if (k_out) {
            *k_out = 0;
        }
        return nullptr;
    }
    if (k_out) {
        *k_out = (int32_t) mtp_chain_top_k_out;
    }
    return mtp_chain_top_out.data();
}

void llama_context::set_capture_layers(const std::vector<int32_t> & layer_ids) {
    const int32_t n_layer = (int32_t) model.hparams.n_layer();
    if (layer_ids.size() > LLAMA_MAX_LAYERS) {
        throw std::invalid_argument("Too many capture layers");
    }
    for (int32_t il : layer_ids) {
        if (il < 0 || il >= n_layer || il >= LLAMA_MAX_LAYERS) {
            throw std::invalid_argument("Capture layer index out of range");
        }
    }
    // reset
    cparams.embeddings_capture = false;
    cparams.n_capture_layers   = 0;
    cparams.capture_layer_idx  = {};

    // enabling/disabling capture adds/removes the t_h_capture node from the
    // graph (see llm_graph_result::set_outputs()), so the scheduler's
    // backend-assignment table -- built against whatever topology was live
    // at the last reserve -- must be re-derived before the next decode.
    // Without this, ggml_backend_sched_get_tensor_backend() on the newly
    // introduced t_h_capture tensor correctly reports "unknown" (nullptr),
    // since the scheduler never split a graph that contained it.
    sched_need_reserve = true;

    if (layer_ids.empty()) {
        return;
    }

    uint32_t n = 0;
    for (int32_t il : layer_ids) {
        cparams.capture_layer_idx[n++] = il;
    }

    cparams.n_capture_layers        = n;
    cparams.embeddings_capture      = n > 0;
    // capture rows reuse the masked output-row layout; force masked extraction on.
    cparams.embeddings_nextn_masked = true;
}

void llama_context::set_dspark_ctx(const float * feat, int64_t n_ctx_rows, int64_t n_embd_cap, const int32_t * pos) {
    if (n_ctx_rows <= 0 || n_embd_cap <= 0 || feat == nullptr) {
        // reset: no staged context (e.g. before the very first drafter round,
        // where the whole prompt still needs to go through as context on the
        // first call, or between unrelated decodes).
        dspark_ctx.n_ctx_rows = 0;
        dspark_ctx.n_embd_cap = 0;
        dspark_ctx.v_ctx_feat.clear();
        dspark_ctx.v_ctx_pos.clear();
        return;
    }

    dspark_ctx.n_ctx_rows = n_ctx_rows;
    dspark_ctx.n_embd_cap = n_embd_cap;

    dspark_ctx.v_ctx_feat.assign(feat, feat + (size_t) n_ctx_rows * (size_t) n_embd_cap);

    dspark_ctx.v_ctx_pos.resize((size_t) n_ctx_rows);
    if (pos != nullptr) {
        std::copy(pos, pos + n_ctx_rows, dspark_ctx.v_ctx_pos.begin());
    } else {
        // caller didn't supply explicit positions: assume a contiguous run
        // ending just before the current staged sequence length. this is a
        // convenience default; callers doing real multi-round decoding should
        // pass explicit positions since the growing-cache bookkeeping (Phase 2)
        // owns the authoritative position numbering.
        std::iota(dspark_ctx.v_ctx_pos.begin(), dspark_ctx.v_ctx_pos.end(), 0);
    }
}

// fork: a drafter's context rows, Basalt's Dflash2CtxRows (src/basalt/include/basalt/models/qwen4exp/decode/
// dflash2_vocab.hpp; Basalt's Dflash2Drafter::bind, note_prompt and ctx_send in src/models/qwen4exp/decode/dflash2.cpp)
bool llama_context::draft_ctx_rows_enable() {
    if (draft_ctx_ring) {
        return true;
    }
    const char * why = nullptr;
    const llama_model * tgt = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    ggml_tensor * head = tgt ? tgt->output : nullptr;
    if (model.d2t == nullptr) {
        why = "the drafter's head scores the whole vocabulary (no d2t map)";
    } else if (head == nullptr) {
        why = "no target context with an output head";
    } else if (head->ne[0] != (int64_t) model.hparams.n_embd) {
        why = "the target's head is not as wide as the drafter's hidden state";
    } else if (tgt->w_scales.get_input(head) != nullptr) {
        why = "the target's head has an input scale";
    } else if (model.d2t->type != GGML_TYPE_I64 || ggml_n_dims(model.d2t) != 1) {
        why = "the d2t map is not a vector of I64 ids";
    }
    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();
    std::vector<int32_t> listed;
    if (why == nullptr) {
        std::vector<int64_t> d2t((size_t) model.d2t->ne[0]);
        ggml_backend_tensor_get(model.d2t, d2t.data(), 0, ggml_nbytes(model.d2t));
        std::vector<uint8_t> seen((size_t) n_vocab, 0);
        for (const int64_t t : d2t) {
            if (t < 0 || t >= n_vocab || t >= head->ne[1] || seen[(size_t) t]++) {
                why = "the d2t map repeats an id or holds one outside the vocabulary";
                break;
            }
            listed.push_back((int32_t) t);
        }
        if (why == nullptr && (int64_t) listed.size() + basalt::core::Dflash2CtxRows::kRows >= n_vocab) {
            why = "the vocabulary has no room for the context rows beside the listed ones";
        }
    }
    if (why != nullptr) {
        // the server drops the library's info lines: the switch's lines go to stderr
        fprintf(stderr, "%s: draft context rows OFF: %s\n", __func__, why);
        fflush(stderr);
        return false;
    }

    draft_ctx_ring = std::make_shared<basalt::core::Dflash2CtxRows>();
    draft_ctx_ring->reset(n_vocab, listed.data(), (int64_t) listed.size());
    draft_ctx_stage.assign((size_t) basalt::core::Dflash2CtxRows::kRows, -1);
    draft_ctx_rows.slot.assign((size_t) basalt::core::Dflash2CtxRows::kRows, 0);
    draft_ctx_rows.bias.assign((size_t) basalt::core::Dflash2CtxRows::kRows, 0.0f);
    draft_ctx_rows_at = -1;
    draft_ctx_rows_form();
    sched_need_reserve = true;
    // the listed tokens score on the drafter's own head when it ships one (a reduced vocabulary does; a pack's drafter
    // carries the target's int8 rows of its vocabulary, copied at load), the context rows on the target's head; Basalt's
    // Dflash2Drafter reads both from the target's int8 head. The line names both heads (round L review M3)
    fprintf(stderr, "%s: draft context rows ON: %lld rows (%lld a prompt at most) beside %zu listed tokens; the listed "
            "tokens score on %s (%s), the context rows on the target's head (%s)\n", __func__,
            (long long) basalt::core::Dflash2CtxRows::kRows, (long long) basalt::core::Dflash2CtxRows::kPromptRows,
            listed.size(), model.output != nullptr ? "the drafter's own head" : "the target's head",
            ggml_type_name(model.output != nullptr ? model.output->type : head->type), ggml_type_name(head->type));
    fflush(stderr);
    return true;
}

// the graph's form of the ring: what Basalt's upload sends (the rows noted since the last one, at their ring
// positions), and for an unused slot a token that no slot and no listed row holds, its logit -inf
void llama_context::draft_ctx_rows_form() {
    if (!draft_ctx_ring || draft_ctx_ring->noted() == draft_ctx_rows_at) {
        return;
    }
    draft_ctx_rows_at = draft_ctx_ring->noted();
    // the copy is synchronous here (set_input), so the staging is free again at once
    const basalt::core::Dflash2CtxRows::Upload u = draft_ctx_ring->stage(draft_ctx_stage.data());
    draft_ctx_ring->sent(u);
    draft_ctx_ring->released();

    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();
    int32_t free_id = 0;
    for (size_t i = 0; i < draft_ctx_stage.size(); ++i) {
        const int32_t t = draft_ctx_stage[i];
        if (t >= 0) {
            draft_ctx_rows.slot[i] = t;
            draft_ctx_rows.bias[i] = 0.0f;
            continue;
        }
        while (free_id < n_vocab && draft_ctx_ring->scored(free_id) != 0) {
            ++free_id;
        }
        GGML_ASSERT(free_id < n_vocab); // enable checked the room
        draft_ctx_rows.slot[i] = free_id++;
        draft_ctx_rows.bias[i] = -INFINITY;
    }
}

void llama_context::draft_ctx_rows_note_prompt(const llama_token * ids, int64_t n) {
    if (!draft_ctx_ring || ids == nullptr || n <= 0) {
        return;
    }
    draft_ctx_ring->note_prompt(ids, n);
    draft_ctx_rows_form();
}

void llama_context::draft_ctx_rows_note(const llama_token * ids, int32_t n) {
    if (!draft_ctx_ring || ids == nullptr) {
        return;
    }
    for (int32_t i = 0; i < n; ++i) {
        draft_ctx_ring->note(ids[i]);
    }
    draft_ctx_rows_form();
}

int32_t llama_context::draft_ctx_rows_scored(llama_token t) const {
    if (!draft_ctx_ring || t < 0 || t >= (llama_token) model.vocab.n_tokens()) {
        return -1;
    }
    return draft_ctx_ring->scored(t);
}

int64_t llama_context::draft_ctx_rows_noted() const {
    return draft_ctx_ring ? draft_ctx_ring->noted() : -1;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    // fork (round M, LLAMA_SERVER_KEEP_SAMPLER): the chain attached to seq_id again (a server slot's kept sampler,
    // reset for its next request): its backend state and the graphs that sample with it stand, no reserve
    if (sampler) {
        const auto it = sampling.samplers.find(seq_id);
        if (it != sampling.samplers.end() && it->second == sampler) {
            return true;
        }
    }

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end,
        llama_cvec_mode   mode) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d, mode = %d\n", __func__, il_start, il_end, (int) mode);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end, mode);

    sched_need_reserve = true;

    return res;
}

void llama_context::set_adapter_cvec_seq(llama_seq_id seq_id, bool enabled) {
    if (cvec->set_seq(seq_id, enabled)) {
        // the graphs now carry the per-token mask
        sched_need_reserve = true;
    }
}


llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    // layer-major prompt order: a replayed piece's memory state was put back by replay_seek
    const int64_t t_ap0 = host_t.on ? ggml_time_us() : 0; // fork (round M): the apply's time, LLAMA_HOST_TIMING
    extern thread_local bool llama_hybrid_apply_timing;   // fork (round M): a hybrid-indexer memory's apply in parts
    llama_hybrid_apply_timing = host_t.on && ubatch.n_tokens <= LLAMA_DECODE_KV_GRID_TOKENS;
    const bool apply_ok = !mctx || lm_cur.replay || mctx->apply();
    llama_hybrid_apply_timing = false;
    if (!apply_ok) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    const bool host_dec = host_t.on && gtype != LLM_GRAPH_TYPE_ENCODER && ubatch.n_tokens > 1 &&
                          ubatch.n_tokens <= LLAMA_DECODE_KV_GRID_TOKENS;
    if (host_t.on && gtype != LLM_GRAPH_TYPE_ENCODER && ubatch.n_tokens <= LLAMA_DECODE_KV_GRID_TOKENS) {
        (host_dec ? host_t.apply_dec_ms : host_t.apply1_ms) += (ggml_time_us() - t_ap0) / 1000.0;
        host_t.n_dec += host_dec;
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    static const bool chain_stats_on = [] {
        const char * e = getenv("LLAMA_MTP_DRAFT_TIMING");
        return e && atoi(e) != 0;
    }();
    const bool chain_stats = chain_stats_on && cparams.mtp_chain_n > 0;
    const int64_t t_cs0 = chain_stats ? ggml_time_us() : 0;

    // LLAMA_HOST_TIMING (fork): the phases of a decode's ubatch (the encoder's are not counted: the per-decode parts
    // would not match the per-ubatch ones); a ubatch of one token (a draft's) has its own parts (round K3, D3)
    const bool host_on  = host_t.on && gtype != LLM_GRAPH_TYPE_ENCODER;
    const bool host_one = ubatch.n_tokens == 1;
    const int64_t t_h0 = host_on ? ggml_time_us() : 0;
    int64_t t_hb = t_h0; // after the graph build

    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
        // fork (round K3, D3): the hosted MoE takes the graph's hosted layers from its last start
        if (moe_cache) {
            moe_cache->hosted_reuse();
        }
        if (chain_stats) {
            mtp_chain_rs.reused++;
        }
        if (host_on) {
            (host_one ? host_t.n_reused1 : host_t.n_reused)++;
        }
    } else {
        if (chain_stats) {
            const std::string why = graph_reuse_disable ? std::string("disabled") : res->reuse_miss_reason(gparams);
            mtp_chain_rs.miss[why.empty() ? std::string("?") : why]++;
        }
        if (host_on) {
            const std::string why = graph_reuse_disable ? std::string("disabled") :
                gf_res_prev_active != res ? std::string("no previous graph") : res->reuse_miss_reason(gparams);
            (host_one ? host_t.miss1 : host_t.miss)[why.empty() ? std::string("?") : why]++;
        }
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (host_on) {
            t_hb = ggml_time_us();
        }

        n_built++;
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active = res;
    }

    const int64_t t_cs1 = chain_stats ? ggml_time_us() : 0;
    const int64_t t_ha  = host_on ? ggml_time_us() : 0; // after the scheduler's reset and allocation

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // fork: the last graph's batched upload may still read them (ggml_backend_sched_set_deferred_host_uploads)
        const int64_t t_uw0 = host_dec ? ggml_time_us() : 0;
        ggml_backend_sched_wait_host_uploads(sched.get());
        if (host_dec) {
            host_t.upwait_dec_ms += (ggml_time_us() - t_uw0) / 1000.0; // fork (round M)
        }

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        if (host_on && !host_one) {
            // LLAMA_HOST_TIMING (round K3, D3): llm_graph_result::set_inputs's loop, each input's time by its class
            for (auto & input : res->inputs) {
                const int64_t t_i0 = ggml_time_us();
                input->set_input(&ubatch);
                const double ms = (ggml_time_us() - t_i0) / 1000.0;
                host_t.set_by[typeid(*input).name()] += ms;
                if (host_dec) {
                    host_t.set_by_dec[typeid(*input).name()] += ms; // fork (round M): a verify's inputs alone
                }
            }
        } else {
            res->set_inputs(&ubatch);
        }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // a streamed table: the next ubatch's rows are read while this one computes (a prompt in several ubatches)
    if (mctx && model.has_streamed()) {
        if (const llama_ubatch * next = mctx->get_ubatch_next()) {
            model.prefetch_streamed(*next, mctx);
        }
    }
    // fork (round L piece 3, B, LLAMA_PLE_AHEAD): a mapped table's rows of the next ubatch, read in the background (this
    // ubatch is in the cells: the next one's predecessors are found)
    if (ple_ahead && mctx && memory) {
        if (const llama_ubatch * next = mctx->get_ubatch_next()) {
            model.prefetch_next(*next, memory->get_kv_tail_cache(), 0);
            const int64_t u = ++ple_ahead_n[0];
            if ((u & (u - 1)) == 0) {
                ple_ahead_report(false);
            }
        }
    }

    const int64_t t_cs2 = chain_stats ? ggml_time_us() : 0;
    const int64_t t_hs  = host_on ? ggml_time_us() : 0; // after the inputs

    // fork (round M, LLAMA_ELASTIC_ALLOC_ROOM): the CUDA pool a prompt ubatch grows inside its graph is mapped before
    // it, out of the room the expert cache gives first (the most pool per token of the ubatches before)
    const bool room_pool = alloc_room.on && alloc_room.pool_reserve != nullptr && ubatch.n_tokens >= 1024;
    if (room_pool) {
        alloc_room_pool(ubatch.n_tokens);
    }

    const int64_t t_gc0  = ggml_time_us();
    const auto    status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    t_compute_us += ggml_time_us() - t_gc0;

    if (room_pool) {
        size_t peak = 0, mapped = 0;
        alloc_room.pool_peak(alloc_room.backend, &peak, &mapped);
        alloc_room.rate = std::max(alloc_room.rate, (double) peak/ubatch.n_tokens);
    }

    if (host_on) {
        const int64_t t_hc = ggml_time_us();
        (host_one ? host_t.n_ubatch1   : host_t.n_ubatch)++;
        (host_one ? host_t.build1_ms   : host_t.build_ms)   += (t_hb - t_h0) / 1000.0;
        (host_one ? host_t.alloc1_ms   : host_t.alloc_ms)   += (t_ha - t_hb) / 1000.0;
        (host_one ? host_t.set1_ms     : host_t.set_ms)     += (t_hs - t_ha) / 1000.0;
        (host_one ? host_t.compute1_ms : host_t.compute_ms) += (t_hc - t_hs) / 1000.0;
    }

    if (chain_stats) {
        const int64_t t_cs3 = ggml_time_us();
        mtp_chain_rs.build_ms   += (t_cs1 - t_cs0) / 1000.0;
        mtp_chain_rs.set_ms     += (t_cs2 - t_cs1) / 1000.0;
        mtp_chain_rs.compute_ms += (t_cs3 - t_cs2) / 1000.0;
        if (++mtp_chain_rs.n == 64) {
            mtp_chain_rs.report();
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        // fork: the deferred PLE rows (llama-host-rows.h) the device did not take are withdrawn
        for (auto & input : res->inputs) {
            input->compute_failed();
        }
        ret = status;
        return nullptr;
    }

    // fork (LLAMA_QSA_IDS): the use counter, the QSA layers that attended through their selection ids
    if (res->qsa_ids_layers > 0) {
        qsa_ids_count(ubatch.n_tokens, res->qsa_ids_layers);
    }
    // fork (round M, LLAMA_QSA_SELECT): the QSA layers whose selection was one ggml_qsa_select
    if (res->qsa_select_layers > 0) {
        qsa_select_count(ubatch.n_tokens, res->qsa_select_layers);
    }
    // fork (round M, the decode step, LLAMA_QSA_SELECT_DEC): those of a decode or verify window
    if (res->qsa_select_dec_layers > 0) {
        qsa_select_dec_count(ubatch.n_tokens, res->qsa_select_dec_layers);
    }
    // fork (round M, the decode step, LLAMA_QSA_POOLED_STORE): the QSA layers that read the pooled-key store
    if (res->qsa_pstore_layers > 0) {
        qsa_pstore_count(res->qsa_pstore_layers);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

void llama_context::qsa_ids_count(uint32_t n_tokens, int32_t n_layers) {
    qsa_ids_ubatches++;
    qsa_ids_passes += n_layers;
    qsa_ids_tokens += n_tokens;
    if ((qsa_ids_ubatches & (qsa_ids_ubatches - 1)) == 0) {
        qsa_ids_report("");
    }
}

void llama_context::qsa_ids_report(const char * when) const {
    // on stderr: a server's log hides the library's info lines, and a job checks the use count
    fprintf(stderr, "llama_context: QSA selected-cell attention: %lld ubatches, %lld layer passes, %lld tokens%s\n",
            (long long) qsa_ids_ubatches, (long long) qsa_ids_passes, (long long) qsa_ids_tokens, when);
    fflush(stderr);
}

void llama_context::qsa_select_count(uint32_t n_tokens, int32_t n_layers) {
    qsa_select_ubatches++;
    qsa_select_passes += n_layers;
    qsa_select_tokens += n_tokens;
    if ((qsa_select_ubatches & (qsa_select_ubatches - 1)) == 0) {
        qsa_select_report("");
    }
}

void llama_context::qsa_select_report(const char * when) const {
    fprintf(stderr, "llama_context: QSA selection op: %lld ubatches, %lld layer passes, %lld tokens%s\n",
            (long long) qsa_select_ubatches, (long long) qsa_select_passes, (long long) qsa_select_tokens, when);
    fflush(stderr);
}

void llama_context::qsa_select_dec_count(uint32_t n_tokens, int32_t n_layers) {
    qsa_select_dec_ubatches++;
    qsa_select_dec_passes += n_layers;
    qsa_select_dec_tokens += n_tokens;
    if ((qsa_select_dec_ubatches & (qsa_select_dec_ubatches - 1)) == 0) {
        qsa_select_dec_report("");
    }
}

void llama_context::qsa_pstore_count(int32_t n_layers) {
    qsa_pstore_ubatches++;
    qsa_pstore_passes += n_layers;
    if ((qsa_pstore_ubatches & (qsa_pstore_ubatches - 1)) == 0) {
        qsa_pstore_report("");
    }
}

void llama_context::qsa_pstore_report(const char * when) const {
    fprintf(stderr, "llama_context: QSA pooled-key store: %lld ubatches, %lld layer passes%s\n",
            (long long) qsa_pstore_ubatches, (long long) qsa_pstore_passes, when);
    fflush(stderr);
}

void llama_context::qsa_select_dec_report(const char * when) const {
    fprintf(stderr, "llama_context: QSA decode selection op: %lld ubatches, %lld layer passes, %lld tokens%s\n",
            (long long) qsa_select_dec_ubatches, (long long) qsa_select_dec_passes, (long long) qsa_select_dec_tokens,
            when);
    fflush(stderr);
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;
    sync_pending = true;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // extract multi-layer capture embeddings (concatenated per position).
    // single bulk copy: t_h_capture is already [n_capture * n_embd, n_tokens].
    if (embd_capture.data && cparams.n_capture_layers > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_tensor * t_cap = res->get_h_capture();
        if (!t_cap) {
            LLAMA_LOG_ERROR("%s: target graph did not produce requested capture layers\n", __func__);
            return -1;
        }
        ggml_backend_t backend_c = ggml_backend_sched_get_tensor_backend(sched.get(), t_cap);
        GGML_ASSERT(backend_c != nullptr);
        const uint32_t row = cparams.n_capture_layers * hparams.n_embd;
        GGML_ASSERT(n_tokens * (int64_t) row <= (int64_t) embd_capture.size);
        ggml_backend_tensor_get_async(backend_c, t_cap, embd_capture.data, 0, (size_t) n_tokens * row * sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// fork (layer-major prompt order, Basalt port prefill row 4b): the groups of layers before the last one, for a prompt
// batch of several pieces (ubatches). Group 0 applies each piece to the memory, keeps the state its apply derived
// (replay_save) and writes the residual after its layers to the piece's rows of the boundary; each later group puts a
// piece's state back (replay_seek) and runs its layers on those rows. The last group runs in decode's loop, which reads
// the outputs. Returns 0 if the batch goes on: used, the prefix ran (the loop replays the pieces); else the batch runs
// piece by piece, with lm_cur.replay set if its first piece is applied already (a memory that cannot replay). Any other
// value: decode's error code.
int llama_context::lm_prefix(llama_memory_context_i * mctx, bool & used) {
    used   = false;
    lm_cur = {};
    if (lm_group <= 0 || mctx == nullptr || mctx->n_ubatches() < 2) {
        return 0;
    }
    const int32_t  n_layer    = (int32_t) model.hparams.n_layer();
    const uint32_t n_pieces   = mctx->n_ubatches();
    // without a streamed cache only the check mode runs the order (every piece size, the boundary the context's own)
    const int64_t  cache_min  = moe_cache ? moe_cache->lm_stream_min() : 0;
    const bool     own        = cache_min <= 0 && lm_check;
    const int64_t  stream_min = own ? 1 : cache_min;
    // a batch of several pieces that runs piece by piece: counted by reason, the first of each on stderr
    static const char * const why_text[LM_SKIP_N] = {
        "the MoE cache does not stream prompts",
        "embeddings, non-causal attention, an MTP chain or layer taps",
        "its first piece is below the stream size or holds several sequences",
        "the memory did not keep the first piece's state (replay_save)",
        "the MoE cache has no room for the boundary beside the ring",
    };
    const auto skip = [&](int why) {
        if (lm_skipped[why]++ == 0) {
            fprintf(stderr, "llama_context: layer-major prompt order: a batch of %u pieces runs piece by piece: %s "
                "(the first such batch; counted at exit)\n", n_pieces, why_text[why]);
            fflush(stderr);
        }
    };
    bool taps = cparams.embeddings_layer_inp_dev || cparams.n_capture_layers > 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        taps = taps || cparams.embeddings_layer_inp[il];
    }
    if (stream_min <= 0) {
        skip(0);
        return 0;
    }
    if (cparams.embeddings || !cparams.causal_attn || cparams.mtp_chain_n > 0 || taps) {
        skip(1);
        return 0;
    }
    const llama_ubatch & u0 = mctx->get_ubatch();
    if ((int64_t) u0.n_tokens < stream_min || u0.n_seqs_unq != 1) {
        skip(2);
        return 0;
    }
    const llama_seq_id seq0 = u0.seq_id[0][0];
    const llama_pos    pos0 = u0.pos[0];

    // the first piece's state decides whether this memory replays
    if (!mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        return -3;
    }
    if (!mctx->replay_save()) {
        skip(3);
        lm_cur.replay = true; // the loop takes the first piece as applied
        return 0;
    }

    // the residual between layers: qwen4exp's hc streams, else one row
    const int64_t width = (int64_t) model.hparams.n_embd*std::max<uint32_t>(1, model.hparams.dsv4_hc_mult);
    ggml_tensor * boundary = own ? lm_check_boundary(width, ub_run, n_pieces)
                                 : moe_cache->lm_begin(width, ub_run, n_pieces);
    if (boundary == nullptr) {
        skip(4);
        lm_cur.replay = true;
        return 0;
    }

    if (boundary != lm_key_t || boundary->data != lm_key_data || boundary->ne[2] != lm_key_n) {
        lm_gen++;
        lm_key_t    = boundary;
        lm_key_data = boundary->data;
        lm_key_n    = boundary->ne[2];
    }

    const auto fail = [&](ggml_status status) -> int {
        LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, seq0, pos0);
        memory->seq_rm(seq0, pos0, -1);
        lm_cur = {};
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            default:                       return -3;
        }
    };

    used = true;
    lm_batches++;
    const int64_t t_lm0 = host_t.on ? ggml_time_us() : 0;
    const int32_t n_groups = (n_layer + lm_group - 1)/lm_group;
    const llm_graph_type gtype = ctx_type_to_graph_type(cparams.ctx_type);
    for (int32_t gi = 0; gi + 1 < n_groups; ++gi) {
        for (uint32_t k = 0; k < n_pieces; ++k) {
            if (gi == 0 && k > 0) {
                // the next piece, applied by process_ubatch below and saved after
                if (!mctx->next()) {
                    return fail(GGML_STATUS_FAILED);
                }
            } else if (gi > 0 && !mctx->replay_seek(k)) {
                LLAMA_LOG_ERROR("%s: the memory did not replay piece %u\n", __func__, k);
                return fail(GGML_STATUS_FAILED);
            }
            const llama_ubatch & ubatch = mctx->get_ubatch();

            lm_cur.il_begin = gi*lm_group;
            lm_cur.il_end   = (gi + 1)*lm_group;
            lm_cur.piece    = k;
            lm_cur.boundary = boundary;
            lm_cur.gen      = lm_gen;
            lm_cur.replay   = gi > 0 || k == 0; // piece 0 of group 0 was applied above
            if (!own) {
                moe_cache->lm_piece(gi, k);
            }
            n_outputs = 0; // the graphs before the last group have no outputs

            ggml_status status;
            const auto * res = process_ubatch(ubatch, gtype, mctx, status);
            if (!res) {
                return fail(status);
            }
            if (gi == 0 && k > 0 && !mctx->replay_save()) {
                LLAMA_LOG_ERROR("%s: the memory did not keep the state of piece %u\n", __func__, k);
                return fail(GGML_STATUS_FAILED);
            }
            lm_graphs++;
        }
    }

    // every layer-major batch says so on stderr (the engagement a job checks before it reports a number for the order)
    if (host_t.on) {
        fprintf(stderr, "llama_context: layer-major batch %llu: %u pieces of up to %u tokens, %d groups of %d layers; "
            "the groups before the last took %.1f ms to queue\n", (unsigned long long) lm_batches, n_pieces,
            ub_run, n_groups, lm_group, (ggml_time_us() - t_lm0)/1000.0);
    } else {
        fprintf(stderr, "llama_context: layer-major batch %llu: %u pieces of up to %u tokens, %d groups of %d layers\n",
            (unsigned long long) lm_batches, n_pieces, ub_run, n_groups, lm_group);
    }
    fflush(stderr);

    // the last group's layers, for the loop
    lm_cur.il_begin = (n_groups - 1)*lm_group;
    lm_cur.il_end   = -1;
    lm_cur.piece    = 0;
    lm_cur.boundary = boundary;
    lm_cur.gen      = lm_gen;
    lm_cur.replay   = true;
    lm_cur.own      = own;
    return 0;
}

ggml_tensor * llama_context::lm_check_boundary(int64_t width, int64_t rows, int64_t n_pieces) {
    // one F32 [width, rows, n_pieces] tensor in a buffer of the first layer's device, kept while it is large enough
    const size_t need = (size_t) width*rows*n_pieces*sizeof(float);
    if (lm_check_ctx) {
        ggml_tensor * t = ggml_get_first_tensor(lm_check_ctx.get());
        if (t != nullptr && t->ne[0] == width && t->ne[1] == rows && t->ne[2] == n_pieces) {
            return t; // the same boundary: the graphs of an earlier batch stay reusable
        }
    }
    if (!lm_check_buf || ggml_backend_buffer_get_size(lm_check_buf.get()) < need) {
        lm_check_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(model.dev_layer(0)), need));
        if (!lm_check_buf) {
            return nullptr;
        }
    }
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    lm_check_ctx.reset(ggml_init(params));
    ggml_tensor * t = ggml_new_tensor_3d(lm_check_ctx.get(), GGML_TYPE_F32, width, rows, n_pieces);
    ggml_set_name(t, "lm_boundary");
    if (ggml_backend_tensor_alloc(lm_check_buf.get(), t, ggml_backend_buffer_get_base(lm_check_buf.get())) != GGML_STATUS_SUCCESS) {
        return nullptr;
    }
    return t;
}

// round M: decode_once's code for a batch whose planned chunk the cache could not lend (its entries left the memory)
static const int LLAMA_DECODE_PP_AGAIN = -1000;

// round M: a prompt batch whose chunk found no loan runs again instead of failing: once in the chunks the cache lends
// now (it gave slots to the KV or to the card's margin since the plan, or a later chunk asked for more than the first;
// Basalt plans the loan again after every shrink, relend), then in plain ubatches on the context's own buffers, which
// need no loan. The rows of the next-token double buffer go where the first run put them
int llama_context::decode(const llama_batch_ext & batch_inp) {
    const int64_t      gen0  = nextn_gen;
    float * const      cur0  = nextn_cur;
    float * const      prev0 = nextn_prev;
    const void * const seen0 = nextn_buf_seen;
    const bool         ev0[2] = { nextn_ev_set[0], nextn_ev_set[1] };

    pp_again   = 0;
    pp_off_tok = 0;
    pp_off_out = 0;
    pp_off_ids.clear();
    // round M (the 512k job): the part of the batch that runs again: the tokens after those decoded before the refused
    // chunk (they stay in the memory, and a recurrent state cannot be taken back to the batch's start)
    std::unique_ptr<llama_batch_ext> rest;
    int ret = decode_once(batch_inp);
    while (ret == LLAMA_DECODE_PP_AGAIN) {
        pp_again++;
        pp_agains++;
        nextn_gen       = gen0;
        nextn_cur       = cur0;
        nextn_prev      = prev0;
        nextn_buf_seen  = seen0;
        nextn_ev_set[0] = ev0[0];
        nextn_ev_set[1] = ev0[1];
        const llama_batch_ext & cur = rest ? *rest : batch_inp;
        const uint32_t done = std::min<uint32_t>(pp_resume_tok, (uint32_t) cur.tokens.size());
        n_queued_tokens -= std::min<int64_t>(n_queued_tokens, (int64_t) (cur.tokens.size() - done));
        if (done > 0) {
            auto next = std::make_unique<llama_batch_ext>(cur);
            next->tokens.erase(next->tokens.begin(), next->tokens.begin() + done);
            for (int32_t id : pp_resume_ids) {
                pp_off_ids.push_back(id + (int32_t) pp_off_tok);
            }
            pp_off_tok += done;
            pp_off_out += pp_resume_out;
            rest = std::move(next);
        }
        std::fprintf(stderr, "llama_context: prompt on lent buffers: the batch of %zu tokens runs again (%s): from its "
            "token %u, the %u tokens decoded before the refused chunk stay in the memory\n",
            batch_inp.tokens.size(), pp_again == 1 ? "in the chunks the cache lends now" :
                                                     "in ubatches on the context's own buffers",
            pp_off_tok, pp_off_tok);
        std::fflush(stderr);
        llama_graph_batch_idx_off = pp_off_tok; // the device rows of the rest (next-token rows, layer inputs)
        ret = decode_once(rest ? *rest : batch_inp);
        llama_graph_batch_idx_off = 0;
    }
    // round M (the 512k job): a reading after every prompt batch (a warm-up prompt's too): what its graphs let through
    // inside them, or what another program took meanwhile, is given back now
    if (elastic_guard_on && elastic_kv && batch_inp.tokens.size() > 16) {
        std::string err;
        if (!elastic_kv->guard(true, err)) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
        }
        // round M: the totals as they go (a harness that ends the server with TerminateProcess never sees the exit's)
        elastic_kv->log_totals();
        alloc_room.graph_report();
    }
    pp_again   = 0;
    pp_off_tok = 0;
    pp_off_out = 0;
    pp_off_ids.clear();
    return ret;
}

int llama_context::decode_once(const llama_batch_ext & batch_inp) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    // the card's budget at run time (llama_elastic_kv::guard): a prompt batch reads the free memory first, decode
    // steps every LLAMA_ELASTIC_GUARD_EVERY calls
    const int64_t t_gd0 = host_t.on ? ggml_time_us() : 0; // fork (round M): the guard's time, LLAMA_HOST_TIMING
    if (elastic_kv) {
        // round M: a prompt's margin, and at the first decode step after the prompt the cache takes it back (Basalt's
        // cache_regrow_side after a release: an event, not the guard's hysteresis)
        const int64_t extra = batch_inp.tokens.size() > 16 ? elastic_kv->prompt_extra : 0;
        const bool    back  = extra == 0 && elastic_kv->extra > 0;
        elastic_kv->extra = extra;
        // round M (the card read inside a graph): GGML_CUDA_CARD_TEST_STEAL's clock starts with the first prompt batch
        // of 8,192 tokens or more (a long read's, not a warm-up's or a short turn's)
        if (alloc_room.graph_on && alloc_room.test_start != nullptr && batch_inp.tokens.size() >= 8192) {
            alloc_room.test_start();
        }
        if (back && elastic_guard_on && moe_cache && moe_cache->elastic() && elastic_kv->decode_slices) {
            // round M (decode speed): the regrow in slices, one a decode call from this one on (decode_guard), not
            // the whole of it here (312 ms on this call in the 512k job's fit_stack arm)
            elastic_kv->regrow_due    = true;
            elastic_kv->regrow_prompt = true;
            elastic_kv->regrow_idle   = false;
            elastic_kv->regrow_live0  = -1;
            elastic_kv->regrow_n      = 0;
            elastic_kv->regrow_ms     = 0.0;
        } else if (back && elastic_guard_on && moe_cache && moe_cache->elastic()) {
            std::string err;
            const int64_t before = moe_cache->elastic_live();
            if (!elastic_kv->regrow(err)) {
                LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
            } else if (moe_cache->elastic_live() != before) {
                std::fprintf(stderr, "regrow: after the prompt the expert cache takes %lld -> %lld slots back\n",
                    (long long) before, (long long) moe_cache->elastic_live());
                std::fflush(stderr);
            }
        }
    }
    if (elastic_guard_on && elastic_kv) {
        std::string err;
        const bool ok = batch_inp.tokens.size() > 16 ? elastic_kv->guard(true, err) : elastic_kv->decode_guard(err);
        if (!ok) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
        }
        if (batch_inp.tokens.size() <= 16 && (++elastic_kv->n_report & 1023) == 0) {
            elastic_kv->log_totals(); // every 1024 decode calls
            alloc_room.graph_report();
        }
    }
    if (host_t.on && elastic_kv && batch_inp.tokens.size() <= LLAMA_DECODE_KV_GRID_TOKENS) {
        const double ms = (ggml_time_us() - t_gd0) / 1000.0;
        host_t.guard_ms    += ms;
        host_t.guard_max_ms = std::max(host_t.guard_max_ms, ms);
        host_t.n_guard++;
    }

    // LLAMA_HOST_TIMING (fork): the batch's preparation, up to its first ubatch; a batch of one token (a draft's) has
    // its own parts (round K3, D3)
    const bool host_on  = host_t.on;
    const bool host_one = batch_inp.tokens.size() == 1;
    const int64_t t_d0 = host_on ? ggml_time_us() : 0;

    // fork (round L piece 3, LLAMA_PROMPT_BATCH_LINE=1): a prompt batch's line on stderr (above 64 tokens): the graphs
    // built (each one an allocator run) and reused, the host time outside the compute calls and in them, the chunks on
    // lent buffers
    struct pb_line {
        llama_context & ctx;
        size_t  n_tok;
        int64_t t0, built0, comp0, chunks0;
        int32_t reused0;
        ~pb_line() {
            if (!ctx.pb_line_on || n_tok <= 64) {
                return;
            }
            const double comp = (ctx.t_compute_us - comp0) / 1000.0;
            const double all  = (ggml_time_us() - t0) / 1000.0;
            fprintf(stderr, "llama_context: prompt batch: %zu tokens, %lld graphs built (each an allocator run), %d "
                "reused, %.1f ms of host time outside the compute calls, %.1f ms in them, %lld chunks on lent buffers\n",
                n_tok, (long long) (ctx.n_built - built0), ctx.n_reused - reused0, all - comp, comp,
                (long long) (ctx.pp_chunks - chunks0));
            fflush(stderr);
        }
    } pb { *this, batch_inp.tokens.size(), ggml_time_us(), n_built, t_compute_us, pp_chunks, n_reused };

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // ARC-LAB: a chained MTP draft is one graph over the whole batch (catch-up rows, anchor, one row per later step)
    if (cparams.mtp_chain_n > 0 && (n_tokens_all > cparams.n_ubatch || n_tokens_all < cparams.mtp_chain_n)) {
        LLAMA_LOG_ERROR("%s: MTP chain of %u steps needs %u..%u tokens in one ubatch, got %u\n", __func__,
                cparams.mtp_chain_n, cparams.mtp_chain_n, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;
    sync_pending = true;

    output_swaps.clear();
    // round M: the rest of a batch keeps the first part's indices (its rows stay where the first run put them)
    if (pp_off_tok > 0 && embd_batch_idxs.size() >= pp_off_tok) {
        embd_batch_idxs.resize(pp_off_tok);
    } else {
        embd_batch_idxs.clear();
    }

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    // --ubatch-fit-cells: a batch whose graphs span more cells than the full ubatch's reserve runs in smaller ubatches,
    // n_ubatch x ub_fit / cells tokens, so its graphs fit the same buffers (an MTP chain and a batch of spans are one
    // ubatch each, and keep it)
    ub_run = cparams.n_ubatch;
    if (ub_fit > 0 && n_tokens_all > 1 && cparams.mtp_chain_n == 0 && !(output_all && balloc->has_spans())) {
        const uint32_t n_kv_max = memory->n_kv_bound(n_tokens_all);
        ub_run = ubatch_fit_tokens(n_kv_max);
        if (ub_run < cparams.n_ubatch && n_tokens_all > ub_run) {
            ub_fit_batches++;
            ub_fit_min = ub_fit_min == 0 ? ub_run : std::min(ub_fit_min, ub_run);
            fprintf(stderr, "llama_context: ubatch fit: a batch of %u tokens over up to %u cells runs in ubatches of %u "
                    "tokens (n_ubatch %u, reserved at %u cells)\n", n_tokens_all, n_kv_max, ub_run, cparams.n_ubatch, ub_fit);
            fflush(stderr);
        }
    }

    // fork (round L piece 3, LLAMA_PROMPT_LEND): a prompt batch above n_ubatch runs in chunks on lent buffers (pp_plan,
    // after the memory grew for the batch); any other batch first returns the loan of the prompt before, whose refill
    // runs behind it. pp_r releases a batch's buffers on every exit
    pp_batch   = false;
    pp_refused = false;
    bool pp_try = pp_lend_on && pp_e.sched && n_tokens_all > cparams.n_ubatch && ub_run == cparams.n_ubatch &&
                  cparams.mtp_chain_n == 0 && !(output_all && balloc->has_spans()) && pp_again < 2;
    if (!pp_try) {
        pp_return();
    }
    struct pp_end_r {
        llama_context & ctx;
        ~pp_end_r() { ctx.pp_batch_end(); }
    } pp_r { *this };

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, ub_run, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        // round L piece 3: the chunk the loan holds now that the memory grew for the batch; the batch split again in it
        if (pp_try) {
            pp_try = false;
            // round M: the pool the chunk's graphs use is mapped before the cache lends: the room for it comes from
            // the cache's first slots, and a cut cannot reach into the slots a batch holds
            if (alloc_room.on && alloc_room.pool_reserve != nullptr) {
                if (const uint32_t most = pp_plan(n_tokens_all, n_outputs_all); most > ub_run) {
                    alloc_room_pool(most); // the plan after it is this chunk or a smaller one
                }
            }
            const uint32_t chunk = pp_plan(n_tokens_all, n_outputs_all);
            if (chunk > ub_run) {
                ub_run   = chunk;
                pp_batch = true;
                continue;
            }
            pp_return();
        }

        break;
    }

    // reserve output buffer (round M: with the rows of a batch's first part, when only its rest runs again)
    if (output_reserve(pp_off_out + n_outputs_all) < pp_off_out + n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, pp_off_out + n_outputs_all);
        return -2;
    };

    // LLAMA_MTP_PREFILL_LEAN: odd decodes write the unmasked nextn rows into a second buffer, so a reader can still
    // take the previous decode's rows while this one runs (the MTP head's prompt catch-up, one batch behind)
    const bool nextn_dbuf = llama_mtp_prefill_lean() && cparams.embeddings_nextn && !cparams.embeddings_nextn_masked &&
                            embd_nextn.data != nullptr && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP;
    if (nextn_dbuf) {
        float * main_rows = embd_nextn.data;
        const size_t bytes = embd_nextn.size * sizeof(float);
        if (!buf_nextn_alt || ggml_backend_buffer_get_size(buf_nextn_alt.get()) < bytes) {
            synchronize();
            buf_nextn_alt.reset(ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(buf_output.get()), bytes));
            nextn_prev = nullptr;
            nextn_cur  = nullptr;
        }
        float * alt_rows = buf_nextn_alt ? (float *) ggml_backend_buffer_get_base(buf_nextn_alt.get()) : nullptr;
        // the previous rows survive only if their buffer was not reallocated by output_reserve
        const bool main_same = nextn_buf_seen == (const void *) buf_output.get();
        nextn_buf_seen = buf_output.get();
        nextn_prev = (nextn_cur != nullptr && (nextn_cur == alt_rows || (main_same && nextn_cur == main_rows))) ? nextn_cur : nullptr;
        nextn_gen++;
        nextn_cur = (alt_rows && (nextn_gen & 1)) ? alt_rows : main_rows;
        if (nextn_cur == nextn_prev) {
            nextn_prev = nullptr; // no alternate buffer: the previous rows are overwritten
        }
        embd_nextn.data = nextn_cur;
        nextn_ev_set[nextn_gen & 1] = false;
    }

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    // round M: the rest of a batch writes its rows after the first part's
    int64_t n_outputs_prev = pp_off_out;
    int64_t n_tokens_prev  = pp_off_tok;
    // round M: a prompt chunk on lent buffers: the recurrent cells' metadata before its apply (put back if it finds no
    // loan), and the memory's recurrent part
    llama_memory_recurrent * pp_recr = nullptr;
    if (pp_batch) {
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            pp_recr = hyb->get_mem_recr();
        } else {
            pp_recr = dynamic_cast<llama_memory_recurrent *>(memory.get());
        }
    }
    llama_memory_recurrent::meta_snapshot pp_snap;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    if (host_on) {
        (host_one ? host_t.n_decode1 : host_t.n_decode)++;
        (host_one ? host_t.prep1_ms : host_t.prep_ms) += (ggml_time_us() - t_d0) / 1000.0;
    }

    // fork (layer-major prompt order, Basalt port prefill row 4b): the groups before the last; the loop below runs the
    // last group of each piece, its memory state put back (lm_prefix)
    struct lm_reset {
        llama_context & ctx;
        ~lm_reset() {
            ctx.lm_cur = {};
            if (ctx.moe_cache) {
                ctx.moe_cache->lm_end();
            }
        }
    } lm_r { *this };
    bool     lm_used  = false;
    uint32_t lm_piece = 0;
    if (const int ret = lm_prefix(mctx.get(), lm_used); ret != 0) {
        return ret;
    }
    const int32_t lm_last_group = lm_used ? lm_cur.il_begin/lm_group : 0;
    int32_t guard_ubatches = 0;
    // round M: the first position of each sequence in a batch on lent buffers (what leaves the memory when a chunk
    // finds no loan and the batch runs again)
    std::vector<llama_pos> pp_pos0(pp_batch ? LLAMA_MAX_SEQ : 0, std::numeric_limits<llama_pos>::max());

    do {
        if (lm_used) {
            if (!mctx->replay_seek(lm_piece)) {
                LLAMA_LOG_ERROR("%s: the memory did not replay piece %u\n", __func__, lm_piece);
                return -3;
            }
            lm_cur.piece = lm_piece;
            if (!lm_cur.own) {
                moe_cache->lm_piece(lm_last_group, lm_piece);
            }
            lm_piece++;
        }

        const auto & ubatch = mctx->get_ubatch();

        if (!pp_pos0.empty()) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                llama_pos & p0 = pp_pos0[ubatch.seq_id[i][0]];
                p0 = std::min(p0, ubatch.pos[i]);
            }
        }

        // round M: the card's budget is read again before every prompt ubatch after the batch's first (the batch's own
        // read is at the top of decode): what another process took while the graph before ran is given back before
        // the next one, not a whole batch later
        if (elastic_guard_on && elastic_kv && !lm_used && ubatch.n_tokens > 16 && guard_ubatches++ > 0) {
            std::string err;
            if (!elastic_kv->guard(true, err)) {
                LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
            }
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        // ARC-LAB: a chained MTP draft runs on the cached scheduler + graph of its batch shape (mtp_chain_cache)
        mtp_chain_entry * chain_e = cparams.mtp_chain_n > 0 ? mtp_chain_entry_for(ubatch.n_tokens) : nullptr;
        if (chain_e) {
            std::swap(sched,       chain_e->sched);
            std::swap(gf_res_prev, chain_e->res);
            std::swap(gf_res_prev_active, chain_e->active);
        }

        // fork (round K3, D3): a plain decode of a few rows in an MTP draft context runs on the entry of its row count
        // (mtp_shape_graphs); prompt-sized batches stay on the context's own scheduler. The entry stays swapped in
        // until the ubatch's outputs are read (they look their backends up in its scheduler) and goes back on every
        // exit of this iteration
        struct shape_swap {
            llama_context &   ctx;
            mtp_chain_entry * e;
            void swap() {
                if (e != nullptr) {
                    std::swap(ctx.sched,              e->sched);
                    std::swap(ctx.gf_res_prev,        e->res);
                    std::swap(ctx.gf_res_prev_active, e->active);
                }
            }
            ~shape_swap() { swap(); }
        };
        // round L (LLAMA_SHAPE_GRAPHS): a DFlash drafter's decodes by row count and kind (its input, whether it has
        // outputs); a verify window's by row count (a decode call of at most 8 tokens, not a prompt's last ubatch).
        // shape_which: 0 draft, 1 verify, -1 neither
        // round L piece 3 (LLAMA_PROMPT_LEND): a prompt chunk above n_ubatch runs on the prompt scheduler (pp_e)
        const bool pp_ub = pp_batch && ubatch.n_tokens > cparams.n_ubatch;
        const bool is_mtp_ctx = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
        const int shape_which = chain_e != nullptr || is_mtp_ctx || pp_ub ? -1 :
            shape_graphs_draft && ubatch.n_tokens <= 16 ? 0 :
            shape_graphs_verify && n_tokens_all <= 8 ? 1 : -1;
        const uint32_t shape_kind = shape_which == 0 ? 1u | (ubatch.embd ? 2u : 0u) | (n_outputs > 0 ? 4u : 0u) :
                                    shape_which == 1 ? 8u : 0u;
        shape_swap shape_e { *this, pp_ub ? &pp_e :
                             chain_e == nullptr && mtp_shape_graphs && is_mtp_ctx && ubatch.n_tokens <= 16 ?
                                 mtp_chain_entry_for(ubatch.n_tokens, true) :
                             shape_which >= 0 ? mtp_chain_entry_for(ubatch.n_tokens, true, shape_kind) : nullptr };
        shape_e.swap();
        const int32_t shape_r0 = n_reused;

        // round M, a test's switch (LLAMA_PROMPT_LEND_TEST_REFUSE=N): the Nth chunk on lent buffers finds no loan, once,
        // so a job reads the batch run again without another process taking the card's memory at the right moment
        static const int64_t pp_test_at = [] {
            const char * e = getenv("LLAMA_PROMPT_LEND_TEST_REFUSE");
            return e ? (int64_t) atoll(e) : (int64_t) 0;
        }();
        const bool pp_test = pp_ub && pp_test_at > 0 && pp_agains == 0 && pp_chunks + 1 == pp_test_at;
        if (pp_test) {
            pp_refused = true;
            status     = GGML_STATUS_ALLOC_FAILED;
            fprintf(stderr, "llama_context: prompt on lent buffers: LLAMA_PROMPT_LEND_TEST_REFUSE: chunk %lld (%u tokens) "
                "is given no loan\n", (long long) pp_test_at, ubatch.n_tokens);
            fflush(stderr);
        }
        if (pp_ub && pp_recr != nullptr) {
            pp_recr->meta_save(pp_snap);
        }
        const auto * res = pp_test ? nullptr :
            process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        if (pp_ub && res != nullptr) {
            pp_chunks++;
            pp_tokens   += ubatch.n_tokens;
            pp_chunk_max = std::max(pp_chunk_max, ubatch.n_tokens);
        }
        if (shape_which >= 0 && res != nullptr) {
            shape_uses[shape_which]++;
            shape_reused[shape_which] += n_reused != shape_r0;
            const int64_t u = shape_uses[shape_which];
            if ((u & (u - 1)) == 0) {
                shape_graphs_report(shape_which, false);
            }
        }
        const int64_t t_po = host_on ? ggml_time_us() : 0; // LLAMA_HOST_TIMING: the outputs start
        if (!lm_used) {
            lm_cur.replay = false; // a first piece lm_prefix applied (a memory that cannot replay) is the only one
        }

        if (chain_e) {
            // the per-step argmax rows, mapped to tokens in get_mtp_chain_ids()
            if (res && res->t_mtp_chain_ids) {
                // one copy of all the ids (LLAMA_MTP_CHAIN_TIGHT bit 16)
                ggml_tensor *  t = res->t_mtp_chain_ids;
                ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                GGML_ASSERT(b != nullptr && t->ne[0] == (int64_t) res->t_mtp_chain.size());
                mtp_chain_out.resize(res->t_mtp_chain.size());
                ggml_backend_tensor_get_async(b, t, mtp_chain_out.data(), 0, mtp_chain_out.size() * sizeof(int32_t));
                mtp_chain_n_out = (uint32_t) res->t_mtp_chain.size();
            } else if (res && !res->t_mtp_chain.empty()) {
                mtp_chain_out.resize(res->t_mtp_chain.size());
                for (size_t s = 0; s < res->t_mtp_chain.size(); ++s) {
                    ggml_tensor *  t = res->t_mtp_chain[s];
                    ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                    GGML_ASSERT(b != nullptr);
                    ggml_backend_tensor_get_async(b, t, &mtp_chain_out[s], 0, sizeof(int32_t));
                }
                mtp_chain_n_out = (uint32_t) res->t_mtp_chain.size();
            }
            // fork (Basalt port design e): each step's top logits, in the same wait as the ids
            if (res && res->t_mtp_chain_top && !res->t_mtp_chain.empty()) {
                ggml_tensor *  t = res->t_mtp_chain_top;
                ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                GGML_ASSERT(b != nullptr && t->ne[0] % (int64_t) res->t_mtp_chain.size() == 0);
                mtp_chain_top_out.resize(t->ne[0]);
                ggml_backend_tensor_get_async(b, t, mtp_chain_top_out.data(), 0, mtp_chain_top_out.size() * sizeof(float));
                mtp_chain_top_k_out = (uint32_t) (t->ne[0] / (int64_t) res->t_mtp_chain.size());
            }
            std::swap(sched,       chain_e->sched);
            std::swap(gf_res_prev, chain_e->res);
            std::swap(gf_res_prev_active, chain_e->active);
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            // round M (the 512k job): a chunk the cache could not lend: the chunks decoded before it stay (a recurrent
            // state cannot go back to the batch's start), the chunk's own apply is undone (the recurrent cells'
            // metadata put back, then its positions removed: attention cells and indexer keys), and decode() runs the
            // batch's tokens after the first part again. The first part is a prefix of the batch when the batch is
            // one sequence in position order (a prompt); otherwise the whole batch leaves the memory, as before,
            // which a recurrent memory refuses: then the batch fails
            bool again = pp_refused && status == GGML_STATUS_ALLOC_FAILED && !pp_pos0.empty();
            uint32_t resume = 0;
            if (again && !lm_used && n_tokens_prev > (int64_t) pp_off_tok) {
                const auto & toks = batch_inp.tokens;
                const uint32_t k = (uint32_t) (n_tokens_prev - pp_off_tok);
                bool prefix = k < toks.size() && toks[0].seq_ids.size() == 1;
                const llama_seq_id s0 = prefix ? *toks[0].seq_ids.begin() : 0;
                for (size_t i = 0; prefix && i < toks.size(); ++i) {
                    prefix = toks[i].seq_ids.size() == 1 && *toks[i].seq_ids.begin() == s0 &&
                             (i == 0 || toks[i].pos[0] > toks[i - 1].pos[0]);
                }
                prefix = prefix && toks[k].pos[0] == pos_min[s0];
                resume = prefix ? k : 0;
            }
            if (pp_ub && pp_recr != nullptr && !pp_test) {
                pp_recr->meta_restore(pp_snap); // pp_test ran no apply: nothing to put back
            }
            for (int s = 0; again && resume == 0 && s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::min(pos_min[s], pp_pos0[s]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                if (!memory->seq_rm(s, pos_min[s], -1) && again) {
                    LLAMA_LOG_ERROR("%s: the memory refused to remove them: the batch cannot run again\n", __func__);
                    again = false;
                }
            }

            if (again) {
                pp_resume_tok = resume;
                pp_resume_out = resume > 0 ? (uint32_t) (n_outputs_prev - pp_off_out) : 0;
                pp_resume_ids.clear();
                if (resume > 0) {
                    const auto & out_ids = balloc->get_out_ids();
                    for (uint32_t j = 0; j < pp_resume_out && j < out_ids.size(); ++j) {
                        pp_resume_ids.push_back((int32_t) out_ids[j]);
                    }
                }
                return LLAMA_DECODE_PP_AGAIN;
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract multi-layer capture embeddings, concatenated per output position.
        // capture always uses the masked (output-row) layout, so t_h_capture is
        // [n_capture * n_embd, n_outputs]; copy in one shot per ubatch.
        if (embd_capture.data && cparams.n_capture_layers > 0 && n_outputs > 0 &&
            cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
            ggml_tensor * t_cap = res->get_h_capture();
            if (!t_cap) {
                LLAMA_LOG_ERROR("%s: target graph did not produce requested capture layers\n", __func__);
                return -1;
            }
            ggml_backend_t backend_c = ggml_backend_sched_get_tensor_backend(sched.get(), t_cap);
            GGML_ASSERT(backend_c != nullptr);
            const uint32_t row              = cparams.n_capture_layers * hparams.n_embd;
            float *        embd_capture_out = embd_capture.data + (size_t) n_outputs_prev * row;
            GGML_ASSERT((n_outputs_prev + n_outputs) * (int64_t) row <= (int64_t) embd_capture.size);
            ggml_backend_tensor_get_async(backend_c, t_cap, embd_capture_out, 0,
                                          (size_t) n_outputs * row * sizeof(float));
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= pp_off_out + n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= pp_off_out + n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                nextn_backend = backend_h;
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            for (const auto idx : batch_idxs) {
                embd_batch_idxs.push_back(idx + pp_off_tok); // round M: the rest of a batch is indexed in the batch
            }
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            // fork (round K3, D3): the lean greedy tokens of all rows in one tensor (llm_graph_context::build_sampling)
            // come back in one copy
            if (res->t_sampled_rows != nullptr && sampling.sampled.has_data()) {
                ggml_tensor * ids = res->t_sampled_rows;
                GGML_ASSERT(ggml_is_contiguous(ids) && (size_t) n_outputs_prev + ggml_nelements(ids) <= sampling.sampled.size);
                ggml_backend_tensor_get_async(ggml_backend_sched_get_tensor_backend(sched.get(), ids), ids,
                                              sampling.sampled.data + n_outputs_prev, 0, ggml_nbytes(ids));
            } else {
                copy_tensor_async_rows(res->t_sampled,    sampling.sampled,    1,      n_outputs_prev, sched.get());
            }
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        if (host_on) {
            (ubatch.n_tokens == 1 ? host_t.out1_ms : host_t.out_ms) += (ggml_time_us() - t_po) / 1000.0;
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    // LLAMA_HOST_TIMING: the running totals after each prompt-sized batch too (64 tokens or more, so drafting's verify
    // batches do not print): a server ended with TerminateProcess never runs the destructor, and the tools' logs stop
    // at exit before it. LLAMA_HOST_TIMING=N (N > 1): also every N decodes, the decode loop's verify batches included
    if (host_on && (batch_inp.tokens.size() >= 64 ||
            (host_t.every > 0 && (host_t.n_decode + host_t.n_decode1) % host_t.every == 0))) {
        host_t.report();
        // the prefill streaming's running totals: the expert bytes that crossed the link, per prompt by difference
        uint64_t up = 0, moved = 0, ng = 0;
        if (moe_cache && moe_cache->stream_totals(up, moved, ng)) {
            fprintf(stderr, "llama_context: prefill streaming totals: %.3f GiB uploaded, %.3f GiB from cached slots, "
                "%llu streamed graphs\n", up/1073741824.0, moved/1073741824.0, (unsigned long long) ng);
            fflush(stderr);
        }
    }

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (nextn_dbuf && nextn_backend) {
        const int k = (int) (nextn_gen & 1);
        if (!nextn_ev[k]) {
            nextn_ev[k] = ggml_backend_event_new(ggml_backend_get_device(nextn_backend));
        }
        if (nextn_ev[k]) {
            ggml_backend_event_record(nextn_ev[k], nextn_backend);
            nextn_ev_set[k] = true;
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith (round M: the first part's
    // outputs too, when only the rest of a batch ran again)
    n_outputs = pp_off_out + n_outputs_all;

    // round M: the rest of a batch run again: the first part's outputs keep their rows, the rest's follow them, by
    // token of the whole batch (one sequence in position order, so in order)
    if (pp_off_tok > 0) {
        auto & out_ids = balloc->get_out_ids();
        GGML_ASSERT(out_ids.size() == (size_t) n_outputs_all && pp_off_ids.size() == (size_t) pp_off_out);
        for (uint32_t j = 0; j < pp_off_out; ++j) {
            output_ids[pp_off_ids[j]] = (int32_t) j;
        }
        for (uint32_t i = 0; i < n_outputs_all; ++i) {
            output_ids[out_ids[i] + pp_off_tok] = (int32_t) (pp_off_out + i);
        }
    } else
    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;
    bool has_embd_capture = cparams.n_capture_layers > 0;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    embd_capture.size      = has_embd_capture ? (size_t) cparams.n_capture_layers * hparams.n_embd * n_outputs_max : 0;
    const size_t new_size  = (logits.size + embd.size + embd_nextn.size + embd_capture.size +
                              embd_layer_inp_float_count + backend_float_count) *
                                 sizeof(float) +
                             (backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            embd_capture.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    embd_capture = has_embd_capture ? buffer_view<float>{ (float *) (base + offset), embd_capture.size } :
                                      buffer_view<float>{ nullptr, 0 };
    offset += embd_capture.size * sizeof(float);

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, const llama_ubatch & ubatch) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    const size_t n_tokens = ubatch.n_tokens;

    // fork (round L, the DFlash2 drafter's tap rows): the runs of rows to copy, [begin, end) in the ubatch; a row of a
    // sequence below its floor is left as it was (its reader skips it)
    std::vector<std::pair<size_t, size_t>> runs;
    {
        bool any_floor = false;
        for (const llama_pos p : layer_inp_pos_min) {
            any_floor = any_floor || p > 0;
        }
        if (!any_floor || ubatch.pos == nullptr || ubatch.seq_id == nullptr) {
            runs.emplace_back(0, n_tokens);
        } else {
            for (size_t i = 0; i < n_tokens; ++i) {
                const llama_seq_id s = ubatch.seq_id[i][0];
                const bool keep = s < 0 || (size_t) s >= layer_inp_pos_min.size() || ubatch.pos[i] >= layer_inp_pos_min[s];
                if (!keep) {
                    continue;
                }
                if (!runs.empty() && runs.back().second == i) {
                    runs.back().second = i + 1;
                } else {
                    runs.emplace_back(i, i + 1);
                }
            }
        }
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // fork: the runs of rows past their sequences' floors, where a row's bytes can be read at an offset (a
        // contiguous tensor in the backend's own buffer type; a tensor-split buffer reads from offset zero only)
        const bool by_rows = !(runs.size() == 1 && runs[0].first == 0 && runs[0].second == n_tokens) &&
            ggml_is_contiguous(t) && t->buffer != nullptr &&
            ggml_backend_buffer_get_type(t->buffer) == ggml_backend_get_default_buffer_type(backend);
        if (by_rows) {
            const size_t row_bytes = row_floats*sizeof(float);
            size_t kept = 0;
            for (const auto & [r0, r1] : runs) {
                ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset + r0*row_floats,
                    r0*row_bytes, (r1 - r0)*row_bytes);
                kept += r1 - r0;
            }
            if (!extracted) {
                layer_inp_rows_skipped += (int64_t) (n_tokens - kept); // rows, counted once over the layers
            }
        } else {
            // Tensor-split backends require a zero source offset.
            ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        }
        extracted = true;
    }
    return extracted;
}

void llama_context::set_embeddings_layer_inp_pos_min(llama_seq_id seq_id, llama_pos pos) {
    if (seq_id < 0 || seq_id >= (llama_seq_id) cparams.n_seq_max) {
        return;
    }
    if (layer_inp_pos_min.size() < cparams.n_seq_max) {
        layer_inp_pos_min.resize(cparams.n_seq_max, -1);
    }
    layer_inp_pos_min[seq_id] = pos;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_capture.size > 0) {
            const uint64_t row = (uint64_t) cparams.n_capture_layers * n_embd;
            for (uint64_t k = 0; k < row; k++) {
                std::swap(embd_capture.data[i0 * row + k], embd_capture.data[i1 * row + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // fork (LLAMA_QSA_IDS): each QSA layer scores and selects in token windows of 256 or more (a test's window can be
    // narrower), about 32 nodes a window
    if (cparams.qsa_ids) {
        const uint32_t w = cparams.qsa_ids_window > 0 ? std::min<uint32_t>(cparams.qsa_ids_window, 256u) : 256u;
        const uint32_t nt = n_tokens > 0 ? n_tokens : cparams.n_ubatch; // round L piece 3: a prompt chunk's tokens
        res += (32u*((nt + w - 1)/w) + 64u)*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    // ARC-LAB: reserve with the regular graph, never a chained MTP draft (it needs real tokens and hidden rows)
    const uint32_t save_mtp_chain_n = cparams.mtp_chain_n;
    cparams.mtp_chain_n = 0;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!hdmd.rot.empty() || !hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, hdmd.rot, hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;
    cparams.mtp_chain_n = save_mtp_chain_n;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        // fork (round M, the 512k job): a reserve the card refused asks the expert cache for all it can give (down to
        // its floor), once, and runs again: only a request that does not fit with the cache yielded whole fails, never
        // one that met the cache a moment after it took its room back (the guard maps the slots back later)
        bool again = false;
        if (elastic_kv) {
            std::string err;
            if (!elastic_kv->give_all("compute buffers the card refused", err)) {
                LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
            }
            again = elastic_kv->n_give_all_runs > 0 && elastic_kv->give_all_last > 0;
        }
        if (!again || !ggml_backend_sched_reserve(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
            return nullptr;
        }
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.dspark_ctx  =*/ &dspark_ctx,
        /*.dspark_has_context =*/ !dspark_ctx.v_ctx_feat.empty(),
        /*.dspark_ctx_rows    =*/ dspark_ctx.n_ctx_rows,
        /*.dspark_ctx_width   =*/ dspark_ctx.n_embd_cap,
        /*.draft_ctx_rows     =*/ draft_ctx_ring ? &draft_ctx_rows : nullptr,
        /*.hdmd        =*/ (hdmd.rot.empty() && hdmd.inv.empty()) ? nullptr : &hdmd,
        /*.mtp_chain_embd =*/ mtp_chain_embd,
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.il_begin    =*/ lm_cur.il_begin,
        /*.il_end      =*/ lm_cur.il_end,
        /*.lm_piece    =*/ lm_cur.piece,
        /*.lm_boundary =*/ lm_cur.boundary,
        /*.lm_gen      =*/ lm_cur.gen,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    sync_pending = true;
    copy_experts.reset();

    // LLAMA_HOST_TIMING (round K3, D3): the compute call of a batched graph in parts
    const bool host_on = host_t.on && batched;
    const int64_t t_g0 = host_on ? ggml_time_us() : 0;

    // prefill streaming: lend the rings and queue the expert copies of this graph's streamed layers (or give the
    // slots back), before the hosted MoE admits into the cache
    // hosted MoE: admit the experts the last graph missed and start the host thread on the layers of this one
    if (moe_cache) {
        moe_cache->stream_begin(gf);
        moe_cache->hosted_begin(gf);
    }

    const int64_t t_g1 = host_on ? ggml_time_us() : 0;

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);

    if (host_on) {
        host_t.n_graphs++;
        host_t.n_splits += ggml_backend_sched_get_n_splits(sched.get());
        host_t.moe_ms   += (t_g1 - t_g0) / 1000.0;
        host_t.sched_ms += (ggml_time_us() - t_g1) / 1000.0;
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
        if (moe_cache) {
            moe_cache->hosted_cancel(); // the layers armed for this graph will not be published
        }
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    // the bytes of one expert, and the distances between experts: more than its size in the host tensor when the
    // experts are strided views of expert blobs (a .basalt pack); the scheduler's copy dst is then contiguous
    const size_t  expert_size = ggml_row_size(src->type, src->ne[0])*src->ne[1];
    const size_t  src_stride  = src->nb[2];
    const size_t  dst_stride  = dst->nb[2];
    const bool    contiguous  = src_stride == expert_size && dst_stride == expert_size;

    // upload experts [e0, e1), then `padding` bytes of expert e1
    const auto upload = [&](int64_t e0, int64_t e1, size_t padding) {
        if (contiguous) {
            const size_t offset = e0*expert_size;
            const size_t size   = (e1 - e0)*expert_size + padding;
            if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, offset, size))) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
            }
            return;
        }
        for (int64_t e = e0; e < e1 || (e == e1 && padding > 0); ++e) {
            const size_t size = e < e1 ? expert_size : padding;
            if (!(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, e*src_stride, e*dst_stride, size))) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + e*src_stride, e*dst_stride, size);
            }
        }
    };

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                upload(next, e, 0);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        upload(next, last + 1, padding);

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;
    sync_pending = true;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.path_kv_mean_center         =*/ nullptr,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.moe_cache_profile           =*/ nullptr,
        /*.moe_cache_profile_save      =*/ nullptr,
        /*.moe_host_op                 =*/ false,
        /*.moe_stream                  =*/ false,
        /*.kv_elastic                  =*/ false,
        /*.vram_reserve_mib            =*/ (int32_t) LLAMA_ELASTIC_RESERVE_MIB,
        /*.ubatch_fit_cells            =*/ 0,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.kv_tail                     =*/ 0,
        /*.kv_head                     =*/ 128,
        /*.kv_tail_reserve             =*/ -1,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    const bool turbo_k = params.type_k == GGML_TYPE_TURBO2_0 ||
                         params.type_k == GGML_TYPE_TURBO3_0 ||
                         params.type_k == GGML_TYPE_TURBO4_0;
    const bool turbo_v = params.type_v == GGML_TYPE_TURBO2_0 ||
                         params.type_v == GGML_TYPE_TURBO3_0 ||
                         params.type_v == GGML_TYPE_TURBO4_0;

    if ((turbo_k || turbo_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for TurboQuant KV cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        } else {
            LLAMA_LOG_ERROR("%s: TurboQuant KV cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_k = model->hparams.n_embd_head_k(il);
            if (turbo_k) {
                head_k = GGML_PAD(head_k, 128);
            }
            if (head_k % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_v = model->hparams.n_embd_head_v(il);
            if (turbo_v && !model->hparams.is_mla()) {
                head_v = GGML_PAD(head_v, 128);
            }
            if (head_v % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.path_kv_mean_center != nullptr && params.type_k != GGML_TYPE_Q4_0) {
        LLAMA_LOG_ERROR("%s: path_kv_mean_center requires the K cache type to be Q4_0 (got %s)\n",
                __func__, ggml_type_name(params.type_k));
        return nullptr;
    }


    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

bool llama_context::elastic_trim(int32_t n_keep) {
    if (!elastic_kv) {
        return false;
    }
    std::string err;
    if (!elastic_kv->trim(n_keep, err)) {
        LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
        return false;
    }
    return true;
}

bool llama_elastic_trim(llama_context * ctx, int32_t n_keep) {
    return ctx->elastic_trim(n_keep);
}

bool llama_context::elastic_yield() {
    if (!elastic_kv) {
        return true;
    }
    std::string err;
    if (!elastic_kv->yield(err)) {
        LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
        return false;
    }
    return true;
}

bool llama_context::elastic_settle() {
    if (!elastic_kv) {
        return true;
    }
    std::string err;
    if (!elastic_kv->settle(err)) {
        LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
        return false;
    }
    return true;
}

// fork (Basalt port round M, LLAMA_ELASTIC_ALLOC_ROOM=1): the fit's order. The CUDA backend calls the elastic
// manager before each device allocation outside a graph (a scheduler's reserve, a gallocr growth, the pool's growth
// below), so the expert cache gives the memory first; from the server's yield to the final settle the cache maps
// nothing back (llama_elastic_kv::hold)
static void llama_alloc_room_cb(void * user, int device, size_t bytes) {
    auto * st = (llama_alloc_room *) user;
    if (st == nullptr || st->mgr == nullptr || (st->device >= 0 && device != st->device)) {
        return;
    }
    std::string err;
    if (!st->mgr->make_room(bytes, err)) {
        LLAMA_LOG_WARN("alloc room: %s\n", err.c_str());
    }
}

// fork (Basalt port round M, the card read inside a graph, LLAMA_ELASTIC_GRAPH_GUARD=1): the CUDA backend calls the
// elastic manager between two nodes of a prompt graph, at most every GGML_CUDA_CARD_CHECK_MS ms (100 by default), on the
// thread that set the hook; the manager reads the card and gives back what the rest of the graph does not read
static void llama_card_check_cb(void * user, int device, size_t need) {
    auto * st = (llama_alloc_room *) user;
    if (st == nullptr || st->gmgr == nullptr || (st->device >= 0 && device != st->device)) {
        return;
    }
    std::string err;
    if (!st->gmgr->graph_guard(need, err)) {
        LLAMA_LOG_WARN("graph guard: %s\n", err.c_str());
    }
}

void llama_alloc_room::graph_report() const {
    if (gmgr == nullptr) {
        return;
    }
    std::fprintf(stderr, "llama_elastic: graph guard: %llu checks, %llu gave back, %.0f MiB (%llu found nothing the rest "
        "of a graph does not read; %llu calls from the backend)\n", (unsigned long long) gmgr->n_graph_checks,
        (unsigned long long) gmgr->n_graph_gave, gmgr->graph_given/1048576.0, (unsigned long long) gmgr->n_graph_short,
        (unsigned long long) (checks != nullptr ? checks() : 0));
    std::fflush(stderr);
}

void llama_alloc_room::report() const {
    std::fprintf(stderr, "alloc room (LLAMA_ELASTIC_ALLOC_ROOM): %llu device allocations checked by the CUDA backend, the "
        "pool grown %llu times before a prompt graph (%.0f MiB), %.1f KiB of pool a prompt token\n",
        (unsigned long long) (calls != nullptr ? calls() : 0), (unsigned long long) n_reserves, reserved/1048576.0,
        rate/1024.0);
    std::fflush(stderr);
}

void llama_context::alloc_room_init() {
    // on by default since round M's 512k job (2026-12-20): without it a prompt's compute buffers, reserved after the
    // guard gave the cache its room back, found the card short and the request failed; LLAMA_ELASTIC_ALLOC_ROOM=0 is off
    const char * env = getenv("LLAMA_ELASTIC_ALLOC_ROOM");
    const bool want = env == nullptr || atoi(env) != 0;
    if (!elastic_kv || elastic_kv->dev == nullptr) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(elastic_kv->dev);
    alloc_room.set_room     = (decltype(alloc_room.set_room))     ggml_backend_reg_get_proc_address(reg,
        "ggml_backend_cuda_set_alloc_room");
    alloc_room.calls        = (decltype(alloc_room.calls))        ggml_backend_reg_get_proc_address(reg,
        "ggml_backend_cuda_alloc_room_calls");
    alloc_room.pool_reserve = (decltype(alloc_room.pool_reserve)) ggml_backend_reg_get_proc_address(reg,
        "ggml_backend_cuda_pool_reserve");
    alloc_room.pool_peak    = (decltype(alloc_room.pool_peak))    ggml_backend_reg_get_proc_address(reg,
        "ggml_backend_cuda_pool_peak");
    for (auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == elastic_kv->dev) {
            alloc_room.backend = b.get();
        }
    }
    const bool can = alloc_room.set_room != nullptr && alloc_room.pool_reserve != nullptr && alloc_room.pool_peak != nullptr
        && alloc_room.backend != nullptr;
    alloc_room.on = want && can;
    if (alloc_room.on) {
        alloc_room.mgr    = elastic_kv.get();
        alloc_room.device = -1;
        std::sscanf(ggml_backend_dev_name(elastic_kv->dev), "CUDA%d", &alloc_room.device);
        elastic_kv->hold_on = true;
        alloc_room.set_room(llama_alloc_room_cb, &alloc_room);
    }
    // round M (the card read inside a graph): opt-in until measured on the card
    {
        const char * genv = getenv("LLAMA_ELASTIC_GRAPH_GUARD");
        const bool gwant = genv != nullptr && atoi(genv) != 0;
        alloc_room.set_check  = (decltype(alloc_room.set_check))  ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_set_card_check");
        alloc_room.checks     = (decltype(alloc_room.checks))     ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_card_checks");
        alloc_room.test_start = (decltype(alloc_room.test_start)) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_card_test_start");
        // the hook is set with every elastic manager (round M, the 512k job): an allocation the card refuses inside a
        // graph asks it first; the checks between nodes only with the switch
        if (alloc_room.set_check != nullptr) {
            if (alloc_room.device < 0) {
                std::sscanf(ggml_backend_dev_name(elastic_kv->dev), "CUDA%d", &alloc_room.device);
            }
            alloc_room.gmgr     = elastic_kv.get();
            alloc_room.graph_ms = alloc_room.set_check(llama_card_check_cb, &alloc_room, gwant ? 1 : 0);
            alloc_room.graph_on = alloc_room.graph_ms > 0;
        }
        if (alloc_room.graph_on) {
            std::fprintf(stderr, "llama_elastic: graph guard: ON (every %d ms)\n", alloc_room.graph_ms);
        } else {
            std::fprintf(stderr, "llama_elastic: graph guard: %s\n", !gwant ? "OFF" :
                alloc_room.set_check == nullptr ? "OFF (the backend has no check hook)" : "OFF (GGML_CUDA_CARD_CHECK_MS=0)");
        }
    }
    std::fprintf(stderr, "llama_context: the fit's order (LLAMA_ELASTIC_ALLOC_ROOM): %s\n", alloc_room.on
        ? "ON (the expert cache takes its room at the final settle, after the load's last allocation; after it, yield "
          "first, then allocate: before each device allocation outside a graph the cache gives the room, and a prompt "
          "ubatch's pool growth is mapped before its graph; from a yield to the next settle it maps nothing back)"
        : want ? "OFF (the backend has no room hook)" : "OFF");
    std::fflush(stderr);
}

void llama_context::alloc_room_pool(uint32_t n_tokens) {
    size_t peak = 0, mapped = 0;
    alloc_room.pool_peak(alloc_room.backend, &peak, &mapped);
    // an eighth above the most measured; before the first prompt ubatch a figure from Qwen4 (17 KiB a token measured)
    const double rate = alloc_room.rate > 0.0 ? alloc_room.rate*1.125 : 56.0*1024.0;
    const size_t want = (size_t) (rate*n_tokens);
    if (want <= mapped) {
        return;
    }
    alloc_room.pool_reserve(alloc_room.backend, want);
    size_t now = 0;
    alloc_room.pool_peak(alloc_room.backend, &peak, &now); // the reserve's own use is not a graph's peak
    if (now > mapped) {
        alloc_room.n_reserves++;
        alloc_room.reserved += now - mapped;
        std::fprintf(stderr, "alloc room: the CUDA pool grows %.0f -> %.0f MiB before a prompt ubatch of %u tokens (%.1f "
            "KiB a token)\n", mapped/1048576.0, now/1048576.0, n_tokens, alloc_room.rate/1024.0);
    }
}

// fork (round M): the card. The reserve is the backend's: it takes it off each device (ggml-cuda-card.h), so the total
// and the free memory everything here reads are the card's, and no allocation can use what is reserved
static std::atomic<int32_t> g_vram_reserve_mib{-1};

void llama_vram_reserve_apply() {
    const int32_t mib = g_vram_reserve_mib.load();
    if (mib < 0) {
        return;
    }
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        auto set = (void (*)(int, size_t)) ggml_backend_reg_get_proc_address(ggml_backend_reg_get(i),
            "ggml_backend_cuda_set_card_reserve");
        if (set != nullptr) {
            set(-1, (size_t) mib << 20);
        }
    }
}

void llama_vram_reserve_set(int32_t mib) {
    g_vram_reserve_mib.store(std::max<int32_t>(mib, 0));
    llama_vram_reserve_apply();
}

bool llama_context::vram_settle_final(llama_context * other) {
    // Basalt's order: everything allocates before the expert cache takes the rest. The cache gives its VRAM down to its
    // floor first (a no-op when the caller yielded before its last allocations); then what the switches set since the
    // contexts were made allocates (a drafter's taps make the target reserve its graphs again at its first batch
    // otherwise, past the settle); then the settle maps the room above the reserve
    elastic_yield();
    sched_reserve();
    if (other != nullptr && other != this) {
        other->sched_reserve();
    }
    bool ok = elastic_settle();

    ggml_backend_dev_t dev = elastic_kv ? elastic_kv->dev : model.dev_output();
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return ok;
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    const int64_t reserve = (int64_t) cparams.vram_reserve_mib << 20;
    if (elastic_kv) {
        const char * e = getenv("LLAMA_ELASTIC_GUARD");
        elastic_guard_on = e == nullptr || atoi(e) != 0;
        // round M (the 512k job): the first reading right after the settle, not at the first real prompt: what other
        // programs took while the model loaded is given back before the warm-up's graphs allocate
        if (elastic_guard_on) {
            std::string err;
            if (!elastic_kv->guard(true, err)) {
                LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
            }
        }
    }
    const char * guard = !elastic_kv ? "" : elastic_guard_on
        ? "; the guard is ON (before every prompt batch, after every prompt ubatch and every 8 decode calls: below the "
          "margin the expert cache gives slots back)"
        : "; the guard is OFF (LLAMA_ELASTIC_GUARD=0)";
    // round M: `free` and `total` are the card's (the device without the reserve)
    if (free == 0) {
        LLAMA_LOG_ERROR("%s: the card is full with everything loaded on %s (a %lld MiB card: the device without its %lld "
            "MiB reserve)%s\n", __func__, ggml_backend_dev_name(dev), (long long) (total >> 20), (long long) (reserve >> 20),
            guard);
        return false;
    }
    // stderr, as the elastic manager's lines: a server's log drops the library's info lines below -lv 4
    std::fprintf(stderr, "%s: %lld MiB of the card free with everything loaded on %s (a %lld MiB card: the device without "
        "its %lld MiB reserve; margin %lld MiB)%s\n", __func__, (long long) (free >> 20), ggml_backend_dev_name(dev),
        (long long) (total >> 20), (long long) (reserve >> 20), (long long) (elastic_kv ? elastic_kv->reserve >> 20 : 0),
        guard);
    std::fflush(stderr);
    return ok;
}

bool llama_vram_settle_final(llama_context * ctx, llama_context * ctx_other) {
    return ctx == nullptr || ctx->vram_settle_final(ctx_other);
}

// fork (round M): the card read while the server waits for work (its queue's idle tick, every second): another program
// that takes the card while no batch runs is answered now, not at the next request's first batch, whose own allocations
// would then meet a card already short. The guard a prompt batch runs; a prompt's regrow still in slices (the request
// ended before its decode calls took the room back) is finished at once, the server having nothing else to do
void llama_context::elastic_idle() {
    if (!elastic_guard_on || !elastic_kv) {
        return;
    }
    llama_elastic_kv & m = *elastic_kv;
    if (m.n_idle == 0) {
        std::fprintf(stderr, "llama_elastic: idle guard: ON (a reading every second while the server waits; "
            "LLAMA_ELASTIC_IDLE_GUARD=0 turns it off)\n");
        std::fflush(stderr);
    }
    m.n_idle++;
    // no prompt batch runs: its margin is no longer kept (a request that ended at its prompt never had the decode
    // call that sets it back and starts the regrow)
    const bool back = m.extra > 0;
    m.extra = 0;
    std::string err;
    const uint64_t y0 = m.n_guard_yields;
    const uint64_t r0 = m.n_guard_regrows;
    const int64_t  l0 = moe_cache && moe_cache->elastic() ? moe_cache->elastic_live() : 0;
    if ((m.regrow_due || back || m.regrow_idle) && moe_cache && moe_cache->elastic()) {
        if (!m.regrow(err)) {
            LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
        } else if (moe_cache->elastic_live() != l0) {
            std::fprintf(stderr, "regrow: after the prompt the expert cache takes %lld -> %lld slots back (idle)\n",
                (long long) l0, (long long) moe_cache->elastic_live());
            std::fflush(stderr);
            m.n_idle_regrows++;
        }
        m.regrow_due   = false;
        m.regrow_idle  = false;
        m.regrow_live0 = -1;
        m.regrow_n     = 0;
        m.regrow_ms    = 0.0;
    }
    if (!m.guard(true, err)) {
        LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
    }
    m.n_idle_yields  += m.n_guard_yields  - y0;
    m.n_idle_regrows += m.n_guard_regrows - r0;
}

void llama_elastic_idle(llama_context * ctx) {
    if (ctx != nullptr) {
        ctx->elastic_idle();
    }
}

uint64_t llama_context::elastic_room_wanted(int64_t positions) const {
    return elastic_kv ? elastic_kv->room_wanted(positions) : 0;
}

void llama_context::moe_usage_save() {
    if (moe_cache) {
        moe_cache->usage_save();
    }
}

uint64_t llama_layer_major_batches(const llama_context * ctx) {
    return ctx == nullptr ? 0 : ctx->layer_major_batches();
}

uint64_t llama_ubatch_fit_batches(const llama_context * ctx) {
    return ctx == nullptr ? 0 : ctx->ubatch_fit_batches();
}

uint32_t llama_context::ubatch_fit_tokens(uint32_t n_kv) const {
    if (ub_fit == 0 || n_kv <= ub_fit) {
        return cparams.n_ubatch;
    }
    // the same cells x tokens as the full ubatch at ub_fit cells, rounded down: to a 256-token grid (Basalt's chunk
    // grid, serve/loans.cpp: request_chunk) from 256 tokens, to 32 below
    uint64_t n = (uint64_t) cparams.n_ubatch*ub_fit/n_kv;
    n = n >= 256 ? n/256*256 : n >= 32 ? n/32*32 : std::max<uint64_t>(n, 1);
    return (uint32_t) std::min<uint64_t>(n, cparams.n_ubatch);
}

void llama_context::moe_usage_restore() {
    if (moe_cache) {
        moe_cache->usage_restore();
    }
}

void llama_moe_usage_save(llama_context * ctx) {
    ctx->moe_usage_save();
}

void llama_moe_usage_restore(llama_context * ctx) {
    ctx->moe_usage_restore();
}

bool llama_elastic_yield(llama_context * ctx) {
    return ctx == nullptr || ctx->elastic_yield();
}

bool llama_elastic_settle(llama_context * ctx) {
    return ctx == nullptr || ctx->elastic_settle();
}

uint64_t llama_elastic_room_wanted(const llama_context * ctx, int64_t n_positions) {
    return ctx == nullptr ? 0 : ctx->elastic_room_wanted(n_positions);
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

void llama_set_embeddings_layer_inp_block(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_block(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

void llama_prefetch_tokens(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, const llama_token * tokens,
                           int32_t n_tokens, int32_t i_first) {
    ctx->prefetch_tokens(seq_id, pos, tokens, n_tokens, i_first);
}

void llama_prefetch_prompt(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, const llama_token * tokens,
                           int32_t n_tokens, int32_t i_first) {
    if (ctx != nullptr) {
        ctx->prefetch_prompt(seq_id, pos, tokens, n_tokens, i_first);
    }
}

int32_t llama_mtp_chain_support(const llama_context * ctx) {
    return ctx->mtp_chain_support();
}

void llama_set_mtp_chain(llama_context * ctx, int32_t n_steps) {
    ctx->set_mtp_chain(n_steps > 0 ? (uint32_t) n_steps : 0u);
}

const llama_token * llama_get_mtp_chain_ids(llama_context * ctx) {
    return ctx->get_mtp_chain_ids();
}

void llama_set_mtp_chain_top_k(llama_context * ctx, int32_t k) {
    ctx->set_mtp_chain_top_k(k > 0 ? (uint32_t) k : 0u);
}

const float * llama_get_mtp_chain_top(llama_context * ctx, int32_t * k) {
    return ctx->get_mtp_chain_top(k);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

int64_t llama_get_embeddings_nextn_gen(llama_context * ctx) {
    return ctx->get_embeddings_nextn_gen();
}

const float * llama_get_embeddings_nextn_gen_data(llama_context * ctx, int64_t gen) {
    return ctx->get_embeddings_nextn_gen_data(gen);
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

// multi-layer hidden-state tap C API (staging) -------------------------------

void llama_set_capture_layers(llama_context * ctx, const int32_t * layer_ids, size_t n_layers) {
    std::vector<int32_t> ids;
    ids.reserve(n_layers);
    for (size_t i = 0; i < n_layers; ++i) {
        ids.push_back(layer_ids[i]);
    }
    ctx->set_capture_layers(ids);
}

uint32_t llama_get_n_capture(llama_context * ctx) {
    return ctx->get_n_capture();
}

float * llama_get_embeddings_capture(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_embeddings_capture();
}

float * llama_get_embeddings_capture_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();
    return ctx->get_embeddings_capture_ith(i);
}

// dspark drafter target-context staging C API --------------------------------

void llama_set_dspark_ctx(llama_context * ctx,
                          const float *   feat,
                          int64_t         n_ctx_rows,
                          int64_t         n_embd_cap,
                          const int32_t * pos) {
    ctx->set_dspark_ctx(feat, n_ctx_rows, n_embd_cap, pos);
}

// fork: a drafter's context rows C API ------------------------------------------

bool llama_draft_ctx_rows_enable(llama_context * ctx) {
    return ctx->draft_ctx_rows_enable();
}

void llama_draft_ctx_rows_note_prompt(llama_context * ctx, const llama_token * ids, int64_t n) {
    ctx->draft_ctx_rows_note_prompt(ids, n);
}

void llama_draft_ctx_rows_note(llama_context * ctx, const llama_token * ids, int32_t n) {
    ctx->draft_ctx_rows_note(ids, n);
}

int32_t llama_draft_ctx_rows_scored(llama_context * ctx, llama_token t) {
    return ctx->draft_ctx_rows_scored(t);
}

int64_t llama_draft_ctx_rows_noted(llama_context * ctx) {
    return ctx->draft_ctx_rows_noted();
}

void llama_set_embeddings_layer_inp_pos_min(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    ctx->set_embeddings_layer_inp_pos_min(seq_id, pos);
}

int64_t llama_embeddings_layer_inp_rows_skipped(llama_context * ctx) {
    return ctx->embeddings_layer_inp_rows_skipped();
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

int32_t llama_set_adapter_cvec_ext(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end,
      llama_cvec_mode   mode) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end, mode);

    return res ? 0 : -1;
}

void llama_set_adapter_cvec_seq(
        llama_context * ctx,
         llama_seq_id   seq_id,
                 bool   enabled) {
    if (seq_id < 0) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d\n", __func__, seq_id);
        return;
    }
    ctx->set_adapter_cvec_seq(seq_id, enabled);
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

    // exact KV tail: rows inside a query window that had no exact copy (after rollbacks deeper than the reserve)
    llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
    llama_kv_cache * kv = mem ? mem->get_kv_tail_cache() : nullptr;
    if (kv && kv->has_tail()) {
        LLAMA_LOG_INFO("%s:  kv tail misses = %10llu    rows inside the window read quantized (sum over batches)\n",
                __func__, (unsigned long long) kv->tail_missed_sum());
    }
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

bool llama_context_is_flash_attn(const struct llama_context * ctx) {
    return ctx && ctx->get_cparams().flash_attn;
}

// One rule for "this draft context keeps a KV of its own, indexed by the target's positions" (an MTP head that is
// not a Gemma assistant). Only then may a caller trim its rows or size it by target positions (--spec-draft-window,
// --spec-draft-depth-max). DFlash/DSpark and EAGLE3 drafts keep private position domains even when they own their
// KV, and a Gemma assistant reads the target's KV through ctx_other.
static bool llama_draft_owns_target_positions(const llama_model & model, enum llama_context_type type, bool has_ctx_other) {
    switch (model.arch) {
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:
        case LLM_ARCH_DSPARK:
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return false;
        default:
            break;
    }
    return type == LLAMA_CONTEXT_TYPE_MTP && !has_ctx_other;
}

bool llama_model_draft_owns_target_positions(const struct llama_model * model, enum llama_context_type type) {
    return model && llama_draft_owns_target_positions(*model, type, /*has_ctx_other =*/ false);
}

static llama_kv_cache * llama_context_kv_tail_cache(const struct llama_context * ctx) {
    llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
    return mem ? mem->get_kv_tail_cache() : nullptr;
}

size_t llama_kv_tail_bytes(const struct llama_context * ctx) {
    llama_kv_cache * kv = llama_context_kv_tail_cache(ctx);
    return kv && kv->has_tail() ? kv->tail_size_bytes() : 0;
}

uint32_t llama_kv_tail_slots(const struct llama_context * ctx) {
    llama_kv_cache * kv = llama_context_kv_tail_cache(ctx);
    return kv && kv->has_tail() ? kv->get_tail_slots() : 0;
}

uint32_t llama_kv_tail_used(const struct llama_context * ctx, uint32_t stream) {
    llama_kv_cache * kv = llama_context_kv_tail_cache(ctx);
    return kv && kv->has_tail() ? kv->tail_used_slots(stream) : 0;
}

uint32_t llama_kv_tail_missed(const struct llama_context * ctx) {
    llama_kv_cache * kv = llama_context_kv_tail_cache(ctx);
    return kv && kv->has_tail() ? kv->tail_missed_last() : 0;
}

uint64_t llama_kv_tail_missed_total(const struct llama_context * ctx) {
    llama_kv_cache * kv = llama_context_kv_tail_cache(ctx);
    return kv && kv->has_tail() ? kv->tail_missed_sum() : 0;
}

size_t llama_kv_attn_bytes(const struct llama_context * ctx) {
    llama_kv_cache * kv = llama_context_kv_tail_cache(ctx);
    return kv ? kv->size_bytes_kv() : 0;
}

bool llama_context_draft_owns_target_positions(const struct llama_context * ctx) {
    return ctx && llama_draft_owns_target_positions(ctx->get_model(), ctx->get_cparams().ctx_type,
                                                    ctx->get_cparams().ctx_other != nullptr);
}
