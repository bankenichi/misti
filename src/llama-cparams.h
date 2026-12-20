#pragma once

#include "llama-hparams.h"  // LLAMA_MAX_LAYERS
#include "llama.h"

#include <array>
#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    bool     gdn_basalt = false; // GDN layers: Basalt's state layout and window ops (llama_model::gdn_basalt_supported)
    // fork (Basalt port, round L piece 4): QSA layers attend each token's selected cells through their ids
    // (ggml_flash_attn_ext_rows), the indexer's scores in token windows (LLAMA_QSA_IDS)
    bool     qsa_ids = false;
    uint32_t qsa_ids_window = 0; // a test's tokens per score window (LLAMA_QSA_IDS_WINDOW), 0: sized from the ubatch
    bool     qsa_ids_sort   = false; // a test's ascending cell lists (LLAMA_QSA_IDS_SORT): the mask path's sum order
    // fork (round M): a prompt ubatch's QSA selection as one op on Basalt's kernels (ggml_qsa_select, LLAMA_QSA_SELECT)
    bool     qsa_select     = false;
    // fork (round M, the decode step): a decode or verify window's QSA selection as the same op on the kernels Basalt's
    // verifier runs (LLAMA_QSA_SELECT_DEC)
    bool     qsa_select_dec = false;
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    // ARC-LAB: > 0: the next DECODER_MTP graph drafts this many tokens in one graph (llama_set_mtp_chain)
    uint32_t mtp_chain_n = 0;
    // fork (Basalt port design e): > 0: the chain graph also outputs each step's k highest logits
    // (llama_set_mtp_chain_top_k), so the host can apply p_min or the cumulative rule after it returns
    uint32_t mtp_chain_top_k = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0

    // multi-layer hidden-state tap (EAGLE3 / dspark target-feature reuse)
    // when n_capture_layers > 0 the model graph concatenates the per-layer output
    // of each layer in capture_layer_idx[0..n_capture_layers) along dim0 and the
    // context exposes it per position as a row of width [n_capture_layers * n_embd].
    // the order of capture_layer_idx defines the concatenation order.
    bool                                  embeddings_capture = false;
    uint32_t                              n_capture_layers   = 0;
    std::array<int32_t, LLAMA_MAX_LAYERS> capture_layer_idx  = {};

    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool fused_hc_mix;       // hyper-connection read with the previous half's write folded in (ggml_hc_mix)
    bool auto_fhcm;
    bool fused_hc_mix_bf16;  // fork: a prompt's reads (more than 512 tokens) with the residual in BF16 (ggml_hc_mix_bf16)
    bool auto_fhcmb;

    uint32_t kv_tail;        // exact KV tail: newest positions read exact (0 = off)
    uint32_t kv_head;        // exact KV tail: first positions read exact
    uint32_t kv_tail_reserve; // exact KV tail: rows kept exact past the window for rollbacks
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;
    bool   moe_host_op;
    bool   moe_stream;
    bool    kv_elastic;
    int32_t vram_reserve_mib;
    uint32_t ubatch_fit_cells;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_block = false; // hyper-connection models: the layer's attention input after its hc mix, not the stream mean
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
