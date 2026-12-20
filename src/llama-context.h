#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-elastic.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <memory>
#include <vector>

namespace basalt::core {
class Dflash2CtxRows;
}

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

// fork (Basalt port round M, LLAMA_ELASTIC_ALLOC_ROOM=1): the fit's order, "yield first, then allocate": the CUDA
// backend's room hook calls the elastic manager before each device allocation outside a graph, and a prompt ubatch's
// pool growth is mapped before its graph
struct llama_alloc_room {
    bool               on      = false;
    int                device  = -1;      // the CUDA device of the elastic manager
    llama_elastic_kv * mgr     = nullptr;
    ggml_backend_t     backend = nullptr; // the CUDA backend whose pool a prompt ubatch grows
    bool     (*pool_reserve)(ggml_backend_t, size_t)               = nullptr;
    void     (*pool_peak)(ggml_backend_t, size_t *, size_t *)      = nullptr;
    void     (*set_room)(void (*)(void *, int, size_t), void *)    = nullptr;
    uint64_t (*calls)()                                            = nullptr;
    // round M (the card read inside a graph, LLAMA_ELASTIC_GRAPH_GUARD=1): the backend's check hook between two nodes,
    // its counter, and GGML_CUDA_CARD_TEST_STEAL's clock (started by the first prompt batch of 8,192 tokens or more)
    bool     graph_on   = false;
    int      graph_ms   = 0;
    int      (*set_check)(void (*)(void *, int, size_t), void *, int) = nullptr;
    uint64_t (*checks)()                                           = nullptr;
    void     (*test_start)()                                       = nullptr;
    llama_elastic_kv * gmgr = nullptr;
    void graph_report() const;
    double   rate       = 0.0; // the most pool bytes in use per token of a prompt ubatch of 1,024 tokens or more
    uint64_t n_reserves = 0;   // the pool grown before a graph
    size_t   reserved   = 0;   // bytes grown so
    void report() const;
};

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // round B of the Basalt port: see llama_elastic_trim
    bool elastic_trim(int32_t n_keep);
    // round B: see llama_elastic_yield and llama_elastic_settle
    bool elastic_yield();
    // Basalt port prefill row 5: see llama_moe_usage_save
    void moe_usage_save();
    void moe_usage_restore();
    // Basalt port prefill row 4b: see llama_layer_major_batches
    uint64_t layer_major_batches() const { return lm_batches; }
    // the single configuration: see llama_ubatch_fit_batches
    uint64_t ubatch_fit_batches() const { return ub_fit_batches; }
    bool elastic_settle();
    // the card's budget: see llama_vram_settle_final
    bool vram_settle_final(llama_context * other);
    // fork (round M): the card read while the server is idle, see llama_elastic_idle
    void elastic_idle();
    // fork (round M, LLAMA_ELASTIC_ALLOC_ROOM): the room hook's set-up and a prompt ubatch's pool growth before its graph
    void alloc_room_init();
    void alloc_room_pool(uint32_t n_tokens);
    uint64_t elastic_room_wanted(int64_t positions) const;

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    // LLAMA_MTP_PREFILL_LEAN: unmasked nextn rows alternate between two host buffers, so the rows of the previous
    // decode stay readable (without waiting for the current one) until the next decode
    int64_t get_embeddings_nextn_gen() const { return nextn_gen; }
    const float * get_embeddings_nextn_gen_data(int64_t gen);

    float * get_embeddings_layer_inp(uint32_t lid);

    // multi-layer hidden-state tap (EAGLE3 / dspark target-feature reuse).
    // get_embeddings_capture_ith returns the concatenated [n_capture * n_embd] row
    // for output position i, captured layers laid out in capture order.
    float *  get_embeddings_capture();
    float *  get_embeddings_capture_ith(int32_t i);
    uint32_t get_n_capture() const;
    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);

    // register the ordered set of intermediate layers to capture. pass an empty
    // list to disable. the concatenation order follows the order of layer_ids.
    void set_capture_layers(const std::vector<int32_t> & layer_ids);

    // dspark drafter: stage the target-tap context window consumed by the next
    // decode() call. feat is [n_ctx_rows * n_embd_cap] row-major (row i is
    // position pos[i]'s raw concatenated multi-layer tap feature, pre dspark.fc).
    // pass n_ctx_rows <= 0 (or feat == nullptr) to clear the staged context.
    void set_dspark_ctx(const float * feat, int64_t n_ctx_rows, int64_t n_embd_cap, const int32_t * pos);

    // fork: a drafter's context rows (llama_draft_ctx_rows_enable and the rest in llama-ext.h)
    bool    draft_ctx_rows_enable();
    void    draft_ctx_rows_note_prompt(const llama_token * ids, int64_t n);
    void    draft_ctx_rows_note(const llama_token * ids, int32_t n);
    int32_t draft_ctx_rows_scored(llama_token t) const;
    int64_t draft_ctx_rows_noted() const;

    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    void set_embeddings_layer_inp_block(bool value);

    // fork (round L, the DFlash2 drafter's tap rows): a sequence's rows at positions below `pos` are not copied to the
    // host layer-input buffers (the drafter reads only a prompt's last rows); -1: every row (the default)
    void set_embeddings_layer_inp_pos_min(llama_seq_id seq_id, llama_pos pos);
    int64_t embeddings_layer_inp_rows_skipped() const { return layer_inp_rows_skipped; }

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);

    // llama_prefetch_tokens (fork, round K3 D3)
    void prefetch_tokens(llama_seq_id seq_id, llama_pos pos, const llama_token * tokens, int32_t n_tokens, int32_t i_first);
    // fork (round L piece 3, B): the next prompt batch's rows, read ahead when LLAMA_PLE_AHEAD is on (ple_ahead)
    void prefetch_prompt(llama_seq_id seq_id, llama_pos pos, const llama_token * tokens, int32_t n_tokens, int32_t i_first);

    // ARC-LAB: chained MTP drafts (llama-ext.h llama_mtp_chain_support / llama_set_mtp_chain / llama_get_mtp_chain_ids)
    int32_t         mtp_chain_support() const;
    void            set_mtp_chain(uint32_t n_steps);
    const int32_t * get_mtp_chain_ids();
    void            set_mtp_chain_top_k(uint32_t k);       // fork (Basalt port design e)
    const float *   get_mtp_chain_top(int32_t * k_out);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end,
        llama_cvec_mode   mode = LLAMA_CVEC_MODE_ADD);

    void set_adapter_cvec_seq(llama_seq_id seq_id, bool enabled);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);
    int decode_once(const llama_batch_ext & batch_inp); // one run of the batch; decode() runs it again after pp_refused

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, const llama_ubatch & ubatch);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens = 0) const; // fork: n_tokens > 0, the nodes of a ubatch that size (round L piece 3)

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // fork (round L piece 4, LLAMA_QSA_IDS): Basalt's QSA form, its device check (once), off reason and use counter
    bool        qsa_ids_resolved = false;
    std::string qsa_ids_off;
    int64_t     qsa_ids_ubatches = 0;
    int64_t     qsa_ids_passes   = 0;
    int64_t     qsa_ids_tokens   = 0;
    void qsa_ids_count(uint32_t n_tokens, int32_t n_layers);
    void qsa_ids_report(const char * when) const;

    // fork (round M, LLAMA_QSA_SELECT): a prompt ubatch's QSA selection as one op, its device check (once), off reason
    // and use counter
    bool        qsa_select_resolved = false;
    std::string qsa_select_off;
    int64_t     qsa_select_ubatches = 0;
    int64_t     qsa_select_passes   = 0;
    int64_t     qsa_select_tokens   = 0;
    void qsa_select_count(uint32_t n_tokens, int32_t n_layers);
    void qsa_select_report(const char * when) const;

    // fork (round M, the decode step, LLAMA_QSA_SELECT_DEC): a decode or verify window's QSA selection as the same op,
    // its device check (once), off reason and use counter
    bool        qsa_select_dec_resolved = false;
    std::string qsa_select_dec_off;
    int64_t     qsa_select_dec_ubatches = 0;
    int64_t     qsa_select_dec_passes   = 0;
    int64_t     qsa_select_dec_tokens   = 0;
    void qsa_select_dec_count(uint32_t n_tokens, int32_t n_layers);
    void qsa_select_dec_report(const char * when) const;

    // fork (round M, the decode step, LLAMA_QSA_POOLED_STORE): Basalt's pooled-key store, its mode and use counter
    int         qsa_pstore_mode     = 0;
    int64_t     qsa_pstore_ubatches = 0;
    int64_t     qsa_pstore_passes   = 0;
    void qsa_pstore_count(int32_t n_layers);
    void qsa_pstore_report(const char * when) const;

    // why the automatic flash attention check turned FA off for an op with an exact KV tail (for the --kv-tail error)
    std::string fa_tail_off_reason;

    // the first FlashAttention op with an exact KV tail in the last split graph (graph_reserve with split_only; a full
    // reserve resets the assignments) that the scheduler put on the CPU while its cache lives in device memory
    // ("<buffer>: <what>"), or an empty string
    std::string tail_fa_on_cpu() const;

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    // dspark drafter: staged target-tap context window for the next decode call.
    // see llama_dspark_ctx in llama-graph.h for why this needs its own side channel
    // instead of riding batch.token/embd.
    llama_dspark_ctx dspark_ctx;
    // fork: a drafter's context rows: Basalt's ring (basalt::core::Dflash2CtxRows) and the graph's form of it, rebuilt
    // when the ring has noted a token since (draft_ctx_rows_at)
    std::shared_ptr<basalt::core::Dflash2CtxRows> draft_ctx_ring;
    llama_draft_ctx_rows draft_ctx_rows;
    std::vector<int32_t> draft_ctx_stage;
    int64_t              draft_ctx_rows_at = -1;
    void                 draft_ctx_rows_form();
    llama_moe_cache_ptr moe_cache;
    // round B of the Basalt port (llama-elastic.h): the elastic KV's manager (after the memory and the MoE cache, so it
    // goes first)
    std::shared_ptr<llama_elastic_kv> elastic_kv;
    // the run-time guard of the card's budget (llama_elastic_kv::guard): on from llama_vram_settle_final, unless
    // LLAMA_ELASTIC_GUARD=0
    bool elastic_guard_on = false;
    llama_alloc_room alloc_room;
    // round L piece 5 (LLAMA_ELASTIC_KV_SLOTS=1): Basalt's server figures, a floor and a grow of 4,096 cells
    bool elastic_slots = false;
    // a draft context (cparams.ctx_other) whose caches joined the target's manager: they leave it when the draft goes
    std::weak_ptr<llama_elastic_kv> elastic_peer;
    std::vector<llama_kv_cache *>   elastic_joined;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index
    std::vector<llama_pos> layer_inp_pos_min;  // fork: per sequence, set_embeddings_layer_inp_pos_min
    int64_t layer_inp_rows_skipped = 0;        // fork: rows not copied for it

    // concatenated multi-layer hidden states (2-dimensional array:
    // [n_outputs][n_capture_layers * n_embd]). populated only when
    // cparams.n_capture_layers > 0 and the model graph filled t_h_capture.
    buffer_view<float> embd_capture = { nullptr, 0 };

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // the Hadamard transforms this context's graphs consult: the model's own, plus the target's when the model
    // borrows its token embeddings or output head through ctx_other (those tensors keep the target's folding)
    llama_hadamard hdmd;

    // ARC-LAB: chained MTP drafts. mtp_chain_embd: device copy of the token_embd rows the draft head can produce (row k
    // = token mtp_chain_vocab[k]), built on first use unless LLAMA_MTP_CHAIN_GPU_EMBD=0. mtp_chain_out: the last chain
    // decode's per-step argmax rows, read back asynchronously.
    ggml_tensor *           mtp_chain_embd = nullptr;
    ggml_context_ptr        mtp_chain_ctx;
    ggml_backend_buffer_ptr mtp_chain_buf;
    bool                    mtp_chain_embd_tried = false;
    mutable bool            mtp_chain_rows_logged = false; // mtp_chain_support() declined because of kv_rows (logged once)
    std::vector<int32_t>    mtp_chain_vocab;   // draft-head index -> token id (empty: no draft head, indices are tokens)
    std::vector<int32_t>    mtp_chain_out;
    std::vector<int32_t>    mtp_chain_tok;     // mtp_chain_out mapped to token ids

    // ARC-LAB: chain graphs are kept per batch shape, each with its own scheduler, so a draft whose shape (rows, steps)
    // and per-step KV lengths match an earlier one reuses its built and allocated graph: no build, split or allocation
    // per draft, and the regular decodes keep their own reusable graph in gf_res_prev
    struct mtp_chain_entry {
        ggml_backend_sched_ptr sched;
        std::array<llm_graph_result_ptr, 2> res;
        llm_graph_result * active = nullptr;
    };
    std::map<uint64_t, mtp_chain_entry> mtp_chain_cache;
    mtp_chain_entry * mtp_chain_entry_for(uint32_t n_tokens, bool plain = false, uint32_t kind = 0);
    // fork (round K3, D3): an MTP draft context runs its plain (unchained) decodes on the same per-shape entries, keyed
    // by the row count, as Basalt's drafter keeps one captured graph per row count (MtpDrafter::prefill_exec_[T]): the
    // catch-up batch (accepted + 1 rows) and the one-row drafts then stop rebuilding each other's graph every step.
    // Env LLAMA_MTP_SHAPE_GRAPHS=0 turns it off
    bool                    mtp_shape_graphs = true;
    // fork (round L, the drafter loop's graphs): LLAMA_SHAPE_GRAPHS names the switches, default neither:
    // - "draft": a DFlash drafter context's decodes of up to 16 rows run on one graph per row count and kind (the
    //   verification rows it takes, the block it drafts), which otherwise rebuild each other's graph every step;
    // - "verify": a context's decodes of up to 8 rows (a verify window) run on one graph per row count, as Basalt's
    //   verifier keeps one captured graph per window size (Verifier::exec_[T]); for a draft length that varies
    //   (--spec-draft-cumulative)
    // Each prints its ON/OFF line at load and its uses (at the 1st, 2nd, 4th ... and at exit)
    bool                    shape_graphs_draft  = false;
    bool                    shape_graphs_verify = false;
    int64_t                 shape_uses[2]   = { 0, 0 }; // draft, verify: decodes on an entry
    int64_t                 shape_reused[2] = { 0, 0 }; // of them, on the entry's graph as it was
    void                    shape_graphs_report(int which, bool at_exit) const;

    // fork (round L piece 3, LLAMA_PROMPT_LEND; Basalt's prompt loan, serve/loans.cpp and serve/prompt.cpp): a prompt
    // batch of more than n_ubatch tokens runs in chunks of up to n_batch tokens on a scheduler of its own (pp_e), whose
    // device buffers the expert cache lends (its slots below the ring). Between the batches of one prompt the slots go
    // back empty and the buffers are released; at the prompt's end (the first decode that is not a prompt batch) the
    // experts the loan took are refilled in Basalt's batches of a loan's return. The chunk is Basalt's plan_lend: the
    // largest on the 256-token grid whose buffers (pp_a + pp_b x T + pp_c x outputs bytes, measured at reserve over all
    // cells) the loan holds. "host": the CPU check, a buffer of the context lends. ON/OFF line at load; uses at the 1st,
    // 2nd, 4th ... batch and at exit
    bool                       pp_lend_on   = false;
    bool                       pp_lend_host = false;
    bool                       pp_said      = false;   // the ON/OFF line was printed
    mtp_chain_entry            pp_e;
    ggml_backend_buffer_type_t pp_buft      = nullptr; // the lending type, in pp_e's scheduler in place of pp_base
    ggml_backend_buffer_type_t pp_base      = nullptr;
    std::unique_ptr<uint8_t[]> pp_host;                // the CPU check's lender
    size_t                     pp_host_size = 0;
    double                     pp_a = 0.0, pp_b = 0.0, pp_c = 0.0;
    bool                       pp_batch     = false;   // this batch runs its large ubatches on pp_e
    bool                       pp_held      = false;   // a loan of this prompt waits for its refill (pp_return)
    int64_t                    pp_batches = 0, pp_chunks = 0, pp_tokens = 0, pp_asks = 0, pp_short = 0, pp_returns = 0;
    size_t                     pp_bytes_max = 0;
    uint32_t                   pp_chunk_max = 0;
    // round M: a planned chunk's buffers come from the loan or not at all (never a device allocation of their size
    // beside the cache). pp_refused: the cache could not lend them; the batch's entries leave the memory and decode()
    // runs it again (pp_again 1: in the chunks the cache lends now, Basalt's relend after a shrink; 2: in plain
    // ubatches on the context's own buffers, which need no loan)
    bool                       pp_refused   = false;
    int32_t                    pp_again     = 0;
    int64_t                    pp_agains    = 0;
    // round M (the 512k job): the run again keeps the chunks decoded before the refused one. decode_once sets
    // pp_resume_tok/out (the batch's tokens decoded before the chunk, and their outputs) and pp_resume_ids (those
    // outputs' tokens in the batch); decode() runs the tokens after them, and pp_off_tok/out place the rest's rows
    // (outputs, next-token rows, layer inputs) after the first ones
    uint32_t                   pp_resume_tok = 0;
    uint32_t                   pp_resume_out = 0;
    std::vector<int32_t>       pp_resume_ids;
    uint32_t                   pp_off_tok    = 0;
    uint32_t                   pp_off_out    = 0;
    std::vector<int32_t>       pp_off_ids;    // the outputs of the batch's first part, by token (offsets included)
    static void *              pp_lend_cb(void * user_data, size_t size);
    void *                     pp_lend_bytes(size_t size);
    uint32_t                   pp_plan(uint32_t n_tokens_all, uint32_t n_outputs_all) const;
    void                       pp_setup(const llama_memory_context_i * mctx);
    void                       pp_batch_end();
    void                       pp_return();
    void                       pp_report(bool at_exit) const;

    // fork (round L piece 3, B, LLAMA_PLE_AHEAD=1): the PLE input once a batch on the host's critical path at most: a
    // mapped table's rows of a prompt batch's next ubatch are read in the background while this one computes (the piece
    // order), and the next prompt batch's while this batch is decoded (llama_prefetch_prompt, from the server: the one
    // chunk's order). ON/OFF line at load; uses (next ubatches, next batches) at the 1st, 2nd, 4th ... and at exit
    bool                       ple_ahead    = false;
    int64_t                    ple_ahead_n[2] = { 0, 0 };
    void                       ple_ahead_report(bool at_exit) const;
    // fork (round L piece 3, LLAMA_PROMPT_BATCH_LINE=1): a line for each prompt batch above 64 tokens (decode's pb_line)
    bool                       pb_line_on   = false;
    uint32_t                mtp_chain_n_out = 0;
    // fork (Basalt port design e): the last chain decode's top logits per step (llama_set_mtp_chain_top_k), read back
    // asynchronously with the ids; mtp_chain_top_k_out values per step, 0 when the chain produced none
    std::vector<float>      mtp_chain_top_out;
    uint32_t                mtp_chain_top_k_out = 0;

    // ARC-LAB: LLAMA_MTP_DRAFT_TIMING=1: per chain decode, whether its cached graph was reused (else why not) and the
    // host time of process_ubatch's parts; printed to stderr every 64 chain decodes
    struct mtp_chain_reuse_stats {
        int                        n = 0, reused = 0;
        double                     build_ms = 0, set_ms = 0, compute_ms = 0;
        std::map<std::string, int> miss;
        void report();
    };
    mtp_chain_reuse_stats mtp_chain_rs;

    // P9 of the Basalt port (design a), fork addition: with LLAMA_HOST_TIMING=1 the main thread's time by phase for the
    // ubatches of more than one token, logged when the context is freed: the batch's preparation in decode (up to the
    // first ubatch, with the scheduler's reserve), graph build, the scheduler's reset and allocation, the inputs, the
    // compute call, and the outputs after it
    struct host_timing {
        bool   on = false;
        int    n_ubatch = 0, n_decode = 0, n_reused = 0, every = 0;
        double prep_ms = 0, build_ms = 0, alloc_ms = 0, set_ms = 0, compute_ms = 0, out_ms = 0;
        // round K3, D3: the same parts for the decodes of one token (a draft's), the device waits in synchronize, and
        // why a graph was not reused (by the reason llm_graph_result::reuse_miss_reason gives)
        int    n_ubatch1 = 0, n_decode1 = 0, n_reused1 = 0, n_sync = 0;
        double prep1_ms = 0, build1_ms = 0, alloc1_ms = 0, set1_ms = 0, compute1_ms = 0, out1_ms = 0, sync_ms = 0;
        std::map<std::string, int> miss, miss1;
        std::map<std::string, double> set_by; // the inputs of the ubatches of more than one token, ms by input class
        // graph_compute of a batched graph: the MoE cache's begin, the scheduler's compute call, its splits
        int    n_graphs = 0, n_splits = 0;
        double moe_ms = 0, sched_ms = 0;
        bool mtp = false; // an MTP context (LLAMA_CONTEXT_TYPE_MTP): the line says "draft"
        // fork (round M): the ubatches of 2-16 tokens (a verify's): the memory's apply, the wait for the last graph's
        // uploads, their inputs by class; the one-token ubatches' apply; the guard and regrow a call of up to 16 tokens
        int    n_dec = 0, n_guard = 0;
        double apply_dec_ms = 0, apply1_ms = 0, upwait_dec_ms = 0, guard_ms = 0, guard_max_ms = 0;
        std::map<std::string, double> set_by_dec;
        void report() const;
    };
    host_timing host_t;

    // fork (layer-major prompt order, Basalt port prefill row 4b): with LLAMA_PROMPT_LAYER_MAJOR=g (layers a group), a
    // prompt batch of several ubatches (pieces) of a model that builds layer ranges (llama_model::supports_layer_range)
    // runs group by group: each piece through layers [il_begin, il_end), the residual between groups kept in a boundary
    // the MoE cache lends from its slots, so that a streamed expert goes up once a batch instead of once a piece. The
    // memory applies each piece once (group 0) and replays it in the later groups (llama_memory_context_i::replay_seek)
    struct layer_major {
        int32_t       il_begin = 0;
        int32_t       il_end   = -1;
        uint32_t      piece    = 0;
        ggml_tensor * boundary = nullptr;
        bool          replay   = false; // process_ubatch: the memory context was sought to `piece`, not applied
        bool          own      = false; // the boundary is the context's (check mode): the MoE cache is not told
        uint64_t      gen      = 0;     // llm_graph_params::lm_gen
    };
    // the last boundary's tensor, data and pieces; a change makes a new generation (lm_prefix)
    uint64_t            lm_gen      = 0;
    const ggml_tensor * lm_key_t    = nullptr;
    const void *        lm_key_data = nullptr;
    int64_t             lm_key_n    = 0;
    layer_major lm_cur;
    int32_t     lm_asked = 0; // LLAMA_PROMPT_LAYER_MAJOR
    int32_t     lm_group = 0; // layers a group, 0: off (decided after the model's and the memory's capabilities)
    uint64_t    lm_batches = 0, lm_graphs = 0;
    // LLAMA_PROMPT_LAYER_MAJOR_CHECK=1: the order also runs without a streamed MoE cache, its boundary in a buffer of
    // the context's on the first layer's device; for the bit-exactness test against the piece order (test-llama-archs
    // --layer-major, the CPU backend), it has no speed meaning
    bool                    lm_check = false;
    ggml_context_ptr        lm_check_ctx;
    ggml_backend_buffer_ptr lm_check_buf;
    ggml_tensor * lm_check_boundary(int64_t width, int64_t rows, int64_t n_pieces);
    // batches of several pieces that ran piece by piece, by reason (lm_prefix); the first of each reason is logged
    static constexpr int LM_SKIP_N = 5;
    uint64_t    lm_skipped[LM_SKIP_N] = {};

    // --ubatch-fit-cells (the single configuration of the Basalt port): the graphs are reserved for a full ubatch at
    // ub_fit cells (and for the ubatch below at all of them); a batch whose graphs span more cells runs in smaller
    // ubatches. 0: off (decided at load after the memory's capability)
    uint32_t ub_fit = 0;
    uint64_t ub_fit_batches = 0;     // batches that ran in smaller ubatches
    uint32_t ub_fit_min     = 0;     // the smallest ubatch they ran in
    uint32_t ub_run         = 0;     // the current batch's ubatch (decode), n_ubatch without the fit
    // the tokens of a ubatch whose graphs span n_kv cells
    uint32_t ubatch_fit_tokens(uint32_t n_kv) const;
    // runs the groups before the last of a prompt batch; false: the batch runs piece by piece (nothing was computed)
    int lm_prefix(llama_memory_context_i * mctx, bool & used);

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // LLAMA_MTP_PREFILL_LEAN double buffer for unmasked nextn rows (see get_embeddings_nextn_gen_data)
    ggml_backend_buffer_ptr buf_nextn_alt;
    int64_t   nextn_gen      = 0;        // decodes that produced unmasked nextn rows
    float   * nextn_cur      = nullptr;  // rows of decode nextn_gen
    float   * nextn_prev     = nullptr;  // rows of decode nextn_gen - 1 (nullptr: gone)
    ggml_backend_t       nextn_backend = nullptr;
    ggml_backend_event_t nextn_ev[2]   = { nullptr, nullptr };
    bool      nextn_ev_set[2] = { false, false };
    const void * nextn_buf_seen = nullptr; // buf_output at the previous decode (a reallocation drops the old rows)

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;
    bool sync_pending       = true;  // ARC-LAB: work queued since the last synchronize (LLAMA_SYNC_TRIM)

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused

    // fork (round L piece 3, the prompt batch's line): graphs built (each one an allocator run), and the host time in
    // the compute calls; decode prints a prompt batch's share of them with its host time outside the compute calls
    int64_t n_built      = 0;
    int64_t t_compute_us = 0;
};
