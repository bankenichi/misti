#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;
struct llama_kv_arena;
struct llama_elastic_kv;
struct llama_elastic_api;

//
// llama_kv_cache
//

// The key type of an indexer pool (hybrid-idx, DSA, MSA, DSV4 lightning indexer). An indexer reads its pool raw (row
// gathers, the indexer op), while a turbo cache stores rotated, normalized blocks that only the attention path
// un-rotates: read raw, the indexer's scores are wrong. Such a pool is kept in q8_0 when the main key type is turbo.
inline ggml_type llama_kv_indexer_key_type(ggml_type type_k) {
    const bool turbo = type_k == GGML_TYPE_TURBO2_0 || type_k == GGML_TYPE_TURBO3_0 || type_k == GGML_TYPE_TURBO4_0;
    return turbo ? GGML_TYPE_Q8_0 : type_k;
}

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false);

    ~llama_kv_cache();

    // round B of the Basalt port (llama-elastic.h): the tensors' elastic buffers, null when the KV is not elastic
    llama_kv_arena * get_elastic() const { return elastic.get(); }
    // the manager whose rules back the cells (llama_context sets it on the caches it registered)
    void set_elastic_mgr(llama_elastic_kv * mgr) { elastic_mgr = mgr; }
    // the cells find_slot may use: the backed ones of an elastic KV (of the cache whose cells it shares), else n
    uint32_t elastic_cap(uint32_t n) const;
    // the cells up to the last one in use (an elastic KV has one stream)
    uint32_t elastic_used() const;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // ARC-LAB: get_n_kv as it would be if only the first n_rows of the applied ubatch held their cells (the KV length
    // a decode of just those rows would attend over; chained MTP drafts size each step's view with it)
    uint32_t get_n_kv_prefix(const slot_info & sinfo, uint32_t n_rows) const;
    bool     get_v_trans() const { return v_trans; }
    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // TurboQuant: get rotation matrices (stored as row-major C arrays)
    // turbo_rotation = R (forward rotation, for Q pre-rotate-queries)
    // turbo_rotation_inv = R^T = R^{-1} (inverse rotation, for V output un-rotation)
    ggml_tensor * get_turbo_rotation() const { return turbo_rotation; }
    ggml_tensor * get_turbo_rotation_inv() const { return turbo_rotation_inv; }

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization
    ggml_tensor * get_turbo_innerq_scale_inv() const { return turbo_innerq_scale_inv; }
    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // K-cache mean-centering (see docs/kv-mean-center.md)
    //

    // load a per-layer bias file (GGUF, tensors named "kv_bar.blk.<il>.k") and enable
    // mean-centering for every layer it covers: the bias is subtracted from the K vector
    // right before it is written into the cache in cpy_k().
    //
    // when require_q4_0 is true (the default, used by the --kv-mean-center CLI flag), loading
    // fails for any layer whose K cache type is not GGML_TYPE_Q4_0, since that is the only case
    // this feature is intended/validated for. require_q4_0 = false is used by tests to exercise
    // the exact same subtraction code path against an unquantized (e.g. F32) K cache, in order to
    // validate the softmax-invariance argument without confounding it with quantization error.
    //
    // returns false (and logs an error) on failure; the cache is left with centering disabled.
    bool load_kv_mean_center(const char * path, bool require_q4_0 = true);

    //
    // exact tail (--kv-tail / --kv-head, docs/development/kv-exact-tail.md)
    //
    // F16 copies of the newest rows (and the first rows) of every sequence next to the complete quantized cache.
    // A query at position p reads a key row exact when the row has a copy and p - pos < n_tail, or it is a head row
    // (written at a position < n_head); otherwise it reads the quantized row. Every row is still written quantized.
    //

    llama_kv_cache * get_kv_tail_cache() override { return this; }

    // layer-major prompt order: a batch replays unless the exact tail moves rows between slots on each apply
    bool supports_replay() const override { return !has_tail(); }

    // --ubatch-fit-cells: the n_kv of the graphs while the next n_tokens are placed (get_n_kv's padding over the cells
    // in use plus n_tokens, the size at most), and the cells init_full's context reserves for (all when 0)
    uint32_t n_kv_bound(uint32_t n_tokens) const override;
    void     set_reserve_cells(uint32_t n_cells) override { n_reserve_cells = n_cells; }
    uint32_t get_reserve_cells() const;

    // allocate the tail buffers and turn the tail on; n_reserve rows per sequence are kept exact past the window (so a
    // rollback of up to that many positions keeps them), n_ubatch sizes the slots of the rows of one ubatch
    // returns false with the reason when this cache cannot take a tail
    bool tail_enable(uint32_t n_tail, uint32_t n_head, uint32_t n_reserve, uint32_t n_ubatch, std::string & err);

    bool     has_tail()        const { return tail_n > 0; }
    size_t   size_bytes_kv()   const { return size_k_bytes() + size_v_bytes(); }
    uint32_t get_tail_n()      const { return tail_n; }
    uint32_t get_tail_head()   const { return tail_m; }
    uint32_t get_tail_slots()  const { return tail_size; } // slots per stream (S)
    uint32_t get_tail_reserve() const { return tail_r; }
    size_t   tail_size_bytes() const;

    // rows of the sequences of a ubatch inside the window of one of its queries without an exact copy (read quantized:
    // after a rollback deeper than the reserve, an older state without copies, evicted rows): the last ubatch, and the
    // sum over all ubatches
    uint32_t tail_missed_last() const { return tail_missed_ubatch; }
    uint64_t tail_missed_sum()  const { return tail_missed_total; }

    // rows of one stream that hold an exact copy, for tests and diagnostics
    uint32_t tail_used_slots(uint32_t strm) const;

    // the buffer holding model layer il's K cache, or nullptr if this cache has no such layer
    ggml_backend_buffer_t layer_k_buffer(int32_t il) const;

    // F16 views [n_embd_head', n_head_kv, S, ns] of the tail of the streams of sinfo (cf. get_k / get_v)
    ggml_tensor * get_tail_k(ggml_context * ctx, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * get_tail_v(ggml_context * ctx, int32_t il, const slot_info & sinfo) const;

    // store the exact rows of k_cur / v_cur (the tensors cpy_k / cpy_v get) in their slots
    ggml_tensor * cpy_tail_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * tail_idxs, int32_t il) const;
    ggml_tensor * cpy_tail_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * tail_idxs, int32_t il) const;

    ggml_tensor * build_input_tail_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    void          set_input_tail_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    // masks computed in the graph (qwen4exp QSA): per query row, 0 in `incl` for the slots read exact (-inf
    // elsewhere), and in `sidx` the flat index (row*n_kv + cell) of each such slot's cell in the row's selection mask,
    // or n_kv*n_tokens + row*S + slot (a padding element of its own) for the other slots
    void set_input_tail_graph_mask(ggml_tensor * incl, ggml_tensor * sidx, const llama_ubatch * ubatch, uint32_t n_kv) const;

    void set_input_tail_shift(ggml_tensor * dst) const;

    // slot bookkeeping around one ubatch (llama_kv_cache_context::apply): release the slots of rows that left every
    // window (positions as before the ubatch), then give each new row a slot
    void tail_release();
    void tail_assign(const slot_info & sinfo, const llama_ubatch & ubatch);

    // graph building accounting: every attention read of a tailed cache must also read its tail. Checked once the
    // worst-case graphs are reserved, so a model whose attention path does not pass the tail is refused at start-up.
    void tail_count_read(bool with_tail) const;
    bool tail_check_reads(std::string & err) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // Gemma4 MTP: one-token slot_info pointing at the last populated cell for seq_id (read-only graphs).
    slot_info mtp_slot_info(llama_seq_id seq_id) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // --ubatch-fit-cells: the cells init_full's context reserves the graphs for, 0 = all
    uint32_t n_reserve_cells = 0;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // TurboQuant rotation matrices (128x128, row-major stored)
    ggml_tensor * turbo_rotation = nullptr;      // R (forward rotation)
    ggml_tensor * turbo_rotation_inv = nullptr;   // R^T = R^{-1} (inverse rotation)

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization (128 floats)
    ggml_tensor * turbo_innerq_scale_inv = nullptr;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    // K-cache mean-centering bias (see load_kv_mean_center()):
    //   k_bar[ikv] is indexed like `layers` and is nullptr for layers without a bias, or if
    //   centering was never enabled (k_bar.empty() in that case).
    //   each tensor is F32, shaped [n_embd_head_k(il), n_head_kv(il)] so it broadcasts against
    //   the [n_embd_head, n_head, n_tokens] k_cur tensor seen in cpy_k().
    std::vector<ggml_tensor *> k_bar;
    std::vector<ggml_context_ptr> k_bar_ctxs;
    std::vector<ggml_backend_buffer_ptr> k_bar_bufs;

    // exact tail, see tail_enable(); tail_n == 0 means off and nothing below is used
    uint32_t tail_n    = 0; // N: newest positions read exact
    uint32_t tail_m    = 0; // M: head positions read exact
    uint32_t tail_r    = 0; // R: rollback reserve, rows kept past the window
    uint32_t tail_size = 0; // S: slots per stream

    struct kv_tail_stream {
        std::vector<int32_t> cell_slot; // [kv_size] slot of the cell, -1 if none (may be stale for an empty cell)
        std::vector<int32_t> slot_cell; // [S]       cell of the slot, -1 if free
        std::vector<uint8_t> cell_head; // [kv_size] the row was written at a position < tail_m
        std::vector<int32_t> free_slots; // min-heap (std::greater): the lowest free slot first
    };
    std::vector<kv_tail_stream> tail_streams;

    // per layer (indexed like `layers`): F16 [n_embd_k_gqa', S, n_stream] and its per-stream 2D views
    std::vector<ggml_tensor *> tail_k;
    std::vector<ggml_tensor *> tail_v;
    std::vector<std::vector<ggml_tensor *>> tail_k_stream;
    std::vector<std::vector<ggml_tensor *>> tail_v_stream;

    llama_memory_bufs tail_bufs;

    mutable uint32_t tail_reads_body = 0; // attention reads of the cache while building graphs
    mutable uint32_t tail_reads_tail = 0; // ... that also read the tail

    uint32_t tail_missed_ubatch = 0; // see tail_missed_last()
    uint64_t tail_missed_total  = 0;
    uint64_t tail_missed_warned = 0; // tail_missed_total at the last warning (the next one once it has doubled)

    // per sequence: rows inside its windows may lack their exact copy. Set by the operations that can cause it, for the
    // sequences they touch (seq_rm, the destination of seq_cp, seq_add and seq_div for every sequence of the stream since
    // cells shared by sequences move together, a state read, and the sequences of a row evicted in tail_assign); cleared
    // for a sequence when tail_assign walks its windows and counts none. While a sequence's flag is clear, every row of
    // its windows has its copy and tail_assign skips its walk (up to N positions per sequence and ubatch). One flag for
    // the whole cache would be cleared by a ubatch of another sequence and lose the count of the one rolled back.
    std::bitset<LLAMA_MAX_SEQ> tail_may_miss;

    void tail_mark_may_miss(llama_seq_id seq_id);   // seq_id < 0: every sequence
    void tail_mark_may_miss_stream(uint32_t strm);  // every sequence of the stream

    void tail_free_slot(kv_tail_stream & ts, int32_t slot);
    static int32_t tail_pop_free_slot(kv_tail_stream & ts);
    void tail_reset(uint32_t strm);

    // round B of the Basalt port (llama-elastic.h): the tensors of the context in elastic buffers, the floor's cells
    // backed; the manager grows and shrinks them
    std::unique_ptr<llama_kv_arena> elastic;
    ggml_context_ptr elastic_ctx;
    llama_elastic_kv * elastic_mgr = nullptr;

    void elastic_init(ggml_backend_buffer_type_t buft, ggml_context_ptr ctx, const llama_elastic_api * api, size_t gran,
            uint32_t kv_size, int64_t floor);
    llama_elastic_kv * elastic_manager() const;
    // the cells `need` backed before they are written (prepare, state_read)
    void elastic_need(int64_t need) const;


    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // the exact-tail section of a stream's state, after its V data (see state_write_data)
    void state_write_tail(llama_io_write_i & io, const cell_ranges_t & cr) const;
    bool state_read_tail (llama_io_read_i  & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo, bool present);

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;
    const llama_ubatch * get_ubatch_next() const override;

    // fork (layer-major prompt): the KV length each ubatch's apply() derived
    uint32_t n_ubatches() const override { return (uint32_t) ubatches.size(); }
    bool replay_save() override;
    bool replay_seek(uint32_t i) override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    // ARC-LAB: chained MTP drafts. KV length a decode of only the first n_rows of this ubatch would see, and views
    // of the cache with an explicit length (the same views get_k / get_v return for that length)
    uint32_t      get_n_kv_prefix(uint32_t n_rows) const;
    ggml_tensor * get_k_n(ggml_context * ctx, int32_t il, uint32_t n_kv_view) const;
    ggml_tensor * get_v_n(ggml_context * ctx, int32_t il, uint32_t n_kv_view) const;
    bool          is_v_trans() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    // fork (round M, LLAMA_DECODE_KV_GRID): the grid's cap for this ubatch (the cache's backed cells), 0 when the
    // ubatch is off the grid; grid_recap puts the lengths back on the grid under another cap, so the caches of one
    // memory (the hybrid indexer's attention and indexer caches) pad a ubatch alike
    uint32_t grid_cap() const;
    void     grid_recap(uint32_t cap);

    // TurboQuant rotation accessors
    ggml_tensor * get_turbo_rotation() const;
    ggml_tensor * get_turbo_rotation_inv() const;

    // Override virtual methods from llama_memory_context_i
    ggml_tensor * get_turbo_rot_forward() const override;
    ggml_tensor * get_turbo_rot_inverse() const override;

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization
    ggml_tensor * get_turbo_innerq_scale_inv() const override;
    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    // exact tail (see llama_kv_cache::tail_enable)
    bool          has_tail()       const;
    uint32_t      get_tail_slots() const; // 0 without a tail
    ggml_tensor * get_tail_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_tail_v(ggml_context * ctx, int32_t il) const;
    ggml_tensor * cpy_tail_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * tail_idxs, int32_t il) const;
    ggml_tensor * cpy_tail_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * tail_idxs, int32_t il) const;
    ggml_tensor * build_input_tail_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    void          set_input_tail_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void          set_input_tail_graph_mask(ggml_tensor * incl, ggml_tensor * sidx, const llama_ubatch * ubatch) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;

    // fork (layer-major prompt): n_kv and n_kv_rows of each applied ubatch
    std::vector<std::pair<int32_t, uint32_t>> replay_n;

    // fork (round M, LLAMA_DECODE_KV_GRID): the applied ubatch's grid step bound and its lengths before the grid
    uint32_t grid_g         = 0;
    uint32_t grid_n_kv      = 0;
    uint32_t grid_n_kv_rows = 0;
};
