#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          host_ok = false;   // the hosted MoE may compute the misses: plain SwiGLU, no bias before down, no amax rescaling
    ggml_tensor * cur     = nullptr; // [n_embd, n_tokens] the expert input, for the hosted MoE
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
    ggml_tensor * pub     = nullptr; // hosted MoE: the publish of the layer (ggml_moe_host_publish), its misses computed by the host thread
    bool          stream  = false;   // prefill streaming: slots are the selected experts, the matmuls read the ring (get_stream_weight); in place, their slots in the whole banks
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    // profile: fill the cache before the first token with the experts a profile file uses most (llama-moe-profile.h: a ranking
    //          in Basalt's v1 or Strata's STRP format, or learned frequencies written by profile_save), nullptr or empty for none
    // profile_save: at exit, write the frequencies learned in this session, merged with those of the loaded profile
    // host_op: graphs of up to llama_moe_host::max_tokens tokens compute the misses on a host thread with Basalt's CPU
    //          expert pool while the device computes the hits, in one split (llama-moe-host.h); the experts missed by a
    //          graph are admitted to the cache before the next one
    // stream: prefill streaming; for the ubatches of Basalt's stream-all size or more (2,048 tokens), each group lends
    //         two layers' worth of its slots as a ring, a second stream copies each layer's experts there ahead of its
    //         matmuls (the cached ones from their slots, the others from the host experts), and the slots come back at
    //         the next smaller ubatch (Basalt's prefill streaming)
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            const char * profile = nullptr, const char * profile_save = nullptr, bool host_op = false, bool stream = false,
            size_t elastic_front = 0, int32_t lm_group = 0);
    // lm_group: the context's layer-major decision (layers a group, 0: off); the ring the streamer is made for holds
    // 2 lm_group layers, a layer-major batch lends them all, every other batch the default two
    ~llama_moe_cache();

    // before a graph is computed: with hosted layers, admit the experts missed by the last hosted graph, upload the
    // residency and start serving the layers of gf; nothing for a graph without hosted layers
    void hosted_begin(ggml_cgraph * gf);

    // before hosted_begin: its graph is the one the context started last time, reused unchanged (it is not scanned
    // again for its hosted layers)
    void hosted_reuse();

    // the context waits on the device: after a hosted graph, once its layers are served, the adaptive tier ranks its
    // next round while the device finishes the graph (Basalt's rank_ahead)
    void hosted_wait();

    // after a graph that hosted_begin started failed to compute: the hosted MoE stops serving it and resets
    void hosted_cancel();

    // before a graph is computed, ahead of hosted_begin: with streamed layers, lend the rings and queue the copies of
    // their experts; without, give the lent slots back
    void stream_begin(ggml_cgraph * gf);

    // stops the hosted MoE (its server thread and mailbox) and the prefill streaming; the context calls it before it
    // frees its backends
    void hosted_end();

    // the adaptive tier's routing counts (Basalt's drive usage), saved before internal warm-up prompts and restored after
    // them, so their routing does not seed the first request's adaptation (Basalt port prefill row 5)
    void usage_save();
    void usage_restore();

    // layer-major prompt order (Basalt port prefill row 4b, LLAMA_PROMPT_LAYER_MAJOR): the ubatch size from which the
    // prefill streams (0: no prefill streaming)
    int64_t lm_stream_min() const;

    // before the first graph of a layer-major batch: lends the boundary (F32 [width, rows, n_pieces]) from the streamed
    // group's slots below its ring, with the ring; nullptr if the cache has no room for it (the batch runs piece by
    // piece). Until lm_end, every ubatch streams its layers (also below the stream-all size)
    ggml_tensor * lm_begin(int64_t width, int64_t rows, int64_t n_pieces);

    // before each graph of a layer-major batch: its group of layers and piece. The groups take the two halves of the
    // ring in turn; the pieces after the first of a group read the ring entries the first one filled (no copies)
    void lm_piece(int32_t group, uint32_t piece);

    // after the batch: back to the piece by piece order (the slots come back at the next graph without streamed layers)
    // and to the default ring of two
    void lm_end();

    // round L piece 3 (LLAMA_PROMPT_LEND, Basalt's prompt loan): the device buffer type of the group that lends a prompt
    // batch its buffers (nullptr without prefill streaming); the bytes it can lend now; a loan of `bytes` below the ring,
    // with it (nullptr if the cache cannot lend them and keep a layer's experts; a larger request in the same batch
    // lends more); a batch's end with more of the prompt to come (pp_pause: the slots back empty, the refill waits);
    // the prompt's end (pp_end: the slots back, refilled in Basalt's batches of a loan's return)
    ggml_backend_buffer_type_t pp_buft() const;
    size_t pp_lendable() const;
    void * pp_lend(size_t bytes);
    void   pp_pause();
    void   pp_end();
    // the loan's counters: lends, lends grown within a batch, batches, slots refilled
    void   pp_stats(size_t & lends, size_t & grown, size_t & batches, size_t & refilled) const;

    // prefill streaming's running totals (false without streaming): the expert bytes uploaded from the host, the bytes
    // copied from cached slots, and the streamed graphs. The context prints them with its host timing after each prompt,
    // so a server that is killed still shows what crossed the link per prompt
    bool stream_totals(uint64_t & bytes_up, uint64_t & bytes_moved, uint64_t & n_graphs) const;

    // prefill streaming: the ring view that the matmul of w reads, for the layer being built, nullptr if not streamed
    ggml_tensor * get_stream_weight(const ggml_tensor * w) const;

    // prefill streaming: the weight or input scales of the ring view of w on the cache device, in expert order (or the
    // device copy of a per-tensor scale), nullptr if w is not streamed or has no such scale
    ggml_tensor * get_stream_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at src_offset of the host experts w to dst_offset of the copy dst
    // of w with direct I/O (the offsets differ when the experts of w are strided)
    // returns false if direct I/O is not enabled
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t src_offset, size_t dst_offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // round B of the Basalt port (llama-elastic.h): the expert cache that gives way to the elastic KV. With
    // elastic_front > 0 at construction, the banks of the one cached group on a device with elastic buffers are address
    // ranges reserved for every slot and backed by segments (Basalt's segmented arena, mirrored: granule-sized segments
    // over the first elastic_front bytes, about 1 GiB after); at load only the last segment and the cache's floor are
    // backed, until elastic_settle. The cache gives up its FIRST slots (its last ones hold the prefill ring and the zero
    // rows). Off (false) otherwise. The calls below are Basalt's ExpertCache's, in bytes of the cache's mapped tail.
    bool    elastic() const;
    // the slots backed now (Basalt's slots()), all of them (full_slots()), and the least the cache keeps (Basalt's
    // cache_floor_slots: the prefill ring and a layer's experts, then 128 more)
    int64_t elastic_live() const;
    int64_t elastic_slots() const;
    int64_t elastic_floor() const;
    // the VRAM the banks' segments hold now (mapped_bytes) and when all are mapped (full_bytes)
    size_t  elastic_mapped() const;
    size_t  elastic_full() const;
    int64_t elastic_slots_after_shrink(int64_t keep_bytes) const;
    int64_t elastic_seg_start_below(int64_t pos) const;
    // keeps the segments whose bytes after them are below keep_bytes: the slots of the others leave the cache (their
    // experts are served from host memory), after the cache's own work in flight on them lands; the caller drained the
    // context first. False with err when the driver refused
    bool    elastic_shrink(int64_t keep_bytes, std::string & err);
    // round M (the card read inside a graph): elastic_shrink between two nodes of a running graph, cut only below the
    // slots nothing still to come in the graph reads (`safe_slots` of the first slots; 0: not known, nothing given);
    // `gave`: the bytes given back. False with err when the driver refused
    bool    elastic_shrink_in_graph(int64_t keep_bytes, int64_t & gave, int64_t & safe_slots, std::string & err);
    // maps segments back while the mapped bytes stay at most want_bytes, and refills the slots it gets back with the
    // experts they held, or the layer's most used ones not cached (Basalt's cache_regrow); a driver refusal only stops
    // the growth
    bool    elastic_grow(size_t want_bytes, std::string & err);
    // at load, after the compute buffers: grows to want_bytes, then the link probe and the warm start that elastic mode
    // held back until the cache had its memory
    bool    elastic_settle(size_t want_bytes, std::string & err);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
