#include "llama-kv-cache.h"

#include "gguf.h"
#include "llama-elastic.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-decode-step.h"

#include <algorithm>
#include <functional>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>

static bool llama_kv_type_is_turbo(ggml_type type) {
    return type == GGML_TYPE_TURBO2_0 || type == GGML_TYPE_TURBO3_0 || type == GGML_TYPE_TURBO4_0;
}

static bool llama_kv_tail_row_exact(const llama_kv_cells & cells, const std::vector<uint8_t> & cell_head, uint32_t c,
        llama_pos p_q, uint32_t n_tail);

// The tensor type as a saved state names it. turbo4's codebook was replaced by the Lloyd-Max levels of N(0, 1/128);
// a state written with the earlier table holds the same type id and row size but decodes at the wrong scale with
// this one. turbo4 states written from here on carry a codebook-revision bit, so an earlier turbo4 state fails the
// type check on load (the caller then recomputes the prompt) instead of being read wrongly. Other types: unchanged.
static const int32_t LLAMA_KV_STATE_TURBO4_CODEBOOK_REV1 = 1 << 16;

// Set in the v_trans word of a stream's state when an exact-tail section follows its V data. A tail is only written
// with flash attention (v_trans == 0), so a reader without this flag rejects such a state as an incompatible V layout
// instead of misreading the extra section.
static const uint32_t LLAMA_KV_STATE_HAS_TAIL = 1u << 8;

static int32_t llama_kv_state_type_id(ggml_type type) {
    return (int32_t) type | (type == GGML_TYPE_TURBO4_0 ? LLAMA_KV_STATE_TURBO4_CODEBOOK_REV1 : 0);
}

static void llama_kv_state_type_hint(int32_t type_i, int32_t type_i_ref) {
    if (type_i_ref == (int32_t) GGML_TYPE_TURBO4_0 && type_i == llama_kv_state_type_id(GGML_TYPE_TURBO4_0)) {
        LLAMA_LOG_ERROR("%s: the state was saved with the earlier turbo4 codebook and cannot be read; discard it\n", __func__);
    }
}

#ifndef INNERQ_MAX_CHANNELS
#define INNERQ_MAX_CHANNELS 128
#endif

#ifdef GGML_USE_CUDA
#if defined(_WIN32) && !defined(__MINGW32__)
#define TURBO_IQ_IMPORT __declspec(dllimport)
#else
#define TURBO_IQ_IMPORT
#endif
extern TURBO_IQ_IMPORT float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS];
TURBO_IQ_IMPORT bool turbo_innerq_needs_tensor_update(void);
TURBO_IQ_IMPORT void turbo_innerq_mark_tensor_updated(void);
#else
static float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS] = {};
static bool turbo_innerq_needs_tensor_update(void) { return false; }
static void turbo_innerq_mark_tensor_updated(void) {}
#endif

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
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
               const char * name_tag,
                     bool   is_indexer) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl), tail_bufs(no_alloc) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                // Three additional tensors hold the TurboQuant rotation metadata
                // and the live InnerQ scale vector.
                /*.mem_size   =*/ size_t((2u*(1 + n_stream)*n_layer + 3)*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    int turbo_layer_adaptive = 0;
    if (const char * env = getenv("TURBO_LAYER_ADAPTIVE")) {
        turbo_layer_adaptive = atoi(env);
    } else if (type_v == GGML_TYPE_TURBO2_0 && n_layer >= 8) {
        turbo_layer_adaptive = 7;
    }
    if (turbo_layer_adaptive > 0) {
        LLAMA_LOG_INFO("%s: TurboQuant layer-adaptive mode %d enabled\n", __func__, turbo_layer_adaptive);
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_type layer_type_k = type_k;
        ggml_type layer_type_v = type_v;
        const bool k_cfg_turbo = llama_kv_type_is_turbo(type_k);
        const bool v_cfg_turbo = llama_kv_type_is_turbo(type_v);

        if (turbo_layer_adaptive == 1 && k_cfg_turbo && n_layer >= 8 && (il < 4 || il >= n_layer - 4)) {
            layer_type_k = GGML_TYPE_Q8_0;
            layer_type_v = GGML_TYPE_Q8_0;
        } else if (turbo_layer_adaptive == 2 && k_cfg_turbo && n_layer >= 8 && il >= n_layer - 8) {
            layer_type_k = GGML_TYPE_Q8_0;
            layer_type_v = GGML_TYPE_Q8_0;
        } else if (turbo_layer_adaptive == 5 && v_cfg_turbo && n_layer >= 8) {
            layer_type_v = (il < 2 || il >= n_layer - 2) ? GGML_TYPE_TURBO4_0 : GGML_TYPE_TURBO2_0;
        } else if (turbo_layer_adaptive == 6 && v_cfg_turbo && n_layer >= 8) {
            layer_type_v = il >= n_layer - 8 ? GGML_TYPE_TURBO4_0 : GGML_TYPE_TURBO2_0;
        } else if (turbo_layer_adaptive == 7 && v_cfg_turbo && n_layer >= 8) {
            layer_type_v = (il < 2 || il >= n_layer - 2) ? GGML_TYPE_Q8_0 : GGML_TYPE_TURBO2_0;
        }

        const uint32_t head_k = hparams.n_embd_head_k(il);
        const uint32_t head_v = hparams.n_embd_head_v(il);
        uint32_t n_embd_k_gqa_eff = n_embd_k_gqa;
        uint32_t n_embd_v_gqa_eff = n_embd_v_gqa;

        if (llama_kv_type_is_turbo(layer_type_k) && head_k % 128 != 0) {
            const uint32_t head_k_eff = GGML_PAD(head_k, 128);
            n_embd_k_gqa_eff = n_embd_k_gqa / head_k * head_k_eff;
            if (il == 0) {
                LLAMA_LOG_INFO("%s: TurboQuant K head padding %u -> %u\n", __func__, head_k, head_k_eff);
            }
        }
        if (has_v && llama_kv_type_is_turbo(layer_type_v) && head_v % 128 != 0) {
            const uint32_t head_v_eff = GGML_PAD(head_v, 128);
            n_embd_v_gqa_eff = n_embd_v_gqa / head_v * head_v_eff;
            if (il == 0) {
                LLAMA_LOG_INFO("%s: TurboQuant V head padding %u -> %u\n", __func__, head_v, head_v_eff);
            }
        }

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, layer_type_k, n_embd_k_gqa_eff, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, layer_type_v, n_embd_v_gqa_eff, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa_eff, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa_eff, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, });

        if (turbo_rotation == nullptr && k_cfg_turbo) {
            turbo_rotation = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 128);
            ggml_set_name(turbo_rotation, "turbo_rotation");
            turbo_rotation_inv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 128);
            ggml_set_name(turbo_rotation_inv, "turbo_rotation_inv");
            turbo_innerq_scale_inv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, INNERQ_MAX_CHANNELS);
            ggml_set_name(turbo_innerq_scale_inv, "turbo_innerq_scale_inv");
        }
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // round B of the Basalt port (llama-elastic.h): when llama_context asked for an elastic KV, the tensors go to elastic
    // buffers, each reserved for the whole context, with the floor's cells backed
    if (llama_elastic_request * ereq = no_alloc ? nullptr : llama_elastic_request::current()) {
        size_t gran = 0;
        const llama_elastic_api * api = nullptr;
        const char * why = nullptr;
        if (other) {
            why = "it shares the cells of another cache";
        } else if (n_stream != 1) {
            why = "it keeps a stream per sequence (the KV is not unified)";
        } else if (v_trans) {
            why = "its V is transposed (flash attention is off)";
        } else if (n_swa > 0 || swa_type != LLAMA_SWA_TYPE_NONE) {
            why = "it has a sliding window";
        } else if (turbo_rotation != nullptr || llama_kv_type_is_turbo(type_k) || llama_kv_type_is_turbo(type_v)) {
            why = "it holds TurboQuant types";
        } else if (layers.empty() || ctx_map.size() != 1) {
            why = "its layers are not all on one device";
        } else if ((api = llama_elastic_api::get(ctx_map.begin()->first, &gran)) == nullptr) {
            why = "its device has no elastic buffers";
        }
        if (why != nullptr) {
            ereq->refused.push_back(std::string("the KV cache ") + name_tag + (*name_tag ? " " : "") + "stays whole: " + why);
        } else {
            elastic_init(ctx_map.begin()->first, std::move(ctx_map.begin()->second), api, gran, kv_size, ereq->floor);
            ctx_map.clear();
            ereq->caches.push_back(this);
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    // ggml_backend_alloc_ctx_tensors_from_buft() may return an aggregate buffer while
    // individual tensors point at child buffers, so comparing tensor->buffer with the
    // returned handle can skip initialization. Initialize after every context has been
    // allocated and address each tensor through its own backend buffer.
    if (turbo_rotation != nullptr && !ctxs_bufs.no_alloc) {
#include "turbo-rotation-data.h"
        GGML_ASSERT(turbo_rotation->buffer != nullptr);
        GGML_ASSERT(turbo_rotation_inv->buffer != nullptr);
        GGML_ASSERT(turbo_innerq_scale_inv->buffer != nullptr);

        ggml_backend_tensor_set(turbo_rotation,     TURBO_ROTATION_R,  0, sizeof(TURBO_ROTATION_R));
        ggml_backend_tensor_set(turbo_rotation_inv, TURBO_ROTATION_RT, 0, sizeof(TURBO_ROTATION_RT));

        float ones[INNERQ_MAX_CHANNELS];
        std::fill(std::begin(ones), std::end(ones), 1.0f);
        ggml_backend_tensor_set(turbo_innerq_scale_inv, ones, 0, sizeof(ones));
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            !llama_kv_type_is_turbo(type_k) &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            !llama_kv_type_is_turbo(type_v) &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

llama_kv_cache::~llama_kv_cache() = default;

// round B of the Basalt port (llama-elastic.h): Basalt's KvArena over the cache's tensors, one elastic buffer each
void llama_kv_cache::elastic_init(ggml_backend_buffer_type_t buft, ggml_context_ptr ctx, const llama_elastic_api * api,
        size_t gran, uint32_t kv_size, int64_t floor) {
    auto ar = std::make_unique<llama_kv_arena>();
    ar->api  = api;
    ar->gran = gran;
    ar->pages = ((int64_t) kv_size + ar->page_cells - 1)/ar->page_cells;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->view_src != nullptr) {
            continue;
        }
        GGML_ASSERT(ggml_is_contiguous(t) && t->ne[2] == 1); // a prefix of cells is a prefix of bytes
        llama_kv_arena::array a;
        a.page_bytes = (size_t) ar->page_cells*t->nb[1];
        const size_t size = std::max(ggml_backend_buft_get_alloc_size(buft, t), (size_t) ar->pages*a.page_bytes);
        ggml_backend_buffer_t buf = api->alloc(buft, size);
        if (buf == nullptr) {
            throw std::runtime_error("failed to reserve the address range of an elastic KV tensor");
        }
        a.buf.reset(buf);
        a.reserved = ggml_backend_buffer_get_size(buf);
        // the device's buffer initializes a quantized tensor's padding past its rows unless it holds compute data:
        // none of it is backed yet
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        if (ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to place an elastic KV tensor");
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_ANY);
        ar->arrays.push_back(std::move(a));
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->view_src != nullptr && t->buffer == nullptr) {
            GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
        }
    }
    std::string err;
    if (!ar->map(std::min<int64_t>(floor, ar->max_cells()), err)) {
        throw std::runtime_error("elastic KV: " + err);
    }
    LLAMA_LOG_INFO("%s: %10s elastic KV: %.2f MiB reserved for %u cells, %lld cells backed (%.2f MiB), granule %zu KiB\n",
        __func__, ggml_backend_buft_name(buft), ar->reserved_bytes()/1048576.0, kv_size, (long long) ar->cells(),
        ar->mapped_bytes()/1048576.0, gran >> 10);
    elastic     = std::move(ar);
    elastic_ctx = std::move(ctx);
}

uint32_t llama_kv_cache::elastic_cap(uint32_t n) const {
    if (other) {
        return other->elastic_cap(n);
    }
    return elastic ? (uint32_t) std::min<int64_t>(n, elastic->cells()) : n;
}

uint32_t llama_kv_cache::elastic_used() const {
    uint32_t n = 0;
    for (const auto & cells : v_cells) {
        n = std::max(n, cells.used_max_p1());
    }
    return n;
}

llama_elastic_kv * llama_kv_cache::elastic_manager() const {
    return other ? other->elastic_manager() : elastic_mgr;
}

void llama_kv_cache::elastic_need(int64_t need) const {
    llama_elastic_kv * mgr = elastic_manager();
    if (mgr == nullptr) {
        return;
    }
    std::string err;
    if (!mgr->adjust(need, err)) {
        LLAMA_LOG_WARN("%s: %s\n", __func__, err.c_str());
    }
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            const auto buft = ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;

        if (has_tail()) {
            tail_reset(s);
        }
    }
    tail_may_miss.reset();

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
        if (elastic) {
            for (auto & a : elastic->arrays) {
                ggml_backend_buffer_clear(a.buf.get(), 0); // the backed bytes
            }
        }
        for (auto & [_, buf] : tail_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // a rollback deeper than the reserve leaves window rows of the sequence's next queries without their copies
    if (has_tail()) {
        tail_mark_may_miss(seq_id);
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = cells.used_min(), i_end = cells.used_max_p1(); i < i_end; ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    // the destination's windows can reach rows whose copies the source's windows released (a copy across streams
    // replaces the whole destination stream)
    if (has_tail()) {
        if (s0 == s1) {
            tail_mark_may_miss(seq_id_dst);
        } else {
            tail_mark_may_miss_stream(s1);
        }
    }

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    // the destination stream gets the same cells, so the same slots; update() copies the tail data with the stream
    if (has_tail()) {
        tail_streams[s1] = tail_streams[s0];
    }

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    // shifted positions can bring rows whose copies were released back into a window; a cell shared by several
    // sequences has one position, so every sequence of the stream may be affected
    if (has_tail()) {
        tail_mark_may_miss_stream(seq_to_stream[seq_id]);
    }

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    // shifted positions can bring rows whose copies were released back into a window; a cell shared by several
    // sequences has one position, so every sequence of the stream may be affected
    if (has_tail()) {
        tail_mark_may_miss_stream(seq_to_stream[seq_id]);
    }

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    if (elastic && !elastic->arrays.empty()) {
        ret[ggml_backend_buffer_get_type(elastic->arrays[0].buf.get())] += elastic->mapped_bytes();
    }

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    for (const auto & [buft, size] : tail_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    // round B of the Basalt port (llama-elastic.h): the cells the ubatches can take are backed first (the KV grows by
    // steps, taking the expert cache's first slots); giving cells back is llama_elastic_trim's, at Basalt's trim points
    if (elastic_manager() != nullptr && n_stream == 1) {
        int64_t need = v_cells[0].used_max_p1();
        for (const auto & ubatch : ubatches) {
            need += ubatch.n_tokens;
        }
        elastic_need(need);
    }

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }

                if (has_tail()) {
                    ggml_backend_tensor_copy(tail_k_stream[il][ssrc], tail_k_stream[il][sdst]);
                    ggml_backend_tensor_copy(tail_v_stream[il][ssrc], tail_v_stream[il][sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::mtp_slot_info(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t st    = seq_to_stream[seq_id];
    const auto &   cells = v_cells[st];

    const llama_pos pmax = cells.seq_pos_max(seq_id);

    uint32_t idx = 0;

    if (pmax >= 0) {
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.seq_has(i, seq_id) && cells.pos_get(i) == pmax) {
                idx = i;
                break;
            }
        }
    }

    slot_info res = {
        /*.s0   =*/ 0,
        /*.s1   =*/ 0,
        /*.strm =*/ { (llama_seq_id) st },
        /*.idxs =*/ { { idx } },
    };

    return res;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // round B (llama-elastic.h): an elastic KV places tokens only in the cells memory backs
        const uint32_t n_cap = elastic_cap(cells.size());
        if (head_cur >= n_cap) {
            head_cur = 0;
        }

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > n_cap) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, n_cap);
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > n_cap) {
                n_tested += n_cap - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= n_cap) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    // TurboQuant K cells are transformed and quantized. The generic K-shift
    // graph cannot reapply RoPE in that representation, so shifting them in
    // place would silently corrupt attention. The server can reprefill the
    // retained text window instead.
    for (const auto & layer : layers) {
        if (layer.k && llama_kv_type_is_turbo(layer.k->type)) {
            return false;
        }
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::n_kv_bound(uint32_t n_tokens) const {
    // get_n_kv's padding: a slot is found below the cells in use plus the tokens placed, so no graph of the next
    // n_tokens spans more
    const uint32_t n_pad = 256;

    uint32_t result = 0;
    for (uint32_t s = 0; s < (uint32_t) v_cells.size(); ++s) {
        const auto & cells = v_cells[s];
        const uint64_t want = (uint64_t) cells.used_max_p1() + n_tokens;
        const uint32_t padded = (uint32_t) std::min<uint64_t>(cells.size(), std::max<uint64_t>(n_pad, GGML_PAD(want, n_pad)));
        result = std::max(result, padded);
    }

    return result;
}

uint32_t llama_kv_cache::get_reserve_cells() const {
    const uint32_t size = get_size();

    return n_reserve_cells > 0 ? std::min(n_reserve_cells, size) : size;
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_n_kv_prefix(const slot_info & sinfo, uint32_t n_rows) const {
    GGML_ASSERT(sinfo.n_stream() == 1);

    const auto & cells = v_cells[sinfo.strm[0]];
    const auto & idxs  = sinfo.idxs[0];

    // highest used cell, not counting the cells of rows >= n_rows (they were empty before this ubatch)
    uint32_t p1 = cells.used_max_p1();
    while (p1 > 0) {
        const uint32_t c = p1 - 1;
        bool later = false;
        for (size_t k = n_rows; k < idxs.size() && !later; ++k) {
            later = idxs[k] == c;
        }
        if (!later && !cells.is_empty(c)) {
            break;
        }
        --p1;
    }

    // same padding as get_n_kv
    const uint32_t n_pad_cur = 256;

    return std::min(cells.size(), std::max(n_pad_cur, GGML_PAD(p1, n_pad_cur)));
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    const bool is_turbo = llama_kv_type_is_turbo(k->type);
    if (is_turbo) {
        assert(n_embd_k_gqa >= hparams.n_embd_k_gqa(il));
    } else {
        assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));
    }

    const uint32_t head_k = hparams.n_embd_head_k(il);
    const uint32_t head_k_eff = is_turbo ? GGML_PAD(head_k, 128) : head_k;

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            head_k_eff, hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, head_k_eff),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t head_v = hparams.n_embd_head_v(il);
    const uint32_t head_v_eff = llama_kv_type_is_turbo(v->type) ? GGML_PAD(head_v, 128) : head_v;

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                head_v_eff, hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, head_v_eff),                         // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), head_v_eff, ns,
            ggml_row_size(v->type, kv_size*head_v_eff),                 // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    // optional per-(head,channel) mean-centering: subtract a fixed bias from the K vector
    // before it is written into the cache. this is exactly softmax-invariant (the same
    // constant is added to every logit of a query's row, which softmax does not see), so
    // nothing else in attention needs to change. see load_kv_mean_center().
    if (!k_bar.empty() && k_bar[ikv] != nullptr) {
        ggml_tensor * bias = k_bar[ikv];
        if (bias->type != k_cur->type) {
            bias = ggml_cast(ctx, bias, k_cur->type);
        }
        k_cur = ggml_sub(ctx, k_cur, bias);
    }

    int64_t n_embd_head       = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const bool is_turbo = llama_kv_type_is_turbo(k->type);
    if (is_turbo && n_embd_head % 128 != 0) {
        k_cur = ggml_pad(ctx, k_cur, GGML_PAD(n_embd_head, 128) - n_embd_head, 0, 0, 0);
        n_embd_head = k_cur->ne[0];
    }

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    ggml_tensor * result = ggml_set_rows(ctx, k, k_cur, k_idxs);
    if (is_turbo) {
        const int32_t group_size = 128;
        memcpy(result->op_params, &group_size, sizeof(group_size));
    }
    return result;
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    int64_t n_embd_head       = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const bool is_turbo = llama_kv_type_is_turbo(v->type);
    if (is_turbo && n_embd_head % 128 != 0) {
        v_cur = ggml_pad(ctx, v_cur, GGML_PAD(n_embd_head, 128) - n_embd_head, 0, 0, 0);
        n_embd_head = v_cur->ne[0];
    }

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        ggml_tensor * result = ggml_set_rows(ctx, v, v_cur, v_idxs);
        if (is_turbo) {
            const int32_t group_size = 128;
            memcpy(result->op_params, &group_size, sizeof(group_size));
        }
        return result;
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

bool llama_kv_cache::load_kv_mean_center(const char * path, bool require_q4_0) {
    GGML_ASSERT(path != nullptr);
    GGML_ASSERT(k_bar.empty() && "K-cache mean-centering already loaded");

    ggml_context * ctx_data = nullptr;

    struct gguf_init_params gguf_params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx_data,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(path, gguf_params);
    if (!ctx_gguf) {
        LLAMA_LOG_ERROR("%s: failed to load K-cache mean-centering bias file from %s\n", __func__, path);
        return false;
    }

    // validate the cache type first, so an unsupported cache type gets its actionable error
    // even when the bias file's basis would also mismatch
    if (require_q4_0) {
        for (const auto & layer : layers) {
            if (layer.k->type != GGML_TYPE_Q4_0) {
                LLAMA_LOG_ERROR("%s: K-cache mean-centering requires K cache type %s, but layer %d has type %s\n",
                        __func__, ggml_type_name(GGML_TYPE_Q4_0), layer.il, ggml_type_name(layer.k->type));
                gguf_free(ctx_gguf);
                ggml_free(ctx_data);
                return false;
            }
        }
    }

    // the bias is only valid in the basis it was measured in: a bias calibrated with the
    // Hadamard K-cache rotation active must be applied with the rotation active, and vice
    // versa. a mismatched basis measurably degrades quantization quality instead of
    // improving it (see tools/kv-mean-center/README.md), so refuse it outright.
    {
        const int64_t idx_k_rot = gguf_find_key(ctx_gguf, "kv_mean_center.k_rot");
        if (idx_k_rot >= 0) {
            if (gguf_get_kv_type(ctx_gguf, idx_k_rot) != GGUF_TYPE_BOOL) {
                LLAMA_LOG_ERROR("%s: bias file %s has a non-boolean kv_mean_center.k_rot key - malformed file\n",
                        __func__, path);
                gguf_free(ctx_gguf);
                ggml_free(ctx_data);
                return false;
            }
            const bool bias_k_rot = gguf_get_val_bool(ctx_gguf, idx_k_rot);
            if (bias_k_rot != (n_rot_k > 0)) {
                LLAMA_LOG_ERROR("%s: bias file %s was calibrated with the K-cache rotation %s, but it is %s "
                        "for this context - recalibrate with matching cache settings "
                        "(or set LLAMA_ATTN_ROT_DISABLE=1 consistently in both)\n",
                        __func__, path,
                        bias_k_rot  ? "active" : "inactive",
                        n_rot_k > 0 ? "active" : "inactive");
                gguf_free(ctx_gguf);
                ggml_free(ctx_data);
                return false;
            }
        } else {
            LLAMA_LOG_WARN("%s: bias file %s does not record its calibration basis (kv_mean_center.k_rot); "
                    "K-cache rotation is %s for this context - a basis mismatch degrades quality\n",
                    __func__, path, n_rot_k > 0 ? "active" : "inactive");
        }
    }

    k_bar.resize(layers.size(), nullptr);

    // one ggml context (+ backend buffer) per unique buffer type, so each bias tensor ends up
    // on the same device as the K cache tensor it is subtracted against (see cpy_k())
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }

        ggml_init_params params = {
            /*.mem_size   =*/ layers.size()*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };

        ggml_context * res = ggml_init(params);
        if (res) {
            ctx_map.emplace(buft, res);
            k_bar_ctxs.emplace_back(res);
        }

        return res;
    };

    bool ok = true;
    size_t n_centered = 0;

    for (size_t ikv = 0; ikv < layers.size() && ok; ++ikv) {
        const int32_t il = layers[ikv].il;

        const std::string name = "kv_bar.blk." + std::to_string(il) + ".k";

        ggml_tensor * src = ggml_get_tensor(ctx_data, name.c_str());
        if (!src) {
            // no bias provided for this layer - leave it uncentered
            continue;
        }

        if (src->type != GGML_TYPE_F32) {
            LLAMA_LOG_ERROR("%s: bias tensor %s must be F32 (got %s)\n",
                    __func__, name.c_str(), ggml_type_name(src->type));
            ok = false;
            break;
        }

        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        const int64_t n_head_kv   = hparams.n_head_kv(il);

        if (ggml_nelements(src) != n_embd_head*n_head_kv) {
            LLAMA_LOG_ERROR("%s: bias tensor %s has %" PRId64 " elements, expected %" PRId64 " (n_embd_head_k * n_head_kv)\n",
                    __func__, name.c_str(), ggml_nelements(src), n_embd_head*n_head_kv);
            ok = false;
            break;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(model.dev_layer(il));

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for K-cache mean-centering bias (layer %d)\n", __func__, il);
            ok = false;
            break;
        }

        ggml_tensor * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_head, n_head_kv);
        ggml_format_name(bias, "kv_bar_l%d", il);

        k_bar[ikv] = bias;
        n_centered++;
    }

    if (ok) {
        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                LLAMA_LOG_ERROR("%s: failed to allocate buffer for K-cache mean-centering bias\n", __func__);
                ok = false;
                break;
            }
            k_bar_bufs.emplace_back(buf);
        }
    }

    if (ok) {
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (!k_bar[ikv]) {
                continue;
            }

            const int32_t il = layers[ikv].il;
            const std::string name = "kv_bar.blk." + std::to_string(il) + ".k";

            ggml_tensor * src = ggml_get_tensor(ctx_data, name.c_str());
            ggml_backend_tensor_set(k_bar[ikv], src->data, 0, ggml_nbytes(k_bar[ikv]));
        }
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx_data);

    if (!ok) {
        // roll back so cpy_k() never observes a half-initialized k_bar
        k_bar.clear();
        k_bar_bufs.clear();
        k_bar_ctxs.clear();

        return false;
    }

    LLAMA_LOG_INFO("%s: loaded K-cache mean-centering bias for %zu / %zu layer(s) from %s\n",
            __func__, n_centered, layers.size(), path);

    return true;
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    // the shift input covers the cells the graph shifts (an elastic KV's backed ones, round B)
    const uint32_t n = (uint32_t) (dst->ne[0]/n_stream);

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < n; ++i) {
            data[s*n + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // elements per mask row: n_kv, or n_kv + S with an exact tail (the slot columns are filled afterwards)
    int64_t stride;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = args.stride*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = args.stride*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        // with an exact tail the mask has S more columns, one per slot, after the n_kv cell columns
        const int64_t n_tail_cols = has_tail() ? tail_size : 0;
        const int64_t n_kv        = dst->ne[0] - n_tail_cols;
        const int64_t n_stream    = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(n_kv > 0);
        GGML_ASSERT(n_tail_cols == 0 || !rows);

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.stride           =*/ dst->ne[0],
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        // exact tail: a visible cell whose row is read exact by the query moves from its cell column to its slot
        // column, keeping its value (0 or the ALiBi bias); every other slot column is -inf. So each key is visible
        // at most once per query, from the quantized cache or from its exact copy.
        if (n_tail_cols > 0) {
            GGML_ASSERT(dst->type == GGML_TYPE_F16);

            ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
            const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);

            // every token of a sequence reuses the mask row of the first one with block_uniform (see above)
            uint32_t seq_first[LLAMA_MAX_SEQ];
            std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, n_tokens);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                seq_first[ubatch->seq_id[i][0]] = std::min(seq_first[ubatch->seq_id[i][0]], i);
            }

            for (uint32_t i = 0; i < n_tokens; ++i) {
                const llama_seq_id seq_id = ubatch->seq_id[i][0];
                const uint32_t     strm   = seq_to_stream[seq_id];
                const auto & cells = v_cells[strm];
                const auto & ts    = tail_streams[strm];

                const uint32_t  iq  = attn_mask.block_uniform ? seq_first[seq_id] : i;
                const llama_pos p_q = ubatch->pos[iq];

                ggml_fp16_t * row = data + (size_t) dst->ne[0]*i;

                for (uint32_t t = 0; t < tail_size; ++t) {
                    ggml_fp16_t & col_slot = row[n_kv + t];
                    col_slot = drop;

                    const int32_t c = ts.slot_cell[t];
                    if (c < 0 || c >= n_kv || ts.cell_slot[c] != (int32_t) t || cells.is_empty(c)) {
                        continue;
                    }

                    ggml_fp16_t & col_cell = row[c];
                    if (col_cell == drop) {
                        continue; // not visible to this query
                    }

                    if (llama_kv_tail_row_exact(cells, ts.cell_head, c, p_q, tail_n)) {
                        col_slot = col_cell;
                        col_cell = drop;
                    }
                }
            }
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

//
// exact tail (docs/development/kv-exact-tail.md)
//

static bool llama_kv_tail_type_is_exact(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F32;
}

bool llama_kv_cache::tail_enable(uint32_t n_tail, uint32_t n_head, uint32_t n_reserve, uint32_t n_ubatch, std::string & err) {
    GGML_ASSERT(n_tail > 0);
    GGML_ASSERT(tail_n == 0 && "the exact tail is enabled once");

    if (other) {
        err = "the cache shares its cells with another cache";
        return false;
    }
    if (is_indexer) {
        err = "the cache is an indexer pool";
        return false;
    }
    if (swa_type != LLAMA_SWA_TYPE_NONE) {
        err = "sliding-window caches are not supported";
        return false;
    }
    if (v_trans) {
        err = "the exact tail needs flash attention";
        return false;
    }
    if (layers.empty()) {
        err = "the cache has no layers";
        return false;
    }

    bool any_quantized = false;
    for (const auto & layer : layers) {
        if (layer.v == nullptr) {
            err = "caches without a separate V (MLA) are not supported";
            return false;
        }
        const bool k_exact = llama_kv_tail_type_is_exact(layer.k->type);
        const bool v_exact = llama_kv_tail_type_is_exact(layer.v->type);
        // one side F16/BF16/F32, the other quantized: the tail would store a second copy of the side that is already
        // exact (and round BF16/F32 rows to F16)
        if (k_exact != v_exact) {
            err = format("the K cache (%s) and the V cache (%s) must both be quantized: the exact side would be stored "
                    "twice; quantize both (for example -ctk q8_0 -ctv q4_0) or use no --kv-tail",
                    ggml_type_name(layer.k->type), ggml_type_name(layer.v->type));
            return false;
        }
        any_quantized = any_quantized || !k_exact;
    }
    if (!any_quantized) {
        err = "neither the K nor the V cache is quantized, there is nothing to keep exact";
        return false;
    }

    const uint32_t kv_size      = get_size();
    const uint32_t n_seq_stream = n_stream == 1 ? n_seq_max : 1;

    // every sequence of a stream: M head rows and N + R window rows (R: the rollback reserve, rows kept exact past the
    // window so that a rollback of up to R positions finds the rows that re-enter the window still exact); plus the
    // rows of one ubatch, which need their slots before the rows they push out of the window are released. A cell
    // holds at most one slot, so more slots than cells are never needed.
    const uint64_t n_slots = (uint64_t) n_seq_stream*(n_head + n_tail + n_reserve) + n_ubatch;

    if (n_tail >= kv_size) {
        LLAMA_LOG_WARN("%s: --kv-tail %u covers the whole cache (%u cells per stream): every row is kept in F16 next to "
                "its quantized row, which takes more memory than an F16 cache (-ctk f16 -ctv f16) of the same context\n",
                __func__, n_tail, kv_size);
    }

    tail_n    = n_tail;
    tail_m    = n_head;
    tail_r    = n_reserve;
    tail_size = (uint32_t) std::min<uint64_t>(GGML_PAD(n_slots, 256), GGML_PAD(kv_size, 256));

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;

    tail_k.assign(layers.size(), nullptr);
    tail_v.assign(layers.size(), nullptr);
    tail_k_stream.assign(layers.size(), {});
    tail_v_stream.assign(layers.size(), {});

    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        const auto & layer = layers[ikv];

        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(layer.k->buffer);

        auto & ctx = ctx_map[buft];
        if (!ctx) {
            ggml_init_params params = { 2u*(1 + n_stream)*layers.size()*ggml_tensor_overhead(), nullptr, true };
            ctx.reset(ggml_init(params));
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for the kv tail");
            }
        }

        // the row sizes of the main cache, including the turbo head padding, so the views match get_k/get_v
        ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, layer.k->ne[0], tail_size, n_stream);
        ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, layer.v->ne[0], tail_size, n_stream);
        ggml_format_name(k, "cache_tail_k_l%d", layer.il);
        ggml_format_name(v, "cache_tail_v_l%d", layer.il);

        tail_k[ikv] = k;
        tail_v[ikv] = v;

        for (uint32_t s = 0; s < n_stream; ++s) {
            tail_k_stream[ikv].push_back(ggml_view_2d(ctx.get(), k, k->ne[0], tail_size, k->nb[1], s*k->nb[2]));
            tail_v_stream[ikv].push_back(ggml_view_2d(ctx.get(), v, v->ne[0], tail_size, v->nb[1], s*v->nb[2]));
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = tail_bufs.emplace(std::move(ctx), buft, "kv tail");
        LLAMA_LOG_INFO("%s: %10s KV tail buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf),
                ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    tail_streams.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        tail_reset(s);
    }

    LLAMA_LOG_INFO("%s: exact tail: newest %u and first %u positions of each sequence in F16, reserve %u, "
            "%u slots per stream, %.2f MiB\n", __func__, tail_n, tail_m, tail_r, tail_size,
            tail_size_bytes()/1024.0/1024.0);

    return true;
}

size_t llama_kv_cache::tail_size_bytes() const {
    size_t size = 0;
    for (size_t ikv = 0; ikv < tail_k.size(); ++ikv) {
        size += ggml_nbytes(tail_k[ikv]) + ggml_nbytes(tail_v[ikv]);
    }
    return size;
}

uint32_t llama_kv_cache::tail_used_slots(uint32_t strm) const {
    if (!has_tail()) {
        return 0;
    }
    // slots of removed rows are released lazily (tail_release), so count the ones whose cell still holds the row
    const auto & ts    = tail_streams.at(strm);
    const auto & cells = v_cells.at(strm);
    uint32_t n = 0;
    for (uint32_t t = 0; t < tail_size; ++t) {
        const int32_t c = ts.slot_cell[t];
        n += c >= 0 && ts.cell_slot[c] == (int32_t) t && !cells.is_empty(c) ? 1 : 0;
    }
    return n;
}

ggml_backend_buffer_t llama_kv_cache::layer_k_buffer(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return nullptr;
    }
    const ggml_tensor * k = layers[it->second].k;
    return k->view_src ? k->view_src->buffer : k->buffer;
}

void llama_kv_cache::tail_reset(uint32_t strm) {
    auto & ts = tail_streams[strm];
    const uint32_t kv_size = get_size();

    ts.cell_slot.assign(kv_size, -1);
    ts.cell_head.assign(kv_size, 0);
    ts.slot_cell.assign(tail_size, -1);
    ts.free_slots.resize(tail_size);
    // ascending order is a min-heap: slot 0 first, so a fresh sequence fills the slots in position order
    for (uint32_t i = 0; i < tail_size; ++i) {
        ts.free_slots[i] = (int32_t) i;
    }
}

void llama_kv_cache::tail_mark_may_miss(llama_seq_id seq_id) {
    // called before the callers' range asserts: an invalid id is left to them (bitset::set would throw)
    if (seq_id < 0) {
        tail_may_miss.set();
    } else if ((size_t) seq_id < tail_may_miss.size()) {
        tail_may_miss.set((size_t) seq_id);
    }
}

void llama_kv_cache::tail_mark_may_miss_stream(uint32_t strm) {
    for (uint32_t q = 0; q < n_seq_max; ++q) {
        if (seq_to_stream[q] == strm) {
            tail_may_miss.set(q);
        }
    }
}

void llama_kv_cache::tail_free_slot(kv_tail_stream & ts, int32_t slot) {
    const int32_t c = ts.slot_cell[slot];
    if (c >= 0 && ts.cell_slot[c] == slot) {
        ts.cell_slot[c] = -1;
        ts.cell_head[c] = 0;
    }
    ts.slot_cell[slot] = -1;
    ts.free_slots.push_back(slot);
    std::push_heap(ts.free_slots.begin(), ts.free_slots.end(), std::greater<int32_t>());
}

int32_t llama_kv_cache::tail_pop_free_slot(kv_tail_stream & ts) {
    GGML_ASSERT(!ts.free_slots.empty());
    std::pop_heap(ts.free_slots.begin(), ts.free_slots.end(), std::greater<int32_t>());
    const int32_t slot = ts.free_slots.back();
    ts.free_slots.pop_back();
    return slot;
}

void llama_kv_cache::tail_release() {
    if (!has_tail()) {
        return;
    }

    std::vector<llama_pos> pos_max(n_seq_max);

    for (uint32_t s = 0; s < n_stream; ++s) {
        auto & ts    = tail_streams[s];
        const auto & cells = v_cells[s];

        for (uint32_t q = 0; q < n_seq_max; ++q) {
            pos_max[q] = seq_to_stream[q] == s ? cells.seq_pos_max(q) : -1;
        }

        for (uint32_t slot = 0; slot < tail_size; ++slot) {
            const int32_t c = ts.slot_cell[slot];
            if (c < 0) {
                continue;
            }
            // the row was removed (seq_rm, seq_keep, clear of a sequence): its copy goes with it
            if (cells.is_empty(c) || ts.cell_slot[c] != (int32_t) slot) {
                tail_free_slot(ts, slot);
                continue;
            }
            if (ts.cell_head[c]) {
                continue;
            }
            const llama_pos p0 = cells.pos_get(c);
            bool keep = false;
            for (uint32_t q = 0; q < n_seq_max && !keep; ++q) {
                keep = pos_max[q] >= 0 && cells.seq_has(c, q) && pos_max[q] - p0 < (llama_pos) (tail_n + tail_r);
            }
            if (!keep) {
                tail_free_slot(ts, slot);
            }
        }
    }
}

void llama_kv_cache::tail_assign(const slot_info & sinfo, const llama_ubatch & ubatch) {
    if (!has_tail()) {
        return;
    }

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const uint32_t strm = sinfo.strm[s];
        auto & ts    = tail_streams[strm];
        const auto & cells = v_cells[strm];

        // the lowest free slots first (the free list is a min-heap): the rows of a ubatch, in position order, get
        // ascending slots, contiguous where the free slots are (the rows that just left the window free a contiguous
        // run when they got one), so state save and restore move few long runs (state_write_tail)

        // the cells of this ubatch in this stream: their slots must not be taken for another row of the ubatch
        std::vector<uint8_t> in_ubatch(cells.size(), 0);
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            in_ubatch[sinfo.idxs[s][ii]] = 1;
        }

        uint32_t n_evicted = 0;

        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;
            const int32_t  c = (int32_t) sinfo.idxs[s][ii];

            int32_t slot = ts.cell_slot[c];
            if (slot < 0 || ts.slot_cell[slot] != c) {
                if (ts.free_slots.empty()) {
                    // The sizing in tail_enable() assumes at most N + R window rows per sequence, i.e. distinct
                    // positions. Rows that share a position (M-RoPE image tokens) can exceed it: the oldest row
                    // outside this ubatch (head rows last) loses its copy and is read quantized from then on.
                    int32_t victim = -1;
                    llama_pos victim_pos = std::numeric_limits<llama_pos>::max();
                    bool victim_head = true;
                    for (uint32_t t = 0; t < tail_size; ++t) {
                        const int32_t vc = ts.slot_cell[t];
                        if (vc < 0 || in_ubatch[vc]) {
                            continue;
                        }
                        const bool head = ts.cell_head[vc] != 0;
                        const llama_pos p = cells.is_empty(vc) ? -1 : cells.pos_get(vc);
                        if ((victim_head && !head) || (head == victim_head && p < victim_pos)) {
                            victim = (int32_t) t;
                            victim_pos = p;
                            victim_head = head;
                        }
                    }
                    // S >= n_ubatch, so a slot outside the ubatch always exists
                    GGML_ASSERT(victim >= 0 && "kv tail: no slot to evict");
                    // the sequences of the evicted row may now miss it inside a window
                    const int32_t vc = ts.slot_cell[victim];
                    if (!cells.is_empty(vc)) {
                        for (uint32_t q = 0; q < n_seq_max; ++q) {
                            if (seq_to_stream[q] == strm && cells.seq_has(vc, (llama_seq_id) q)) {
                                tail_may_miss.set(q);
                            }
                        }
                    }
                    tail_free_slot(ts, victim);
                    n_evicted++;
                }
                slot = tail_pop_free_slot(ts);
                ts.slot_cell[slot] = c;
                ts.cell_slot[c]    = slot;
            }
            // a reused cell keeps its slot; the graph of this ubatch writes the new row into it
            ts.cell_head[c] = ubatch.pos[i] < (llama_pos) tail_m ? 1 : 0;
        }

        if (n_evicted > 0) {
            LLAMA_LOG_WARN("%s: kv tail: %u slots per stream are not enough for the rows inside the window (rows sharing "
                    "positions?): %u older rows are read quantized from now on\n", __func__, tail_size, n_evicted);
        }
    }

    // rows inside the window of a query of this ubatch that have no exact copy: after a rollback deeper than the
    // reserve, an older state without copies, or evictions as above. They are read quantized (the mask finds no
    // slot); counted per ubatch, summed, and logged: a warning when such rows appear or grow in number (at most each
    // time the running total has doubled, so routine deep rollbacks in a server do not log every time), debug output
    // while the same rows age out of the window. Counted per sequence only while an operation that can cause them
    // happened to it since its last count of zero (tail_may_miss); the other sequences of the ubatch are not walked.
    uint32_t n_missed = 0;
    if (tail_may_miss.any()) {
        llama_pos p_lo[LLAMA_MAX_SEQ];
        llama_pos p_hi[LLAMA_MAX_SEQ];
        std::fill(p_lo, p_lo + LLAMA_MAX_SEQ, std::numeric_limits<llama_pos>::max());
        std::fill(p_hi, p_hi + LLAMA_MAX_SEQ, (llama_pos) -1);
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                const llama_seq_id q = ubatch.seq_id[i][k];
                p_lo[q] = std::min(p_lo[q], ubatch.pos[i]);
                p_hi[q] = std::max(p_hi[q], ubatch.pos[i]);
            }
        }
        for (uint32_t q = 0; q < n_seq_max; ++q) {
            if (p_hi[q] < 0 || !tail_may_miss.test(q)) {
                continue;
            }
            const uint32_t strm = seq_to_stream[q];
            const auto & cells = v_cells[strm];
            const auto & ts    = tail_streams[strm];
            const auto & sp    = cells.seq_pos_get((llama_seq_id) q);
            // the union of the windows of the sequence's queries in this ubatch: positions (p_lo - N, p_hi]
            uint32_t n_missed_q = 0;
            for (auto it = sp.lower_bound({ p_lo[q] - (llama_pos) tail_n + 1, 0 }); it != sp.end() && it->first <= p_hi[q]; ++it) {
                const uint32_t c    = it->second;
                const int32_t  slot = ts.cell_slot[c];
                n_missed_q += slot < 0 || ts.slot_cell[slot] != (int32_t) c ? 1 : 0;
            }
            if (n_missed_q == 0) {
                tail_may_miss.reset(q);
            }
            n_missed += n_missed_q;
        }
    }
    const uint32_t n_missed_prev = tail_missed_ubatch;
    tail_missed_ubatch = n_missed;
    tail_missed_total += n_missed;
    if (n_missed > n_missed_prev && tail_missed_total >= 2*tail_missed_warned) {
        LLAMA_LOG_WARN("%s: kv tail: %u rows inside the window have no exact copy and are read quantized until they "
                "leave it (a rollback deeper than the reserve of %u positions, a state saved without the tail, or rows "
                "sharing positions); %llu so far (logged again once that total has doubled)\n", __func__, n_missed,
                tail_r, (unsigned long long) tail_missed_total);
        tail_missed_warned = tail_missed_total;
    } else if (n_missed > 0) {
        LLAMA_LOG_DEBUG("%s: kv tail: %u rows inside the window have no exact copy\n", __func__, n_missed);
    }
}

ggml_tensor * llama_kv_cache::get_tail_k(ggml_context * ctx, int32_t il, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = tail_k[ikv];

    const uint64_t ne0 = k->ne[0];
    const uint32_t head_k = hparams.n_embd_head_k(il);
    const uint32_t head_k_eff = llama_kv_type_is_turbo(layers[ikv].k->type) ? GGML_PAD(head_k, 128) : head_k;

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            head_k_eff, hparams.n_head_kv(il), tail_size, ns,
            ggml_row_size(k->type, head_k_eff),
            ggml_row_size(k->type, ne0),
            ggml_row_size(k->type, ne0*tail_size),
            ggml_row_size(k->type, ne0*tail_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_tail_v(ggml_context * ctx, int32_t il, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * v = tail_v[ikv];

    const uint64_t ne0 = v->ne[0];
    const uint32_t head_v = hparams.n_embd_head_v(il);
    const uint32_t head_v_eff = llama_kv_type_is_turbo(layers[ikv].v->type) ? GGML_PAD(head_v, 128) : head_v;

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, v,
            head_v_eff, hparams.n_head_kv(il), tail_size, ns,
            ggml_row_size(v->type, head_v_eff),
            ggml_row_size(v->type, ne0),
            ggml_row_size(v->type, ne0*tail_size),
            ggml_row_size(v->type, ne0*tail_size)*sinfo.s0);
}

// the exact row in the domain the attention reads the quantized row in: turbo rows are stored rotated by the forward
// Walsh-Hadamard transform (the query is rotated once and the output un-rotated once for both kinds of rows)
static ggml_tensor * llama_kv_tail_prepare_row(ggml_context * ctx, ggml_tensor * cur, bool turbo, int64_t ne0_cache) {
    if (turbo) {
        if (cur->ne[0] % 128 != 0) {
            cur = ggml_pad(ctx, cur, GGML_PAD(cur->ne[0], 128) - cur->ne[0], 0, 0, 0);
        }
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx, cur);
        }
        cur = ggml_turbo_wht(ctx, cur, 0, 128, nullptr);
    }

    GGML_ASSERT(ggml_row_size(cur->type, cur->ne[0]) == cur->nb[1]);
    GGML_ASSERT(cur->ne[0]*cur->ne[1] == ne0_cache);

    return ggml_view_2d(ctx, cur, cur->ne[0]*cur->ne[1], cur->ne[2], cur->nb[2], 0);
}

ggml_tensor * llama_kv_cache::cpy_tail_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * tail_idxs, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    // the same mean-centering as cpy_k(), so both copies of a row hold the same vector
    if (!k_bar.empty() && k_bar[ikv] != nullptr) {
        ggml_tensor * bias = k_bar[ikv];
        if (bias->type != k_cur->type) {
            bias = ggml_cast(ctx, bias, k_cur->type);
        }
        k_cur = ggml_sub(ctx, k_cur, bias);
    }

    ggml_tensor * k = tail_k[ikv];

    // InnerQ (a per-channel K scale of the turbo quantizer, TURBO_INNERQ) is not applied to the exact rows: the graph
    // passes no InnerQ scale to Q (build_attn_mha), so exact rows and dequantized rows are in the same basis. If InnerQ
    // is re-enabled there, build_attn_mha refuses it with a tail until these rows get the same scale.
    k_cur = llama_kv_tail_prepare_row(ctx, k_cur, llama_kv_type_is_turbo(layers[ikv].k->type), k->ne[0]);

    if (n_stream > 1) {
        k = ggml_reshape_2d(ctx, k, k->ne[0], (int64_t) tail_size*n_stream);
    }

    return ggml_set_rows(ctx, k, k_cur, tail_idxs);
}

ggml_tensor * llama_kv_cache::cpy_tail_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * tail_idxs, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * v = tail_v[ikv];

    v_cur = llama_kv_tail_prepare_row(ctx, v_cur, llama_kv_type_is_turbo(layers[ikv].v->type), v->ne[0]);

    if (n_stream > 1) {
        v = ggml_reshape_2d(ctx, v, v->ne[0], (int64_t) tail_size*n_stream);
    }

    return ggml_set_rows(ctx, v, v_cur, tail_idxs);
}

ggml_tensor * llama_kv_cache::build_input_tail_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    ggml_tensor * idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ubatch.n_tokens);

    ggml_set_input(idxs);
    ggml_set_name(idxs, "attn_inp_tail_idxs");

    return idxs;
}

void llama_kv_cache::set_input_tail_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    GGML_ASSERT(has_tail());
    GGML_ASSERT(ubatch->n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & ts = tail_streams[sinfo.strm[s]];
        const int64_t offs = (int64_t) sinfo.strm[s]*tail_size;

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            const int32_t slot = ts.cell_slot[sinfo.idxs[s][i]];
            GGML_ASSERT(slot >= 0);
            data[s*sinfo.size() + i] = offs + slot;
        }
    }
}

// whether the row in cell c (of stream ts / cells) is read exact by a query at position p_q
static bool llama_kv_tail_row_exact(const llama_kv_cells & cells, const std::vector<uint8_t> & cell_head, uint32_t c,
        llama_pos p_q, uint32_t n_tail) {
    return cell_head[c] || p_q - cells.pos_get(c) < (llama_pos) n_tail;
}

void llama_kv_cache::set_input_tail_graph_mask(ggml_tensor * incl, ggml_tensor * sidx, const llama_ubatch * ubatch, uint32_t n_kv) const {
    GGML_ASSERT(has_tail());
    GGML_ASSERT(incl->type == GGML_TYPE_F32 && sidx->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_backend_buffer_is_host(incl->buffer) && ggml_backend_buffer_is_host(sidx->buffer));

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t S        = tail_size;

    GGML_ASSERT(ggml_nelements(incl) == (int64_t) S*n_tokens);
    GGML_ASSERT(ggml_nelements(sidx) == (int64_t) S*n_tokens);
    GGML_ASSERT((int64_t) (n_kv + S)*n_tokens <= INT32_MAX);

    float   * m = (float *)   incl->data;
    int32_t * g = (int32_t *) sidx->data;

    const int64_t pad0 = (int64_t) n_kv*n_tokens;

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     strm   = seq_to_stream[seq_id];
        const auto & cells = v_cells[strm];
        const auto & ts    = tail_streams[strm];
        const llama_pos p_q = ubatch->pos[i];

        for (uint32_t t = 0; t < S; ++t) {
            const int32_t c = ts.slot_cell[t];
            const bool valid = c >= 0 && (uint32_t) c < n_kv && !cells.is_empty(c) && ts.cell_slot[c] == (int32_t) t;
            const bool exact = valid && cells.seq_has(c, seq_id) && llama_kv_tail_row_exact(cells, ts.cell_head, c, p_q, tail_n);
            g[(size_t) i*S + t] = (int32_t) (exact ? (int64_t) i*n_kv + c : pad0 + (int64_t) i*S + t);
            m[(size_t) i*S + t] = exact ? 0.0f : -INFINITY;
        }
    }
}

void llama_kv_cache::set_input_tail_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];
        const auto & ts    = tail_streams[s];

        for (uint32_t t = 0; t < tail_size; ++t) {
            const int32_t c = ts.slot_cell[t];
            const bool valid = c >= 0 && !cells.is_empty(c) && ts.cell_slot[c] == (int32_t) t;
            data[s*tail_size + t] = valid ? cells.get_shift(c) : 0;
        }
    }
}

void llama_kv_cache::tail_count_read(bool with_tail) const {
    if (with_tail) {
        tail_reads_tail++;
    } else {
        tail_reads_body++;
    }
}

bool llama_kv_cache::tail_check_reads(std::string & err) const {
    const bool ok = !has_tail() || tail_reads_body <= tail_reads_tail;
    if (!ok) {
        err = format("the model reads its KV cache in %u attention calls of which only %u read the exact tail",
                tail_reads_body, tail_reads_tail);
    }
    tail_reads_body = 0;
    tail_reads_tail = 0;
    return ok;
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    if (elastic) {
        size += elastic->mapped_bytes();
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]
    ggml_tensor * tail_shift = nullptr; // I32 [S*n_stream], the shift of each exact-tail slot's cell

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }

    if (tail_shift && tail_shift->buffer) {
        kv_self->set_input_tail_shift(tail_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    // round B (llama-elastic.h): an elastic KV shifts the cells memory backs
    const uint32_t n_shift = elastic_cap(get_size());

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_shift*n_stream);
    ggml_set_input(inp->k_shift);

    // the exact K rows get the same RoPE shift as their quantized rows
    if (has_tail()) {
        inp->tail_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) tail_size*n_stream);
        ggml_set_input(inp->tail_shift);
    }

    const auto & cparams = lctx->get_cparams();

    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        const auto & layer = layers[ikv];
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * k   = n_shift == get_size() ? layer.k : ggml_view_2d(ctx, layer.k, layer.k->ne[0], n_shift, layer.k->nb[1], 0);
        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);

        if (has_tail()) {
            ggml_build_forward_expand(gf, build_rope_shift(cparams, ctx, tail_k[ikv], inp->tail_shift, layer.k_rot, il));
        }
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // a state without copies (or with fewer than this cache keeps) leaves window rows without them
    if (has_tail()) {
        tail_mark_may_miss(seq_id);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = (this->v_trans ? 1 : 0) | (has_tail() ? LLAMA_KV_STATE_HAS_TAIL : 0);
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = llama_kv_state_type_id(k->type);
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    // the member, not the written word: that one also carries LLAMA_KV_STATE_HAS_TAIL
    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = llama_kv_state_type_id(v->type);
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = llama_kv_state_type_id(v->type);
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }

    if (has_tail()) {
        state_write_tail(io, cr);
    }
}

// Exact-tail section: one flag byte per written cell (bit 0: the row has an exact copy, bit 1: head row), the number
// of layers, then per layer the K rows and the V rows (F16) of the flagged cells in cell order, each preceded by the
// type and the row size.
void llama_kv_cache::state_write_tail(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];
    const auto & ts    = tail_streams[cr.strm];

    std::vector<uint8_t> flags;
    std::vector<int32_t> slots;
    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const int32_t slot  = ts.cell_slot[i];
            const bool    valid = slot >= 0 && ts.slot_cell[slot] == (int32_t) i && !cells.is_empty(i);
            flags.push_back((valid ? 1 : 0) | (valid && ts.cell_head[i] ? 2 : 0));
            if (valid) {
                slots.push_back(slot);
            }
        }
    }
    io.write(flags.data(), flags.size());

    const uint32_t n_layer = layers.size();
    io.write(&n_layer, sizeof(n_layer));

    // the rows in cell order, moved as runs of consecutive slots: one transfer per run instead of one per row (slots
    // are handed out lowest first, so a sequence's rows mostly sit in a few runs)
    std::vector<std::pair<size_t, size_t>> runs; // (first index into slots, length)
    for (size_t j = 0; j < slots.size(); ) {
        size_t k = j + 1;
        while (k < slots.size() && slots[k] == slots[k - 1] + 1) {
            k++;
        }
        runs.emplace_back(j, k - j);
        j = k;
    }
    LLAMA_LOG_DEBUG("%s: %zu exact rows per layer in %zu runs of consecutive slots\n", __func__, slots.size(), runs.size());

    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        for (ggml_tensor * t : { tail_k_stream[ikv][cr.strm], tail_v_stream[ikv][cr.strm] }) {
            const int32_t  type_i   = (int32_t) t->type;
            const uint64_t size_row = ggml_row_size(t->type, t->ne[0]);
            io.write(&type_i,   sizeof(type_i));
            io.write(&size_row, sizeof(size_row));
            for (const auto & [j, n] : runs) {
                io.write_tensor(t, (size_t) slots[j]*size_row, n*size_row);
            }
        }
    }
}

bool llama_kv_cache::state_read_tail(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo, bool present) {
    // the restored cells may have held other rows: whatever slots they had are stale now
    if (has_tail()) {
        auto & ts = tail_streams[strm];
        for (uint32_t i = 0; i < cell_count; ++i) {
            const int32_t c    = (int32_t) sinfo.idxs[0][i];
            const int32_t slot = ts.cell_slot[c];
            if (slot >= 0 && ts.slot_cell[slot] == c) {
                tail_free_slot(ts, slot);
            }
        }
    }

    if (!present) {
        if (has_tail()) {
            // a state written without a tail (an older binary, or a context without --kv-tail): the rows are restored
            // without exact copies and read quantized until they leave the window
            LLAMA_LOG_WARN("%s: the state has no exact-tail rows: the newest %u restored rows are read from the "
                    "quantized cache until they leave the window\n", __func__, std::min<uint32_t>(cell_count, tail_n));
        }
        return true;
    }

    std::vector<uint8_t> flags(cell_count);
    io.read(flags.data(), cell_count);

    uint32_t n_layer_ref;
    io.read(&n_layer_ref, sizeof(n_layer_ref));
    if (n_layer_ref != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count in the exact-tail section (%u instead of %u)\n", __func__,
                n_layer_ref, (uint32_t) layers.size());
        return false;
    }

    // slots for the flagged rows (only if this cache has a tail; otherwise the section is read and dropped), lowest
    // first (the free list is a min-heap) so the restored rows sit in few runs of consecutive slots
    std::vector<int32_t> slots;
    uint32_t n_dropped = 0;
    for (uint32_t i = 0; i < cell_count; ++i) {
        if (!(flags[i] & 1)) {
            continue;
        }
        int32_t slot = -1;
        if (has_tail()) {
            auto & ts = tail_streams[strm];
            if (!ts.free_slots.empty()) {
                const int32_t c = (int32_t) sinfo.idxs[0][i];
                slot = tail_pop_free_slot(ts);
                ts.slot_cell[slot] = c;
                ts.cell_slot[c]    = slot;
                ts.cell_head[c]    = (flags[i] & 2) ? 1 : 0;
            } else {
                n_dropped++;
            }
        }
        slots.push_back(slot);
    }
    if (n_dropped > 0) {
        LLAMA_LOG_WARN("%s: %u exact-tail rows of the state do not fit this cache's tail and are read quantized\n",
                __func__, n_dropped);
    }

    // runs of consecutive slots (and of rows without a slot, which are skipped): one transfer per run
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t j = 0; j < slots.size(); ) {
        size_t k = j + 1;
        if (slots[j] < 0) {
            while (k < slots.size() && slots[k] < 0) {
                k++;
            }
        } else {
            while (k < slots.size() && slots[k] >= 0 && slots[k] == slots[k - 1] + 1) {
                k++;
            }
        }
        runs.emplace_back(j, k - j);
        j = k;
    }

    std::vector<uint8_t> skip;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        for (int kv = 0; kv < 2; ++kv) {
            int32_t  type_i_ref;
            uint64_t size_row_ref;
            io.read(&type_i_ref,   sizeof(type_i_ref));
            io.read(&size_row_ref, sizeof(size_row_ref));

            ggml_tensor * t = has_tail() ? (kv == 0 ? tail_k_stream[ikv][strm] : tail_v_stream[ikv][strm]) : nullptr;
            if (t && (type_i_ref != (int32_t) t->type || size_row_ref != ggml_row_size(t->type, t->ne[0]))) {
                LLAMA_LOG_ERROR("%s: mismatched exact-tail rows (type %d, %zu bytes per row)\n", __func__,
                        type_i_ref, (size_t) size_row_ref);
                return false;
            }
            for (const auto & [j, n] : runs) {
                if (t && slots[j] >= 0) {
                    io.read_tensor(t, (size_t) slots[j]*size_row_ref, n*size_row_ref);
                } else {
                    skip.resize(n*size_row_ref);
                    io.read(skip.data(), skip.size());
                }
            }
        }
    }

    return true;
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        // round B (llama-elastic.h): the cells the sequence gets back are backed first
        if (sinfo_in == nullptr) {
            elastic_need((int64_t) cells.used_max_p1() + cell_count);
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // round B (llama-elastic.h): the cells restored are backed first
        if (sinfo_in == nullptr) {
            elastic_need(cell_count);
        }
        if (cell_count > elastic_cap(cells.size())) {
            LLAMA_LOG_ERROR("%s: the elastic KV could not back %u cells\n", __func__, cell_count);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    // an exact-tail section follows the V data (see LLAMA_KV_STATE_HAS_TAIL)
    const bool tail_present = (v_trans & LLAMA_KV_STATE_HAS_TAIL) != 0;
    v_trans &= ~LLAMA_KV_STATE_HAS_TAIL;

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = llama_kv_state_type_id(k->type);
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            llama_kv_state_type_hint(k_type_i, k_type_i_ref);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = llama_kv_state_type_id(v->type);
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                llama_kv_state_type_hint(v_type_i, v_type_i_ref);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = llama_kv_state_type_id(v->type);
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                llama_kv_state_type_hint(v_type_i, v_type_i_ref);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return state_read_tail(io, strm, cell_count, sinfo, tail_present);
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                ggml_backend_tensor_memset(k, 0, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(v, 0, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    // the cells the graphs are reserved for: all of them, or --ubatch-fit-cells (whose context reserves the corner
    // over all cells itself)
    n_kv = kv->get_reserve_cells();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    // exact tail: release the slots of rows that left every window (positions as before this ubatch), place the
    // ubatch, then give its rows slots
    kv->tail_release();
    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    kv->tail_assign(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);
    // fork (round M, LLAMA_DECODE_KV_GRID): a decode-sized ubatch's lengths on a coarser grid, within the backed cells
    // (a memory of several caches then puts them all on the smallest cap, see grid_recap)
    grid_g         = 0;
    grid_n_kv      = n_kv;
    grid_n_kv_rows = n_kv_rows;
    if (const uint32_t g = llama_decode_kv_grid(ubatches[i_cur].n_tokens); g > 0) {
        grid_g = g;
        const uint32_t cap = kv->elastic_cap(kv->get_size());
        const uint32_t n_kv_base = n_kv;
        n_kv      = llama_decode_kv_grid_pad(n_kv, 256, g, cap);
        n_kv_rows = n_kv_rows > 0 ? llama_decode_kv_grid_pad(n_kv_rows, 256, g, cap) : 0;
        llama_decode_kv_grid_count(kv, n_kv, n_kv > n_kv_base);
    }

    if (kv->get_turbo_innerq_scale_inv() != nullptr && turbo_innerq_needs_tensor_update()) {
        ggml_tensor * scale = kv->get_turbo_innerq_scale_inv();
        if (scale->buffer != nullptr) {
            ggml_backend_tensor_set(scale, g_innerq_scale_inv_host, 0, INNERQ_MAX_CHANNELS*sizeof(float));
            turbo_innerq_mark_tensor_updated();
            LLAMA_LOG_INFO("%s: updated TurboQuant InnerQ scale tensor\n", __func__);
        }
    }

    return true;
}

uint32_t llama_kv_cache_context::grid_cap() const {
    return grid_g > 0 ? kv->elastic_cap(kv->get_size()) : 0;
}

void llama_kv_cache_context::grid_recap(uint32_t cap) {
    if (grid_g == 0) {
        return;
    }
    n_kv      = llama_decode_kv_grid_pad(grid_n_kv, 256, grid_g, cap);
    n_kv_rows = grid_n_kv_rows > 0 ? llama_decode_kv_grid_pad(grid_n_kv_rows, 256, grid_g, cap) : 0;
}

bool llama_kv_cache_context::replay_save() {
    // the exact tail moves rows between slots on each apply, which a replay would not undo
    if (ubatches.empty() || kv->has_tail()) {
        return false;
    }
    replay_n.resize(ubatches.size(), { -1, 0 });
    replay_n[i_cur] = { n_kv, n_kv_rows };
    return true;
}

bool llama_kv_cache_context::replay_seek(uint32_t i) {
    if (i >= replay_n.size() || replay_n[i].first < 0) {
        return false;
    }
    i_cur     = i;
    n_kv      = replay_n[i].first;
    n_kv_rows = replay_n[i].second;
    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

const llama_ubatch * llama_kv_cache_context::get_ubatch_next() const {
    return status == LLAMA_MEMORY_STATUS_SUCCESS && i_cur + 1 < ubatches.size() ? &ubatches[i_cur + 1] : nullptr;
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_prefix(uint32_t n_rows) const {
    return kv->get_n_kv_prefix(sinfos[i_cur], n_rows);
}

ggml_tensor * llama_kv_cache_context::get_k_n(ggml_context * ctx, int32_t il, uint32_t n_kv_view) const {
    kv->tail_count_read(false);
    return kv->get_k(ctx, il, n_kv_view, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v_n(ggml_context * ctx, int32_t il, uint32_t n_kv_view) const {
    return kv->get_v(ctx, il, n_kv_view, sinfos[i_cur]);
}

bool llama_kv_cache_context::is_v_trans() const {
    return kv->get_v_trans();
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    kv->tail_count_read(false);
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

bool llama_kv_cache_context::has_tail() const {
    return kv->has_tail();
}

uint32_t llama_kv_cache_context::get_tail_slots() const {
    return kv->has_tail() ? kv->get_tail_slots() : 0;
}

ggml_tensor * llama_kv_cache_context::get_tail_k(ggml_context * ctx, int32_t il) const {
    kv->tail_count_read(true);
    return kv->get_tail_k(ctx, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_tail_v(ggml_context * ctx, int32_t il) const {
    return kv->get_tail_v(ctx, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_tail_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * tail_idxs, int32_t il) const {
    return kv->cpy_tail_k(ctx, k_cur, tail_idxs, il);
}

ggml_tensor * llama_kv_cache_context::cpy_tail_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * tail_idxs, int32_t il) const {
    return kv->cpy_tail_v(ctx, v_cur, tail_idxs, il);
}

ggml_tensor * llama_kv_cache_context::build_input_tail_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_tail_idxs(ctx, ubatch);
}

void llama_kv_cache_context::set_input_tail_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_tail_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_tail_graph_mask(ggml_tensor * incl, ggml_tensor * sidx, const llama_ubatch * ubatch) const {
    kv->set_input_tail_graph_mask(incl, sidx, ubatch, n_kv);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

ggml_tensor * llama_kv_cache_context::get_turbo_rotation() const {
    return kv->get_turbo_rotation();
}

ggml_tensor * llama_kv_cache_context::get_turbo_rotation_inv() const {
    return kv->get_turbo_rotation_inv();
}

ggml_tensor * llama_kv_cache_context::get_turbo_rot_forward() const {
    return kv->get_turbo_rotation();
}

ggml_tensor * llama_kv_cache_context::get_turbo_rot_inverse() const {
    return kv->get_turbo_rotation_inv();
}

ggml_tensor * llama_kv_cache_context::get_turbo_innerq_scale_inv() const {
    return kv->get_turbo_innerq_scale_inv();
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
