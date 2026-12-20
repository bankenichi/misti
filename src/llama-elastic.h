#pragma once

// Round B of the Basalt port: the elastic KV and the expert cache that gives way to it (src/basalt/PORTED.md).
//
// Basalt backs a session's KV with a floor of cells at start (kElasticKvBase, 32,768) and gives the expert cache every
// other byte above the card's reserve (--vram-reserve-mib, 1,024 MiB). As a conversation grows, its KV takes whole steps
// of cells (kKvGrowCells, 16,384) from the cache's VRAM, whose slots it takes are emptied first (their experts go back
// to host memory and are computed there until the cache has room again); when the conversation shrinks, the KV gives
// the memory back and the cache maps it again and refills it. Every address stays the same: the KV's tensors and the
// cache's banks are address ranges reserved whole and backed piece by piece (ggml-cuda's elastic buffers,
// basalt-elastic.cuh, on Basalt's vmm.cpp). `-c` is the ceiling.
//
// The rules are Basalt's (src/models/qwen4exp/serve/kv.cpp: kv_fit_side, kv_release_side, cache_regrow_side;
// serve/qfn_slots.cpp: slot_cells, slot_kv_trim; decode/kv_arena.cpp; core/expert_cache.cpp's segmented arena;
// include/basalt/core/elastic_kv.hpp; Basalt v0.7.2, https://github.com/jesdga95/basalt, commit
// c696074aa19b348df8efcdf2ce5da31f3a61293e, Copyright (c) 2026 Jesús Gulfo, MIT License, see licenses/LICENSE-basalt).
// The fork's glue: the KV is llama.cpp's cells (one stream, K and V row-major, so a prefix of cells is a prefix of
// bytes), the cache is the fork's MoE cache, which gives up its first slots (its last ones hold the prefill ring and
// the zero rows). Written for the fork by an AI agent (Claude Opus 5.5).

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct ggml_tensor;
struct ggml_context;
class llama_kv_cache;
class llama_moe_cache;

// Basalt's figures (include/basalt/core/elastic_kv.hpp, serve/verify.cpp, load/options.hpp)
constexpr int64_t LLAMA_ELASTIC_KV_FLOOR     = 32768; // kElasticKvBase: cells backed at start
constexpr int64_t LLAMA_ELASTIC_KV_GROW      = 16384; // kKvGrowCells: a solo session's grow step
// Basalt's server (qwen4exp's adapter: pooled_slots when the KV is elastic, o.batch > 0): kElasticKvBaseBatch cells at
// start and kKvGrowCells = 4096 a grow (serve/verify.cpp); the fork's switch LLAMA_ELASTIC_KV_SLOTS=1 (round L piece 5)
constexpr int64_t LLAMA_ELASTIC_KV_FLOOR_SLOTS = 4096;
constexpr int64_t LLAMA_ELASTIC_KV_GROW_SLOTS  = 4096;
constexpr int64_t LLAMA_ELASTIC_KV_GRID      = 256;   // the cell grid of a grow's fallback (kv_fit's search)
constexpr int64_t LLAMA_ELASTIC_RESERVE_MIB  = 1024;  // --vram-reserve-mib's default
// round M: the reserve is not part of the card (the backend takes it off the device, llama_vram_reserve_set), so the
// manager never sees it. What it keeps free ON the card is this margin (LLAMA_ELASTIC_MARGIN_MIB): what a graph
// allocates while it runs (nothing can move then) comes out of it, and a check after the graph restores it. It rises
// to what the graphs were seen to take and falls back slowly
constexpr int64_t LLAMA_ELASTIC_MARGIN_MIB   = 128;
// while a prompt batch runs the margin is this much larger (LLAMA_ELASTIC_PROMPT_MARGIN_MIB): its graphs are the ones
// that allocate (a pool past its measured rate at a new depth, a kernel's first scratch), and the slots given for it
// come back at the first decode steps after the prompt
constexpr int64_t LLAMA_ELASTIC_PROMPT_MARGIN_MIB = 256;
// the run-time guard (llama_elastic_kv::guard): a read every this many decode calls, a regrow once the free memory is
// this far above the reserve (the fork's figures: a read costs tens of microseconds; the hysteresis keeps a desktop
// that moves by a few tens of MiB from making the cache give and take slots back and forth)
constexpr int64_t LLAMA_ELASTIC_GUARD_EVERY      = 8; // decode calls between two reads (a read is one NVML query)
constexpr int64_t LLAMA_ELASTIC_GUARD_HYST_MIB   = 256;
// round M (the steal arm): the room hook's bytes with this bit are the card's shortfall after it refused an allocation
// (ggml-cuda.cu's GGML_CUDA_ROOM_FORCE, the same bit): make_room gives it and the margin whatever room() says
constexpr size_t  LLAMA_ELASTIC_ROOM_FORCE       = (size_t) 1 << 63;

// the backend's elastic buffers (ggml_backend_reg_get_proc_address), null when its device has none
struct llama_elastic_api {
    size_t                (*granularity)(ggml_backend_buffer_type_t)                  = nullptr;
    ggml_backend_buffer_t (*alloc)(ggml_backend_buffer_type_t, size_t)                = nullptr;
    bool                  (*map)(ggml_backend_buffer_t, size_t, size_t, bool *)       = nullptr;
    size_t                (*unmap)(ggml_backend_buffer_t, size_t, size_t)             = nullptr;
    size_t                (*mapped)(ggml_backend_buffer_t)                            = nullptr;

    // the entry points of buft's backend (buft must be its device's default buffer type), and the granularity; null
    // when they are missing or the device has no virtual memory management
    static const llama_elastic_api * get(ggml_backend_buffer_type_t buft, size_t * gran = nullptr);
};

// Basalt's KvArena (decode/kv_arena.cpp) over a KV cache's tensors: one elastic buffer per tensor, each reserved for
// the whole context; `map` backs the first cells of every tensor, `unmap` gives back the mappings past a cut. A page is
// `page_cells` cells of a tensor's rows; a map splits at the grid lines of `extent_cells`, so a release can give back
// what a grow took.
struct llama_kv_arena {
    struct extent {
        size_t off, bytes;
    };
    struct array {
        ggml_backend_buffer_ptr buf;
        size_t page_bytes = 0;
        size_t reserved   = 0;
        std::vector<extent> extents; // back to back from offset 0
        size_t mapped() const { return extents.empty() ? 0 : extents.back().off + extents.back().bytes; }
    };

    const llama_elastic_api * api = nullptr;
    std::vector<array> arrays;
    size_t   gran         = 0;
    int64_t  pages        = 0;
    int64_t  page_cells   = LLAMA_ELASTIC_KV_GRID;
    int64_t  extent_cells = LLAMA_ELASTIC_KV_GROW;
    int64_t  cells_       = 0;   // backed in every array (whole pages)

    int64_t max_cells() const { return pages*page_cells; }
    int64_t cells() const { return cells_; }
    size_t  need(const array & a, int64_t cells) const;
    size_t  mapped_bytes() const;
    size_t  bytes_for(int64_t cells) const;
    size_t  grow_bytes(int64_t cells) const;
    size_t  reserved_bytes() const;
    // backs at least the first `cells` cells of every array (zeroed); false with `err` (and *oom when the device lacked
    // the memory); what was mapped stays
    bool    map(int64_t cells, std::string & err, bool * oom = nullptr);
    // gives back every mapping that starts at or past the bytes of `cells` cells (after the device is idle)
    bool    unmap(int64_t cells, std::string & err);
    void    recount();
};

// Basalt's segmented arena (core/expert_cache.cpp: open_segmented, shrink, grow, slots_after_shrink, seg_start_below)
// over the banks of the fork's MoE cache, mirrored: Basalt's cache gives up its last bytes, the fork's its first slots.
// A segment is a range of slots, backed in every bank by the granules its slots' bytes start in; the segments mapped
// are always a suffix [first, n_seg). Granule-sized segments over the first `front` slots (the most the KV can take),
// segments of about 1 GiB after them; the last one also holds the rows past the slots (zero rows, padding).
struct llama_elastic_arena {
    struct bank {
        ggml_backend_buffer_t buf = nullptr; // owned by the cache
        size_t row      = 0;                 // bytes of a slot
        size_t reserved = 0;
    };

    const llama_elastic_api * api = nullptr;
    size_t  gran    = 0;
    int64_t n_slots = 0;
    std::vector<bank>    banks;
    std::vector<int64_t> seg_slot; // [n_seg + 1]: segment k holds slots [seg_slot[k], seg_slot[k + 1])
    int64_t first = 0;             // the first mapped segment (n_seg: none)

    // the segment boundaries: granule-sized segments over the first `front_slots` slots, about `head` bytes after
    void    layout(int64_t front_slots, size_t head = (size_t) 1 << 30);
    int64_t n_seg() const { return (int64_t) seg_slot.size() - 1; }
    // the bytes of bank b before segment k (k == n_seg: the bank's whole range)
    size_t  bank_at(size_t b, int64_t k) const;
    size_t  seg_bytes(int64_t k) const;
    // the bytes of the segments after segment k (Basalt's seg_off_ of the mirrored segment)
    size_t  after(int64_t k) const;
    size_t  mapped_bytes() const;
    size_t  full_bytes() const;
    // the slots wholly backed now, and those left if the segments kept were those whose bytes after them are below
    // `keep_bytes` (Basalt's slots_after_shrink)
    int64_t live() const;
    int64_t slots_after_shrink(int64_t keep_bytes) const;
    // the largest `after(k)` below `pos` among the mapped segments, -1 if none (Basalt's seg_start_below)
    int64_t seg_start_below(int64_t pos) const;
    // unmaps the segments not kept (Basalt's shrink); false with err when the driver refused one
    bool    shrink(int64_t keep_bytes, std::string & err);
    // maps segments below the first mapped one while the mapped bytes stay at most `want_bytes` (Basalt's grow);
    // false with err (and *oom) when the driver refused one
    bool    grow(size_t want_bytes, std::string & err, bool * oom = nullptr);
    // maps segments until at least `slots` slots are live, whatever the room (the cache's floor at load)
    bool    grow_slots(int64_t slots, std::string & err);
};

// llama_context asks for an elastic KV around create_memory (one per thread at a time): every llama_kv_cache made
// meanwhile that can be elastic (offloaded to a device with elastic buffers, one stream, V not transposed, no TurboQuant
// type, no sliding window, no shared cells) keeps its tensors in elastic buffers with `floor` cells backed, and
// registers here
struct llama_elastic_request {
    int64_t floor = LLAMA_ELASTIC_KV_FLOOR;
    std::vector<llama_kv_cache *> caches;
    std::vector<std::string>      refused; // why a cache could not be elastic

    explicit llama_elastic_request(int64_t floor);
    ~llama_elastic_request();
    static llama_elastic_request * current();

private:
    llama_elastic_request * prev = nullptr;
};

// the manager: Basalt's kv_fit_side / kv_release_side / cache_regrow_side for one card and one solo session's rules
struct llama_elastic_kv {
    ~llama_elastic_kv();

    std::vector<llama_kv_cache *> kvs;  // the KV caches whose cells move together (attention, and an indexer's keys)
    llama_moe_cache * cache   = nullptr; // the expert cache that gives way, or null
    ggml_backend_dev_t dev    = nullptr;
    std::function<void()> drain;       // the context's work in flight lands (llama_context::synchronize)
    int64_t floor     = LLAMA_ELASTIC_KV_FLOOR;
    int64_t step      = LLAMA_ELASTIC_KV_GROW;
    int64_t reserve   = LLAMA_ELASTIC_MARGIN_MIB << 20;  // round M: the margin kept free on the card (see above)
    int64_t margin_base  = LLAMA_ELASTIC_MARGIN_MIB << 20;
    int64_t prompt_extra = LLAMA_ELASTIC_PROMPT_MARGIN_MIB << 20;
    int64_t extra        = 0;                             // prompt_extra while a prompt batch runs, else 0
    int64_t card_reserve = 0;                             // what the backend took off the device, for the log lines
    uint64_t (*in_graph)() = nullptr;                     // the backend's bytes allocated inside graphs, read and reset
    int64_t  in_graph_bytes = 0, in_graph_most = 0;
    int      quiet_checks   = 0;
    int64_t max_cells = 0;
    size_t  gran      = 0;

    bool settled = false; // the cache took the VRAM above the reserve once (its warm start ran)

    // fork (Basalt port round M, LLAMA_ELASTIC_ALLOC_ROOM=1, the fit's order): `hold` from a yield to the settle after
    // it (the load's last allocations): release and the guard map nothing back, so the load never takes more than the
    // final footprint; `busy` while the manager moves memory (the room hook does nothing then); `owed` after slots
    // were given for the room, the guard may map them back once the room is past its hysteresis
    bool hold      = false;
    bool hold_on   = false; // the switch: yield sets hold only with it
    int  busy      = 0;
    bool owed      = false;
    uint64_t n_room_calls = 0, n_room_yields = 0;
    // give_all's runs and what its last run gave (bytes)
    uint64_t n_give_all_runs = 0;
    int64_t  give_all_last   = 0;
    int64_t  room_given   = 0;

    // the run-time guard's state (guard): how many decode calls since its last read, and whether it last found the card
    // below the reserve with nothing left to give (logged once until the room is back)
    int64_t guard_calls = 0;
    bool    guard_short = false;

    // stats
    uint64_t n_grows = 0, n_releases = 0, n_short = 0, n_regrows = 0, n_yields = 0;
    uint64_t n_guard_yields = 0, n_guard_regrows = 0;
    int64_t  peak_cells = 0;
    double   ms_moves   = 0.0;

    int64_t cells() const;               // backed now (the least over the caches)
    int64_t room() const;                // free VRAM above the reserve (signed)
    size_t  grow_bytes(int64_t cells) const;
    size_t  bytes_for(int64_t cells) const;
    size_t  mapped_bytes() const;

    // the cells a batch with `positions` positions after it needs at once: grows when they pass the cells backed
    // (Basalt's slot_kv_back with the solo session's slot_cells: the positions and a grow step); false with err when
    // the KV cannot take the cells. It never gives cells back: that is trim's, at the points Basalt trims.
    bool adjust(int64_t positions, std::string & err);
    // Basalt's slot_room_wanted: the bytes a batch reaching `positions` positions would take from the expert cache (the
    // KV's grow past the free VRAM above the reserve); 0 when no grow is due or the room covers it
    uint64_t room_wanted(int64_t positions) const;
    // Basalt's slot_kv_trim (a request's start, a slot dropped, a context rebuilt shorter): keeps the positions (and the
    // cells in use) and a grow step, the floor at least; the cache maps what that leaves (room_take)
    bool trim(int64_t positions, std::string & err);
    // Basalt's kv_fit_side: backs `cells` (at least the floor, at most -c), taking the cache's first slots when the
    // free VRAM above the reserve is short; down to `min_cells` when `cells` would take the cache below its floor
    bool fit(int64_t cells, int64_t min_cells, std::string & err);
    // Basalt's kv_release_side: keeps max(cells, floor), gives back the rest, then the cache maps the room again
    bool release(int64_t cells, std::string & err);
    // Basalt's cache_regrow_side: the cache maps the free VRAM above the reserve again and refills those slots
    bool regrow(std::string & err);
    // how regrow, settle and the guard give the room to the cache: in passes of 3/4 of the free memory above the
    // reserve, read again after each pass, so what a pass takes beyond the bytes it maps never comes out of the reserve
    bool map_room(std::string & err, bool settling = false);
    uint64_t n_map_passes = 0;
    // the last KV mapping (Basalt's kv_mapped_at): a reading taken within 15 ms of it does not show it yet on a driver
    // that pages device memory
    std::chrono::steady_clock::time_point t_mapped {};
    bool mapped_recently() const {
        return t_mapped != std::chrono::steady_clock::time_point {} &&
            std::chrono::steady_clock::now() - t_mapped < std::chrono::milliseconds(15);
    }
    // at load, after the compute buffers: the cache takes the VRAM above the reserve (its warm start follows); called
    // again after yield and later allocations, it takes the room left, or gives back what they took of the reserve
    bool settle(std::string & err);
    // before allocations that come after the context (a draft context, a vision projector; Basalt makes everything
    // before its cache takes the rest): the cache gives its VRAM down to its floor back to the driver, the experts it
    // drops are what settle uploads again
    bool yield(std::string & err);
    // the card's budget at run time (fork, 2026-12-14; the model shares the card with a desktop, whose memory moves, and
    // with what the process allocates after its load: pool growth, graph instances): reads the device's free memory;
    // below the reserve the cache gives back granules until it is back (down to its floor), and once the free memory is
    // `hysteresis` above the reserve again after such a yield, the cache maps the room back (regrow). One stderr line per
    // event. `force`: read now (a prompt batch); otherwise every LLAMA_ELASTIC_GUARD_EVERY calls
    bool guard(bool force, std::string & err);
    // fork (round M): "yield first, then allocate": before a device allocation of `bytes` outside a graph (the CUDA
    // backend's room hook), the cache gives granules until the free memory less `bytes` is at the reserve, down to its
    // floor. One stderr line per allocation that took slots
    bool make_room(size_t bytes, std::string & err);
    // fork (round M, the 512k job): an allocation the card refused (a scheduler's reserve of compute buffers): the
    // cache gives every granule above its floor, so that the caller can try once more before it fails; the guard maps
    // them back once the room is past its hysteresis (owed). One stderr line when it gave
    bool give_all(const char * why, std::string & err);
    // fork (round M, the card read inside a graph, LLAMA_ELASTIC_GRAPH_GUARD=1): the CUDA backend's check between two
    // nodes of a running graph: reads the card, and when it is under the margin the cache gives back what no node still
    // to run in the graph reads (llama_moe_cache::elastic_shrink_in_graph), in the guard's order (its first slots, by
    // the shortfall, down to its floor). Nothing else moves inside a graph: the KV's tail (its attention reads the
    // cells), the lent prompt buffers and the ring (the graph's own buffers), the CUDA pool (its blocks hold the
    // graph's tensors). Counted for the summary line
    // `need`: 0 for the periodic check; the bytes of an allocation the card refused inside the graph (a pool growth)
    bool graph_guard(size_t need, std::string & err);
    uint64_t n_graph_checks = 0, n_graph_gave = 0, n_graph_short = 0;
    int64_t  graph_given    = 0;
    // fork (round M, decode speed, LLAMA_ELASTIC_DECODE_SLICES, on unless =0): the guard on a decode call (up to 16
    // tokens). Nothing but a read when the card is above the margin and nothing is owed; below it, one cut of the
    // shortfall and `decode_slack` more (no 5 ms re-reads: the next call reads again); the room given back (after a
    // prompt: regrow_due; after a yield, past the hysteresis: owed) in slices of at most `slice_bytes` a call, each
    // read again at the next call, until the room above the margin is used or the cache is full
    bool decode_guard(std::string & err);
    bool    decode_slices = true;
    int64_t slice_bytes   = 32ll << 20; // LLAMA_ELASTIC_REGROW_SLICE_MIB
    int64_t decode_slack  = 32ll << 20; // LLAMA_ELASTIC_DECODE_SLACK_MIB
    bool    regrow_due    = false;      // after a prompt: the cache takes its room back, a slice a decode call
    // LLAMA_ELASTIC_SLICE_WHOLE (on unless =0): a segment longer than a slice (the arena's head segments) goes whole on
    // a decode call; =0 leaves it to the idle guard (regrow_idle), so no decode call maps more than a slice
    bool    slice_whole   = true;
    bool    regrow_idle   = false;
    bool    regrow_prompt = false;      // the slices are a prompt's regrow (else the guard's, owed)
    bool    recheck       = false;      // the next decode call reads the card (after a cut or a slice)
    int64_t regrow_live0  = -1;         // the cache's slots when the slices began
    double  regrow_ms     = 0.0;
    int     regrow_n      = 0;
    uint64_t n_slices = 0, n_decode_yields = 0;
    // fork (round M): the idle guard's readings (llama_elastic_idle), and those that gave or took slots
    uint64_t n_idle = 0, n_idle_yields = 0, n_idle_regrows = 0;
    int64_t  slices_bytes = 0;
    double   slice_max_ms = 0.0, decode_yield_max_ms = 0.0;
    // what the backend let through inside graphs since the last read (guard, decode_guard): the margin covers it
    void read_in_graph();
    // the guard's regrow after a reading `r` above the margin: the whole room in map_room's passes (owed, past the
    // hysteresis)
    bool guard_regrow(int64_t r, std::string & err);
    void log_stats() const;
    // the decode-call guard's and the idle guard's totals (log_stats at exit; llama_context after every prompt batch and
    // every 1024 decode calls)
    void log_totals() const;
    uint64_t n_report = 0;
    // Basalt's start line (log_elastic_kv_ceiling): the cells the KV can reach before the cache meets its floor
    int64_t ceiling() const;
    // Basalt's kv_cache_spare_granules: the granules the cache can give before its floor
    int64_t cache_spare_granules() const;
    // below the reserve (settle, guard): the cache gives granules until the free memory read again is at the reserve or
    // the cache is at its floor. The device reads 0 free once the process asked for more than the card has (the
    // driver's system-memory fallback holds the rest), so one cut by the shortfall seen can leave the reserve short
    bool give_to_reserve(std::string & err, int64_t need = 0);
};
