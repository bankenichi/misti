// Round B of the Basalt port: see llama-elastic.h. The arena and the manager's rules are Basalt's (decode/kv_arena.cpp,
// core/expert_cache.cpp's segmented arena, serve/kv.cpp's kv_fit_side / kv_release_side / cache_regrow_side,
// program/image_loan.cpp's kv_cache_spare_granules and kv_ceiling, Basalt v0.7.2, https://github.com/jesdga95/basalt,
// commit c696074aa19b348df8efcdf2ce5da31f3a61293e, Copyright (c) 2026 Jesús Gulfo, MIT License, see
// licenses/LICENSE-basalt), rewritten as glue over the fork's KV cache and MoE cache. Written for the fork by an AI
// agent (Claude Opus 5.5).

#include "llama-elastic.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-moe-cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>

// the manager's events go to stderr, as the MoE cache's statistics do: a server's log drops the library's info lines
// below -lv 4, and a grow or a release is what round B's rows read
#define LLAMA_ELASTIC_LOG(...) do { std::fprintf(stderr, __VA_ARGS__); std::fflush(stderr); } while (0)

static std::string llama_elastic_mib(int64_t bytes) {
    return std::to_string(bytes >> 20);
}

//
// llama_elastic_request
//

static thread_local llama_elastic_request * g_elastic_request = nullptr;

llama_elastic_request::llama_elastic_request(int64_t floor) : floor(floor), prev(g_elastic_request) {
    g_elastic_request = this;
}

llama_elastic_request::~llama_elastic_request() {
    g_elastic_request = prev;
}

llama_elastic_request * llama_elastic_request::current() {
    return g_elastic_request;
}

//
// llama_elastic_kv (Basalt's kv_fit_side / kv_release_side / cache_regrow_side, one card, a solo session)
//

llama_elastic_kv::~llama_elastic_kv() {
    for (llama_kv_cache * kv : kvs) {
        kv->set_elastic_mgr(nullptr);
    }
}

namespace {
// fork (round M): the manager is moving memory; the room hook waits for the next allocation
struct elastic_busy {
    int & n;
    explicit elastic_busy(int & n) : n(n) { n++; }
    ~elastic_busy() { n--; }
};
} // namespace

int64_t llama_elastic_kv::cells() const {
    int64_t c = max_cells;
    for (const llama_kv_cache * kv : kvs) {
        c = std::min<int64_t>(c, kv->get_elastic()->cells());
    }
    return c;
}

int64_t llama_elastic_kv::room() const {
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    return (int64_t) free - reserve - extra;
}

size_t llama_elastic_kv::grow_bytes(int64_t c) const {
    size_t b = 0;
    for (const llama_kv_cache * kv : kvs) {
        b += kv->get_elastic()->grow_bytes(c);
    }
    return b;
}

size_t llama_elastic_kv::bytes_for(int64_t c) const {
    size_t b = 0;
    for (const llama_kv_cache * kv : kvs) {
        b += kv->get_elastic()->bytes_for(c);
    }
    return b;
}

size_t llama_elastic_kv::mapped_bytes() const {
    size_t b = 0;
    for (const llama_kv_cache * kv : kvs) {
        b += kv->get_elastic()->mapped_bytes();
    }
    return b;
}

bool llama_elastic_kv::adjust(int64_t positions, std::string & err) {
    const elastic_busy moving(busy);
    if (positions <= cells()) {
        return true;
    }
    // a solo session's slot_cells: the positions and a grow step (kv_fit raises it to the floor)
    return fit(std::min<int64_t>(positions + step, max_cells), std::min<int64_t>(positions, max_cells), err);
}

uint64_t llama_elastic_kv::room_wanted(int64_t positions) const {
    if (positions <= cells()) {
        return 0; // no grow is due
    }
    // the cells adjust would back (slot_cells and kv_fit's floor), against room_above_reserve
    const int64_t c   = std::min<int64_t>(std::max<int64_t>(std::min<int64_t>(positions + step, max_cells), floor), max_cells);
    const int64_t add = (int64_t) grow_bytes(c);
    if (add <= 0) {
        return 0;
    }
    const int64_t r = std::max<int64_t>(0, room());
    return add > r ? (uint64_t) (add - r) : 0;
}

bool llama_elastic_kv::trim(int64_t positions, std::string & err) {
    const elastic_busy moving(busy);
    // the cells in use stay whatever the caller asks (another sequence, a server slot, may hold them)
    int64_t used = 0;
    for (const llama_kv_cache * kv : kvs) {
        used = std::max<int64_t>(used, kv->elastic_used());
    }
    const int64_t keep = std::max(positions, used);
    return release(keep <= 0 ? 0 : keep + step, err);
}

bool llama_elastic_kv::fit(int64_t want, int64_t min_cells, std::string & e) {
    const elastic_busy moving(busy);
    const bool segmented = cache != nullptr && cache->elastic();
    int64_t c = std::min<int64_t>(std::max<int64_t>(want, floor), max_cells);
    int64_t add = (int64_t) grow_bytes(c);
    if (add <= 0) {
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t had       = cells();
    const int64_t before    = segmented ? cache->elastic_live() : 0;
    const int64_t kv_before = (int64_t) mapped_bytes();
    int64_t room = this->room();

    bool drained    = false;
    bool driver_oom = false;
    for (int shrink_pass = 0;; ++shrink_pass) {
        add = (int64_t) grow_bytes(c);
        if (add <= 0) {
            break;
        }
        auto fail_room = [&] {
            n_short++;
            e = "elastic KV: +" + llama_elastic_mib(add) + " MiB of KV would pass the VRAM it may use (" +
                llama_elastic_mib(std::max<int64_t>(0, room)) + " MiB left above the margin)";
            return false;
        };
        if (add <= std::max<int64_t>(0, room) && !driver_oom) {
            std::string me;
            bool ok = true;
            for (llama_kv_cache * kv : kvs) {
                ok = ok && kv->get_elastic()->map(c, me);
            }
            if (ok) {
                break;
            }
            if (!segmented) {
                e = "elastic KV: " + me;
                return false;
            }
            add = (int64_t) grow_bytes(c);
            if (add <= 0) {
                break;
            }
            driver_oom = true;
            room = std::min<int64_t>(room, 0);
        }
        if (!segmented || shrink_pass >= 16) {
            return fail_room();
        }
        // only a cache that gives its slots waits for the work in flight (it reads and fills them)
        if (!drained) {
            if (drain) {
                drain();
            }
            drained = true;
        }
        const int64_t g = (int64_t) std::max<size_t>(gran, 1);
        auto keep_for = [&](int64_t a) {
            return std::max<int64_t>(0, ((int64_t) cache->elastic_mapped() - (a - room))/g*g);
        };
        const int64_t cfloor = cache->elastic_floor();
        auto leaves_floor = [&](int64_t x) {
            const int64_t a = (int64_t) grow_bytes(x);
            return a <= room && !driver_oom ? true : cache->elastic_slots_after_shrink(keep_for(a)) >= cfloor;
        };
        if (!leaves_floor(c)) {
            // the most cells on the 256-cell grid that leave it, down to `min_cells`
            int64_t best = -1;
            if (min_cells > 0 && min_cells < c && leaves_floor(min_cells)) {
                best = min_cells;
                for (int64_t lo = min_cells/LLAMA_ELASTIC_KV_GRID + 1, hi = c/LLAMA_ELASTIC_KV_GRID; lo <= hi;) {
                    const int64_t mid = lo + (hi - lo)/2;
                    if (mid*LLAMA_ELASTIC_KV_GRID > min_cells && leaves_floor(mid*LLAMA_ELASTIC_KV_GRID)) {
                        best = mid*LLAMA_ELASTIC_KV_GRID;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
            }
            if (best < 0) {
                n_short++;
                const int64_t w = min_cells > 0 && min_cells < c ? min_cells : c;
                e = "elastic KV: " + std::to_string(w) + " cells of KV (+" + llama_elastic_mib((int64_t) grow_bytes(w)) +
                    " MiB) would take the expert cache below the " + std::to_string(cfloor) + " slots the next prompt " +
                    "chunk needs (" + std::to_string(cache->elastic_live()) + " now, " +
                    llama_elastic_mib(room) + " MiB free above the margin)";
                return false;
            }
            c   = best;
            add = (int64_t) grow_bytes(c);
        }
        // whole segments: everything not kept goes
        int64_t keep = keep_for(add);
        // when mapping hit the driver's OOM despite the free memory read, an extra slack is reclaimed if the floor allows
        const int64_t slack = std::max<int64_t>(g, 16LL << 20);
        if (driver_oom && keep >= slack) {
            const int64_t keep_slack = std::max<int64_t>(0, (keep - slack)/g*g);
            if (cache->elastic_slots_after_shrink(keep_slack) >= cfloor) {
                keep = keep_slack;
            }
        }
        const int64_t cache_before = (int64_t) cache->elastic_mapped();
        // a keep just past a whole segment's boundary would give nothing: one shrink at the nearest boundary below the
        // mapped end, when the floor allows it
        const int64_t cand = cache->elastic_seg_start_below(cache_before);
        if (keep > cand && cache->elastic_slots_after_shrink(cand) >= cfloor) {
            keep = cand;
        }
        if (keep >= cache_before) {
            return fail_room();
        }
        if (!cache->elastic_shrink(keep, e)) {
            return false;
        }
        if ((int64_t) cache->elastic_mapped() >= cache_before) {
            return fail_room();
        }
        driver_oom = false;
        room = this->room();
    }
    n_grows++;
    t_mapped = std::chrono::steady_clock::now();
    peak_cells = std::max(peak_cells, cells());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ms_moves += ms;
    LLAMA_ELASTIC_LOG("%s: elastic KV: %lld cells backed (+%.0f MiB, from %lld), the expert cache %lld -> %lld slots, in %.1f ms\n",
        __func__, (long long) cells(), ((int64_t) mapped_bytes() - kv_before)/1048576.0, (long long) had, (long long) before,
        (long long) (segmented ? cache->elastic_live() : 0), ms);
    return true;
}

bool llama_elastic_kv::release(int64_t keep, std::string & e) {
    const elastic_busy moving(busy);
    keep = std::min<int64_t>(std::max<int64_t>(keep, floor), max_cells);
    if (bytes_for(cells()) <= bytes_for(keep)) {
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (drain) {
        drain();
    }
    const bool segmented = cache != nullptr && cache->elastic();
    const int64_t before = segmented ? cache->elastic_live() : 0;
    const int64_t had    = cells();
    for (llama_kv_cache * kv : kvs) {
        if (!kv->get_elastic()->unmap(keep, e)) {
            e = "elastic KV: " + e;
            return false;
        }
    }
    if (!regrow(e)) {
        return false;
    }
    n_releases++;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ms_moves += ms;
    if (had != cells() || before != (segmented ? cache->elastic_live() : 0)) {
        LLAMA_ELASTIC_LOG("%s: elastic KV: %lld -> %lld cells backed, the expert cache %lld -> %lld slots, in %.1f ms\n", __func__,
            (long long) had, (long long) cells(), (long long) before, (long long) (segmented ? cache->elastic_live() : 0), ms);
    }
    return true;
}

bool llama_elastic_kv::regrow(std::string & e) {
    const elastic_busy moving(busy);
    if (hold || cache == nullptr || !cache->elastic() || cache->elastic_mapped() >= cache->elastic_full()) {
        return true;
    }
    if (room() <= 0) {
        return true;
    }
    if (!map_room(e)) {
        return false;
    }
    n_regrows++;
    return true;
}

// The room goes back to the cache in passes of 3/4 of what the device shows free above the reserve, the free memory
// read again after each pass once its refill landed: what a pass takes beyond the bytes it maps (the regrow of
// 2026-12-14 left the reserve 380 to 700 MiB short) comes out of the quarter left, never out of the reserve.
bool llama_elastic_kv::map_room(std::string & e, bool settling) {
    const int64_t least = std::max<int64_t>((int64_t) gran, 32ll << 20);
    for (int pass = 0; pass < 8; ++pass) {
#if defined(_WIN32)
        // Basalt's cache_regrow_side on a driver that pages device memory: the free-memory reading includes mappings
        // just made only a moment later (it waits 5 ms), and 64 MiB stay out of the regrow against that jitter
        const int64_t cushion = 64ll << 20;
        if (pass > 0 || mapped_recently()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
#else
        const int64_t cushion = 0;
#endif
        const int64_t r      = room() - cushion;
        const size_t  mapped = cache->elastic_mapped();
        const bool    more   = r >= least && mapped < cache->elastic_full();
        if (!more && !(settling && pass == 0)) {
            break;
        }
        // a settle's pass is the cache's settle: its tier and its warm start fill the slots a pass backs (the first
        // pass runs even with no room, for them); a regrow's pass refills what the slots held
        const size_t want = mapped + (more ? (size_t) (r - r/4) : 0);
        if (!(settling ? cache->elastic_settle(want, e) : cache->elastic_grow(want, e))) {
            return false;
        }
        if (cache->elastic_mapped() <= mapped) {
            break;
        }
        n_map_passes++;
        if (drain) {
            drain();
        }
    }
    return true;
}

bool llama_elastic_kv::settle(std::string & e) {
    const elastic_busy moving(busy);
    if (cache != nullptr && cache->elastic()) {
        const int64_t r = room();
        if (r < 0 && settled) {
            // what was allocated since the last settle took part of the reserve: the cache gives it back, down to its
            // floor (Basalt allocates everything before its cache takes the rest, so it never needs this)
            if (!give_to_reserve(e)) {
                return false;
            }
            if (room() < 0) {
                LLAMA_LOG_WARN("%s: elastic KV: %lld MiB of the %lld MiB margin are in use after the expert cache gave what "
                    "it can\n", __func__, (long long) (-room() >> 20), (long long) ((reserve + extra) >> 20));
            }
        } else {
            const int64_t before = cache->elastic_live();
            if (!map_room(e, true)) {
                return false;
            }
            // the slots mapped again are refilled, and what the refill allocates on the device comes out of the room
            // the free memory showed before it: the cache gives that back
            if (room() < 0) {
                const int64_t mapped    = (int64_t) cache->elastic_mapped();
                const int64_t grown     = cache->elastic_live();
                const int64_t short_mib = -room() >> 20;
                if (!give_to_reserve(e)) {
                    return false;
                }
                LLAMA_ELASTIC_LOG("%s: elastic KV: after its regrow (%lld -> %lld slots) the margin was %lld MiB short: "
                    "the expert cache gave %.0f MiB back, %lld slots now\n", __func__, (long long) before,
                    (long long) grown, (long long) short_mib, (mapped - (int64_t) cache->elastic_mapped())/1048576.0,
                    (long long) cache->elastic_live());
            }
        }
    }
    settled = true;
    hold    = false;
    owed    = false;
    const int64_t full = max_cells;
    const int64_t c    = ceiling();
    LLAMA_ELASTIC_LOG("%s: elastic KV: %lld cells backed (floor %lld, grow step %lld, -c %lld); about %lld cells fit before "
        "the expert cache reaches the %lld slots a prompt chunk needs (%lld at full context); %lld MiB margin kept free on the "
        "card (the device without its %lld MiB reserve)\n", __func__,
        (long long) cells(), (long long) floor, (long long) step, (long long) full, (long long) c,
        (long long) (cache != nullptr && cache->elastic() ? cache->elastic_floor() : 0), (long long) full,
        (long long) ((reserve + extra) >> 20), (long long) (card_reserve >> 20));
    return true;
}

int64_t llama_elastic_kv::cache_spare_granules() const {
    if (cache == nullptr || !cache->elastic()) {
        return 0;
    }
    const int64_t g      = (int64_t) std::max<size_t>(gran, 1);
    const int64_t mapped = (int64_t) cache->elastic_mapped();
    const int64_t cfloor = std::min<int64_t>(cache->elastic_floor(), cache->elastic_slots());
    int64_t lo = 0;
    int64_t hi = mapped/g;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1)/2;
        if (cache->elastic_slots_after_shrink(mapped - mid*g) >= cfloor) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

bool llama_elastic_kv::give_to_reserve(std::string & e, int64_t need) {
    const int64_t g      = (int64_t) std::max<size_t>(gran, 1);
    const int64_t cfloor = std::min<int64_t>(cache->elastic_floor(), cache->elastic_slots());
    bool drained = false;
    for (int i = 0; i < 16; ++i) {
#if defined(_WIN32)
        // Basalt's kv_fit_side on a driver that pages device memory: right after an unmapping the reading can still
        // be short, it is read again 5 ms later
        if (i > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
#endif
        const int64_t r = room() - need;
        if (r >= 0) {
            break;
        }
        const int64_t mapped = (int64_t) cache->elastic_mapped();
        int64_t keep = std::max<int64_t>(mapped - (-r + g - 1)/g*g, mapped - g*cache_spare_granules());
        // a segment longer than the cut (the arena's head segments) goes whole, else none of it would
        const int64_t cand = cache->elastic_seg_start_below(keep + 1);
        if (cand >= 0 && cand < keep && cache->elastic_slots_after_shrink(cand) >= cfloor) {
            keep = cand;
        }
        if (keep >= mapped) {
            break;
        }
        if (!drained && drain) {
            drain();
            drained = true;
        }
        if (!cache->elastic_shrink(keep, e)) {
            return false;
        }
        if ((int64_t) cache->elastic_mapped() >= mapped) {
            break;
        }
    }
    return true;
}

bool llama_elastic_kv::yield(std::string & e) {
    const elastic_busy moving(busy);
    hold = hold_on; // round M: until the settle after the allocations this yield is for
    const int64_t n = cache_spare_granules();
    if (n <= 0) {
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (drain) {
        drain();
    }
    const int64_t g      = (int64_t) std::max<size_t>(gran, 1);
    const int64_t before = cache->elastic_live();
    const int64_t mapped = (int64_t) cache->elastic_mapped();
    if (!cache->elastic_shrink(mapped - g*n, e)) {
        return false;
    }
    n_yields++;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    LLAMA_ELASTIC_LOG("%s: elastic KV: the expert cache yields %lld -> %lld slots (%.0f MiB) for the allocations that "
        "follow, in %.1f ms\n", __func__, (long long) before, (long long) cache->elastic_live(),
        (mapped - (int64_t) cache->elastic_mapped())/1048576.0, ms);
    return true;
}

bool llama_elastic_kv::guard(bool force, std::string & e) {
    const elastic_busy moving(busy);
    if (!settled || cache == nullptr || !cache->elastic()) {
        return true;
    }
    if (!force && ++guard_calls < LLAMA_ELASTIC_GUARD_EVERY) {
        return true;
    }
    guard_calls = 0;
    read_in_graph();
    const int64_t r = room();
    const int64_t g = (int64_t) std::max<size_t>(gran, 1);
    if (r < 0) {
        const int64_t mapped = (int64_t) cache->elastic_mapped();
        const int64_t keep   = std::max<int64_t>(mapped - (-r + g - 1)/g*g, mapped - g*cache_spare_granules());
        if (keep >= mapped) {
            if (!guard_short) {
                LLAMA_ELASTIC_LOG("guard: the card: %lld MiB free, %lld MiB below the %lld MiB margin, and the expert cache is "
                    "at its floor (%lld slots): nothing left to give\n", (long long) ((r + reserve + extra) >> 20),
                    (long long) (-r >> 20), (long long) ((reserve + extra) >> 20), (long long) cache->elastic_live());
                guard_short = true;
            }
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t before = cache->elastic_live();
        if (!give_to_reserve(e)) {
            return false;
        }
        n_guard_yields++;
        owed = true;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ms_moves += ms;
        LLAMA_ELASTIC_LOG("guard: the card: %lld MiB free, below the %lld MiB margin: the expert cache yields %lld -> %lld slots "
            "(%.0f MiB), %lld MiB free now, in %.1f ms\n", (long long) ((r + reserve + extra) >> 20), (long long) ((reserve + extra) >> 20),
            (long long) before, (long long) cache->elastic_live(), (mapped - (int64_t) cache->elastic_mapped())/1048576.0,
            (long long) ((room() + reserve + extra) >> 20), ms);
        return true;
    }
    return guard_regrow(r, e);
}

void llama_elastic_kv::read_in_graph() {
    // what the card let through inside graphs since the last check came out of the margin: the margin covers that
    // much from now on, and falls back a step after a while without any
    if (in_graph != nullptr) {
        const int64_t got = (int64_t) in_graph();
        if (got > 0) {
            in_graph_bytes += got;
            in_graph_most   = std::max(in_graph_most, got);
            quiet_checks    = 0;
            const int64_t want = std::min<int64_t>(got + (64ll << 20), 1024ll << 20);
            if (want > reserve) {
                LLAMA_ELASTIC_LOG("guard: %lld MiB were allocated inside graphs since the last check: the margin kept free "
                    "on the card goes %lld -> %lld MiB\n", (long long) (got >> 20), (long long) (reserve >> 20),
                    (long long) (want >> 20));
                reserve = want;
            }
        } else if (reserve > margin_base && ++quiet_checks >= 64) {
            quiet_checks = 0;
            reserve = std::max(margin_base, reserve - (32ll << 20));
        }
    }
}

// the guard's regrow (a prompt batch's reading, or a decode call's with LLAMA_ELASTIC_DECODE_SLICES=0): the whole room
// in map_room's passes
bool llama_elastic_kv::guard_regrow(int64_t r, std::string & e) {
    guard_short = false;
    // the room is back: only after the guard gave slots, and once it is past the hysteresis
    if (owed && !hold && r >= (LLAMA_ELASTIC_GUARD_HYST_MIB << 20) &&
        cache->elastic_mapped() < cache->elastic_full()) {
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t before = cache->elastic_live();
        const int64_t mapped = (int64_t) cache->elastic_mapped();
        if (!map_room(e)) {
            return false;
        }
        if ((int64_t) cache->elastic_mapped() <= mapped) {
            return true; // no whole segment fits the room: still owed, tried again at the next check
        }
        n_guard_regrows++;
        owed = false;
        const int64_t grown = cache->elastic_live();
        // as settle(): the slots mapped again are refilled, and what the refill allocates on the device comes out of
        // the room read before it; the cache gives that back now, not at the next check (round L review S2)
        char gave[96] = "";
        if (room() < 0) {
            const long long short_mib = (long long) (-room() >> 20);
            if (!give_to_reserve(e)) {
                return false;
            }
            snprintf(gave, sizeof(gave), ", the refill took %lld MiB of the margin: %lld slots kept", short_mib,
                (long long) cache->elastic_live());
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ms_moves += ms;
        LLAMA_ELASTIC_LOG("guard: the card: %lld MiB free, %lld MiB above the %lld MiB margin: the expert cache takes %lld -> "
            "%lld slots (%.0f MiB) back%s, in %.1f ms\n", (long long) ((r + reserve + extra) >> 20), (long long) (r >> 20),
            (long long) ((reserve + extra) >> 20), (long long) before, (long long) grown,
            ((int64_t) cache->elastic_mapped() - mapped)/1048576.0, gave, ms);
    }
    return true;
}

// fork (round M, decode speed): the guard on a decode call. The 512k job's decode steps (2026-12-20, fit_stack) spent
// 1.39 ms a call in it on average and 312 ms once: the prompt's whole regrow on the first decode call (map_room: up to
// 8 passes, 5 ms waits between them, a refill each) and, near the margin, give_to_reserve's cuts of 2 to 20 MiB with
// 5 ms re-reads (9 to 19 ms each). Here a call is a read (one NVML query, every LLAMA_ELASTIC_GUARD_EVERY calls when
// nothing is pending), one cut, or one slice; the re-read a cut or a slice needs is the next call's, a decode step
// later (the step's own work has landed then, and the driver's reading with it), never a wait on this one
bool llama_elastic_kv::decode_guard(std::string & e) {
    if (!decode_slices) {
        return guard(false, e);
    }
    const elastic_busy moving(busy);
    if (!settled || cache == nullptr || !cache->elastic()) {
        return true;
    }
    if (!regrow_due && !recheck && ++guard_calls < LLAMA_ELASTIC_GUARD_EVERY) {
        return true;
    }
    guard_calls = 0;
    recheck     = false;
    read_in_graph();
    const int64_t r = room();
    const int64_t g = (int64_t) std::max<size_t>(gran, 1);
    if (r < 0) {
        // the reserve first: one cut by the shortfall and the slack (a desktop that creeps by a few MiB takes a cut
        // every few hundred calls, not every 8), read again at the next call
        const int64_t mapped = (int64_t) cache->elastic_mapped();
        const int64_t cfloor = std::min<int64_t>(cache->elastic_floor(), cache->elastic_slots());
        int64_t keep = std::max<int64_t>(mapped - (-r + decode_slack + g - 1)/g*g, mapped - g*cache_spare_granules());
        const int64_t cand = cache->elastic_seg_start_below(keep + 1);
        if (cand >= 0 && cand < keep && cache->elastic_slots_after_shrink(cand) >= cfloor) {
            keep = cand;
        }
        if (keep >= mapped) {
            if (!guard_short) {
                LLAMA_ELASTIC_LOG("guard: the card: %lld MiB free, %lld MiB below the %lld MiB margin, and the expert cache is "
                    "at its floor (%lld slots): nothing left to give\n", (long long) ((r + reserve + extra) >> 20),
                    (long long) (-r >> 20), (long long) ((reserve + extra) >> 20), (long long) cache->elastic_live());
                guard_short = true;
            }
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t before = cache->elastic_live();
        if (drain) {
            drain();
        }
        if (!cache->elastic_shrink(keep, e)) {
            return false;
        }
        n_guard_yields++;
        n_decode_yields++;
        owed       = true;
        recheck    = true;
        regrow_due = false; // the room the slices were taking is gone; the guard's hysteresis decides when it is back
        if (regrow_n > 0 && regrow_prompt) {
            std::fprintf(stderr, "regrow: after the prompt the expert cache takes %lld -> %lld slots back (in %d slices, "
                "%.1f ms in all, ended by a cut)\n", (long long) regrow_live0, (long long) before, regrow_n, regrow_ms);
            std::fflush(stderr);
        }
        regrow_live0 = -1;
        regrow_n     = 0;
        regrow_ms    = 0.0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ms_moves += ms;
        decode_yield_max_ms = std::max(decode_yield_max_ms, ms);
        LLAMA_ELASTIC_LOG("guard: the card: %lld MiB free, below the %lld MiB margin: the expert cache yields %lld -> %lld slots "
            "(%.0f MiB) on a decode call, %lld MiB more than the shortfall, in %.1f ms (read again at the next call)\n",
            (long long) ((r + reserve + extra) >> 20), (long long) ((reserve + extra) >> 20), (long long) before,
            (long long) cache->elastic_live(), (mapped - (int64_t) cache->elastic_mapped())/1048576.0,
            (long long) (decode_slack >> 20), ms);
        return true;
    }
    guard_short = false;
    if (!regrow_due && owed && !hold && r >= (LLAMA_ELASTIC_GUARD_HYST_MIB << 20)) {
        regrow_due    = true; // the room is back past the hysteresis after a yield: the slices take it
        regrow_prompt = false;
    }
    const int64_t full   = (int64_t) cache->elastic_full();
    const int64_t mapped = (int64_t) cache->elastic_mapped();
    if (!regrow_due) {
        return true;
    }
    auto finish = [&]() {
        if (regrow_n > 0 && regrow_live0 >= 0) {
            if (regrow_prompt) {
                std::fprintf(stderr, "regrow: after the prompt the expert cache takes %lld -> %lld slots back (in %d slices "
                    "of at most %lld MiB over the decode calls, %.1f ms in all)\n", (long long) regrow_live0,
                    (long long) cache->elastic_live(), regrow_n, (long long) (slice_bytes >> 20), regrow_ms);
                std::fflush(stderr);
            } else {
                n_guard_regrows++;
                LLAMA_ELASTIC_LOG("guard: the card: %lld MiB free, %lld MiB above the %lld MiB margin: the expert cache takes "
                    "%lld -> %lld slots back (in %d slices over the decode calls, %.1f ms in all)\n",
                    (long long) ((r + reserve + extra) >> 20), (long long) (r >> 20), (long long) ((reserve + extra) >> 20),
                    (long long) regrow_live0, (long long) cache->elastic_live(), regrow_n, regrow_ms);
            }
            owed = false;
        }
        regrow_due   = false;
        regrow_live0 = -1;
        regrow_n     = 0;
        regrow_ms    = 0.0;
    };
    if (hold || mapped >= full) {
        finish();
        return true;
    }
    if (mapped_recently()) {
        recheck = true; // the KV mapped within 15 ms: the reading may not show it yet
        return true;
    }
#if defined(_WIN32)
    const int64_t cushion = 64ll << 20; // as map_room's, against the paging driver's jitter
#else
    const int64_t cushion = 0;
#endif
    const int64_t least = std::max<int64_t>((int64_t) gran, 32ll << 20);
    const int64_t avail = r - cushion;
    if (avail < least) {
        finish(); // the room above the margin is used (as map_room's last pass)
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (regrow_live0 < 0) {
        regrow_live0 = cache->elastic_live();
    }
    const int64_t pass = avail - avail/4; // map_room's 3/4: what a slice's refill takes beyond its bytes stays out of the margin
    if (!cache->elastic_grow((size_t) (mapped + std::min(pass, slice_bytes)), e)) {
        return false;
    }
    if ((int64_t) cache->elastic_mapped() <= mapped && pass > slice_bytes && !slice_whole) {
        regrow_idle = true; // LLAMA_ELASTIC_SLICE_WHOLE=0: the idle guard maps it
        finish();
        return true;
    }
    if ((int64_t) cache->elastic_mapped() <= mapped && pass > slice_bytes) {
        // the next segment is longer than a slice (the arena's head segments): it goes whole, as a regrow's pass did
        if (!cache->elastic_grow((size_t) (mapped + pass), e)) {
            return false;
        }
    }
    if ((int64_t) cache->elastic_mapped() <= mapped) {
        finish(); // no whole segment fits the room
        return true;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    n_slices++;
    slices_bytes += (int64_t) cache->elastic_mapped() - mapped;
    slice_max_ms  = std::max(slice_max_ms, ms);
    ms_moves     += ms;
    regrow_ms    += ms;
    regrow_n++;
    recheck = true; // the refill's allocations show at the next call's reading; a cut there if they took the margin
    if ((int64_t) cache->elastic_mapped() >= full) {
        finish();
    }
    return true;
}

bool llama_elastic_kv::make_room(size_t bytes, std::string & e) {
    // round M (the steal arm): the CUDA backend's second call, after the card refused: `bytes` is what the card is
    // short of; the cache gives it and the margin whatever room() says, down to its floor at most
    const bool forced = (bytes & LLAMA_ELASTIC_ROOM_FORCE) != 0;
    bytes &= ~LLAMA_ELASTIC_ROOM_FORCE;
    if (busy > 0 || !settled || cache == nullptr || !cache->elastic()) {
        return true;
    }
    const elastic_busy moving(busy);
    n_room_calls++;
    const int64_t r = room();
    if (forced) {
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t before = cache->elastic_live();
        const int64_t mapped = (int64_t) cache->elastic_mapped();
        if (!give_to_reserve(e, r + (int64_t) bytes + reserve + extra)) {
            return false;
        }
        const int64_t gave = mapped - (int64_t) cache->elastic_mapped();
        if (gave > 0) {
            n_room_yields++;
            room_given += gave;
            owed        = true;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ms_moves += ms;
        LLAMA_ELASTIC_LOG("alloc room: the card refused an allocation, %.0f MiB short: the expert cache yields %lld -> %lld "
            "slots (%.0f MiB)%s, %lld MiB free now, in %.1f ms\n", bytes/1048576.0, (long long) before,
            (long long) cache->elastic_live(), gave/1048576.0, gave > 0 ? "" : ", at its floor",
            (long long) ((room() + reserve + extra) >> 20), ms);
        return true;
    }
    if (r - (int64_t) bytes >= 0) {
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t before = cache->elastic_live();
    const int64_t mapped = (int64_t) cache->elastic_mapped();
    if (!give_to_reserve(e, (int64_t) bytes)) {
        return false;
    }
    const int64_t gave = mapped - (int64_t) cache->elastic_mapped();
    if (gave > 0) {
        n_room_yields++;
        room_given += gave;
        owed        = true;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ms_moves += ms;
    LLAMA_ELASTIC_LOG("alloc room: a device allocation of %.0f MiB with %lld MiB of the card free: the expert cache yields %lld -> "
        "%lld slots (%.0f MiB) first, %lld MiB free now, in %.1f ms\n", bytes/1048576.0, (long long) ((r + reserve + extra) >> 20),
        (long long) before, (long long) cache->elastic_live(), gave/1048576.0, (long long) ((room() + reserve + extra) >> 20), ms);
    return true;
}

bool llama_elastic_kv::give_all(const char * why, std::string & e) {
    give_all_last = 0;
    if (busy > 0 || !settled || cache == nullptr || !cache->elastic()) {
        return true;
    }
    const elastic_busy moving(busy);
    n_give_all_runs++;
    const int64_t n = cache_spare_granules();
    if (n <= 0) {
        LLAMA_ELASTIC_LOG("alloc room: %s: the expert cache is at its floor (%lld slots): nothing left to give\n", why,
            (long long) cache->elastic_live());
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (drain) {
        drain();
    }
    const int64_t g      = (int64_t) std::max<size_t>(gran, 1);
    const int64_t before = cache->elastic_live();
    const int64_t mapped = (int64_t) cache->elastic_mapped();
    if (!cache->elastic_shrink(mapped - g*n, e)) {
        return false;
    }
    give_all_last = mapped - (int64_t) cache->elastic_mapped();
    if (give_all_last > 0) {
        n_room_yields++;
        room_given += give_all_last;
        owed        = true;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ms_moves += ms;
    LLAMA_ELASTIC_LOG("alloc room: %s: the expert cache yields %lld -> %lld slots (%.0f MiB) down to its floor, %lld MiB "
        "of the card free now, and the allocation runs again, in %.1f ms\n", why, (long long) before,
        (long long) cache->elastic_live(), give_all_last/1048576.0, (long long) ((room() + reserve + extra) >> 20), ms);
    return true;
}

bool llama_elastic_kv::graph_guard(size_t need, std::string & e) {
    if (busy > 0 || !settled || cache == nullptr || !cache->elastic()) {
        return true;
    }
    const elastic_busy moving(busy);
    n_graph_checks++;
    const int64_t r = room() - (int64_t) need;
    if (r >= 0) {
        return true;
    }
    const int64_t g      = (int64_t) std::max<size_t>(gran, 1);
    const int64_t mapped = (int64_t) cache->elastic_mapped();
    const int64_t cfloor = std::min<int64_t>(cache->elastic_floor(), cache->elastic_slots());
    int64_t keep = std::max<int64_t>(mapped - (-r + g - 1)/g*g, mapped - g*cache_spare_granules());
    // a segment longer than the cut (the arena's head segments) goes whole, else none of it would (give_to_reserve)
    const int64_t cand = cache->elastic_seg_start_below(keep + 1);
    if (cand >= 0 && cand < keep && cache->elastic_slots_after_shrink(cand) >= cfloor) {
        keep = cand;
    }
    if (keep >= mapped) {
        n_graph_short++;
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t before = cache->elastic_live();
    int64_t gave = 0, safe = 0;
    if (!cache->elastic_shrink_in_graph(keep, gave, safe, e)) {
        return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (gave <= 0) {
        n_graph_short++;
        if ((n_graph_short & (n_graph_short - 1)) != 0) {
            return true; // logged at the 1st, 2nd, 4th, ... time
        }
        LLAMA_ELASTIC_LOG("graph guard: the card: %lld MiB free inside a graph, below the %lld MiB margin: nothing the "
            "rest of the graph does not read to give (the first %lld slots are free to go), %.1f ms\n",
            (long long) ((r + reserve + extra) >> 20), (long long) ((reserve + extra) >> 20), (long long) safe, ms);
        return true;
    }
    n_graph_gave++;
    graph_given += gave;
    owed = true;
    ms_moves += ms;
    LLAMA_ELASTIC_LOG("graph guard: the card: %lld MiB free inside a graph, below the %lld MiB margin: the expert cache "
        "yields %lld -> %lld slots (%.0f MiB) the rest of the graph does not read, %lld MiB free now, in %.1f ms\n",
        (long long) ((r + reserve + extra) >> 20), (long long) ((reserve + extra) >> 20), (long long) before,
        (long long) cache->elastic_live(), gave/1048576.0, (long long) ((room() + reserve + extra) >> 20), ms);
    return true;
}

int64_t llama_elastic_kv::ceiling() const {
    // kv_ceiling_side: the free VRAM above the reserve, plus what the cache's segments down to its floor pay for
    int64_t spare = room();
    if (cache != nullptr && cache->elastic()) {
        spare += (int64_t) std::max<size_t>(gran, 1)*cache_spare_granules();
    }
    spare = std::max<int64_t>(0, spare);
    // kv_ceiling for one session
    int64_t best = std::min(cells(), max_cells);
    for (int64_t lo = best/LLAMA_ELASTIC_KV_GRID + 1, hi = (max_cells + LLAMA_ELASTIC_KV_GRID - 1)/LLAMA_ELASTIC_KV_GRID; lo <= hi;) {
        const int64_t mid = lo + (hi - lo)/2;
        const int64_t c   = std::min<int64_t>(mid*LLAMA_ELASTIC_KV_GRID, max_cells);
        if ((int64_t) grow_bytes(c) <= spare) {
            best = c;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

void llama_elastic_kv::log_stats() const {
    LLAMA_ELASTIC_LOG("llama_elastic_kv: %llu grows, %llu releases, %llu cache regrows, %llu refused, %llu yields, %llu "
        "guard yields, %llu guard regrows, %llu allocation room checks (%llu yields, %.0f MiB), peak %lld cells, %.1f ms "
        "moving; %lld MiB allocated inside graphs (the most between two checks %lld MiB), margin %lld MiB\n",
        (unsigned long long) n_grows,
        (unsigned long long) n_releases, (unsigned long long) n_regrows, (unsigned long long) n_short,
        (unsigned long long) n_yields, (unsigned long long) n_guard_yields, (unsigned long long) n_guard_regrows,
        (unsigned long long) n_room_calls, (unsigned long long) n_room_yields, room_given/1048576.0, (long long) peak_cells,
        ms_moves, (long long) (in_graph_bytes >> 20), (long long) (in_graph_most >> 20), (long long) ((reserve + extra) >> 20));
    log_totals();
}

void llama_elastic_kv::log_totals() const {
    if (decode_slices) {
        LLAMA_ELASTIC_LOG("llama_elastic_kv: decode calls (LLAMA_ELASTIC_DECODE_SLICES): %llu slices taken back (%.0f MiB, "
            "the longest %.1f ms), %llu one-cut yields (the longest %.1f ms)\n", (unsigned long long) n_slices,
            slices_bytes/1048576.0, slice_max_ms, (unsigned long long) n_decode_yields, decode_yield_max_ms);
    }
    if (n_idle > 0) {
        LLAMA_ELASTIC_LOG("llama_elastic: idle guard: %llu readings, %llu gave back, %llu took back\n",
            (unsigned long long) n_idle, (unsigned long long) n_idle_yields, (unsigned long long) n_idle_regrows);
    }
}
