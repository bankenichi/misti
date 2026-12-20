// Round M of the Basalt port (the decode step): what a decode call does on the host before its graph runs. Basalt
// (v0.7.2, https://github.com/jesdga95/basalt, MIT License, see licenses/LICENSE-basalt) records one CUDA graph per
// verify window size and replays it with new inputs (src/models/qwen4exp/decode/verify/capture.cpp, execution.cpp);
// its kernels read the KV lengths at run time, so a window's graph stays valid as the context grows and is recaptured
// only when its session changes. Written for the fork by an AI agent (Claude Opus 5.5).
#pragma once

#include <cstdint>

// LLAMA_DECODE_KV_GRID=N (cells; 0 or unset: off; rounded up to a multiple of 256). ggml's graphs carry the KV
// lengths in their shapes, padded to 256 cells (llama_kv_cache::get_n_kv, the k-pool count of qwen4exp's sparse
// attention to 64 pools), so every 256 cells of growth fails each kept graph's reuse check: the graph is built again,
// allocated, and captured again by the CUDA backend. With the switch, a decode-sized ubatch (at most
// LLAMA_DECODE_KV_GRID_TOKENS tokens) pads them to N cells instead: n_kv and the kv rows of every KV cache context, and
// the k-pool count to N / kpool pools. Never past the cells the cache has backed (an elastic KV's mapped cells) nor
// its size, never below the 256-cell pad. The cells past those in use are masked exactly as the 256-cell pad's are.
constexpr uint32_t LLAMA_DECODE_KV_GRID_TOKENS = 16;

// the grid for a ubatch of n_tokens tokens: 0 when the switch is off or the ubatch is larger than a decode's
uint32_t llama_decode_kv_grid(uint32_t n_tokens);

// n (already padded to 256) rounded up to the grid g, at most cap, never below n
uint32_t llama_decode_kv_grid_pad(uint32_t n, uint32_t g, uint32_t cap);

// counts a decode ubatch's KV length for the cache `owner`: a use, and a step when the length differs from that
// cache's last one (a step is when the graphs that read the cache are built again); prints the counter line at the
// 1st, 2nd, 4th, ... step
void llama_decode_kv_grid_count(const void * owner, uint32_t n_kv);

// the switch's ON / OFF line, once per process (each context calls it at load)
void llama_decode_step_announce();

// the counter lines (a context's destructor: at_exit)
void llama_decode_step_report(bool at_exit);
