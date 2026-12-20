#pragma once

// MUL_MAT of FP8 E4M3 weights at decode widths on Basalt's window_gemm (basalt/src/kernels/cuda/window_gemm*.cu, a
// target of Basalt's shared layer): the matrix read once at memory speed for up to 16 activation rows, bf16 activations,
// fp32 sums, the weight scale (one per tensor or one per row, src[2]) folded into the product. Only where Basalt's
// targets are built (GGML_CUDA_BASALT) and the device is one they are built for.

#include "common.cuh"

// Basalt's shared kernels on this device: built for its compute capability, and not turned off by GGML_CUDA_BASALT_OFF
// (a comma-separated list of mechanisms, or "all"; `name` is one mechanism, e.g. "wgemm").
bool ggml_cuda_basalt_on(int cc, const char * name);

// Whether GGML_CUDA_BASALT_OFF names this mechanism (or "all"), for the fork's additions on Basalt's frame that do not
// need Basalt's targets and run on any NVIDIA device with dp4a.
bool ggml_cuda_basalt_named_off(const char * name);

// A mechanism that is off unless named in GGML_CUDA_BASALT_ON (a comma-separated list): one measured slower than the
// kernel it would replace, kept for comparison. Also needs ggml_cuda_basalt_on(cc, name).
bool ggml_cuda_basalt_opt_in(int cc, const char * name);

// GGML_CUDA_BASALT_LOG=1: each mechanism says once, on stderr, that it runs and on what (stderr because the tools'
// log levels may hide ggml's info lines, llama-server's among them). printf-style; `name` the mechanism.
void ggml_cuda_basalt_log_once(const char * name, const char * fmt, ...);

// Round L (the prefill ledger's rows, 2026-12-14): one opt-in switch a row, named in GGML_CUDA_BASALT_ON and decided
// only through ggml_cuda_basalt_sw_on (one owner). Its decision is on stderr when a CUDA backend starts (ON, or OFF
// with the reason it cannot run here), whatever GGML_CUDA_BASALT_LOG says; its uses are counted, with a line at the
// 1st, 2nd, 4th, 8th ... use (a server's log shows the count without a clean exit) and the totals at exit.
enum ggml_cuda_basalt_sw {
    GGML_CUDA_BASALT_SW_Q8PROMPT, // row 1: the int8 projections of a prompt on Basalt's per-32 Q8 GEMM
    GGML_CUDA_BASALT_SW_QSAUNION, // row 2: QSA prompt attention on Basalt's block-union kernel (basalt-qsa.cu)
    GGML_CUDA_BASALT_SW_HCPROMPT, // row 3: the prompt's hyper-connection reads with the residual in BF16 (basalt-hc.cu)
    GGML_CUDA_BASALT_SW_QSAROWS,  // round M: the cell-ids QSA attention on the block-union kernel, q8_0 read in place (basalt-qsa-rows.cu)
    GGML_CUDA_BASALT_SW_QSADEC,   // round M: the cell-ids QSA attention of a decode or verify window on Basalt's verify kernel (basalt-qsa-dec.cu)
    GGML_CUDA_BASALT_SW_PLEPROMPT, // round M: a prompt's PLE block after its projections on Basalt's batch PLE kernels (basalt-ple.cu)
    GGML_CUDA_BASALT_SW_GDNREPLAY, // round M: gdnprompt's chain in the replay graph a drafter forces (basalt-gdn.cu)
    GGML_CUDA_BASALT_SW_GDNREPLAYCUT, // round M: gdnreplay's generic conv and k norm on the stored tokens only (basalt-gdn.cu)
    GGML_CUDA_BASALT_SW_SHEXPADD, // round M: the gated shared expert's MUL and its ADD to the routed sum in one launch (fusion.cu)
    GGML_CUDA_BASALT_SW_COUNT,
};

// Round L, row 2 (basalt-qsa.cu): a FLASH_ATTN_EXT whose mask is a QSA selection (a TOP_K_MASK over a zero mask) on
// Basalt's block-union prompt attention, when qsaunion is on and the node has the kernel's shapes. False: the node is
// not taken (nothing launched) and ggml-cuda's FlashAttention runs it.
bool ggml_cuda_basalt_qsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Round M (basalt-qsa-rows.cu): a FLASH_ATTN_EXT over per-query cell lists (ggml_flash_attn_ext_rows) on Basalt's
// block-union prompt kernel with q8_0 K and V read in place, when qsarows is on and the node has the kernel's shapes.
// False: nothing launched, ggml-cuda's FlashAttention runs the node.
bool ggml_cuda_basalt_qsa_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Round M, the decode step (basalt-qsa-dec.cu): a FLASH_ATTN_EXT over per-query cell lists of 1 to 16 queries (a decode
// or verify window) on Basalt's verify attention (qsa_dec_attn's 8-head tensor-core kernel and its merge) with q8_0 K
// and V read in place, when qsadec is on and the node has the kernel's shapes. False: nothing launched.
bool ggml_cuda_basalt_qsa_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Round M (basalt-qsa-select.cu): GGML_OP_QSA_SELECT on Basalt's prompt selection (qsa_block_scores_bf16,
// qsa_block_topk_part), and its mask form. The op exists only where the context's switch builds it (LLAMA_QSA_SELECT).
// The first support check on a device prints "ggml_cuda_basalt: qsaselect ON on device D: ..." or "OFF ... (reason)".
bool ggml_cuda_basalt_qsa_select_supported(const ggml_tensor * op, int device);
void ggml_cuda_basalt_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Round M (basalt-ple.cu): the internal op ggml_internal_ple_post on Basalt's batch PLE kernels (opt-in pleprompt).
bool ggml_cuda_basalt_ple_supported(const ggml_tensor * op);
void ggml_cuda_basalt_ple(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_basalt_sw_on(int cc, ggml_cuda_basalt_sw sw);

// a use of the switch: `items` what it ran on (the columns of a product, ...)
void ggml_cuda_basalt_sw_use(ggml_cuda_basalt_sw sw, int64_t items);

// the decisions of the switches named in GGML_CUDA_BASALT_ON, once per device (ggml_backend_cuda_init)
void ggml_cuda_basalt_sw_announce(int device);

bool ggml_cuda_basalt_wgemm_supported(const ggml_tensor * op, int cc);

void ggml_cuda_basalt_wgemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Round K2: MUL_MAT of FP8 E4M3 weights at prompt widths (more than window_gemm's 16 columns) on Basalt's prompt GEMM
// (basalt/src/prefill/fp8_gemm.cu, W8A8 on the FP8 tensor cores): src1 rounded to E4M3 with one scale a row (amax / 448),
// one weight scale for the matrix (or none) folded in; rows a multiple of 128, K of 64. A weight scale per row (a pack's
// FP8 projections) is not folded: returns false, and the caller applies it to the output as for ggml-cuda's kernels.
// GGML_CUDA_BASALT_OFF=fp8prompt keeps ggml-cuda's path (src1 rounded to E4M3 under one scale for the tensor).
bool ggml_cuda_basalt_fp8_prompt_supported(const ggml_tensor * op, int cc);

bool ggml_cuda_basalt_fp8_prompt(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
