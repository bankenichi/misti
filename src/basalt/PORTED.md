# Code ported from Basalt

Basalt (https://github.com/jesdga95/basalt) is an MIT-licensed inference engine by Jesús Gulfo; its licence is in
`licenses/LICENSE-basalt`. The fork takes Basalt's mechanisms into its own llama/ggml path, so other models use them
too. The files below are Basalt's code, carried over with their upstream paths under `src/basalt/`. Each one starts with
a provenance header that names the upstream file, the commit and the changes made. Glue that fits them into the fork
lives outside this directory and is written new.

Upstream: Basalt v0.7.2, commit `c696074aa19b348df8efcdf2ce5da31f3a61293e`.

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/core/model_format.hpp` | `include/basalt/core/model_format.hpp` | none |
| `include/basalt/core/model_file.hpp` | `include/basalt/core/model_file.hpp` | `ModelFile::register_gguf_view` left out, with the comment paragraph about it (the fork builds a `gguf_context` instead: `src/llama-basalt.cpp`); `parse_json` and `ModelFile::load_meta` take how many array items to keep (default as in Basalt) |
| `src/core/model_file.cpp` | `src/core/model_file.cpp` | `register_gguf_view` and its helper `meta_value` left out, with their include; `parse_json` and `load_meta` take how many array items to keep, so the fork reads the whole tokenizer arrays |
| `include/basalt/platform/file.hpp` | `include/basalt/platform/file.hpp` | none |
| `src/platform/file.cpp` | `src/platform/file.cpp` | none |
| `include/basalt/platform/win.hpp` | `include/basalt/platform/win.hpp` | none |
| `include/basalt/platform/memory.hpp` | `include/basalt/platform/memory.hpp` | only `alloc_aligned`, `free_aligned`, `lock_resident` and `unlock_resident` (the last two in round A step 3) |
| `src/platform/memory.cpp` | `src/platform/memory.cpp` | only `alloc_aligned`, `free_aligned`, `lock_resident` and `unlock_resident` with `enable_privilege` (the last three in round A step 3); on Windows `lock_resident` adds its 512 MiB margin to the working-set minimum once, not on every call (a caller locking 120 regions raised a hard minimum of 60 GiB), and `unlock_resident` lowers the minimum by the region again (a second context in the process locked on top of the first one's minimum) |

Round A step 3, the CPU expert pool and its kernels (Basalt's `kernels_cpu` and `ggml_quants` targets), with the
platform and instrumentation headers they include:

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/core/progress.hpp` | `include/basalt/core/progress.hpp` | none |
| `include/basalt/core/trace.hpp` | `include/basalt/core/trace.hpp` | none |
| `include/basalt/core/trace_ring.hpp` | `include/basalt/core/trace_ring.hpp` | none |
| `include/basalt/core/window_clock.hpp` | `include/basalt/core/window_clock.hpp` | none |
| `include/basalt/core/window_parts.hpp` | `include/basalt/core/window_parts.hpp` | none |
| `include/basalt/ggml/ggml.h` | `include/basalt/ggml/ggml.h` | every function this extracted ggml defines with external linkage is renamed with a basalt_ prefix (a block of macros after the include guard), so that it links beside the fork's own ggml, whose functions have the same names |
| `include/basalt/ggml/ggml_common.h` | `include/basalt/ggml/ggml_common.h` | none |
| `include/basalt/kernels/cpu/cpu_quota.hpp` | `include/basalt/kernels/cpu/cpu_quota.hpp` | none |
| `include/basalt/kernels/cpu/exl3_cpu.hpp` | `include/basalt/kernels/cpu/exl3_cpu.hpp` | none |
| `include/basalt/kernels/cpu/expert.hpp` | `include/basalt/kernels/cpu/expert.hpp` | none |
| `include/basalt/kernels/cpu/expert_layout.hpp` | `include/basalt/kernels/cpu/expert_layout.hpp` | none |
| `include/basalt/kernels/cpu/iq1_avx2.hpp` | `include/basalt/kernels/cpu/iq1_avx2.hpp` | none |
| `include/basalt/kernels/cpu/iq_avx2.hpp` | `include/basalt/kernels/cpu/iq_avx2.hpp` | none |
| `include/basalt/kernels/cpu/iq_avx512.hpp` | `include/basalt/kernels/cpu/iq_avx512.hpp` | none |
| `include/basalt/kernels/cpu/kq_avx1.hpp` | `include/basalt/kernels/cpu/kq_avx1.hpp` | none |
| `include/basalt/kernels/cpu/kq_avx2.hpp` | `include/basalt/kernels/cpu/kq_avx2.hpp` | none |
| `include/basalt/kernels/cpu/mxfp4_avx2.hpp` | `include/basalt/kernels/cpu/mxfp4_avx2.hpp` | none |
| `include/basalt/kernels/cpu/mxfp4_avx512.hpp` | `include/basalt/kernels/cpu/mxfp4_avx512.hpp` | none |
| `include/basalt/kernels/cpu/native_expert.hpp` | `include/basalt/kernels/cpu/native_expert.hpp` | none |
| `include/basalt/kernels/cpu/neon.hpp` | `include/basalt/kernels/cpu/neon.hpp` | none |
| `include/basalt/kernels/cpu/nvfp4_avx2.hpp` | `include/basalt/kernels/cpu/nvfp4_avx2.hpp` | none |
| `include/basalt/kernels/cpu/nvfp4_avx512.hpp` | `include/basalt/kernels/cpu/nvfp4_avx512.hpp` | none |
| `include/basalt/kernels/cpu/pool.hpp` | `include/basalt/kernels/cpu/pool.hpp` | none |
| `include/basalt/kernels/cpu/swiglu.hpp` | `include/basalt/kernels/cpu/swiglu.hpp` | none |
| `include/basalt/kernels/f16_bits.hpp` | `include/basalt/kernels/f16_bits.hpp` | none |
| `include/basalt/log.hpp` | `include/basalt/log.hpp` | none |
| `include/basalt/platform/compiler.hpp` | `include/basalt/platform/compiler.hpp` | none |
| `include/basalt/platform/cpu.hpp` | `include/basalt/platform/cpu.hpp` | none |
| `include/basalt/platform/format_check.hpp` | `include/basalt/platform/format_check.hpp` | none |
| `include/basalt/platform/process.hpp` | `include/basalt/platform/process.hpp` | none |
| `include/basalt/platform/system.hpp` | `include/basalt/platform/system.hpp` | none |
| `src/kernels/cpu/cpu_quota.cpp` | `src/kernels/cpu/cpu_quota.cpp` | none |
| `src/kernels/cpu/exl3_avx2.cpp` | `src/kernels/cpu/exl3_avx2.cpp` | none |
| `src/kernels/cpu/exl3_avx2_tables.hpp` | `src/kernels/cpu/exl3_avx2_tables.hpp` | none |
| `src/kernels/cpu/exl3_avx512.cpp` | `src/kernels/cpu/exl3_avx512.cpp` | none |
| `src/kernels/cpu/exl3_avx512_tables.hpp` | `src/kernels/cpu/exl3_avx512_tables.hpp` | none |
| `src/kernels/cpu/exl3_cpu.cpp` | `src/kernels/cpu/exl3_cpu.cpp` | none |
| `src/kernels/cpu/expert.cpp` | `src/kernels/cpu/expert.cpp` | none |
| `src/kernels/cpu/expert_layout.cpp` | `src/kernels/cpu/expert_layout.cpp` | none |
| `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp` | `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp` | none |
| `src/kernels/cpu/ggml/ggml_cpu_dots.c` | `src/kernels/cpu/ggml/ggml_cpu_dots.c` | none |
| `src/kernels/cpu/ggml/ggml_impl.h` | `src/kernels/cpu/ggml/ggml_impl.h` | none |
| `src/kernels/cpu/ggml/ggml_quants.c` | `src/kernels/cpu/ggml/ggml_quants.c` | none |
| `src/kernels/cpu/iq1_avx2.cpp` | `src/kernels/cpu/iq1_avx2.cpp` | none |
| `src/kernels/cpu/iq1_avx2_rows.inc` | `src/kernels/cpu/iq1_avx2_rows.inc` | none |
| `src/kernels/cpu/iq1_avx2_vnni.cpp` | `src/kernels/cpu/iq1_avx2_vnni.cpp` | none |
| `src/kernels/cpu/iq_avx2.cpp` | `src/kernels/cpu/iq_avx2.cpp` | none |
| `src/kernels/cpu/iq_avx2_rows.inc` | `src/kernels/cpu/iq_avx2_rows.inc` | none |
| `src/kernels/cpu/iq_avx2_vnni.cpp` | `src/kernels/cpu/iq_avx2_vnni.cpp` | none |
| `src/kernels/cpu/iq_avx512.cpp` | `src/kernels/cpu/iq_avx512.cpp` | none |
| `src/kernels/cpu/kq_avx1.cpp` | `src/kernels/cpu/kq_avx1.cpp` | none |
| `src/kernels/cpu/kq_avx2.cpp` | `src/kernels/cpu/kq_avx2.cpp` | none |
| `src/kernels/cpu/mxfp4_avx2.cpp` | `src/kernels/cpu/mxfp4_avx2.cpp` | none |
| `src/kernels/cpu/mxfp4_avx2_rows.inc` | `src/kernels/cpu/mxfp4_avx2_rows.inc` | none |
| `src/kernels/cpu/mxfp4_avx2_vnni.cpp` | `src/kernels/cpu/mxfp4_avx2_vnni.cpp` | none |
| `src/kernels/cpu/mxfp4_avx512.cpp` | `src/kernels/cpu/mxfp4_avx512.cpp` | none |
| `src/kernels/cpu/native_expert.cpp` | `src/kernels/cpu/native_expert.cpp` | none |
| `src/kernels/cpu/nvfp4_avx2.cpp` | `src/kernels/cpu/nvfp4_avx2.cpp` | none |
| `src/kernels/cpu/nvfp4_avx2_dpbusd.cpp` | `src/kernels/cpu/nvfp4_avx2_dpbusd.cpp` | none |
| `src/kernels/cpu/nvfp4_avx2_rows.inc` | `src/kernels/cpu/nvfp4_avx2_rows.inc` | none |
| `src/kernels/cpu/nvfp4_avx2_vnni.cpp` | `src/kernels/cpu/nvfp4_avx2_vnni.cpp` | none |
| `src/kernels/cpu/nvfp4_avx512.cpp` | `src/kernels/cpu/nvfp4_avx512.cpp` | none |
| `src/kernels/cpu/pool.cpp` | `src/kernels/cpu/pool.cpp` | none |
| `src/kernels/cpu/q2_avx2.cpp` | `src/kernels/cpu/q2_avx2.cpp` | none |
| `src/kernels/cpu/q2_avx2_rows.inc` | `src/kernels/cpu/q2_avx2_rows.inc` | none |
| `src/kernels/cpu/q2_avx2_vnni.cpp` | `src/kernels/cpu/q2_avx2_vnni.cpp` | none |
| `src/kernels/cpu/stq_pair_avx2.cpp` | `src/kernels/cpu/stq_pair_avx2.cpp` | none |
| `src/kernels/cpu/stq_pair_avx2_vnni.cpp` | `src/kernels/cpu/stq_pair_avx2_vnni.cpp` | none |
| `src/kernels/cpu/stq_pair_avx512.cpp` | `src/kernels/cpu/stq_pair_avx512.cpp` | none |
| `src/kernels/cpu/stq_pair_cpu.cpp` | `src/kernels/cpu/stq_pair_cpu.cpp` | none |
| `src/platform/affinity_linux.hpp` | `src/platform/affinity_linux.hpp` | none |
| `src/platform/cpu.cpp` | `src/platform/cpu.cpp` | none |
| `src/platform/process.cpp` | `src/platform/process.cpp` | none |
| `src/platform/system.cpp` | `src/platform/system.cpp` | none |

Round A step 3, the doorbell between the GPU and the host thread that computes the experts in host memory. This file
lives with the CUDA backend, so its path is outside `src/basalt/`:

| Fork file | Basalt file | Changes |
|---|---|---|
| `ggml/src/ggml-cuda/basalt/doorbell.cuh` | `include/basalt/kernels/doorbell.cuh`, with `spin_pause` from `include/basalt/kernels/dp4a.hpp` | `spin_pause` defined in the file instead of including `dp4a.hpp`; it pauses only on sm_70 and newer, where `__nanosleep` exists |

Round A step 4, prefill streaming. The ring, the issuer thread and the resident skip are adapted into the fork's
expert cache (`src/llama-moe-cache.cpp`, marked there), because they work on the cache's slots rather than on Basalt's
own buffers. Two pieces are carried over as they are: the chunk size from which a prompt chunk streams every expert,
and the function that scales it with the link speed.

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/models/qwen4exp/prefill/prefill.hpp` | `include/basalt/models/qwen4exp/prefill/prefill.hpp` | only the three `kStreamAllMin*` constants of `class Prefill`, in a struct; the rest of the class is Basalt's prefill engine and is not ported |
| `src/models/qwen4exp/load/helpers.hpp` | `src/models/qwen4exp/load/helpers.hpp` | only `stream_all_min_for_gbps` and (round K3, D1a) `adapt_swaps_for_gbps` |
| `src/models/qwen4exp/load/helpers.cpp` | `src/models/qwen4exp/load/helpers.cpp` | only `stream_all_min_for_gbps` and (round K3, D1a) `adapt_swaps_for_gbps`, with their comments |

Round K1, Basalt's decode kernels inside ggml-cuda. ggml does not include from `src/`, so these files keep Basalt's paths
under `ggml/src/ggml-cuda/basalt/` (`include/` and `src/`); `log.hpp` and `format_check.hpp` there are copies of the
files above.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `include/basalt/kernels/pdl.hpp` | `include/basalt/kernels/pdl.hpp` | none |
| `include/basalt/log.hpp` | `include/basalt/log.hpp` | none |
| `include/basalt/platform/format_check.hpp` | `include/basalt/platform/format_check.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/dense_tc.hpp` | `include/basalt/models/qwen4exp/kernels/dense_tc.hpp` | `dense_sk` takes optional row-scale pointers (default null: the scales right after the codes, as in Basalt) |
| `src/models/qwen4exp/kernels/dense_sk.cu` | `src/models/qwen4exp/kernels/dense_sk.cu` | the kernels take the optional row-scale pointers; the unused include of `native_mmvq.hpp` left out; the dp4a tile kernel traps below sm_61 and the tensor-core form below sm_80 (guards only; the glue does not launch them there) |

Round K0, Basalt's shared CUDA kernel layer: the sources of its targets `kernels`, `kernels_tile`, `mmq`,
`prefill_fp8`, `fp8_tma`, `window_gemm`, `prefill_fp4`, `prefill_mxfp8`, `prefill_i8` and `prefill_q8`, with every
header they include. They are under `ggml/src/ggml-cuda/basalt/` at Basalt's paths, next to the K1 files above.
Every file compiled unchanged; three have since changed: `src/kernels/cuda/iq_kernels.cu`, for the fork's own weight
types (below), and `include/basalt/prefill/moe_fp4.hpp` with `src/prefill/moe_fp4.cu`, for the order of the prompt
experts' output rows (round K2). Basalt's third-party notices for these files (ggml and llama.cpp, Infernix, ninfer,
ingine-batch, ExLlamaV3, sushi) are in `licenses/THIRD_PARTY_LICENSES-basalt`, Basalt's own file; each file's header
names the projects it credits.

`ggml/src/ggml-cuda/basalt/CMakeLists.txt` builds them as Basalt's targets (names prefixed `ggml-basalt-`), with
Basalt's sources, architectures (`12X-real`, or `12Xa-real` for the block-scaled and TMA forms) and per-file flags
(`--use_fast_math` where Basalt sets it, `--extended-lambda` and `/bigobj` for `mmq`), as C++20. They are built only
with CUDA 13.0 or newer and a compute capability 12.0 or 12.1 among the build's architectures, as Basalt requires.
Otherwise they are absent and ggml-cuda keeps its own kernels.

What the targets need from outside Basalt's kernel layer, and the glue that supplies it:

| Need | Used by | Glue |
|---|---|---|
| `basalt::core::plan_sms` (Basalt's `src/core/device.cu`, with `plan_sms_device`) | `mmq` (`mmq_host.cu`, the stream-k split) | `glue/core.cu`: the two functions, copied unchanged from Basalt's `device.cu` |
| `ggml_type_size`, `ggml_blck_size`, `ggml_type_name` | `mmq` | the fork's `ggml-base`; the type ids and block sizes of every type `mmq` instantiates equal the fork's |
| Basalt's core headers `device.hpp` and `on_device.hpp` (`mmq_host.cu`), `diag.hpp` (`iq_kernels.cu`, `sampler.cu`) | `mmq`, `kernels` | none: header-only apart from `plan_sms`; they are among the files below |
| the CUDA runtime | all | ggml-cuda's own (the targets link none) |

Names shared with ggml-cuda: Basalt's `mmq` keeps ggml-cuda's names for its host helpers and their types
(`ggml_cuda_info`, `ggml_cuda_error`, `ggml_cuda_get_device`, `ggml_cuda_func_load`, `ggml_cuda_device_info`,
`ggml_cuda_pool`, `ggml_cuda_pool_alloc`, `ggml_backend_cuda_context`, `ggml_cuda_mmq_config`), with other layouts.
The `mmq` target is compiled with a `basalt_` prefix on these names (compile definitions in the CMake file), so neither
a duplicate function nor an inline member or vtable of the same name is merged with ggml-cuda's at the link. The list
is every global symbol both define, read from the built objects. The symbols both still define come from the same
headers on both sides: the C runtime, the CUDA toolkit (CUB, NVTX, libcu++), and the Basalt headers ggml-cuda already
includes for K1 (`log.hpp`, `pdl.hpp`). A link check (`--target ggml-basalt-link-check`, not in the default build)
links every object of every target into one program with the glue, ggml-base and the CUDA runtime: it links, so no
other symbol from Basalt's core is needed.

Left out: `src/ngram/ple_reader.cpp`, the one host source of Basalt's `kernels` target that reads Basalt's own model
files; the fork reads its models its own way.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `include/basalt/core/device.hpp` | `include/basalt/core/device.hpp` | none |
| `include/basalt/core/diag.hpp` | `include/basalt/core/diag.hpp` | none |
| `include/basalt/core/on_device.hpp` | `include/basalt/core/on_device.hpp` | none |
| `include/basalt/ggml/ggml.h` | `include/basalt/ggml/ggml.h` | none |
| `include/basalt/ggml/ggml_common.h` | `include/basalt/ggml/ggml_common.h` | none |
| `include/basalt/kernels/bf16_bits.hpp` | `include/basalt/kernels/bf16_bits.hpp` | none |
| `include/basalt/kernels/bf16_gemv.hpp` | `include/basalt/kernels/bf16_gemv.hpp` | none |
| `include/basalt/kernels/cpu/exl3_cpu.hpp` | `include/basalt/kernels/cpu/exl3_cpu.hpp` | none |
| `include/basalt/kernels/cpu/native_expert.hpp` | `include/basalt/kernels/cpu/native_expert.hpp` | none |
| `include/basalt/kernels/dense_ops.hpp` | `include/basalt/kernels/dense_ops.hpp` | none |
| `include/basalt/kernels/dequant_bf16.hpp` | `include/basalt/kernels/dequant_bf16.hpp` | none |
| `include/basalt/kernels/doorbell.cuh` | `include/basalt/kernels/doorbell.cuh` | none |
| `include/basalt/kernels/dp4a.hpp` | `include/basalt/kernels/dp4a.hpp` | none |
| `include/basalt/kernels/elementwise.hpp` | `include/basalt/kernels/elementwise.hpp` | none |
| `include/basalt/kernels/exl3_kernels.hpp` | `include/basalt/kernels/exl3_kernels.hpp` | none |
| `include/basalt/kernels/expert_plan.cuh` | `include/basalt/kernels/expert_plan.cuh` | none |
| `include/basalt/kernels/expert_plan.hpp` | `include/basalt/kernels/expert_plan.hpp` | none |
| `include/basalt/kernels/expert_rows.hpp` | `include/basalt/kernels/expert_rows.hpp` | none |
| `include/basalt/kernels/f16_bits.hpp` | `include/basalt/kernels/f16_bits.hpp` | none |
| `include/basalt/kernels/fp8_gemm.hpp` | `include/basalt/kernels/fp8_gemm.hpp` | none |
| `include/basalt/kernels/fp8_tma/common.cuh` | `include/basalt/kernels/fp8_tma/common.cuh` | none |
| `include/basalt/kernels/fp8_tma/fp8_gemm.cuh` | `include/basalt/kernels/fp8_tma/fp8_gemm.cuh` | none |
| `include/basalt/kernels/gdn_commit.cuh` | `include/basalt/kernels/gdn_commit.cuh` | none |
| `include/basalt/kernels/gdn_prompt.hpp` | `include/basalt/kernels/gdn_prompt.hpp` | none |
| `include/basalt/kernels/gdn_window.hpp` | `include/basalt/kernels/gdn_window.hpp` | `DecRecArgs::l2_eps`, `l2_post`, `out_scale`: a numerics probe (ggml's forms of the q/k L2 norm and of the output scale), off unless set |
| `include/basalt/kernels/gqa_attn.hpp` | `include/basalt/kernels/gqa_attn.hpp` | none |
| `include/basalt/kernels/head_proxy.cuh` | `include/basalt/kernels/head_proxy.cuh` | none |
| `include/basalt/kernels/head_topk.hpp` | `include/basalt/kernels/head_topk.hpp` | none |
| `include/basalt/kernels/iq_kernels.hpp` | `include/basalt/kernels/iq_kernels.hpp` | none |
| `include/basalt/kernels/kv_cells.cuh` | `include/basalt/kernels/kv_cells.cuh` | none |
| `include/basalt/kernels/kv_fp4.cuh` | `include/basalt/kernels/kv_fp4.cuh` | none |
| `include/basalt/kernels/kv_k8v5.cuh` | `include/basalt/kernels/kv_k8v5.cuh` | none |
| `include/basalt/kernels/logprobs.hpp` | `include/basalt/kernels/logprobs.hpp` | none |
| `include/basalt/kernels/mhc.hpp` | `include/basalt/kernels/mhc.hpp` | none |
| `include/basalt/kernels/moe_ffn.hpp` | `include/basalt/kernels/moe_ffn.hpp` | none |
| `include/basalt/kernels/mxfp4_scale.hpp` | `include/basalt/kernels/mxfp4_scale.hpp` | none |
| `include/basalt/kernels/narrow_bf16.cuh` | `include/basalt/kernels/narrow_bf16.cuh` | none |
| `include/basalt/kernels/native_mmvq.hpp` | `include/basalt/kernels/native_mmvq.hpp` | none |
| `include/basalt/kernels/nvfp4_planes.hpp` | `include/basalt/kernels/nvfp4_planes.hpp` | none |
| `include/basalt/kernels/packed_byte.hpp` | `include/basalt/kernels/packed_byte.hpp` | none |
| `include/basalt/kernels/q6k_vhead.hpp` | `include/basalt/kernels/q6k_vhead.hpp` | none |
| `include/basalt/kernels/q80_screen.hpp` | `include/basalt/kernels/q80_screen.hpp` | none |
| `include/basalt/kernels/q80p.cuh` | `include/basalt/kernels/q80p.cuh` | none |
| `include/basalt/kernels/q80p_dot.cuh` | `include/basalt/kernels/q80p_dot.cuh` | none |
| `include/basalt/kernels/q8_1_finite.hpp` | `include/basalt/kernels/q8_1_finite.hpp` | none |
| `include/basalt/kernels/q8_mma.hpp` | `include/basalt/kernels/q8_mma.hpp` | none |
| `include/basalt/kernels/quantize_act.hpp` | `include/basalt/kernels/quantize_act.hpp` | none |
| `include/basalt/kernels/rope_scaling.hpp` | `include/basalt/kernels/rope_scaling.hpp` | none |
| `include/basalt/kernels/route_lossy.hpp` | `include/basalt/kernels/route_lossy.hpp` | none |
| `include/basalt/kernels/router.hpp` | `include/basalt/kernels/router.hpp` | none |
| `include/basalt/kernels/row_norm.hpp` | `include/basalt/kernels/row_norm.hpp` | none |
| `include/basalt/kernels/sampler.hpp` | `include/basalt/kernels/sampler.hpp` | none |
| `include/basalt/kernels/silu.cuh` | `include/basalt/kernels/silu.cuh` | none |
| `include/basalt/kernels/wait_abort.hpp` | `include/basalt/kernels/wait_abort.hpp` | none |
| `include/basalt/kernels/window_gemm.hpp` | `include/basalt/kernels/window_gemm.hpp` | none |
| `include/basalt/kernels/window_segs.hpp` | `include/basalt/kernels/window_segs.hpp` | none |
| `include/basalt/prefill/fp4_dense.hpp` | `include/basalt/prefill/fp4_dense.hpp` | none |
| `include/basalt/prefill/fp8_gemm.hpp` | `include/basalt/prefill/fp8_gemm.hpp` | none |
| `include/basalt/prefill/i8_gemm.hpp` | `include/basalt/prefill/i8_gemm.hpp` | none |
| `include/basalt/prefill/i8_rows.cuh` | `include/basalt/prefill/i8_rows.cuh` | none |
| `include/basalt/prefill/moe_fp4.hpp` | `include/basalt/prefill/moe_fp4.hpp` | changed: `Batch::dst_ids` (null by default), the output row of each of the TMA down product's rows. Basalt combines its grouped rows itself (`dm_combine4`); ggml's graph wants the routed products in (token, slot) order, and the field saves a pass that would move every row (round K2, `basalt-experts.cu`) |
| `include/basalt/prefill/moe_mmq.hpp` | `include/basalt/prefill/moe_mmq.hpp` | none |
| `include/basalt/prefill/moe_mxfp8.hpp` | `include/basalt/prefill/moe_mxfp8.hpp` | none |
| `include/basalt/prefill/q8_gemm.hpp` | `include/basalt/prefill/q8_gemm.hpp` | none |
| `src/kernels/cuda/bf16_gemv.cu` | `src/kernels/cuda/bf16_gemv.cu` | none |
| `src/kernels/cuda/dense_ops.cu` | `src/kernels/cuda/dense_ops.cu` | none |
| `src/kernels/cuda/dequant_bf16.cu` | `src/kernels/cuda/dequant_bf16.cu` | none |
| `src/kernels/cuda/elementwise.cu` | `src/kernels/cuda/elementwise.cu` | none |
| `src/kernels/cuda/exl3_kernels.cu` | `src/kernels/cuda/exl3_kernels.cu` | none |
| `src/kernels/cuda/expert_plan.cu` | `src/kernels/cuda/expert_plan.cu` | none |
| `src/kernels/cuda/expert_tile.cuh` | `src/kernels/cuda/expert_tile.cuh` | none |
| `src/kernels/cuda/expert_tma.cuh` | `src/kernels/cuda/expert_tma.cuh` | none |
| `src/kernels/cuda/fp4_cvt.cuh` | `src/kernels/cuda/fp4_cvt.cuh` | none |
| `src/kernels/cuda/fp8_gemm.cu` | `src/kernels/cuda/fp8_gemm.cu` | none |
| `src/kernels/cuda/gdn_commit.cu` | `src/kernels/cuda/gdn_commit.cu` | none |
| `src/kernels/cuda/gdn_prompt.cu` | `src/kernels/cuda/gdn_prompt.cu` | none |
| `src/kernels/cuda/gdn_window.cu` | `src/kernels/cuda/gdn_window.cu` | `dec_gdn_rec` takes the probe's forms when `l2_post` / `out_scale` are set (`GGML_CUDA_GDN_WINDOW_GGML_FORMS=1` in the glue; ledger row V1's numerics question) |
| `src/kernels/cuda/gqa_attn.cu` | `src/kernels/cuda/gqa_attn.cu` | none |
| `src/kernels/cuda/gu2.cuh` | `src/kernels/cuda/gu2.cuh` | none |
| `src/kernels/cuda/head_topk.cu` | `src/kernels/cuda/head_topk.cu` | none |
| `src/kernels/cuda/iq_kernels.cu` | `src/kernels/cuda/iq_kernels.cu` | changed: one fork hook, so the routed-expert kernels take the fork's own block types (see "Fork additions on Basalt's frame" below). After Basalt's `Fmt` specialisations it includes `glue/fork_fmts.cuh` when the build defines `BASALT_FORK_FMTS` (otherwise empty lists and two stubs); `GU_FMTS` and `D_FMTS` end with that file's `FORK_GU_FMTS(X)` and `FORK_D_FMTS(X)`; `iq_row_bytes` asks `fork_fmt_row_bytes` for a type it does not know; `native_expert_supported` takes a type that `is_iq` or `fork_fmt` names. Basalt's own types take the same paths as before |
| `src/kernels/cuda/logprobs.cu` | `src/kernels/cuda/logprobs.cu` | none |
| `src/kernels/cuda/mhc.cu` | `src/kernels/cuda/mhc.cu` | none |
| `src/kernels/cuda/mhc_plain.cu` | `src/kernels/cuda/mhc_plain.cu` | none |
| `src/kernels/cuda/moe_ffn.cu` | `src/kernels/cuda/moe_ffn.cu` | none |
| `src/kernels/cuda/moe_tile.cu` | `src/kernels/cuda/moe_tile.cu` | none |
| `src/kernels/cuda/native_bf16.cu` | `src/kernels/cuda/native_bf16.cu` | none |
| `src/kernels/cuda/native_mmvq.cu` | `src/kernels/cuda/native_mmvq.cu` | none |
| `src/kernels/cuda/native_mmvq_wide.hpp` | `src/kernels/cuda/native_mmvq_wide.hpp` | none |
| `src/kernels/cuda/native_mmvq_wide_common.cuh` | `src/kernels/cuda/native_mmvq_wide_common.cuh` | none |
| `src/kernels/cuda/native_mmvq_wide_kquant.cu` | `src/kernels/cuda/native_mmvq_wide_kquant.cu` | none |
| `src/kernels/cuda/native_mmvq_wide_q80.cu` | `src/kernels/cuda/native_mmvq_wide_q80.cu` | none |
| `src/kernels/cuda/nvfp4_grouped_mma.cuh` | `src/kernels/cuda/nvfp4_grouped_mma.cuh` | none |
| `src/kernels/cuda/nvfp4_planes.cu` | `src/kernels/cuda/nvfp4_planes.cu` | none |
| `src/kernels/cuda/philox.cuh` | `src/kernels/cuda/philox.cuh` | none |
| `src/kernels/cuda/q6k_vhead.cu` | `src/kernels/cuda/q6k_vhead.cu` | none |
| `src/kernels/cuda/q80_screen.cu` | `src/kernels/cuda/q80_screen.cu` | none |
| `src/kernels/cuda/q8_mma.cu` | `src/kernels/cuda/q8_mma.cu` | none |
| `src/kernels/cuda/quantize_act.cu` | `src/kernels/cuda/quantize_act.cu` | none |
| `src/kernels/cuda/route_tail_skip.cu` | `src/kernels/cuda/route_tail_skip.cu` | none |
| `src/kernels/cuda/router.cu` | `src/kernels/cuda/router.cu` | none |
| `src/kernels/cuda/row_norm.cu` | `src/kernels/cuda/row_norm.cu` | none |
| `src/kernels/cuda/sampler.cu` | `src/kernels/cuda/sampler.cu` | none |
| `src/kernels/cuda/wait_abort.cu` | `src/kernels/cuda/wait_abort.cu` | none |
| `src/kernels/cuda/window_gemm.cu` | `src/kernels/cuda/window_gemm.cu` | none |
| `src/kernels/cuda/window_gemm.cuh` | `src/kernels/cuda/window_gemm.cuh` | none |
| `src/kernels/cuda/window_gemm_f8.cu` | `src/kernels/cuda/window_gemm_f8.cu` | none |
| `src/kernels/cuda/window_gemm_kernels.hpp` | `src/kernels/cuda/window_gemm_kernels.hpp` | none |
| `src/kernels/cuda/window_gemm_nvfp4.cu` | `src/kernels/cuda/window_gemm_nvfp4.cu` | none |
| `src/kernels/cuda/window_gemm_sliced.cuh` | `src/kernels/cuda/window_gemm_sliced.cuh` | none |
| `src/prefill/fp4_dense.cu` | `src/prefill/fp4_dense.cu` | none |
| `src/prefill/fp8_gemm.cu` | `src/prefill/fp8_gemm.cu` | none |
| `src/prefill/i8_gemm.cu` | `src/prefill/i8_gemm.cu` | none |
| `src/prefill/mmq/instances/mmq_iq1_m.cu` | `src/prefill/mmq/instances/mmq_iq1_m.cu` | none |
| `src/prefill/mmq/instances/mmq_iq1_s.cu` | `src/prefill/mmq/instances/mmq_iq1_s.cu` | none |
| `src/prefill/mmq/instances/mmq_iq2_s.cu` | `src/prefill/mmq/instances/mmq_iq2_s.cu` | none |
| `src/prefill/mmq/instances/mmq_iq2_xs.cu` | `src/prefill/mmq/instances/mmq_iq2_xs.cu` | none |
| `src/prefill/mmq/instances/mmq_iq2_xxs.cu` | `src/prefill/mmq/instances/mmq_iq2_xxs.cu` | none |
| `src/prefill/mmq/instances/mmq_iq3_s.cu` | `src/prefill/mmq/instances/mmq_iq3_s.cu` | none |
| `src/prefill/mmq/instances/mmq_iq3_xxs.cu` | `src/prefill/mmq/instances/mmq_iq3_xxs.cu` | none |
| `src/prefill/mmq/instances/mmq_iq4_nl.cu` | `src/prefill/mmq/instances/mmq_iq4_nl.cu` | none |
| `src/prefill/mmq/instances/mmq_iq4_xs.cu` | `src/prefill/mmq/instances/mmq_iq4_xs.cu` | none |
| `src/prefill/mmq/instances/mmq_mxfp4.cu` | `src/prefill/mmq/instances/mmq_mxfp4.cu` | none |
| `src/prefill/mmq/instances/mmq_nvfp4.cu` | `src/prefill/mmq/instances/mmq_nvfp4.cu` | none |
| `src/prefill/mmq/instances/mmq_q2_0.cu` | `src/prefill/mmq/instances/mmq_q2_0.cu` | none |
| `src/prefill/mmq/instances/mmq_q2_k.cu` | `src/prefill/mmq/instances/mmq_q2_k.cu` | none |
| `src/prefill/mmq/instances/mmq_q3_k.cu` | `src/prefill/mmq/instances/mmq_q3_k.cu` | none |
| `src/prefill/mmq/instances/mmq_q4_k.cu` | `src/prefill/mmq/instances/mmq_q4_k.cu` | none |
| `src/prefill/mmq/instances/mmq_q5_0.cu` | `src/prefill/mmq/instances/mmq_q5_0.cu` | none |
| `src/prefill/mmq/instances/mmq_q5_1.cu` | `src/prefill/mmq/instances/mmq_q5_1.cu` | none |
| `src/prefill/mmq/instances/mmq_q5_k.cu` | `src/prefill/mmq/instances/mmq_q5_k.cu` | none |
| `src/prefill/mmq/instances/mmq_q6_k.cu` | `src/prefill/mmq/instances/mmq_q6_k.cu` | none |
| `src/prefill/mmq/instances/mmq_q8_0.cu` | `src/prefill/mmq/instances/mmq_q8_0.cu` | none |
| `src/prefill/mmq/mma.cuh` | `src/prefill/mmq/mma.cuh` | none |
| `src/prefill/mmq/mmq.cuh` | `src/prefill/mmq/mmq.cuh` | none |
| `src/prefill/mmq/mmq_common.cuh` | `src/prefill/mmq/mmq_common.cuh` | none |
| `src/prefill/mmq/mmq_config.cuh` | `src/prefill/mmq/mmq_config.cuh` | none |
| `src/prefill/mmq/mmq_host.cu` | `src/prefill/mmq/mmq_host.cu` | none |
| `src/prefill/mmq/mmq_load_tiles.cuh` | `src/prefill/mmq/mmq_load_tiles.cuh` | none |
| `src/prefill/mmq/mmq_vec_dot.cuh` | `src/prefill/mmq/mmq_vec_dot.cuh` | none |
| `src/prefill/mmq/quantize.cu` | `src/prefill/mmq/quantize.cu` | none |
| `src/prefill/mmq/quantize.cuh` | `src/prefill/mmq/quantize.cuh` | none |
| `src/prefill/mmq/quantize_swiglu.cu` | `src/prefill/mmq/quantize_swiglu.cu` | none |
| `src/prefill/mmq/vecdotq.cuh` | `src/prefill/mmq/vecdotq.cuh` | none |
| `src/prefill/moe_fp4.cu` | `src/prefill/moe_fp4.cu` | changed: `tma::Args::dst_ids`, set from `Batch::dst_ids` for the down launch; the down epilogue writes row r at `dst_ids[r]` when it is set (two lines). `run_batch` exits with an error when `dst_ids` is set and the widths take its other kernels, which do not read it. Without `dst_ids` every kernel runs as before |
| `src/prefill/moe_mmq.cu` | `src/prefill/moe_mmq.cu` | none |
| `src/prefill/moe_mxfp8.cu` | `src/prefill/moe_mxfp8.cu` | none |
| `src/prefill/q8_gemm.cu` | `src/prefill/q8_gemm.cu` | none |

Fork additions on Basalt's frame (the fork's own weight types, round K). These are not Basalt's code: they extend
Basalt's routed-expert kernels to weight types Basalt does not have, on Basalt's plan, grouping, q8_1 activations and
blob layout. `docs/development/basalt-port.md` says for each what is Basalt's and what is new.

| Fork file | What it is |
|---|---|
| `ggml/src/ggml-cuda/basalt/glue/fork_fmts.cuh` | `Fmt` specialisations for Q4_0, Q4_1, Q1_0, PQ1_0, PQ2_0 and PTQ1_0, beside Basalt's in `iq_kernels.cu` (through its fork hook). The dots of the first five are the CUDA branches of the fork's `ggml-cuda/vecdotq.cuh`, renamed; the PTQ1_0 dot is new (the fork's CUDA dot reads a q8_1 variant with exact integer sums, which Basalt's activations do not carry). It also instantiates the gate/up kernels for two of Basalt's own formats that Basalt compiles only as the down matrix, IQ4_NL and Q5_1 (their `Fmt` is Basalt's, unchanged). `basalt/CMakeLists.txt` defines `BASALT_FORK_FMTS` and adds `glue/` to the include path of `ggml-basalt-kernels` |
| `ggml/src/ggml-cuda/basalt-experts.cu` (merged `gate_up`) | the glue's matcher also takes a merged `gate_up` expert tensor (the gate rows, then the up rows, of each expert: Basalt's blob order) in a MoE cache blob bank, with `src/llama-moe-cache.cpp` laying such a layer out as blobs. Glue, no kernel change |
| `ggml/src/ggml-cuda/basalt-experts.cu` (`mmqprompt`), `basalt-mmq-prompt.h` | prompt chunks of NVFP4 or MXFP4 SwiGLU experts with 8-bit activations on Basalt's MMQ (its instances from round K0, read in place), opted in with `GGML_CUDA_BASALT_ON=mmqprompt`: Basalt's MMQ expert walk (`compute_mmq`, `src/models/qwen4exp/prefill/expert_mmq.cpp`) over every expert in one launch per product with `moe_sort`'s bounds (the router's choices are on the device), for the pack's blobs, a merged `gate_up` and a GGUF model's three expert tensors, the per-expert scales from the products' scale tensors (design c) |
| `ggml/src/ggml-cuda/basalt-experts.cu` (`a4x2prompt`) | prompt chunks of NVFP4 SwiGLU experts whose activations ggml-cuda's MMQ would round to 8 bits (the graph asks for 8) on Basalt's FP4 prompt products with each activation row as two FP4 terms (about 8 bits, `fp4::Product::two`), on by default (`GGML_CUDA_BASALT_OFF=a4x2prompt` keeps MMQ; `GGML_CUDA_BASALT_ON=a4prompt` takes one FP4 term): the sequence of Basalt's `experts_fp4` for its other models (`src/models/inkling2/prompt.cpp`), with `moe_sort`'s grouping and the down rows written to ggml's (token, slot) rows in FP32 in place of Basalt's FP16 rows and combine. Glue only: the kernels are the ported `moe_fp4.cu` unchanged |
| `ggml/src/ggml-cuda/basalt-factor.cu`, `basalt-factor.cuh` | the binary-factor (S1_32) routed experts of the fork's factored models: the gate-up bank, SwiGLU and the down bank as one launch sequence on Basalt's plan (`basalt-plan.cuh`) and q8_1 rows. New code; the sign unpack is the fork's `vec_dot_s1_32` |

The target `llama-basalt-port` builds the reader and the platform files, and `llama-basalt-cpu` the expert pool and its
kernels, as C++20 as Basalt does. libllama stays C++17, so the headers it includes keep to C++17. `llama-basalt-cpu` is
built on x86-64 only, with Basalt's per-file vector-extension flags, and only when the compiler takes them; elsewhere
the fork keeps its own path for host experts.

The files under `include/basalt/ggml/` and `src/kernels/cpu/ggml/` are ggml code that Basalt extracted from llama.cpp
(commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`). They keep their own notice (the ggml authors, MIT, the licence of
this repository); the `THIRD_PARTY_LICENSES` they mention is Basalt's file. Their functions carry a `basalt_` prefix in
this port, so they link beside the fork's own ggml.

Round K, design e, the draft-length rules. The header is Basalt's whole implementation (Basalt has no `.cpp` and no
tests for it). The fork's MTP draft loop calls the cumulative rule (`DraftCumAdapt`) with `--spec-draft-cumulative`; the
cost-aware rule in the same file (`DraftRule`, `DraftRuleAdapt`, after NInfer, Apache-2.0) comes with it and has no
caller yet. `tests/test-draft-cumulative.cpp` checks both against values computed by hand from the source.

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/core/draft_cum.hpp` | `include/basalt/core/draft_cum.hpp` | the include of `basalt/core/diag.hpp` dropped; Basalt's experiment gate on the threshold's scale (an `exp_flag` of 1.0) replaced by its default 1.0 (two places): the fork has no `--exp` gates |

Round L, the DFlash2 drafter's context rows (`--spec-draft-ctx-rows`, off by default). Basalt's DFlash2 head scores the
pack's draft vocabulary plus 1,024 context rows: tokens the conversations used that the vocabulary lacks, read from the
target's int8 head through an id map (`Dflash2Drafter::bind`, `note_prompt`, `ctx_send` in
`src/models/qwen4exp/decode/dflash2.cpp`; the prompt is noted in `src/models/qwen4exp/serve/qfn_slots.cpp`). The ring
is Basalt's header, unchanged, with its test. The glue is the fork's: the draft context holds the ring
(`llama_context::draft_ctx_rows_*`, `llama_draft_ctx_rows_*` in `src/llama-ext.h`), notes a request's prompt in the
DFlash drafter's `begin` and each draft's anchor before the draft (as `ctx_send` does), and gives the drafter's graph
(`src/models/dflash.cpp`, `build_logits`) one slot per ring row: the target's head row of the slot's token
(`ggml_get_rows`, which now reads I8 rows on the CPU and CUDA) times the hidden state and the row scale, through the
head's output transforms, set into the full-vocabulary logits beside the listed rows. Where Basalt's head top-k skips
an unused row (map -1), the fork's slot reads a token that no row holds and adds -inf, so its logit stays -inf. Basalt
copies the rows noted since the last upload from a pinned staging buffer asynchronously; the fork's `set_input` copies
the whole ring synchronously, so the staging is released at once.

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/models/qwen4exp/decode/dflash2_vocab.hpp` | `include/basalt/models/qwen4exp/decode/dflash2_vocab.hpp` | none |
| `tests/test-dflash2-vocab.cpp` (outside `src/basalt`) | `tests/models/qwen4exp/dflash2_vocab_test.cpp` | none |

Round L, the DFlash2 drafter loaded from the pack (`-md PACK#dflash2`). Basalt reads its block drafter from the pack's
`dflash2` section and scores through the target's `head_i8` rows of `mtp/draft_vocab` (`Dflash2Drafter::bind`); the
fork took the drafter from a converted GGUF. The pack's view (`src/llama-basalt.cpp`, `plan_dflash2`,
`write_kv_dflash2`) now builds that GGUF's dflash model from the pack: the section's tensors in place (the BF16 norms
and conv bases widened to F32), `output.weight` / `output.scale` as the head's int8 rows of the draft vocabulary (Q8_0
of block scale 1, the FP32 row scales, as the MTP block's draft head), `d2t` as the vocabulary's ids, the dflash keys
from `meta.dflash2` (the target layers one later: Basalt names the layer whose output it taps, the fork the layer
whose block input it reads) and the target's tokenizer keys with the mask token. `test-basalt-view PACK#dflash2 GGUF`
checks every tensor and key against the converted drafter (84 of 84 tensors equal; the keys its converter adds about
its source excepted). The fork's code, no Basalt file.

Round L, the DFlash2 drafter's tap rows (`--spec-draft-tap-rows`, off by default). Basalt commits only the last
`kTapRows` (2,048) rows of each prompt chunk to its block drafter (`Dflash2Drafter::kTapRows`, `Prefill::dflash2_tap_rows`,
the read in `src/models/qwen4exp/serve/qfn_read.cpp`, with `skip_prompt_gap` keeping the drafter's history contiguous):
the drafter attends a window of 2,048 positions, so it never reads the others. The fork's drafter took every prompt row,
and the target copied every row of its tapped layers to the host for it. With the switch, the server gives the drafters
a prompt's last position before filling its batch (`common_speculative_prompt_end`); the DFlash drafter sets the
target's floor for that sequence (`llama_set_embeddings_layer_inp_pos_min`: `extract_layer_inputs` copies the rows at or
past it, by runs at their offsets) and skips the rows below it, restarting a window that held earlier rows. A cached
prefix that ends before the drafter's window is reused, and the window restarts there, as Basalt's `forget_before` starts
a copied slot's drafter at the copied position; before, the server re-read the whole prompt to rebuild the window. The
switch turns itself off unless every drafter layer attends at most 2,048 positions (then the drafts are those of the
full feed), and no floor is set beside EAGLE3, which reads every row. A prompt with media gives every row. The fork's
code, no Basalt file.

Round L piece 4, Basalt's QSA form (`LLAMA_QSA_IDS=1`, off by default). Basalt's QSA prompt scores the pooled keys for a
window of queries at a time (`sel_batch`: 256 queries, doubled up to 4,096 while the scores fit the room of the chunk's
other stages), keeps each query's top blocks as cell ids (`sel_ids` with its steps) and attends those cells only
(`qsa_prompt_attn_union`; the verify and decode steps through `qsa_decode_attn_batch` / `qsa_dec_attn`). The fork's QSA
layers built tensors of cells times tokens: the host pool mask [n_pool, n_tokens] (1 GiB for a 4,096-token ubatch at
512k), the scores [n_pool, n_tokens], the TOP_K_MASK [n_kv, n_tokens], and a FlashAttention over every cell (with a
q8_0 cache the CUDA kernel reads all cells densely for the verify and for prompts at depth). With the switch, the cache
gives each token its visible pools as a range (`pool_range`: centre and count, in place of the mask row); the graph
(`build_qsa_ids`) builds each window's pool mask from the ranges, scores the window (`ggml_lightning_indexer`), takes
its top blocks, and writes the picks into one [n_top, n_tokens] tensor in place (`ggml_set_2d_inplace`); the picks'
member cells and the tail become each token's list of cell ids, padded to 256 with -1 (masked -inf); the attention reads
each token's list (`build_attn_mha` with kv_rows, `ggml_flash_attn_ext_rows`). The selection is TOP_K_MASK's: the same
picks, a pick live when its score is finite, a cell live unless it is the n_kv sentinel. The window here is 256 queries
doubled up to 4,096 while the window's scores and mask fit 64 KiB a token of the ubatch (`LLAMA_QSA_IDS_WINDOW` sets it
for a test; `LLAMA_QSA_IDS_SORT=1`, a test, sorts each list ascending so the attention sums in the mask path's order). Off with a K/V stream per sequence (a cell id indexes one stream), with the exact KV tail, or where a device
does not run the FlashAttention over the K/V rows (the probe of `resolve_fused_ops`). ON/OFF line on stderr at load, a
use counter ("QSA selected-cell attention: N ubatches, N layer passes, N tokens") at powers of two and at exit. The
fork's code: Basalt's selection and its window rule, on the fork's indexer, top-k and FlashAttention ops; Basalt's own
kernels (`qsa_prompt_attn_union`, `qsa_dec_attn`) are not ported, its decode kernel has no q8_0 V reader. CPU check
(the card hidden, the pack): with ascending lists the KLD against the mask path equals the default's against itself
(the same selection, the same sums); in the default list order 0.0097, the sum order alone; at 512k with 4,096-token
ubatches the estimated compute buffers are 1,453 MiB against the mask path's 7,848, so the ubatch fit is not needed.
Round L, the drafter loop's graphs (`LLAMA_SHAPE_GRAPHS=draft,verify`, off by default). Basalt's verifier keeps one
captured graph per window size (`Verifier::capture`, `exec_[T]` in `src/models/qwen4exp/decode/verify/capture.cpp`),
so a window of any size from 1 to 8 runs without a rebuild; its block drafter launches its commit and draft kernels
directly. A llama context reuses only its last graph: with `--spec-draft-cumulative` the verify window's size changes from
step to step and the target rebuilds and reallocates its graph, and the DFlash drafter's context alternates between the
verification rows it takes (feature rows, no outputs) and the block it drafts (tokens, outputs), so it rebuilds both
every step. The switch extends the per-shape entries the MTP draft context already has (`mtp_chain_entry_for`, round
K3): `verify` runs a decode call of at most 8 tokens on the entry of its row count, `draft` runs a DFlash drafter's
decodes of up to 16 rows on the entry of their row count and kind. Each entry has its own scheduler and compute buffer.
ON/OFF lines at load, uses at the 1st, 2nd, 4th ... and at exit. The fork's code, no Basalt file.

Round K, design d, the residency-table side of a prompt's loan of expert-cache slots: which experts trade places
before a loan takes the cache's last slots, which entries a loan gives back, and the order and batches in which the
lent slots are refilled after the prompt. Basalt keeps these rules in plain functions over tables (no engine state);
the fork's MoE cache calls them on its own residency table (`src/llama-moe-cache-lru.h`). `shared_names.hpp` comes
along because `loan_moves.hpp` includes it.

The size of a loan is glue, not a copy: `moe_cache_lru::loan_first` in `src/llama-moe-cache-lru.h` follows
`QfnEngine::loan_plan` (`src/models/qwen4exp/serve/memory.cpp`) without its auto mode, and differs in one place: when
not even 256 tokens' slots fit beside the live slots kept, it returns -1 and chunk 0 (no loan), where Basalt lends what
it can and leaves the refusal to its caller.

| Fork file | Basalt file | Changes |
|---|---|---|
| `include/basalt/models/qwen4exp/shared_names.hpp` | `include/basalt/models/qwen4exp/shared_names.hpp` | none |
| `src/models/qwen4exp/serve/loan_moves.hpp` | `src/models/qwen4exp/serve/loan_moves.hpp` | none |
| `src/models/qwen4exp/serve/loan_moves.cpp` | `src/models/qwen4exp/serve/loan_moves.cpp` | none |

Round K, design b, Basalt's QSA prompt attention (its KV_MODE 4 reads q4_0 K and V blocks), with the headers it
includes that K0 did not bring. Compiled only, as target `ggml-basalt-prompt-attn` (Basalt's
`model_qwen4exp_prompt_attn`), not linked into ggml-cuda until its glue and its run on the card; the link check takes it.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `src/models/qwen4exp/kernels/qsa_prompt_attn.cu` | `src/models/qwen4exp/kernels/qsa_prompt_attn.cu` | none |
| `src/models/qwen4exp/kernels/qsa_prompt_attn_body.inc` | `src/models/qwen4exp/kernels/qsa_prompt_attn_body.inc` | none |
| `src/models/qwen4exp/kernels/fwht256.cuh` | `src/models/qwen4exp/kernels/fwht256.cuh` | none |
| `include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp` | `include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp` | `include/basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/qsa.hpp` | `include/basalt/models/qwen4exp/kernels/qsa.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/kv_q8.hpp` | `include/basalt/models/qwen4exp/kernels/kv_q8.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/kv_q4.hpp` | `include/basalt/models/qwen4exp/kernels/kv_q4.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/kv_k8v5.hpp` | `include/basalt/models/qwen4exp/kernels/kv_k8v5.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/kv_stream.hpp` | `include/basalt/models/qwen4exp/kernels/kv_stream.hpp` | none |
| `include/basalt/models/qwen4exp/shape.hpp` | `include/basalt/models/qwen4exp/shape.hpp` | none |

Round K, design f, Basalt's hyper-connection read of verify windows (`hc_fp8_mix_read`: NInfer's FP8 gated-residual
chain at the 2048-wide shape, R and the block output in FP32, a separate `R_out`, the inject coefficients raw), with the
headers it includes that earlier rounds did not bring. Compiled as target `ggml-basalt-hc-fp8-mix` (Basalt's
`model_qwen4exp_hc_fp8_mix`: the arch-specific architecture, linking the FP8 TMA target and, for
`native_quantize_q8_1`, the kernels target); the link check takes it.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `src/models/qwen4exp/kernels/hc_fp8_mix.cu` | `src/models/qwen4exp/kernels/hc_fp8_mix.cu` | none |
| `src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp` | `src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp` | `include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/hc_fused.hpp` | `include/basalt/models/qwen4exp/kernels/hc_fused.hpp` | none |

Round K3, D1a, Basalt's adaptive expert tier: which missed experts a round swaps into the expert cache and which
resident ones leave (`SwapRanker`), as Basalt ranks them. The fork's hosted MoE cache calls it over its own residency
table through `src/llama-moe-tier.cpp` (compiled as C++20 with the hosted MoE, since the header uses `std::span`). The
rest is glue in `src/llama-moe-cache.cpp` (`tier_window`), written after Basalt's `src/models/qwen4exp/serve/tiers.cpp`
(`xq_round`, `xq_advance`) and `serve/batch.cpp` for one card whose experts all stay in host memory: the routed entries
counted per expert, a round in a window with no swaps in flight and two windows after one with swaps, the swap cap from
`adapt_swaps_for_gbps` (above), four times the cap after a saturated round, a decay of 0.85 a round, and the copies on
the admitter's stream. Basalt's exchange copies back to RAM, its peer tiers and its landed words have no counterpart
here (the fork keeps every expert in host memory and lands a copy when its batch is done). Two pieces are new: the link
probe follows Basalt's `probe_h2d_gbps` (`src/core/card_link.cpp`: four bursts of 256 MiB from page-locked memory, the
fastest one) with ggml's host buffer type and timer, and a miss takes an empty slot at once (Basalt's server fills
every slot from its profile before the first request; the fork's cache may start empty).

| Fork file | Basalt file | Changes |
|---|---|---|
| `src/models/qwen4exp/serve/tier_rank.hpp` | `src/models/qwen4exp/serve/tier_rank.hpp` | none |

Round K3, D3 (the host time around the verify): Basalt's verify reads its window's small inputs (tokens, steps,
positions) from mapped staging in one launch, `copy_i32_segs_from_mapped` in `src/kernels/cuda/elementwise.cu`, where
every word of every segment has its own thread, so the launch costs one round trip over the link. The fork's scheduler
copied each small host input of a split with its own `set_tensor_async` call (22 a verify graph, 14 a draft graph, about
6.5 us each). The kernel is ported into ggml-cuda as `ggml_backend_host_upload_batch`; the scheduler queues each input
of up to 64 KiB that lives in the host buffer type of the split backend's device (llama's CPU compute buffer is that
pinned type) and sends the split's queue in one launch. With a client that promises to wait before it writes the
inputs again (llama does, before `set_inputs`), the scheduler also skips the wait after the launch and records an event
that is waited for before another backend's split, a reset, an allocation or the next `set_inputs` instead
(glue, on by default since its run on the card, `GGML_SCHED_HOST_UPLOAD_BATCH=0` or `=1` turns it off or keeps the
wait; ledger row D3). Round K3, prefill row 5 (ledger row P14): with `GGML_SCHED_HOST_UPLOAD_BATCH=3` every async host
read of a split is deferred that way, the large inputs too (a prompt piece's masks, which no batch takes), and the
split backend is not drained before the uploads, which queue on its stream behind its earlier work, as Basalt's prompt
queues its inputs with no wait (glue, opt-in, `defer_all` in `ggml_backend_sched_compute_splits`).

| Fork file | Basalt file | Changes |
|---|---|---|
| `ggml/src/ggml-cuda/host-upload.cu`, `host-upload.cuh` | `src/kernels/cuda/elementwise.cu` (`copy_i32_segs_from_mapped_kernel`, `MappedSegs`) | a unit of 4 bytes or 1 byte per segment (any ggml type, a view at any element), 32 segments a launch instead of 6, an entry point the scheduler finds by name |

Round K3, D3, the hosted MoE's graph start: before each hosted graph the cache scanned all 6,400 nodes for the hosted
layers, rebuilt and uploaded the residency of all 40 layers (40 KiB), and ranked the adaptive tier's round, about
0.19 ms of host time a verify before the launch. Basalt's step loop does none of these at the launch: its graphs are
captured once, its residency words change only where a swap lands, and its next round is ranked while the host waits
on the drafts (`rank_ahead` in `src/models/qwen4exp/serve/tiers.cpp`, called from the drafts' launch hook in
`serve/qfn_solo.cpp`; `xq_round` takes that ranking if its inputs are unchanged). The fork now keeps a reused graph's
hosted layers from its last start (the context says when it reuses a graph), rebuilds and uploads only the layers
whose slot map changed (every slot-map write marks its layer) or whose held slots landed, and ranks the next round in
`llama_context::synchronize` once the host thread has served the graph's layers, while the device finishes the
graph's last layers and the output (the fork's drafts run in another context, without the cache, so Basalt's hook
point has no counterpart). The round takes the ranking only if the slot maps it read are unchanged (glue, on by
default since its run on the card; `LLAMA_MOE_HOSTED_FAST` turns the three parts off by bit, 0 is the old start;
ledger row D3).

Round K3, D3, the PLE input: a verify's 64 n-gram rows come from a table of 11.5 GB that is read through the mapping,
and the rows of the last draft's token are cold when the verify starts, so `set_input` read them (one
`PrefetchVirtualMemory` call, 0.17 to 0.25 ms) and a CPU split gathered the rows before the graph was launched. Basalt
gathers a window's rows once its graph is launched (`src/models/qwen4exp/decode/verify/batch_execution.cpp`,
`run_slot_segs`: `ple_defer_keys_`, then `ar_handoff`); the graph runs the window's head meanwhile and, before the PLE
layer, waits for the hand-off and copies the rows from mapped memory (`record_inputs.cpp`, `ple_fork`: `wait_flag_ge`,
`copy_from_mapped`). The fork's graph does the same with a new mode of `GGML_OP_MOE_HOST`, `ggml_host_input_copy`,
placed after layer 0. The gather runs on a worker (`src/llama-host-rows.cpp`) instead of the decode thread: ggml's
scheduler can hold that thread inside the launch when a later split waits for the device (experts on the CPU), and the
worker starts before the launch. A run counter in device memory and two slots with an acknowledgement keep
back-to-back ubatches apart; a failed compute withdraws what the device did not take. Ubatches of up to 16 tokens
(glue, on by default since its run on the card, `LLAMA_PLE_DEFER=0` turns it off; ledger row D3).

| Fork file | Basalt file | Changes |
|---|---|---|
| `ggml/src/ggml-cuda/moe-host.cu` (`host_input_kernel`) | `src/kernels/cuda/elementwise.cu` (`wait_flag_ge_kernel`, `copy_from_mapped_kernel`) | one kernel: the run's number counted in device memory (a CUDA graph replays fixed arguments), the wait takes the abort word, the copy reads the run's slot of two, the run's number and the wait's time are stored for the host afterwards |
| `src/llama-host-rows.cpp`, `.h` | `src/models/qwen4exp/decode/verify/batch_execution.cpp` (`run_slot_segs`, the deferred gather), `execution.cpp` (`ar_handoff`), `kernels/ngram.cpp` (`PleTable::gather_batch`) | the gather on a worker thread from llama.cpp's mapping (one prefetch call for the cold rows, then ggml's row conversion), the hand-off into two mapped slots |

Round K3, D3, the verify's sampling: with `-bs`, the lean greedy chain took the argmax of each of the verify's 4 rows
of 248,320 logits with ggml-cuda's argmax, one block of 1,024 threads a row, 39 µs a row (157 µs of the step's
kernels, plus 9 µs for a padded copy of the logits). Basalt's verify takes the argmax of its window on a thread-block
cluster (`src/kernels/cuda/sampler.cu`, `sample_greedy_cluster`): 8 blocks share a row, each thread keeps four loads in
flight, the blocks' results meet in the first block's shared memory, and the lowest index wins a tie. ggml-cuda's
argmax now runs that kernel on rows of 32,768 values or more where clusters exist (compute capability 9.0 and newer,
code built for it); elsewhere its own kernel runs (port, on by default, `GGML_CUDA_ARGMAX_CLUSTER=0` keeps ggml's
kernel; ledger row D3).

| Fork file | Basalt file | Changes |
|---|---|---|
| `ggml/src/ggml-cuda/argmax.cu` (`argmax_cluster_f32`, `argmax_cluster_launch`) | `src/kernels/cuda/sampler.cu` (`sampler_greedy_cluster_kernel`, `am_take`, `am_merge`, `sample_greedy_cluster`) | renamed; a signed 64-bit row stride; the launch returns false where the kernel cannot run (no clusters, code for an older target, no room for a cluster) instead of exiting on a launch error, and ggml's kernel runs |

Basalt launches that kernel once for its window, with a row a token (`grid (kAmCtas, n_rows)`), and reads the tokens
back in one copy. The fork's sampling graph built, for every output row, a chain on a padded copy of the logits and
copied each row's token on its own. When every output row's chain is the lean greedy one (`llama_sampler_backend_greedy_lean`),
`build_sampling` now takes one argmax over the logits of all the rows and the decode copies the tokens in one copy
(glue, on with `-bs` and the token-only mark, `LLAMA_SAMPLER_GREEDY_BATCH=0` builds a chain a row; ledger row D3).

Round K3, D3, the draft context's graphs: Basalt's drafter captures one graph per row count and keeps it
(`src/models/qwen4exp/decode/mtp/graphs.cpp`, `MtpDrafter::capture_prefill` into `prefill_exec_[T]`, and the round's
graph per T), so its catch-up batch and its one-row steps never rebuild each other. The fork's MTP draft context kept
one previous graph (two slots, by whether the ubatch has outputs): each step's catch-up batch (accepted + 1 rows)
replaced the one-row drafts' graph and the next one-row draft replaced it back, so the catch-up batch never reused its
graph and half of the one-row drafts did not (tier64k conv: 0 of 200 and 199 of 399 reused; 0.20 ms of build and
0.06 ms of allocation for the catch-up batch, 0.08 ms of build for the first one-row draft, every step). An MTP
context's plain decodes of up to 16 rows now run on the per-shape entries the chained drafts already keep
(`mtp_chain_entry_for`: a scheduler and its graphs a row count, the plain entries' schedulers set up as the context's
own), the entry swapped in until the ubatch's outputs are read (glue, on by default, `LLAMA_MTP_SHAPE_GRAPHS=0` keeps
one graph; ledger row D3).

Round K3, D3, the verify's CUDA graphs as the context grows: Basalt captures its verify graph once per window and keeps
it, its attention reading the context's length from device memory (paged KV, `step_t`). The fork's verify graph holds
the KV view's length, padded to 256 cells, so every 256 tokens the graph is rebuilt and ggml-cuda saw changed
properties: it reset the graph's warmup and ran the verify eagerly until two calls agreed, one or two steps of 17-31 ms
more each (graph-level trace, tier64k conv), then captured the 13 graphs. A captured graph whose properties change is
now captured again at once and its instances updated in place; a graph that changed on 3 calls in a row falls back to
the warmup (glue, on by default, `GGML_CUDA_GRAPH_RECAPTURE=0` keeps the warmup; ledger row D3). The capture step itself
still costs 10-35 ms a growth (the graph's rebuild, 13 captures, about 10 instantiations where the update fails).

Round K3, D3, the swaps' source memory: Basalt pins its RAM expert tier (15.69 GiB page-locked on this pack) and
copies a swap in pieces of 1 MiB (`src/core/expert_tier.cpp`, `ExpertTier::issue` and its drain;
`include/basalt/core/tier_policy.hpp`, `kPieceBytes`), so that a copy queued later on the copy engine (a window's rows,
the drafter's result) waits for one piece at most. The fork kept its host experts locked resident in the mapping
(`lock_resident`), pageable for the driver: an admission's copies were staged through the driver's own buffers, and the
link probe, from a host buffer of the device's type, read anything from 6.7 to 40 GB/s from one load to the next (the
adaptive tier's swap budget follows it, 13 to 80 swaps a round). The MoE cache now pins its host expert ranges in place
(`cudaHostRegister`, 16.88 GiB, through a CUDA entry point that does not depend on `GGML_CUDA_REGISTER_HOST`), the
admitter copies a batch in pieces of 1 MiB with at most two queued, and the probe reads from the pinned experts (41.2-41.7
GB/s in every load). Pinned memory without the pieces made the drafts' copies wait behind whole batches (draft decode
0.40-0.53 -> 1.24-1.30 ms a step). Glue, on by default since its run on the card; `LLAMA_MOE_HOST_PIN=0` locks the
experts resident as before, `LLAMA_MOE_ADMIT_PIECE_KIB` sets the piece (0: a batch at once); ledger row D3.

Round K3, decode row V2, the shared expert on its own stream: Basalt's verify forks each layer's shared expert after
the router onto a stream of the device's highest priority and joins it where the combine reads it
(`src/models/qwen4exp/decode/verify/record_layer.cpp`, `sh_fork` and `sh_hi_`). The fork ran the shared expert's 13
kernels a layer on the main stream after the routed experts (25 us a layer, 0.94 ms a step). ggml-cuda's
`graph_optimize` now finds the same regions in any graph of up to 32 tokens with CUDA graphs on
(`ggml/src/ggml-cuda/shexp-stream.cu`): the join is the ADD `ffn_out-N` of the routed output and
`ffn_shexp_gated-N`, the fork the last node both branches need (the walk stops at the previous join), the side
branch every node only the shared expert needs. The region runs on upstream's concurrent-event machinery in a new
contiguous mode (the branches keep their graph order, no fusion crosses the join), both branches' tensors and every
input from outside the region stay allocated until the join (the scheduler's split-input copies included: freed at
their last reader inside the region, their memory went to the side branch), the evaluator drops an invalid region on
its own instead of all of them, the second stream is created at the highest priority and the CUDA graphs are
instantiated with node priorities. Glue, on by default since its run on the card (`GGML_CUDA_SHEXP_STREAM=0` turns it
off, `GGML_CUDA_SHEXP_STREAM_PRIO=0` keeps the default priority; `GGML_CUDA_GRAPH_WHY=1` logs the first changed node
of a recapture); ledger row V2.

Round K3, decode row V1, the GDN layers' middle on Basalt's window: Basalt's verify runs a GDN layer's middle around
`gdn_window.cu`'s device code (in its persistent kernel, `mid_chain.cu`'s `k_mid`) and commits the state lazily, beside
the next layer (`gdn_commit.cu`, `gdn_commit_lazy`), with a layer's recurrent memory in its own rows: the state, then
the conv history, then the window's pending tokens. The fork ran 24 kernels a layer (88 us). Two ggml ops now carry
Basalt's form (`ggml_gdn_commit`, `ggml_gdn_window`, with CPU references in `ggml-cpu/ops.cpp`). The commit folds the
accepted tokens of the previous window (the speculative rollback's count) into the state and the conv history in place.
The window runs the conv, the q and k L2 norms, the gates (from the hidden state and the BF16 alpha and beta rows), the
recurrence and the gated norm. Up to 16 tokens it runs `dec_gdn_rec` and keeps its tokens pending (raw qkv, the conv
output, gate and beta) until the next commit, so a rejected draft costs no rollback. Above 16 tokens it runs
`dec_gdn_gates` and `gdn_recurrence` in pieces of 256 tokens on the state in place
(`ggml/src/ggml-cuda/basalt-gdn-window.cu`). The recurrent memory takes Basalt's rows when the model supports them
(`llama_model::gdn_basalt_supported`; qwen4exp requires replay rows of up to 16 tokens, the GDN geometry and types, and
each layer's device taking both ops), and its state io takes the row size from the tensor. The projections (qkv + z,
out) stay ggml's calls; Basalt's persistent kernel around them is not ported. Glue, opt-in (`LLAMA_GDN_BASALT=1`),
because its KLD is above the floor; ledger row V1.

Round K3, prefill row 4a, the streamed experts read in place: Basalt's prompt computes the routed experts from the cache slots where they sit and uploads only the missing ones. The fork's ring copied every cached expert of a layer into the ring entry each piece (27.6 GB of device copies a 16k prompt). Each ring entry now carries a slot map on the cache device (an expert's cache slot, or the ring slot its upload went to), written by the same upload stream as the weights, and the layer's products take the whole banks with `get_rows(slot map, selected)` as ids (`src/llama-moe-cache.cpp`, `build_stream`, `stream_begin`, `init_stream_inplace`). The Basalt glue recognizes that pattern (`basalt_slot_map_of`) and runs the two-term FP4 product on Basalt's per-expert pointer table (`Product::blobs`) built from the map, with an inverse table from slot to expert for the plan (`basalt_slot_blobs`, `basalt_slot_experts` in `ggml/src/ggml-cuda/basalt-experts.cu`); ggml-cuda's own path takes the slots as ids over the bank. Glue, on by default since its run on the card (`LLAMA_MOE_STREAM_INPLACE=0` keeps the copies); ledger row P8, prefill row 4a.

Round K3, prefill row 4b, the layer-major prompt order: Basalt's prompt runs every piece of a chunk through one layer before the next (`stream_all`, `src/models/qwen4exp/prefill/prefill.cpp`), so each layer's experts cross the link once a chunk, and its residual rows for the chunk sit in device memory between layers. The fork's ubatches ran each piece through all layers, so a layer's experts were streamed once a piece. With `LLAMA_PROMPT_LAYER_MAJOR=g` and `--moe-stream`, a batch of P pieces runs the layers in groups of g: group 0 applies each piece's memory slot and saves its placement (`replay_save` on the KV, recurrent, hybrid and indexed-hybrid memory contexts); later groups return to it (`replay_seek`) and read the residual rows of the previous group from a boundary tensor of [width, n_ubatch, P] F32 lent from the streamed cache group's slots below the ring (`lm_begin`, `src/llama-moe-cache.cpp`); the last group runs in `decode`'s own loop with the outputs. The ring holds 2g entries and the groups alternate halves, so a group's experts are uploaded once and every piece after the group's first reuses its tickets. The models' builders take a layer range (`il_begin`, `il_end`; `qwen4exp`, `qwen35moe`) and expand their unused inputs (`lm_expand_inputs`). Off for PLE models, taps, embeddings, the MTP chain, non-causal attention, several sequences in a piece, a first piece below the stream threshold and a KV with a host tail; if the memory cannot save its placement the batch runs piece by piece. Glue, opt-in (`LLAMA_PROMPT_LAYER_MAJOR` unset keeps the piece order); prefill row 4b, run owed.

Round K3, prefill row 5, the prompt path warmed at load: Basalt's server runs two internal prompts before it takes requests (`warm_prompt_path`, `serve/qfn_serve.cpp`): one of a chunk plus one token and one of half a chunk plus 257, token ids from a fixed LCG (1000 to 4999), each prefilled and then released, with the cache's usage counts saved before and restored after, so the first real prompt finds the prompt kernels loaded, the graphs built and the buffers sized for both a full and a partial chunk. With `--prompt-warmup`, the server's `init` does the same through slot 0 (`warm_prompt_path` in `tools/server/server-context.cpp`): two completion tasks of `n_batch + 1` and `n_batch / 2 + 257` positions with one token to predict and no prompt cache, run by `update_slots` until done; with the elastic KV a pass shrinks by 256 positions (down to 1,024) until its cells fit beside the cache as it is, and is skipped if they still do not, as Basalt's (`llama_elastic_room_wanted` over the manager's `room_wanted`, Basalt's `slot_room_wanted` in `serve/qfn_slots.cpp`); then the slot's prompt is cleared, the elastic KV trimmed to its floor and the metrics reset. `llama_moe_usage_save` and `llama_moe_usage_restore` (`src/llama-moe-cache.cpp`) keep the tier's usage and hit counts as Basalt's `drive.d.usage` copy does. Glue, opt-in; prefill row 5 measured on the card: the first 16k prompt +14.5 % (6,355 against 5,548 tok/s), the server ready 6 s later; it stays opt-in.

Round B, the card budget and the elastic KV: Basalt's virtual memory layer, which reserves an address range and maps
and unmaps physical memory under it through the runtime's driver entry points. ggml-cuda compiles it unless
`GGML_CUDA_NO_VMM` is set.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `include/basalt/core/vmm.hpp` | `include/basalt/core/vmm.hpp` | none |
| `src/core/vmm.cpp` | `src/core/vmm.cpp` | none |

The glue over it (`--kv-elastic`, `--vram-reserve-mib N`, default 1,024): `ggml/src/ggml-cuda/basalt-elastic.cu` gives
ggml-cuda an elastic buffer (a reserved range, mapped and unmapped by whole granules, zeroed when mapped), exposed as
five backend procs (`ggml_backend_elastic_*`). `src/llama-elastic-arena.cpp` rewrites Basalt's `KvArena`
(`decode/kv_arena.cpp`: the KV tensors' cells in pages, mapped in extents of the grow step) and the segmented arena of
its expert cache (`core/expert_cache.cpp`: the cache's slots in segments, the first ones unmapped while the KV holds
their VRAM) over those buffers. `src/llama-elastic.cpp` rewrites Basalt's manager rules (`serve/kv.cpp`'s
`kv_fit_side`, `kv_release_side` and `cache_regrow_side`; `program/image_loan.cpp`'s `kv_cache_spare_granules` and
`kv_ceiling`) for one card and one session: the attention KV backs Basalt's floor (32,768 cells) at load, `prepare`
grows it by Basalt's step (16,384 cells) when the ubatches need cells, from the free VRAM above the reserve and then
from the MoE cache's first slots (retired from its LRU, `src/llama-moe-cache-lru.h`, and refilled with the most used
experts when they come back), and `llama_elastic_trim` gives the cells above the ones in use plus a step back, the cache
taking them again at once. The server trims where Basalt's `slot_kv_trim` runs: a request whose prompt is cut, a slot
erase, and the context-shift path that rebuilds the cache. Glue, opt-in.

Round B, the single configuration: Basalt sizes a prompt chunk by what its buffers may take (`plan_lend` in
`serve/loans.cpp`: the largest chunk on a 256-token grid whose `Prefill::bytes_needed` fits the slots the cache lends),
and its prompt attention reads only the cells the indexer selects, so its buffers do not grow with the context. The
fork's graphs hold masks of cells x tokens (the attention mask, QSA's selection mask, the indexer's scores and pool
mask), and llama.cpp reserves them for every cell of `-c`. With `--ubatch-fit-cells N` (glue, opt-in) the context
reserves the graphs for a full ubatch at N cells (`set_reserve_cells` on the memory: the full context's n_kv and the
indexer's pools) and for the ubatch of a batch over all the cells at all of them, and `decode` runs a batch whose graphs
span more than N cells (`n_kv_bound`) in ubatches of `n_ubatch x N / cells` tokens, on Basalt's 256-token grid: the
chunk sized by the budget, with cells x tokens as the fork's bytes.

Round L, the prefill ledger's rows (2026-12-14): one opt-in switch a row, a name in `GGML_CUDA_BASALT_ON` decided only
through `ggml_cuda_basalt_sw_on` (`ggml/src/ggml-cuda/basalt-wgemm.cu`). When a CUDA backend starts it prints the
decision of each switch the variable names (ON, or OFF with the reason), and each use is counted: a line at the 1st,
2nd, 4th ... use and the totals at exit. Glue.

- Row 1, the dense projections (`q8prompt`): Basalt's prompt path runs a Q8_0 matrix on its per-32 Q8 GEMM
  (`src/prefill/q8_gemm.cu`, already ported in round K0 and unused until now; `models/qwen4exp/prefill/projection.cpp`,
  `dense_proj`'s native branch: the FP16 rows rounded per 32 values, the products on the int8 tensor cores). The pack's
  I8 projections ran on `dense_sk`'s tensor-core form at prompt widths, or on Basalt's i8 GEMM with one activation
  scale a token (`i8prompt`, opt-in for its KLD). The glue (`basalt_q8_prompt` in
  `ggml/src/ggml-cuda/basalt-dense.cu`) runs them on `q8::gemm` at dense_sk's precision: the activations through
  `q8::quantize`, the codes read in place, the weight's block scales written per call as the row's scale. The FP16
  plane holds the scale times 2^12 and the activation scales carry 2^-12, so FP16's 11 bits cover row scales from
  1.5e-8 to 16.
- Row 2, the attention (`qsaunion`): Basalt's prompt path runs a QSA layer of 16 query heads over 2 KV heads on its
  block-union kernel (`src/models/qwen4exp/kernels/qsa_prompt_union.cu`, adapted by Basalt from NInfer, Apache-2.0,
  credited in Basalt's THIRD_PARTY_LICENSES; `models/qwen4exp/prefill/qsa.cpp`): eight adjacent queries share one CTA
  per KV head that walks the union of their selected 4-cell blocks once, and a tile whose union passes 1,280 blocks
  takes the split-D kernel per query. Ported unchanged as target `ggml-basalt-prompt-union` (table below). The glue
  (`ggml/src/ggml-cuda/basalt-qsa.cu`) takes a `FLASH_ATTN_EXT` whose mask is a `TOP_K_MASK` over a zero mask (the
  fork's QSA selection) at Basalt's shapes, builds each query's cells in ascending order from `TOP_K_MASK`'s own
  inputs with its rules (Basalt's `ids` and `steps`), maps a cell to its K/V row with the identity page table at page
  size 1, and gives the kernel FP16 rows: an F16 cache in place, a quantized cache through ggml-cuda's FP16 converter
  (the pass ggml-cuda's FlashAttention makes for it today). Basalt's INT8 mode reads its own int8 layout (an FP16
  scale per 64 values), not q8_0's 34-byte blocks, so it is not used; the kernel writes FLASH_ATTN_EXT's FP32 rows
  (its ungated form), and the gate and the o-projection stay ggml nodes.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `src/models/qwen4exp/kernels/qsa_prompt_union.cu` | `src/models/qwen4exp/kernels/qsa_prompt_union.cu` | none |

- Row 3, the hyper-connection reads (`hcprompt`): Basalt's prompt path keeps the hc-wide residual in BF16 between reads
  and runs each read of a prompt chunk as three launches (`models/qwen4exp/prefill/kernels.cu` and
  `kernels_body.inc`; `prefill/layer.cpp`): `hc_read_f8` applies the previous half's write in place on the BF16
  residual (scale `2*sigmoid(inject/hc)`, rounded to BF16 as stored), takes the stream norms, the inject logits from
  the F32 normed rows and their E4M3 image under one scale a token (amax/448); `fp8_a8_gemm_f32` is the down product
  (`kernels/fp8_gemm.hpp`, BF16 row scales); `gr_up_mix_f8` takes the SiLU of the rank vector into E4M3 under one
  scale a token and runs the up product with the sigmoid gate and the stream mean in its epilogue. Ported unchanged
  as target `ggml-basalt-prefill-kernels` with the files its link needs (table below). The kernels hold n_embd and the
  rank as constants of the pack shapes in `shape.hpp`, chosen before each launch through `active_shape_index_ref()`
  (from the fork's `glue/qwen4exp_shape.cu`, compiled in the C++20 target: `shape.hpp` does not build as C++17).
  The glue: a second form of the fork's fused read, `ggml_hc_mix_bf16` (op param 4 = 1): its F32 result holds R' in
  BF16 (two values a slot), then mixed and inject in F32; a chain's first read takes the F32 residual (Basalt's
  `to_bf16` narrows it into the result), each later read is a view of that result and runs in place on its BF16
  plane, as Basalt's does on its residual buffer (`ggml/src/ggml-cuda/basalt-hc.cu`, `hc_prompt_run`). The block
  output goes to BF16 with a cast (Basalt's projections write it in BF16). The graph (`src/models/qwen4exp.cpp`)
  takes the form for a read of more than 512 tokens with an inject matrix when the context's probe found the device
  takes it (`fused_hc_mix_bf16`, probed at 513 tokens a sequence; the device takes it only with the switch on); the
  decode window and the head keep the F32 form. Whatever reads the streams themselves (a control vector, PLE, a
  layer tap, the layer-major boundary, h_nextn, the head) reads them after `hc_flush`, which ends a chain in F32;
  the DFlash2 block tap copies its plane, which the next read overwrites. The CPU reference
  (`ggml_compute_forward_hc_mix_bf16`) follows the same roundings; `test-hc-mix` checks it against the unfused ops,
  the in-place chain against separate reads, and with the switch on the card against the CPU.

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `include/basalt/models/qwen4exp/prefill/kernels.hpp` | `include/basalt/models/qwen4exp/prefill/kernels.hpp` | none |
| `src/models/qwen4exp/prefill/kernels.cu` | `src/models/qwen4exp/prefill/kernels.cu` | none |
| `src/models/qwen4exp/prefill/kernels_body.inc` | `src/models/qwen4exp/prefill/kernels_body.inc` | none |
| `include/basalt/models/qwen4exp/kernels/mrope.hpp` | `include/basalt/models/qwen4exp/kernels/mrope.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/router_top10.hpp` | `include/basalt/models/qwen4exp/kernels/router_top10.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp` | `include/basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/rope_scaling.hpp` | `include/basalt/models/qwen4exp/kernels/rope_scaling.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/native_rope.hpp` | `include/basalt/models/qwen4exp/kernels/native_rope.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/qsa_seg.hpp` | `include/basalt/models/qwen4exp/kernels/qsa_seg.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp` | `include/basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp` | none |
| `src/models/qwen4exp/kernels/native_rope.cu` | `src/models/qwen4exp/kernels/native_rope.cu` | none |
| `src/models/qwen4exp/kernels/router_top10.cu` | `src/models/qwen4exp/kernels/router_top10.cu` | none |
| `src/models/qwen4exp/kernels/smem_opt_in.cuh` | `src/models/qwen4exp/kernels/smem_opt_in.cuh` | none |
| `src/models/qwen4exp/kernels/native_qsa_indexer.cu` | `src/models/qwen4exp/kernels/native_qsa_indexer.cu` | none |
| `src/models/qwen4exp/kernels/native_qsa_indexer_body.inc` | `src/models/qwen4exp/kernels/native_qsa_indexer_body.inc` | none |

Round M, the prompt read's kernels (`docs/development/basalt-port.md`, "Round M: the prompt read's kernels"):

- The cell-ids attention (`qsarows`): the fork's cell-ids QSA path (`LLAMA_QSA_IDS=1`) gives FlashAttention each
  query's selected cells as ids (`ggml_flash_attn_ext_rows`) over the q8_0 cache. Basalt's block-union kernel and its
  split-D fallback (`qsa_prompt_union.cu`, ported in round L) read FP16 pools or Basalt's own INT8 layout, so the
  fork's file `glue/qsa_rows_q80.cu` (fork code, not a port) carries Basalt's `union_kernel` unchanged and its two
  attention kernels with one change each: the stage copies a cell's q8_0 row (34-byte blocks) into shared memory and
  expands it to FP16 there (the codes exact, the block scale applied as Basalt's INT8 mode applies its own), so the
  cache is read in place and nothing is converted. The glue (`ggml/src/ggml-cuda/basalt-qsa-rows.cu`) builds Basalt's
  `ids` and `steps` from the node's cell ids and mask (live cells compacted, the largest last, as `union_kernel`
  reads it).
- The selection (`qsaselect`): Basalt's prompt selection, ported unchanged as target `ggml-basalt-qsa-select`
  (table below): `qsa_block_scores_bf16` (NInfer's BF16 block scorer, credited in Basalt's THIRD_PARTY_LICENSES),
  `qsa_block_topk_part` (the partitioned radix top-k) and the scorers and top-k they fall back to. They run the fork's
  op `GGML_OP_QSA_SELECT` (graph switch `LLAMA_QSA_SELECT=1`, with `LLAMA_QSA_IDS=1`), called as Basalt's prefill
  calls them (`prefill/qsa.cpp`: windows of queries whose scores fit 24 MB). The glue
  (`ggml/src/ggml-cuda/basalt-qsa-select.cu`) writes Basalt's step records with the ubatch's other sequences' pools
  counted as blocks that score -inf (one sequence: Basalt's records), and maps Basalt's cells (`4b + r`, the tail's
  `4 n_bid + r`) to the cache's cells in place.
- The PLE block (`pleprompt`): Basalt's batch PLE kernels (`native_ple_postops_body.inc`: the grouped norms and
  gate, the normalized value rows, the dilated conv over the history with SiLU and the residual add) copied unchanged
  into `glue/ple_batch_body.inc` and launched by `glue/ple_batch.cu` as `native_ple_postops_batch` launches them; one
  fork kernel writes the state and the chunk's normalized rows for the fork's conv-state store (rollback slots need
  every row), in place of Basalt's `history_batch_kernel`. They run the internal op `ggml_internal_ple_post`
  (`basalt-ple.cu`, opt-in `GGML_CUDA_BASALT_ON=pleprompt`).
- The GDN chain of the replay graph (`gdnreplay`): `basalt-gdn.cu` matches the form `build_conv_state_replay` and
  `build_recurrent_attn_replay` build with a drafter loaded; the kept tokens go through ggml-cuda's replay kernel
  (unchanged), then Basalt's `gdn_recurrence` as for `gdnprompt`. The drafter's replay rows stay on ggml-cuda's
  nodes (opt-in `GGML_CUDA_BASALT_ON=gdnreplay`).

| Fork file (under `ggml/src/ggml-cuda/basalt/`) | Basalt file | Changes |
|---|---|---|
| `include/basalt/models/qwen4exp/kernels/qsa_select.hpp` | `include/basalt/models/qwen4exp/kernels/qsa_select.hpp` | none |
| `include/basalt/models/qwen4exp/kernels/qsa_two_pass.hpp` | `include/basalt/models/qwen4exp/kernels/qsa_two_pass.hpp` | none |
| `src/models/qwen4exp/kernels/qsa_select.cu` | `src/models/qwen4exp/kernels/qsa_select.cu` | none |
| `src/models/qwen4exp/kernels/qsa_topk_part.cu` | `src/models/qwen4exp/kernels/qsa_topk_part.cu` | none |
| `src/models/qwen4exp/kernels/qsa_select_wide.cu` | `src/models/qwen4exp/kernels/qsa_select_wide.cu` | none |
| `glue/ple_batch_body.inc` | `src/models/qwen4exp/kernels/native_ple_postops_body.inc` | lines 5-10 and 60-160 only, unchanged; a provenance header |

| Fork file | What it is |
|---|---|
| `ggml/src/ggml-cuda/basalt/glue/qsa_rows_q80.cu` | Basalt's `union_kernel` (unchanged) and its `union_attn_kernel` / `split_d_kernel` with the q8_0 stage (`union_attn_q80_kernel`, `split_d_q80_kernel`); derived from Basalt (MIT) and NInfer (Apache-2.0), written by an AI agent |
| `ggml/src/ggml-cuda/basalt-qsa-rows.cu` | the glue of `qsarows`: the node match, the lists kernel, the launches, the use counter |
| `ggml/src/ggml-cuda/basalt-qsa-select.cu` | the glue of `qsaselect`: the step records, the other sequences' blocks at -inf, the score windows, the cell map, the mask, the ON/OFF line and the use counter |
| `ggml/src/ggml-cuda/basalt/glue/ple_batch.cu` | the launches of Basalt's batch PLE kernels for hidden sizes 2048 and 2560 (`ple_batch`), and the kernel that writes the conv-state rows; fork code |
| `ggml/src/ggml-cuda/basalt-ple.cu` | the glue of `pleprompt`: the shape checks, the scratch from the pool (the chunk's rows and gates), the use counter |
| `ggml/src/ggml-cuda/basalt-gdn.cu` (round M) | `gdnreplay`: the replay graph's chain in the matcher (CONCAT along dim 1, the CONT conv input, GATED_DELTA_NET with replay inputs), the kept tokens replayed by ggml-cuda's replay-only launch before `gdn_recurrence`, the window transposed into Basalt's history, the use counter; the drafter's stores left on ggml-cuda's nodes |

Round M hooks (the hook table's rows of `qsarows` and `qsaselect`):

| File | Function or place | Identifier | What it does |
|---|---|---|---|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_compute_forward` (`GGML_OP_FLASH_ATTN_EXT`) | `ggml_cuda_basalt_qsa_rows(ctx, dst)` | the cell-ids QSA attention on Basalt's union kernel, q8_0 in place (`qsarows`, opt-in) |
| `ggml/src/ggml-cuda/basalt/CMakeLists.txt` | the targets | `ggml-basalt-qsa-rows`, `ggml-basalt-qsa-select`, `list(APPEND _basalt_targets ...)` | round M's targets linked into ggml-cuda |
| `tests/test-backend-ops.cpp` | `make_test_cases_eval` | `test_qsa_rows` | the union and split-D kernels against the CPU |
| `ggml/include/ggml.h`, `ggml/src/ggml.c` | the op enum, names, constructors | `GGML_OP_QSA_SELECT`, `ggml_qsa_select`, `ggml_qsa_select_mask` | the selection as one op (appended last: no op number moves) |
| `ggml/src/ggml-cpu/ggml-cpu.c`, `ops.cpp`, `ops.h` | `ggml_compute_forward`, `ggml_get_n_tasks` | `ggml_compute_forward_qsa_select` | the CPU reference |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_compute_forward`, `ggml_backend_cuda_device_supports_op` | `ggml_cuda_basalt_qsa_select`, `ggml_cuda_basalt_qsa_select_supported` | the op on Basalt's kernels (`qsaselect`) |
| `ggml/src/ggml-cuda/basalt-qsa-rows.cu` | `basalt_qsa_rows_mask_binary` | `GGML_OP_QSA_SELECT` | `qsarows` takes the op's mask as a binary mask |
| `ggml/src/ggml-cuda/basalt-qsa.cu` | `ggml_cuda_basalt_qsa_attn` | `ggml_basalt_glue::qsa_rows_q80` | `qsaunion` reads a q8_0 cache in place with qsarows' kernels (no whole-cache FP16 copy) |
| `src/llama-cparams.h`, `src/llama-graph.h`, `src/llama-context.cpp/.h` | the cparam, the fused-op probe, the counter | `qsa_select`, `LLM_FUSED_OP_QSA_SELECT`, `LLAMA_QSA_SELECT`, `qsa_select_count` | the graph switch, its ON/OFF line and its counter |
| `src/models/qwen4exp.cpp` | `build_qsa_ids` | `ggml_qsa_select`, `ggml_qsa_select_mask` | a prompt ubatch's selection as the op |
| `tests/test-backend-ops.cpp`, `tests/CMakeLists.txt` | the cases, the targets | `test_qsa_select`, `test-qsa-select` | the card against the CPU; the CPU against a brute force of Basalt's rule |
| `ggml/src/ggml-cuda/internal-ops.cu`, `ggml/src/ggml-cpu/ops.cpp` | the internal-op tables | `"ggml_internal_ple_post"`, `ggml_compute_forward_internal_ple_post` | the PLE block as one op on the card (`pleprompt`) and its CPU reference |
| `ggml/src/ggml-cuda/basalt-wgemm.cu`, `.cuh`, `ggml/src/ggml-cuda/basalt/CMakeLists.txt` | the switch table, the targets | `pleprompt`, `GGML_CUDA_BASALT_SW_PLEPROMPT`, `ggml-basalt-ple` | the switch and the target |
| `src/models/qwen4exp.cpp` | `build_ple` | `"ggml_internal_ple_post"`, `build_conv_state_store(inp, conv_states_all, padded`, `inp->rep_cols_p` | a prompt ubatch's PLE block as the op; the conv state written from its output, with `rs_replay` too (the window as the state, the replay store from the op's rows) |
| `tests/test-backend-ops.cpp`, `tests/CMakeLists.txt` | the cases, the targets | `test_ple_post`, `test-ple-post` | the card against the CPU; the CPU against `build_ple`'s nodes |
| `ggml/src/ggml-cuda/basalt-wgemm.cu`, `.cuh`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `.cuh` | the switch table, the GDN op | `gdnreplay`, `GGML_CUDA_BASALT_SW_GDNREPLAY`, `ggml_cuda_gated_delta_net_replay_state` | the switch; the replay-only launch of the op's replay path for `basalt-gdn.cu` |
| `tests/test-backend-ops.cpp` | `test_gdn_prompt` | `n_pend`, `build_replay` | the replay form a drafter forces, the card against the CPU |

Round M, the decode step's kernel (`docs/development/basalt-port.md`, "Round M: the decode step"):

- The cell-ids attention of a decode or verify window (`qsadec`): Basalt's verifier runs `qsa_dec_attn`'s
  tensor-core kernel (`verify_attn` and `verify_attn_merge` in `qsa_dec_attn_body.inc`) for the rows of every window of
  an INT8 cache with 8 query heads a KV head. It reads Basalt's INT8 layout (codes, one FP16 scale per 64 values) through
  a page table, not q8_0's 34-byte blocks, so the fork's file `glue/qsa_dec_q80.cu` (fork code, not a port) carries the
  two kernels and their helpers with the stage changed: a row is a KV cell read at cell * nb1 + head * nb2, its q8_0 row
  copied whole and expanded to FP16 by Basalt's exact-code step times each block's scale; the arithmetic is Basalt's as
  written. The glue (`ggml/src/ggml-cuda/basalt-qsa-dec.cu`) builds Basalt's `ids` and `steps` from the node's cell ids
  and mask (live cells compacted in list order, the KV length -1 so no list is read as a whole prefix).
- The selection of a decode or verify window (`LLAMA_QSA_SELECT_DEC`): the merged prompt branch's op
  `GGML_OP_QSA_SELECT`, built for a window of 16 tokens or fewer (under 17 a sequence); in its CUDA glue
  (`ggml/src/ggml-cuda/basalt-qsa-select.cu`, fork code) a call of 16 queries or fewer runs the pair Basalt's
  verifier runs (`decode/verify/record_qsa.cpp`): `qsa_block_scores` (FP32) with no active-block bound and the
  identity skip, then `qsa_block_topk` (its thread-block cluster form for calls of up to 16 queries), from the
  target `ggml-basalt-qsa-select` as built. The step records, the other sequences' blocks and the cell map are
  the prompt branch's glue.
- The pooled-only indexer store (`LLAMA_QSA_POOLED_STORE`): Basalt's `idx_pooled` (`decode/layer.cpp`: max_cells /
  block + 2 F32 rows of idx_dim per QSA layer, read in place by `qsa_block_scores` as pooled + b x stride), kept
  by the fork's hybrid indexer memory beside its q8_0 rep rows (fork code, no Basalt file: Basalt's store is an
  arena array, here a ggml tensor per layer). The graph writes each fresh pooled key to its pool's row and hands
  the QSA layer a view of rows 0 .. n_pool - 1 in place of the q8_0 gather. Mode 1 stores the q8_0 values the
  gather reads (the chain's bits), mode 2 Basalt's unrounded FP32. One sequence only.

| Fork file | What it is |
|---|---|
| `ggml/src/ggml-cuda/basalt/glue/qsa_dec_q80.cu` | Basalt's `verify_attn` and `verify_attn_merge` with the q8_0 stage, each changed line marked `fork:`; derived from Basalt (MIT) and NInfer (Apache-2.0), written by an AI agent |
| `ggml/src/ggml-cuda/basalt-qsa-dec.cu` | the glue of `qsadec`: the node match, the lists kernel, the launch, the use counter |

Round M hooks of the decode step's kernels (the hook table's rows of `qsadec`, `seldec` and `pstore`):

| File | Function or place | Identifier | What it does |
|---|---|---|---|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_compute_forward` (`GGML_OP_FLASH_ATTN_EXT`) | `ggml_cuda_basalt_qsa_dec(ctx, dst)` | the cell-ids QSA attention of 1 to 16 queries on Basalt's verify attention, q8_0 in place (`qsadec`, opt-in) |
| `ggml/src/ggml-cuda/basalt/CMakeLists.txt` | the targets | `ggml-basalt-qsa-dec`, `list(APPEND _basalt_targets ggml-basalt-qsa-dec)` | the kernel's target linked into ggml-cuda |
| `tests/test-backend-ops.cpp` | `make_test_cases_eval` | `test_qsa_rows(65536, 2304, n_q_dec)` | the kernel against the CPU at 1, 3, 8 and 16 queries |
| `src/models/qwen4exp.cpp` | `build_qsa_ids` | `qsa_dec_win ? cparams.qsa_select_dec && n_tokens <= 16 : cparams.qsa_select` | a decode or verify window's selection as the merged op (`LLAMA_QSA_SELECT_DEC`, opt-in) |
| `src/llama-context.cpp`, `.h`, `src/llama-cparams.h`, `src/llama-graph.h`, `.cpp` | the constructor, `resolve_fused_ops`, `process_ubatch` | `"LLAMA_QSA_SELECT_DEC"`, `llm_fused_op_qsa_select_dec_probe`, `qsa_select_dec_count(`, `qsa_select_dec_layers` | the switch's one reader, its device check and ON line, its counter |
| `ggml/src/ggml-cuda/basalt-qsa-select.cu` | `ggml_cuda_basalt_qsa_select` | `bk::qsa_block_scores(`, `bk::qsa_block_topk(`, `basalt_qsa_sel_dec_count(` | a call of 16 queries or fewer on Basalt's verify-path pair |
| `tests/test-qsa-select.cpp`, `tests/test-backend-ops.cpp` | `main`, `make_test_cases_eval` | `a decode token past the top-k`, `test_qsa_select(9001, 0, 1)` | the op at decode and verify sizes |
| `src/llama-memory-hybrid-idx.h`, `.cpp` | `pstore_enable`, `set_input_kpool` | `pstore_enable(`, `nstore[i_new] = (int64_t) pi;` | Basalt's pooled-only store per QSA layer and each new pool's row (`pstore`, opt-in) |
| `src/models/qwen4exp.cpp` | `build_inp_kpool`, `build_qsa_sel` | `ggml_set_rows(ctx0, ps, pv, inp_kpool->new_pool_store)`, `pooled = ggml_view_2d(ctx0, w, ...)` | the pooled keys written to the store and read in place, no gather |
| `src/llama-context.cpp`, `.h`, `src/llama-graph.h`, `.cpp` | the constructor, `process_ubatch` | `"LLAMA_QSA_POOLED_STORE"`, `qsa_pstore_count(`, `qsa_pstore_layers` | the switch's one reader, its ON line, its counter |

## Hooks in upstream-owned files

The glue calls into these files from code the fork shares with upstream llama.cpp, where a merge can drop a call
without any test failing (the kernel then never runs and the fork falls back to its own path). Each row names the file,
the function that holds the hook and an identifier that is present only while the hook is. A merge check looks for each
identifier in its file. The check is `scripts/check-fork-hooks.py` over `docs/development/fork-hooks.tsv`, where these
hooks are the rows of the features `basalt-dense`, `basalt-wgemm`, `basalt-experts`, `basalt-factor`, `basalt-gdn`,
`basalt-build` and `basalt-loader`, plus the port's rows of `moe-stream`, `moe-host-op`, `host-register`, `qwen4exp`, `staged-copy`, `stream-plan`, `cuda-graph-pad`, `spec-prefetch`, `host-upload`, `greedy-lean`, `ple-defer`, `argmax-cluster`, `greedy-batch`, `mtp-shape-graphs`, `cuda-graph-recapture`, `host-timing`, `step-timing`, `moe-host-pin`, `shexp-stream`, `gdn-basalt-window`, `graph-mem-report`, `prompt-layer-major`, `elastic-kv`, `prompt-warmup`, `ubatch-fit`, `basalt-switches`, `q8prompt`, `qsaunion`, `hcprompt`, `vram-budget`, `draft-ctx-rows`, `dflash2-pack-load`, `draft-tap-rows`, `qsa-ids`, `shape-graphs` and
`draft-cumulative`, and for design e's chain the rows of `mtp-nextn` (a fork feature older than the port)
(`docs/development/fork-inventory.md` explains each). A new hook gets its row here and in the table in the same commit.

| File | Function or place | Identifier | What it does |
|---|---|---|---|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | includes | `basalt-dense.cuh`, `basalt-wgemm.cuh`, `basalt-experts.cuh`, `basalt-factor.cuh` | the glue of rounds K0 and K1 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_compute_forward`, `case GGML_OP_MUL_MAT` | `ggml_cuda_basalt_dense` | I8 weights on Basalt's dense_sk |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_compute_forward`, `case GGML_OP_MUL_MAT` | `ggml_cuda_basalt_wgemm`, `ggml_cuda_basalt_fp8_prompt` | FP8 E4M3 weights on window_gemm and the FP8 prompt GEMM |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_backend_cuda_device_supports_op`, `case GGML_OP_MUL_MAT` | `ggml_cuda_basalt_dense_supported` | CUDA takes I8 weights |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_graph_evaluate_and_capture` | `ggml_cuda_basalt_try_experts` | matcher: gate, up, GLU, down on the grouped expert kernel |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_graph_evaluate_and_capture` | `ggml_cuda_basalt_try_factor` | matcher: the S1_32 factor chain |
| `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml-cpu/quants.c` / `.h` | `type_traits_cpu` | `[GGML_TYPE_I8]`, `ggml_vec_dot_i8_f32` | the CPU dot of row-scaled int8 rows |
| `ggml/src/ggml-cuda/CMakeLists.txt` | file | `add_subdirectory(basalt)`, `GGML_CUDA_BASALT_TARGETS`, `GGML_CUDA_BASALT`, `dense_sk.cu` | the Basalt CUDA targets |
| `src/CMakeLists.txt` | file | `add_subdirectory(basalt)`, `llama-basalt-port`, `llama-basalt.cpp`, `LLAMA_BASALT_CPU_POOL`, `llama-moe-tier.cpp` | the host-side port, the CPU expert pool, and the adaptive tier's ranking compiled with the hosted MoE |
| `tests/CMakeLists.txt` | file | `test-basalt-view`, `test-basalt-dense` | the port's tests |
| `src/llama-model-loader.cpp` / `.h` | constructor, `load_all_data` | `llama_basalt_is_pack`, `llama_basalt_view`, `basalt_filled`, `BASALT_IDX_PACK`, `BASALT_IDX_DERIVED` | the `.basalt` load format |
| `src/llama-model-loader.cpp` | `load_all_data` | `pinned %.2f MiB of mapped model memory` | the pinned size, as a warning |
| `src/llama-mmap.h` / `.cpp` | `llama_file` | `in_memory_t` | the region of the tensors derived at load |
| `src/llama-context.cpp` | `llama_context::sched_copy_experts` | `src_stride` | expert copies from strided blobs |
| `src/llama-moe-cache.cpp` / `.h` | file | `basalt::`, `kStreamAllMinDefault`, `basalt::platform::lock_resident`, `get_stream_scales` | stream-all size, the CPU pool's resident pages, the ring's scales |
| `src/llama-graph.cpp` | `llm_graph_context::build_lora_mm_id` | `get_stream_scales` | the ring's scales in expert order |
| `include/llama.h`, `common/common.h`, `common/arg.cpp` | params, flags | `moe_host_op`, `moe_stream`, `--moe-host-op`, `--moe-stream` | the hosted MoE and prefill streaming switches |
| `src/models/qwen4exp.cpp` | MTP tensors | `LLM_TENSOR_NEXTN_DRAFT_HEAD_IDS` | the draft vocabulary |
| `tests/test-backend-ops.cpp` | `make_test_cases_eval` | `test_mul_mat_i8_rows`, `test_moe_blob`, `test_factor_experts` | the kernels against the CPU |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | includes | `#include "ggml-cuda/basalt-gdn.cuh"` | the GDN prompt chain glue |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_graph_update_required` | `offsetof(ggml_tensor, buffer) - sizeof(enum ggml_type)` | the padding after `type` is zeroed in the copied node before the property compare, so a rebuilt but identical graph keeps its CUDA graph (fork fix; ledger row D3) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_graph_evaluate_and_capture` | `ggml_cuda_basalt_gdn_reset` | clears a pending chain before each graph |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_graph_evaluate_and_capture` | `ggml_cuda_basalt_gdn_take`, `ggml_cuda_basalt_gdn_begin` | records a chain at its CONCAT, runs it at its last node, skips its other nodes |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_backend_cuda_graph_optimize` | `ggml_cuda_basalt_gdn_add_alloc_deps` | keeps the chain's inputs allocated until its last node |
| `ggml/src/ggml-cuda/common.cuh` | `struct ggml_backend_cuda_context` | `basalt_gdn` | the chain recorded for the graph being evaluated |
| `tests/test-backend-ops.cpp` | `struct test_gdn_prompt`, `make_test_cases_eval` | `GDN_PROMPT` | the chain against the CPU |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_backend_cuda_graph_compute` | `ggml_cuda_stream_plan_log` | the multi-stream plan of each distinct graph, built and checked against the allocator's placement before launch (`stream-plan.hpp` / `.cu`, glue, off unless `GGML_CUDA_STREAM_PLAN=1`; logs only in this step; design a) |
| `common/speculative.cpp` | `common_speculative_impl_draft_mtp`: the draft loop, the chain's cut, `begin`, `accept`; `common_speculative_init` | `cumulative`, `cumulative_discard`, `common_mtp_cumulative_seq` (`common/speculative-mtp-rule.h`), `DraftCumAdapt` | with `--spec-draft-cumulative`, an MTP draft stops by Basalt's cumulative rule instead of `p_min`, and each verified window moves the request's threshold; a window verified for another drafter (`is_other`) or dropped before verification is not observed (design e; review of round K, S3); a drafter other than draft-mtp logs that it ignores the switch (review M5) |
| `common/common.h`, `common/arg.cpp` | `common_params_speculative_draft`, flags | `draft_cumulative`, `--spec-draft-cumulative` | the switch, off by default |
| `tests/CMakeLists.txt` | file | `test-draft-cumulative` | the rule's CPU test |
| `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/getrows.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_compute_forward_get_rows`, `ggml_cuda_get_rows_switch_src0_type`, `ggml_backend_cuda_device_supports_op` | `ggml_compute_forward_get_rows_i8`, `(const int8_t *) src0_d`, `GGML_TYPE_I8` | the gather of I8 rows as their integer values (round L, the DFlash2 context rows) |
| `src/models/dflash.cpp` | `llama_model_dflash::graph_base::build_logits` | `llm_graph_input_draft_ctx_rows`, `ctx_slot` | the drafter's logits score the context rows beside the listed ones (`--spec-draft-ctx-rows`) |
| `src/llama-graph.h` / `.cpp`, `src/llama-context.cpp` / `.h`, `src/llama-ext.h` | `llm_graph_params`, `llm_graph_input_draft_ctx_rows`, `llama_context::graph_params`, `draft_ctx_rows_*` | `draft_ctx_rows`, `llama_draft_ctx_rows_*` | the ring (Basalt's `Dflash2CtxRows`) in the draft context, its graph form and the API |
| `common/speculative.cpp`, `common/common.h`, `common/arg.cpp`, `tests/CMakeLists.txt` | `common_speculative_impl_draft_dflash`, flags | `llama_draft_ctx_rows_note_prompt`, `llama_draft_ctx_rows_note`, `draft_ctx_rows`, `--spec-draft-ctx-rows`, `test-dflash2-vocab` | the prompt and each anchor are noted, the switch with its ON/OFF line and use counters, Basalt's test |
| `src/llama-model-loader.cpp` | constructor | `new llama_file(basalt->path.c_str()` | a pack part's path (`PACK#dflash2`) opens the pack's file (round L, the DFlash2 drafter from the pack) |
| `src/llama-context.cpp` / `.h`, `src/llama-ext.h` | `llama_context::decode`, `extract_layer_inputs`, the API | `extract_layer_inputs(res, n_tokens_prev, ubatch)`, `layer_inp_pos_min`, `llama_set_embeddings_layer_inp_pos_min`, `llama_embeddings_layer_inp_rows_skipped` | the target copies a sequence's layer-input rows from its floor only (round L, the DFlash2 tap rows) |
| `src/llama-model.cpp`, `src/llama-ext.h` | the API | `llama_model_n_swa_layers` | the drafter's sliding-window layers from its hyperparameters (the model's meta strings leave out array keys), the tap rows' gate |
| `common/speculative.cpp` / `.h`, `common/common.h`, `common/arg.cpp`, `tools/server/server-context.cpp` | `common_speculative_impl_draft_dflash` (`prompt_end`, `process`, `begin`, `can_reuse_prefix`), `common_speculative_prompt_end`, flags, the prompt's batch | `tap_from[seq_id] - pos0`, `draft-dflash tap rows: `, `draft_tap_rows`, `--spec-draft-tap-rows`, `common_speculative_prompt_end(`, `common_speculative_draft_window_tap_restart` | the drafter takes a prompt's last 2,048 rows, a rewind past its window or a resume past its end restarts it, the switch with its ON/OFF line and counters |
| `src/models/qwen4exp.cpp`, `src/models/models.h`, `src/llama-memory-hybrid-idx.cpp` / `.h`, `src/llama-context.cpp` / `.h`, `src/llama-cparams.h`, `src/llama-graph.cpp` / `.h` | `build_qsa_sel`, `build_qsa_ids`, `build_attn_qsa`, `build_layer_attn`, `build_inp_kpool`, `set_input_kpool`, `resolve_fused_ops`, `process_ubatch`, `graph_max_nodes` | `build_qsa_ids(`, `res->qsa_ids_layers++`, `pool_range`, `llm_fused_op_qsa_ids_probe`, `getenv("LLAMA_QSA_IDS")`, `qsa_ids_count(` | round L piece 4, Basalt's QSA form: the scores in windows of queries, each token's selected cells by id, the attention over each token's list, the visible pools as a range; the switch, its device check, ON/OFF line and counter |
| `ggml/src/ggml-cuda/fattn.cu` | `ggml_cuda_flash_attn_ext`, `ggml_cuda_flash_attn_ext_rows_sliced` | `ggml_cuda_flash_attn_ext_rows_sliced(` | piece 4 on the card: a call over each token's cell list puts the tokens times the heads in one grid dimension (at most 65,535 blocks); a longer call runs in runs of slices, each on views of its own Q rows, mask rows, lists and output (not CPU-checkable: the card smoke found it) |
| `src/llama-context.cpp`, `src/llama-elastic.cpp` / `.h`, `tools/server/server-context.cpp` | `llama_context::vram_settle_final`, `llama_elastic_kv::give_to_reserve`, `settle`, `guard`, the server's load | `elastic_yield()`, `llama_elastic_yield(ctx_tgt)`, `give_to_reserve(` | Basalt's order at load: what comes after the draft model (the slots' speculative state, the warm-up, the last reserves) allocates with the expert cache at its floor, then the settle maps the rest; below the reserve the cache gives until the free memory read again is back (it reads 0 past the card) |
| `ggml/src/ggml-alloc.c`, `ggml/include/ggml-alloc.h`, `ggml/src/ggml-backend.cpp`, `ggml/include/ggml-backend.h` | `ggml_gallocr_alloc_graph`, `ggml_gallocr_release_buffers`, `ggml_backend_sched_release_buffers`, `ggml_backend_lend_buft_new` | `ggml_gallocr_release_buffers(`, `failed to allocate %s buffer again`, `ggml_backend_lend_buft_alloc_buffer`, `l->wrap(l->base,` | piece 3 (Basalt's prompt loan, serve/loans.cpp and serve/prompt.cpp): a scheduler's compute buffers of one type are freed with the plan kept and taken again at its sizes by the next allocation; a buffer type copies a base type and allocates through a lender (the expert cache's slots below the ring), wrapping the memory in a buffer of the base type that does not own it (the CUDA backend's async copies assert the device's own type), else the base type allocates |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_backend_cuda_buffer_context`, `ggml_backend_cuda_reg_get_proc_address` | `"ggml_backend_buffer_from_device_ptr"`, `if (borrowed)` | piece 3: a CUDA buffer over device memory someone else owns (the lent slots); freeing it gives nothing back |
| `src/llama-context.cpp` / `.h`, `src/llama-moe-cache.cpp` / `.h` | the constructor, `llama_context::sched_reserve`, `decode`, the destructor, `pp_setup`, `pp_plan`, `pp_batch_end`, `pp_return`, `llama_moe_cache::pp_lend`, `pp_pause`, `pp_end` | `LLAMA_PROMPT_LEND`, `pp_setup(mctx.get())`, `pp_plan(n_tokens_all, n_outputs_all)`, `pp_ub ? &pp_e`, `pp_end_r` | piece 3: a prompt batch above n_ubatch runs in chunks of up to n_batch tokens on a scheduler of its own whose device buffer the cache lends below the ring (Basalt's plan_lend: the largest chunk on the 256-token grid whose buffer, a line measured at reserve over all cells, the loan holds); between the batches of a prompt the slots go back empty, at the prompt's end the experts the loan took are refilled in Basalt's batches of a loan's return; `=host` is the CPU check (the context lends) |
| `src/llama-context.cpp` / `.h`, `src/llama-moe-cache.cpp` / `.h` | `llama_context::decode`, `process_ubatch`, the constructor | `struct pb_line`, `n_built++`, `t_compute_us +=`, `LLAMA_PROMPT_BATCH_LINE` | piece 3, part A's measure: under `LLAMA_PROMPT_BATCH_LINE=1` (off by default), a prompt batch's line with the graphs built (each an allocator run) and reused, and the host time outside the compute calls |
| `src/llama-context.cpp` / `.h`, `include/llama.h`, `tools/server/server-context.cpp`, `src/models/qwen4exp.cpp` | the constructor, `process_ubatch`, `prefetch_prompt`, `llama_prefetch_prompt`, the server's prompt batch, `take_unread`, the PLE input | `LLAMA_PLE_AHEAD`, `model.prefetch_next(*next,`, `llama_prefetch_prompt(ctx_tgt,`, `struct pt_end` | piece 3, part B: the per-layer table's rows of the next ubatch (the piece order) and of the next prompt batch (the server, the one-chunk order) read in the background while this one computes, when the table is read from the mapping; the PLE input's host time by part under `LLAMA_HOST_TIMING`; the unread-row filter in linear time |
| `src/llama-context.cpp` / `.h`, `src/llama-elastic.h` | the constructor | `LLAMA_ELASTIC_KV_SLOTS`, `mgr->step = LLAMA_ELASTIC_KV_GROW_SLOTS` | piece 5: Basalt's server figures for an elastic KV (pooled slots: 4,096 cells at start and a grow of 4,096, `kElasticKvBaseBatch` and `kKvGrowCells` in serve/verify.cpp) instead of a solo session's (32,768 and 16,384), opt-in, with its ON/OFF line |
| `src/llama-moe-cache.cpp` | `stream_begin`'s give-back, `pp_end` | `a prompt's loan returned: ` | piece 5: with `LLAMA_MOE_CACHE_LOAN_REFILL=1`, the experts refilled and traded when a prompt's loan comes back (the ring's lend or the lent prompt path), one line a prompt |
| `common/speculative.cpp` | `common_speculative_impl_draft_dflash`: the selector's walk, `begin`, the destructor | `dflash2_rule_offer(`, `dflash2_rule_window`, `dflash2_rule_report` | `--spec-draft-cumulative` on a DFlash2 head: the cumulative rule cuts the window; its counters every 256 windows, once a request and at exit |
| `src/llama-context.cpp` / `.h` | `llama_context::decode`, `mtp_chain_entry_for`, the constructor | `mtp_chain_entry_for(ubatch.n_tokens, true, shape_kind)`, `shape_graphs_report`, `LLAMA_SHAPE_GRAPHS`, `shape_graphs_draft`, `shape_graphs_verify` | a verify window and a DFlash drafter's decodes run on one kept graph per row count and kind (round L) |
| `src/models/qwen35.cpp`, `src/llama-context.cpp`, `src/llama-cparams.h`, `src/llama-graph.h`, `src/llama-ext.h` | `graph_mtp::build_chain`, the chain's readback, `allow_reuse`, the API | `mtp_chain_top`, `mtp_chain_top_k`, `llama_set_mtp_chain_top_k` | the chained draft also outputs each step's top 10 logits when the driver asks for them (design e, (1): the host-side cut) |
| `common/speculative.cpp` | `common_speculative_impl_draft_mtp`: the constructor, `draft_chain`, the draft loop | `chain_cut`, `draft_stops` | with p_min or `--spec-draft-cumulative`, the chain is cut on the host by the loop's own stop rule, now shared by both |
| `tests/CMakeLists.txt`, `tests/test-llama-archs.cpp` | file, `mtp_arch` | `test-mtp-chain`, `LLM_ARCH_QWEN35` | the chain against one decode per draft on a random Qwen3.5 MTP model, on the CPU |
| `tests/CMakeLists.txt` | file | `test-basalt-mmq-prompt` | the MMQ prompt walk's CPU test (decision, plan, scales) |
| `tests/CMakeLists.txt` | file | `test-moe-cache-loan` | the loan rules' CPU test on the MoE cache's residency table (trades, refill, the loan's size; design d) |
| `src/llama-context.cpp`, `src/llama-context.h` | `llama_context::llama_context`, `~llama_context`, `process_ubatch`, `decode`, `graph_compute`, `synchronize`; `struct host_timing` | `LLAMA_HOST_TIMING`, `host_t`, `host_t.every`, `host_t.n_ubatch1`, `host_t.sync_ms`, `host_t.miss`, `host_t.set_by` | the main thread's time per ubatch by phase, on stderr after each batch of 64 tokens or more, every N decodes with `LLAMA_HOST_TIMING=N` (N > 1), and when the context is freed; since round K3 (D3) also the decodes of one token in their own line, the device waits in `synchronize`, why a graph was not reused, the batched compute call split into the MoE cache's begin and the scheduler, and the inputs by class, with the context named target or draft (fork addition, off unless `LLAMA_HOST_TIMING` is set; ledger rows P9 and D3, design a) |
| `include/llama.h`, `src/llama-context.cpp` / `.h`, `src/llama-model.h`, `src/llama-mmap.cpp` / `.h`, `src/llama-impl.cpp` / `.h`, `src/models/models.h`, `src/models/qwen4exp.cpp`, `common/speculative.cpp` | `llama_prefetch_tokens`, `llama_context::prefetch_tokens`, `llama_model::prefetch_next`, `llama_prefetch_async`, `llama_prefetch_rows_async`, `llama_model_qwen4exp::prefetch_next` / `take_unread`, `llm_graph_input_qwen4exp_ple::set_input`, `common_speculative_impl_draft_mtp::prefetch_verify_rows` | `llama_prefetch_tokens`, `prefetch_next`, `llama_prefetch_async_done`, `take_unread`, `LLAMA_SPEC_PREFETCH` | Basalt's draft-time PLE prefetch (`decode/mtp/draft.cpp`, `prefetch_ple`): the MTP draft starts the verify rows' n-gram table reads in the background, the anchor's once the first step is launched, each draft's once the next step is, the last when the draft ends; the verify skips the rows whose reads are under way (glue, on by default since its run on the card, `LLAMA_SPEC_PREFETCH=0` turns it off; ledger row D3) |
| `ggml/src/ggml-backend.cpp`, `ggml/include/ggml-backend.h`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-context.cpp` | `ggml_backend_sched_new`, `ggml_backend_sched_copy_input`, `ggml_backend_sched_compute_splits`, `_reset`, `_alloc_graph`, `_synchronize`, `_free`; `ggml_backend_cuda_reg_get_proc_address`; `llama_context::sched_new`, `process_ubatch` | `ggml_backend_host_upload_batch`, `ggml_backend_sched_queue_host_upload`, `ggml_backend_sched_flush_host_uploads`, `host_upload_pending`, `ggml_backend_sched_set_deferred_host_uploads`, `ggml_backend_sched_wait_host_uploads`, `GGML_SCHED_HOST_UPLOAD_BATCH` | Basalt's mapped segment copy (`copy_i32_segs_from_mapped`) for the scheduler: a split's small host inputs in one launch, the wait after it deferred to the next write of the inputs (glue, on by default since its run on the card, `GGML_SCHED_HOST_UPLOAD_BATCH=0` turns it off; ledger row D3) |
| `tools/server/server-context.cpp` | `server_context_impl`: `struct step_timing` and `yield_timed`; `update_slots`, `pre_decode`, `decode`, `post_decode` | `LLAMA_SERVER_STEP_TIMING`, `st_step`, `yield_timed(step_timing::...)` | the decode loop's steps that verify a draft, split by part (loop gap, draft, checkpoint, batch build, render, target decode call, target wait, draft-context process, decode rest, verify sampling, post rest, queue yield), on stderr every N such steps (fork addition, off unless `LLAMA_SERVER_STEP_TIMING` is set; ledger row D3) |
| `src/llama-moe-cache.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` | `lock_host_experts`, `hosted_end`, `probe_h2d_gbps`, `init_host`, `moe_cache_admitter::create` and `work`; `ggml_backend_cuda_reg_get_proc_address` | `ggml_backend_pin_host_range`, `ggml_backend_unpin_host_range`, `host_unpin(p)`, `LLAMA_MOE_ADMIT_PIECE_KIB`, `host_pinned` | the hosted MoE's host experts pinned in place for the card's copies, the admitter's swaps in 1 MiB pieces (Basalt's `ExpertTier::issue`), the link probe from the pinned experts (glue, on by default since its run on the card, `LLAMA_MOE_HOST_PIN=0` locks them resident instead; ledger row D3) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | includes; `ggml_backend_cuda_graph_optimize`; `ggml_cuda_graph_evaluate_and_capture`; the three instantiations | `shexp-stream.cuh`, `ggml_cuda_shexp_stream_plan`, `ggml_cuda_shexp_stream_check`, `any_interleaved`, `region_no_fusion`, `region_side_last`, `a fusion reached a region's join`, `ggml_cuda_graph_instantiate`, `cudaGraphInstantiateFlagUseNodePriority` | the shared expert's regions planned before upstream's plan, dropped one by one if invalid, upstream's reorder only for its own regions, no fusion into a region's side branch or across its join, CUDA graphs that keep node priorities (glue, on by default, `GGML_CUDA_SHEXP_STREAM=0` off; ledger row V2) |
| `ggml/src/ggml-cuda/graph.cuh` | `ggml_cuda_concurrent_event` | `side_last`, `write_ranges.resize(n_streams + 1)`, `std::prev(it)->second > data_range.first`, `ggml_op_is_empty(tensor->src[i]->op)`, `const char ** why` | the contiguous mode's fields and its validity check (the main stream's branch, the range that starts before, a shared view made before the fork, why a region fails) |
| `ggml/src/ggml-cuda/common.cuh` | `ggml_backend_cuda_context::stream` | `cudaStreamCreateWithPriority`, `ggml_cuda_shexp_stream_priority` | the second stream at the device's highest priority (Basalt's `sh_hi_`; `GGML_CUDA_SHEXP_STREAM_PRIO=0` keeps the default) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_graph_update_required` | `GGML_CUDA_GRAPH_WHY` | diagnostic: the first changed node of a recapture on the log |
| `src/llama-moe-cache.cpp`, `src/llama-moe-host.cpp` / `.h` | `hosted_begin`, `print_stats_line`; `llama_moe_host::stats_str` | `LLAMA_MOE_CACHE_STATS` | the hosted graphs' admissions, the cache's slots and the host thread's CPU rows as running totals on stderr every N hosted graphs (glue, off unless set; ledger row D1a) |
| `src/llama-moe-cache.cpp` | `hosted_begin`, `init_tier`, `tier_window` | `LLAMA_MOE_CACHE_ADAPT`, `tier_window(backend` | Basalt's adaptive tier for the hosted MoE on one cache in place of the LRU's admission of every miss (glue, on by default since its run on the card; `LLAMA_MOE_CACHE_ADAPT=0` keeps the LRU; ledger row D1a) |
| `src/llama-context.cpp`, `src/llama-moe-cache.cpp` / `.h`, `src/llama-moe-cache-lru.h`, `src/llama-moe-host.cpp` / `.h` | `llama_context::process_ubatch` (the reuse branch), `llama_context::synchronize`; `hosted_begin`, `hosted_scan`, `take_served`, `hosted_wait`, `tier_window`, `tier_rank`; `moe_cache_lru::touch`; `set_residency` | `hosted_reuse()`, `hosted_wait()`, `LLAMA_MOE_HOSTED_FAST`, `layer_dirty`, `ahead_gen` | the hosted MoE's graph start without the node scan of a reused graph, with the residency of the changed layers only, and with the tier's round ranked while the device finishes the last graph (Basalt's `rank_ahead`; glue, on by default since its run on the card, `LLAMA_MOE_HOSTED_FAST=0` is the old start; ledger row D3) |
| `src/llama-sampler.cpp`, `src/llama-ext.h`, `common/sampling.cpp` | `llama_sampler_chain_backend_apply`, `llama_sampler_chain_greedy_lean`, `llama_sampler_chain_set_token_only`; `common_sampler_init`, `common_sampler_sample` | `llama_sampler_chain_greedy_lean`, `LLAMA_SAMPLER_GREEDY_LEAN`, `!chain->token_only`, `llama_sampler_chain_set_token_only`, `bid = llama_get_sampled_token_ith` | with backend sampling (`-bs`), a chain that ends in greedy and whose other samplers keep the largest logit (top-k, top-p, min-p, a temperature) computes only the argmax on the device and sends back only the token, as Basalt's verify reads back its tokens, if its owner reads only the token (`llama_sampler_chain_set_token_only`; the common sampler without `n_probs` says so, other chains keep upstream's filtered logits and candidates); the common sampler returns that token before it sets any logits (glue, on with `-bs` since its run on the card, `LLAMA_SAMPLER_GREEDY_LEAN=0` runs the whole chain; ledger row D3) |
| `ggml/include/ggml.h`, `ggml/src/ggml-impl.h`, `ggml/src/ggml.c`, `src/llama-graph.h`, `src/llama-context.cpp`, `src/CMakeLists.txt`, `src/models/models.h` | `ggml_host_input_copy`; `llm_graph_input_i::compute_failed`, `llama_context::process_ubatch`; `llama_model_qwen4exp::ple_defer` | `ggml_host_input_copy`, `GGML_MOE_HOST_INPUT`, `compute_failed`, `llama-host-rows.cpp`, `ple_defer` | Basalt's deferred PLE gather: the op that waits for the rows and copies them from mapped memory, the withdrawal after a failed compute, the worker's source file and the model's worker (glue, `LLAMA_PLE_DEFER`; ledger row D3) |
| `ggml/src/ggml-cuda/argmax.cu`, `tests/test-backend-ops.cpp` | `ggml_cuda_argmax`; `make_test_cases_eval` | `argmax_cluster_launch(src0_d`, `GGML_CUDA_ARGMAX_CLUSTER`; the 248,320 x 4 argmax case | Basalt's cluster argmax on rows of 32,768 values or more, and its test cases (port; ledger row D3) |
| `src/llama-graph.cpp` / `.h`, `src/llama-context.cpp`, `src/llama-sampler.cpp`, `tests/test-backend-sampler.cpp` | `llm_graph_context::build_sampling`, `llm_graph_result::t_sampled_rows`, `llama_context::decode`, `llama_sampler_backend_greedy_lean`; `test_multi_output_greedy_token_only` | `llama_sampler_backend_greedy_lean(s->second)`, `LLAMA_SAMPLER_GREEDY_BATCH`, `t_sampled_rows`, `test_multi_output_greedy_token_only` | the lean greedy rows in one argmax and one copy, and their CPU test against a context without samplers (glue; ledger row D3) |
| `src/llama-context.cpp` / `.h`, `tests/test-mtp-chain.cpp` | `llama_context::decode`, `llama_context::mtp_chain_entry_for`, `llama_context::llama_context`, `llama_context::memory_update`, `llama_context::mtp_shape_graphs`; the loop context against one without them | `mtp_chain_entry_for(ubatch.n_tokens, true)`, `ggml_backend_sched_set_deferred_host_uploads(e.sched.get(), true)`, `LLAMA_MTP_SHAPE_GRAPHS`, `for (auto & [key, e] : mtp_chain_cache)`, `mtp_shape_graphs`, `per-shape draft graphs` | an MTP draft context's plain decodes on one graph per row count, and their CPU test (glue; ledger row D3) |
| `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/graph.cuh` | `ggml_backend_cuda_graph_compute`, `ggml_cuda_graph::n_changed` | `graph->n_changed < 3`, `GGML_CUDA_GRAPH_RECAPTURE`, `graph->n_changed++`, `int n_changed` | a captured graph whose properties change is captured again at once instead of running eagerly through a new warmup (glue; ledger row D3) |
| `src/llama-moe-host.cpp` | the host thread's constructor | `LLAMA_MOE_HOST_FULL_SPEED` | Basalt's `keep_full_speed` (`src/platform/system.cpp`, called by its CLI startup, `program/cli/startup.cpp`): the process opts out of Windows' power throttling when the CPU expert pool starts (glue, opt-in: no gain on the card, and Basalt's serve mode returns before the call; ledger row D3) |
| `tests/test-backend-ops.cpp` | `make_test_cases_eval` | `gguf_layout` | `test_moe_blob` over a GGUF model's three expert tensors |
| `ggml/src/ggml-cuda/batch-copy.cu` | `ggml_cuda_copy_tensor_n` | `ggml_cuda_staged_copy_n` | batched copies through the page-locked staging buffer (`pinned-staging.cu`, glue, off unless `GGML_CUDA_STAGED_COPY_MIB` is set; ledger row P13) |
| `ggml/include/ggml.h`, `ggml/src/ggml.c` | the op enum, `GGML_OP_NAME` / `GGML_OP_SYMBOL`, `ggml_hc_mix` | `GGML_OP_HC_MIX`, `ggml_hc_mix` | the gated low-rank hyper-connection read with the previous half's write folded in, as one op (design f; P3, P6, P7) |
| `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml-cpu/ops.cpp` / `.h` | `ggml_compute_forward`, `ggml_get_n_tasks`; the op's CPU form | `GGML_OP_HC_MIX`, `ggml_compute_forward_hc_mix` | the CPU reference, a port of Basalt's double reference for `hc_fp8_mix` generalized to the shapes |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | includes, `ggml_cuda_compute_forward`, `ggml_backend_cuda_device_supports_op`, `ggml_backend_cuda_buffer_free_buffer` | `basalt-hc.cuh`, `ggml_cuda_basalt_hc_mix`, `ggml_cuda_basalt_hc_mix_supported`, `ggml_cuda_basalt_hc_forget` | the op on Basalt's `hc_fp8_mix_read` in slices of 512 tokens (`basalt-hc.cu`, glue; on by default, `GGML_CUDA_BASALT_OFF=hcmix` keeps the unfused ops); a freed CUDA buffer drops the read's row-scale copies of matrices inside it (they are keyed by address) |
| `src/llama-graph.h`, `src/llama-cparams.h`, `src/llama-context.cpp` | `llm_fused_op`, cparams, the probes | `LLM_FUSED_OP_HC_MIX`, `fused_hc_mix`, `auto_fhcm`, `llm_fused_op_hc_mix_probe` | the fused read is probed like the other fused ops (on where the layer's device takes it) |
| `src/models/models.h`, `src/models/qwen4exp.cpp` | the qwen4exp graph | `hc_pending`, `hc_mix_fusable`, `build_hc_mix_fused`, `hc_flush` | the main graph's reads take the pending write (GPU layers, E4M3 hc matrices with F32 row scales); PLE, a control vector, a layer tap and `h_nextn` apply it first; the MTP graph keeps the unfused ops |
| `tests/CMakeLists.txt` | file | `test-hc-mix` | the op against the unfused ops on the CPU, and a GPU backend that takes it against the CPU op |
| `ggml/include/ggml.h`, `ggml/src/ggml.c` | the op enum, `GGML_OP_NAME` / `GGML_OP_SYMBOL`, the constructors | `GGML_OP_GDN_WINDOW`, `ggml_gdn_commit`, `ggml_gdn_window`, `"GDN_WINDOW"` | Basalt's GDN window and its lazy commit as two ops on Basalt's recurrent rows (ledger row V1) |
| `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml-cpu/ops.cpp` / `.h` | `ggml_compute_forward`, `ggml_get_n_tasks`; the ops' CPU forms | `GGML_OP_GDN_COMMIT`, `ggml_compute_forward_gdn_commit`, `ggml_compute_forward_gdn_window` | the CPU references: the commit of the pending tokens, the window with its tokens kept pending or committed |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | includes, `ggml_cuda_compute_forward`, `ggml_backend_cuda_device_supports_op` | `basalt-gdn-window.cuh`, `ggml_cuda_basalt_gdn_commit`, `ggml_cuda_basalt_gdn_window`, `ggml_cuda_basalt_gdn_window_supported` | the ops on Basalt's `gdn_commit_layers`, `dec_gdn_rec` (up to 16 tokens) and `dec_gdn_gates` + `gdn_recurrence` (more; `basalt-gdn-window.cu`, glue; `GGML_CUDA_BASALT_OFF=gdnwindow` declines them) |
| `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-model.h`, `src/llama-model.cpp`, `src/models/models.h` | cparams, `llama_context::llama_context`, `llama_model::gdn_basalt_supported`, the hybrid memories' creation | `gdn_basalt`, `LLAMA_GDN_BASALT`, `gdn_basalt_supported(cparams)`, `cparams.gdn_basalt)` | the switch, decided before the memory is made (opt-in, `LLAMA_GDN_BASALT=1`; the model says where it can run) |
| `src/llama-memory-recurrent.cpp` / `.h`, `src/llama-memory-hybrid.cpp` / `.h`, `src/llama-memory-hybrid-idx.cpp` / `.h` | the constructors, `state_write_data`, `state_read_data`, `clear` | `this->gdn_basalt`, `s_l[il]->nb[1]` | Basalt's rows (the state, the conv history, the pending tokens; no replay rows), the state io and clears with the tensor's row size |
| `src/models/qwen4exp.cpp` | `build_layer_attn_linear`, `gdn_basalt_supported`, `qwen4exp_gdn_beta_alpha` | `ggml_gdn_window(`, `cparams.gdn_basalt` | the GDN layer's graph on the commit and the window, the commit before the projections (the window's kernel reads the state before its wait) |
| `src/llama-moe-cache.cpp`, `ggml/src/ggml-cuda/basalt-experts.cu` | `init_stream`, `init_stream_inplace`, `build_stream`, `stream_begin`; `basalt_experts_find`, `basalt_experts_prompt_two` | `LLAMA_MOE_STREAM_INPLACE`, `init_stream_inplace`, `basalt_slot_map_of`, `gu.blobs` | the ring's slot maps, the products on the whole banks through them, Basalt's pointer table built from the map |
| `tests/test-backend-ops.cpp` | `struct test_gdn_window`, `make_test_cases_eval` | `new test_gdn_window(` | the window and the commit against the CPU (kept and committed windows of 1 to 300 tokens, two value-head widths) |
| `src/llama-context.cpp` | `llama_graph_mem_report`, `sched_reserve` | `LLAMA_GRAPH_MEM_REPORT` | a diagnostic: what fills each backend's compute buffer in the reserved prompt graph (live tensors from first write to last reader, the peak and the largest tensors at it), off unless set; it sized the prefill rows' compute buffers; at level 2 the largest tensors anywhere in the graph, live at the peak or not |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_placement_probe` (the pool's growth and allocations), the graph compute | `GGML_CUDA_VRAM_TRACE`, `ggml_cuda_vram_trace_log(` | a diagnostic for the VRAM budget: every pool growth and every graph's drop of free VRAM, by node, off unless set |
| `src/llama-context.cpp`, `src/llama-elastic.cpp` | `decode`, `llama_elastic_kv::guard` | `elastic_kv->guard(`, `LLAMA_ELASTIC_GUARD_HYST_MIB` | the runtime guard before a prompt batch and every 64 decode calls: below the reserve the expert cache yields, past the hysteresis it takes the room back and gives back at once what the regrow's refill took of the reserve |
| `src/llama-context.cpp`, `src/llama-context.h` | `llama_context` (init, `decode`, `process_ubatch`, `graph_params`), `lm_prefix` | `LLAMA_PROMPT_LAYER_MAJOR`, `lm_prefix(`, `lm_cur.replay` | the layer-major prompt order: the groups before the last on each piece's saved memory slot, the last group in `decode`'s loop (prefill row 4b, opt-in) |
| `src/llama-graph.h`, `src/llama-graph.cpp` | `llm_graph_params`, `llm_graph_context`, `allow_reuse` | `lm_boundary`, `lm_expand_inputs(` | a graph's layer range, its piece and the boundary rows; unused inputs expanded so their setters find them |
| `src/llama-memory.h`, `llama-kv-cache`, `llama-memory-recurrent`, `llama-memory-hybrid`, `llama-memory-hybrid-idx` | the memory contexts | `replay_save(`, `replay_seek(` | a ubatch's slot placement saved when applied and restored for the later groups |
| `src/models/qwen4exp.cpp`, `src/models/qwen35moe.cpp` | the graph builders | `lm_boundary`, `lm_expand_inputs(` | the builders run a layer range, from and to the boundary rows |
| `ggml/src/ggml-cuda/CMakeLists.txt` | file | `basalt/src/core/vmm.cpp`, `GGML_CUDA_ELASTIC` | Basalt's virtual memory layer and the elastic buffers, unless `GGML_CUDA_NO_VMM` (round B) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | the buffer context, `ggml_backend_cuda_buffer_free_buffer`, `_clear`, `ggml_backend_cuda_reg_get_proc_address` | `"ggml_backend_elastic_map"`, `ggml_cuda_elastic_free(`, `ggml_cuda_elastic_clear(` | the elastic buffer (`basalt-elastic.cu`): freed and cleared through its reservation, its five procs |
| `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h` | the constructor, `prepare`, `find_slot`, `build_graph_shift`, `set_input_k_shift`, `state_read_meta`, `memory_breakdown`, `total_size`, `clear` | `llama_elastic_request::current()`, `elastic_need(`, `n_cap = elastic_cap(cells.size())`, `n_shift = elastic_cap(get_size())` | the KV's tensors on elastic buffers; cells backed before a ubatch or a restore takes them; slots and shifts only over backed cells |
| `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-cparams.h`, `include/llama.h` | the constructor, `~llama_context`, `llama_elastic_trim` | `llama_elastic_request`, `elastic_kv->settle(`, `kv_elastic`, `vram_reserve_mib` | the request around the memory's creation, the manager and the MoE cache's elastic front, the settle after the compute buffers, the trim API |
| `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache-lru.h` | `init`, the constructor, `elastic_*`, the LRU | `elastic_settle(`, `elastic_shrink(`, `n_retired` | the cache's banks on a segmented arena; its first slots retired to the KV and refilled when they come back |
| `common/arg.cpp`, `common/common.cpp`, `common/common.h` | the options, the cparams | `--kv-elastic`, `--vram-reserve-mib` | the switches |
| `tools/server/server-context.cpp` | the prompt truncation, `SERVER_TASK_TYPE_SLOT_ERASE`, the context shift's rebuild | `llama_elastic_trim(` | Basalt's trim points |
| `common/speculative.cpp`, `tools/server/server-context.cpp`, `include/llama.h` | `common_speculative_init_from_params`, `load_model` (the projector) | `llama_elastic_yield(ctx_tgt)`, `llama_elastic_settle(ctx_tgt)` | the cache gives way while a draft or a projector allocates after the target, then takes the rest again (Basalt allocates everything before its cache) |
| `src/llama-context.cpp`, `src/llama-context.h` | the constructor, `~llama_context` | `elastic_peer` | a draft context's caches that hold the target's cells join the target's manager, and leave it with the draft |
| `src/CMakeLists.txt`, `tests/CMakeLists.txt` | file | `llama-elastic.cpp`, `llama-elastic-arena.cpp`, `test-elastic-arena.cpp` | the manager, the arenas and their CPU test |
| `src/CMakeLists.txt` | file | `llama-crash-trace.cpp` | the crash trace (`LLAMA_CRASH_TRACE=1`, Windows): a crash's stack on stderr, a diagnostic for card runs (round L's smoke) |
| `tools/server/server-context.cpp`, `common/arg.cpp`, `common/common.h` | `init` (`warm_prompt_path`), the options | `warm_prompt_path(`, `--prompt-warmup`, `prompt_warmup` | Basalt's prompt-path warm-up: two internal prompts through slot 0 at load (prefill row 5, opt-in) |
| `src/llama-moe-cache.cpp`, `src/llama-context.cpp`, `include/llama.h` | `usage_save`, `usage_restore` | `llama_moe_usage_save`, `llama_moe_usage_restore` | the warm-up leaves the cache's usage counts as they were, like Basalt's saved `drive.d.usage` |
| `src/llama-context.cpp`, `include/llama.h`, `tools/server/server-context.cpp` | `elastic_room_wanted`, `warm_prompt_path` | `llama_elastic_room_wanted(` | a warm-up pass only when its cells fit beside the cache as it is (Basalt's `slot_room_wanted`) |
| `src/llama-memory.h`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h`, `src/llama-memory-hybrid.cpp`, `src/llama-memory-hybrid-idx.cpp` | `llama_memory_i`, `n_kv_bound`, the full context's constructor, the hybrids, the full kpool context | `n_kv_bound(`, `set_reserve_cells(`, `get_reserve_cells()` | the memory bounds a graph's cells and reserves for N cells (`--ubatch-fit-cells`) |
| `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-cparams.h`, `include/llama.h`, `src/llama-ext.h` | the constructor, `sched_reserve`, `decode`, `lm_prefix`, `~llama_context` | `ubatch fit ON: `, `set_reserve_cells(0)`, `init_batch(*balloc, ub_run`, `ubatch_fit_cells`, `llama_ubatch_fit_batches` | the switch's one owner, the reserve at both corners, a batch's smaller ubatches, the layer-major boundary at the batch's ubatch, the counter |
| `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `tests/CMakeLists.txt` | the options, the cparams, the test list | `--ubatch-fit-cells`, `test-ubatch-fit` | the switch and its CPU test |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_backend_cuda_init` | `ggml_cuda_basalt_sw_announce(device)` | round L's switches print their decision at load |
| `ggml/src/ggml-cuda/basalt-dense.cu` | `ggml_cuda_basalt_dense` | `basalt_q8_prompt(ctx` | row 1: a prompt's I8 projections on Basalt's per-32 Q8 GEMM (`q8prompt`, opt-in) |
| `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/basalt/CMakeLists.txt` | `ggml_cuda_compute_forward` (`GGML_OP_FLASH_ATTN_EXT`), the targets | `ggml_cuda_basalt_qsa_attn(ctx, dst)`, `ggml-basalt-prompt-union` | row 2: a QSA selection's prompt attention on Basalt's block-union kernel (`qsaunion`, opt-in) |
| `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/common.cuh` | `ggml_cuda_device_malloc`, the VMM pool, `ggml_backend_cuda_graph_compute`, `ggml_backend_cuda_reg_get_proc_address` | `ggml_cuda_alloc_room(device, size)`, `pool_peak = std::max(pool_peak, pool_used)`, `struct graph_depth_scope`, `"ggml_backend_cuda_set_alloc_room"` | round M, the fit's order (`LLAMA_ELASTIC_ALLOC_ROOM=1`): the room hook before a device allocation outside a graph, the pool's reserve and peak |
| `src/llama-context.cpp`, `src/llama-context.h` | the constructor, `~llama_context`, `process_ubatch` | `alloc_room_init();`, `alloc_room_pool(ubatch.n_tokens)`, `struct llama_alloc_room` | the switch: the hook set on the elastic manager, the cache's first settle at the final one, a prompt ubatch's pool mapped before its graph |
| `tools/server/server-context.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` | `step_timing`, `ggml_backend_cuda_reg_get_proc_address` | `LLAMA_PROFILE_STEPS`, `"ggml_backend_cuda_profiler_range"` | round M: a profiler's capture range over chosen verify steps, for an nsys split of the verify |
| `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/ggml-cuda-card.h`, `common.cuh`, `basalt-elastic.cu`, `basalt-hc.cu`, `fusion.cu`, `mmq-hopper-q1.cu` | `ggml_cuda_device_malloc`, the VMM pool, both memory queries, `ggml_backend_cuda_reg_get_proc_address`, the kernels' own allocations | `ggml_cuda_card_take(size, "device allocation")`, `ggml_cuda_card_view(free, total)`, `ggml_cuda_nvml_memory(`, `ggml_cuda_card_malloc(`, `"ggml_backend_cuda_set_card_reserve"` | round M, the card without its reserve: the backend reports and allocates on (device - reserve); Basalt's reader of the card (NVML) is the source of the free figure |
| `ggml/src/ggml-cuda/basalt/src/prefill/mmq/mmq_host.cu`, `.../models/qwen4exp/kernels/hc_fp8_mix.cu`, `.../kernels/cuda/sampler.cu` | Basalt's files, their `cudaMalloc` calls (1, 1 and 5) | `ggml_cuda_card_malloc(` and the include of `ggml-cuda-card.h` | fork lines in Basalt's source: its own buffers are on the card too; nothing else in the files changed |
| `include/llama.h`, `common/arg.cpp`, `src/llama.cpp`, `src/llama-context.cpp`, `src/llama-elastic.h`, `src/llama-elastic.cpp` | `--vram-reserve-mib`'s handler, the model load, the elastic manager | `llama_vram_reserve_set(`, `llama_vram_reserve_apply();`, `LLAMA_ELASTIC_MARGIN_MIB`, `LLAMA_ELASTIC_GUARD_EVERY` | the reserve reaches the backend before the load; the manager keeps a margin on the card instead of the reserve |
| `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`, `src/llama-context.cpp`, `src/llama-moe-cache.cpp` | the lending buffer type, `pp_lend_bytes`, `decode` / `decode_once`, `pp_lendable` | `GGML_BACKEND_LEND_NONE`, `LLAMA_DECODE_PP_AGAIN`, `stream_n_expert(g) - 128` | round M, the loan's rules from Basalt's `serve/loans.cpp` `plan_lend` (a loan leaves 128 slots) and `qfn_read.cpp` `lend()` (a part's loan is planned again); the fork's glue: a chunk with no loan gets no device buffer and its batch runs again |
| `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/basalt/CMakeLists.txt`, `src/llama-graph.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/models/qwen4exp.cpp` | `ggml_hc_mix_bf16`, `ggml_compute_forward_hc_mix`, the targets, the fused op ids, the cparams, `resolve_fused_ops`, `build_hc_mix_fused` and `hc_flush` | `ggml_hc_mix_bf16(`, `ggml-basalt-prefill-kernels`, `LLM_FUSED_OP_HC_MIX_BF16`, `fused_hc_mix_bf16`, `llm_fused_op_hc_mix_bf16_probe` | row 3: a prompt's hyper-connection reads with the residual in BF16 on Basalt's prompt-chunk kernels (`hcprompt`, opt-in) |
| `src/llama-kv-cache.cpp`, `src/llama-memory-hybrid-idx.cpp` / `.h`, `src/llama-context.cpp`, `src/CMakeLists.txt` | `llama_kv_cache_context::apply`, `kpool_build_state`, `get_n_kpool`, the constructor, `~llama_context` | `llama_decode_kv_grid(`, `get_kpool_top()`, `llama_decode_step_announce();` | round M, the decode step (`LLAMA_DECODE_KV_GRID`): a decode ubatch's KV and pool lengths on a coarser grid, so a kept graph lasts across growth (the fork's form of Basalt's graph per window size with lengths read at run time, `Verifier::capture`); no Basalt source |
| `src/llama-context.cpp`, `tools/server/server-context.cpp` | `set_sampler`, `launch_slot_with_task`, `server_slot::reset` | `it->second == sampler`, `keep_sampler.keep(`, `server_keep_sampler_on()` | round M (`LLAMA_SERVER_KEEP_SAMPLER`): the slot's backend sampler stays attached across requests, so the kept graphs are not dropped by a reserve (Basalt recaptures its verify graphs only when stale); no Basalt source |

This index was written by an AI agent (Claude Opus 5.5) for the fork's owner.
