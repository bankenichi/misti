# Basalt's shared CUDA targets (round K0 of the Basalt port; src/basalt/PORTED.md lists every file and its changes).
# The files are Basalt's, unchanged but for a provenance header, under Basalt's own paths (include/, src/). Each target
# below is one of Basalt's CMakeLists.txt targets with its sources, architecture and flags; the names carry a
# ggml-basalt- prefix. Basalt is C++20 and needs CUDA 13.0 and a compute capability 12.0 or 12.1; the targets are built
# only where the fork's build has both, and are absent otherwise (ggml-cuda's own kernels are the fallback).
#
# In:  CMAKE_CUDA_ARCHITECTURES (after ggml-cuda's 12X -> 12Xa rewrite), CUDAToolkit_VERSION
# Out: GGML_CUDA_BASALT (ON when built) and GGML_CUDA_BASALT_TARGETS in the parent scope

set(GGML_CUDA_BASALT OFF PARENT_SCOPE)
set(GGML_CUDA_BASALT_TARGETS "" PARENT_SCOPE)

if (GGML_USE_HIP OR GGML_USE_MUSA OR GGML_HIP OR GGML_MUSA)
    return()
endif()

# the 12.0 / 12.1 capabilities among the fork's architectures (120a-real, 121a-real, 120-real, ...)
set(_basalt_cc "")
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "[-af].*$" "" _base "${_arch}")
    if (_base MATCHES "^(120|121)$")
        list(APPEND _basalt_cc ${_base})
    endif()
endforeach()
list(REMOVE_DUPLICATES _basalt_cc)

if (NOT _basalt_cc)
    message(STATUS "ggml-cuda: Basalt's kernels not built (no compute capability 12.0 or 12.1 in CMAKE_CUDA_ARCHITECTURES)")
    return()
endif()
if (CUDAToolkit_VERSION VERSION_LESS "13.0")
    message(STATUS "ggml-cuda: Basalt's kernels not built (CUDA ${CUDAToolkit_VERSION}; Basalt needs 13.0 or newer)")
    return()
endif()

# Basalt's two architecture sets: the plain capability for most targets, the a-variant (block-scaled FP4/FP8 mma, TMA
# forms) for the others (Basalt: CMAKE_CUDA_ARCHITECTURES and BASALT_CUDA_ARCH_A)
set(_basalt_arch "")
set(_basalt_arch_a "")
foreach(_cc IN LISTS _basalt_cc)
    list(APPEND _basalt_arch "${_cc}-real")
    list(APPEND _basalt_arch_a "${_cc}a-real")
endforeach()
message(STATUS "ggml-cuda: Basalt's kernels built for ${_basalt_arch} and ${_basalt_arch_a}")

set(_b ${CMAKE_CURRENT_SOURCE_DIR})
set(_k src/kernels/cuda)

function(ggml_basalt_target name arch)
    add_library(${name} STATIC ${ARGN})
    set_target_properties(${name} PROPERTIES
        CUDA_ARCHITECTURES "${arch}"
        CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(${name} PUBLIC ${_b}/include PRIVATE ${_b}/src)
    # Basalt's global definitions (cmake/target_arch.cmake; NOMINMAX and WIN32_LEAN_AND_MEAN with its NVTX headers)
    list(GET _basalt_cc 0 _cc0)
    target_compile_definitions(${name} PRIVATE BASALT_CUDA_CC=${_cc0})
    if (WIN32)
        target_compile_definitions(${name} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if (MSVC)
        target_compile_options(${name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    endif()
    # no CUDA runtime here: ggml-cuda links the one it uses (shared, or static with GGML_STATIC)
endfunction()

# the fork's glue for Basalt's core: plan_sms (see glue/core.cu)
ggml_basalt_target(ggml-basalt-core-glue "${_basalt_arch}" glue/core.cu)

# ---- kernels (Basalt: kernels; src/ngram/ple_reader.cpp, a host file reader, is not brought) ----
ggml_basalt_target(ggml-basalt-kernels "${_basalt_arch}"
    ${_k}/quantize_act.cu ${_k}/expert_plan.cu ${_k}/sampler.cu ${_k}/logprobs.cu ${_k}/elementwise.cu
    ${_k}/bf16_gemv.cu ${_k}/native_mmvq.cu ${_k}/native_mmvq_wide_q80.cu ${_k}/native_mmvq_wide_kquant.cu
    ${_k}/q6k_vhead.cu ${_k}/q80_screen.cu ${_k}/native_bf16.cu ${_k}/dequant_bf16.cu ${_k}/wait_abort.cu
    ${_k}/iq_kernels.cu ${_k}/gdn_window.cu ${_k}/gdn_commit.cu ${_k}/gdn_prompt.cu ${_k}/dense_ops.cu
    ${_k}/moe_ffn.cu ${_k}/gqa_attn.cu ${_k}/nvfp4_planes.cu ${_k}/mhc.cu ${_k}/mhc_plain.cu ${_k}/router.cu
    ${_k}/route_tail_skip.cu ${_k}/row_norm.cu ${_k}/exl3_kernels.cu)
# the fork's own block types as formats of the routed-expert kernels (glue/fork_fmts.cuh, included by iq_kernels.cu's
# one fork hook; src/basalt/PORTED.md)
target_compile_definitions(ggml-basalt-kernels PRIVATE BASALT_FORK_FMTS)
target_include_directories(ggml-basalt-kernels PRIVATE ${_b}/glue)
# "Match the pinned llama.cpp CUDA arithmetic contract" (Basalt): these files only, with fast math
set_source_files_properties(${_k}/native_mmvq.cu ${_k}/native_mmvq_wide_q80.cu ${_k}/native_mmvq_wide_kquant.cu
    ${_k}/native_bf16.cu ${_k}/q6k_vhead.cu ${_k}/q80_screen.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# ---- kernels_tile: the decode-window experts on tensor cores (E2M1 converts with sm_12Xa instructions) ----
ggml_basalt_target(ggml-basalt-kernels-tile "${_basalt_arch_a}" ${_k}/moe_tile.cu ${_k}/head_topk.cu ${_k}/q8_mma.cu)
target_link_libraries(ggml-basalt-kernels-tile PUBLIC ggml-basalt-core-glue)
target_link_libraries(ggml-basalt-kernels PUBLIC ggml-basalt-core-glue ggml-basalt-kernels-tile)

# ---- mmq: ggml-cuda's MMQ as Basalt carries it, one instance per format its packs use ----
set(_basalt_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1
                      q2_k q3_k q4_k q5_k q6_k nvfp4)
set(_basalt_mmq_fast src/prefill/moe_mmq.cu src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
foreach(_t IN LISTS _basalt_mmq_types)
    list(APPEND _basalt_mmq_fast src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
ggml_basalt_target(ggml-basalt-mmq "${_basalt_arch}" ${_basalt_mmq_fast} src/prefill/mmq/quantize_swiglu.cu)
target_compile_options(ggml-basalt-mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
set_source_files_properties(${_basalt_mmq_fast} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
if (MSVC)
    # the instantiated formats exceed COFF's 65536 sections in one object without /bigobj
    target_compile_options(ggml-basalt-mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
# Basalt's mmq is ggml-cuda's MMQ as Basalt carries it, and keeps ggml-cuda's names for its host helpers and their types.
# ggml-cuda defines the same names with other layouts, and an inline member or a vtable of the same name would be merged
# with ggml-cuda's at the link without a word. Here they carry a basalt_ prefix, so the two sets stay apart (the files
# are unchanged; the names are every global symbol both define, found with the link check below).
target_compile_definitions(ggml-basalt-mmq PRIVATE
    ggml_cuda_error=basalt_ggml_cuda_error
    ggml_cuda_get_device=basalt_ggml_cuda_get_device
    ggml_cuda_func_load=basalt_ggml_cuda_func_load
    ggml_cuda_info=basalt_ggml_cuda_info
    ggml_cuda_device_info=basalt_ggml_cuda_device_info
    ggml_cuda_pool=basalt_ggml_cuda_pool
    ggml_cuda_pool_alloc=basalt_ggml_cuda_pool_alloc
    ggml_backend_cuda_context=basalt_ggml_backend_cuda_context
    ggml_cuda_mmq_config=basalt_ggml_cuda_mmq_config)
# ggml_type_size, ggml_blck_size and ggml_type_name: the fork's ggml-base (the type ids and block sizes of every type
# Basalt's mmq instantiates are the fork's)
target_link_libraries(ggml-basalt-mmq PUBLIC ggml-basalt-core-glue ggml-base)

# ---- the a-variant targets: prompt-chunk and decode-window products on the block-scaled / TMA tensor cores ----
ggml_basalt_target(ggml-basalt-prefill-fp8 "${_basalt_arch_a}" src/prefill/fp8_gemm.cu)
ggml_basalt_target(ggml-basalt-fp8-tma "${_basalt_arch_a}" ${_k}/fp8_gemm.cu)
ggml_basalt_target(ggml-basalt-window-gemm "${_basalt_arch_a}"
    ${_k}/window_gemm.cu ${_k}/window_gemm_f8.cu ${_k}/window_gemm_nvfp4.cu)
ggml_basalt_target(ggml-basalt-prefill-fp4 "${_basalt_arch_a}" src/prefill/moe_fp4.cu src/prefill/fp4_dense.cu)
target_link_libraries(ggml-basalt-prefill-fp4 PUBLIC ggml-basalt-mmq)
ggml_basalt_target(ggml-basalt-prefill-mxfp8 "${_basalt_arch_a}" src/prefill/moe_mxfp8.cu)
ggml_basalt_target(ggml-basalt-prefill-i8 "${_basalt_arch_a}" src/prefill/i8_gemm.cu)
ggml_basalt_target(ggml-basalt-prefill-q8 "${_basalt_arch_a}" src/prefill/q8_gemm.cu)

# Round K, design f: Basalt's hyper-connection read of verify windows (NInfer's FP8 gated-residual chain; Basalt:
# model_qwen4exp_hc_fp8_mix, the arch-specific target, linking fp8_tma and, for native_quantize_q8_1, kernels), the
# CUDA form of GGML_OP_HC_MIX (basalt-hc.cu, opt-in hcmix).
ggml_basalt_target(ggml-basalt-hc-fp8-mix "${_basalt_arch_a}" src/models/qwen4exp/kernels/hc_fp8_mix.cu)
target_link_libraries(ggml-basalt-hc-fp8-mix PUBLIC ggml-basalt-fp8-tma ggml-basalt-kernels)

# Round L, row 2: Basalt's QSA prompt attention for 16 query heads over 2 KV heads, the block-union kernel with its
# split-D fallback (Basalt builds it in model_qwen4exp_kernels, the plain capability); the CUDA form of the QSA
# FLASH_ATTN_EXT node behind the opt-in qsaunion (basalt-qsa.cu)
ggml_basalt_target(ggml-basalt-prompt-union "${_basalt_arch}" src/models/qwen4exp/kernels/qsa_prompt_union.cu)

# Round L, row 3: Basalt's prompt-chunk kernels (models/qwen4exp/prefill/kernels.cu, its three shape copies of
# kernels_body.inc; Basalt builds it in model_qwen4exp_prefill, the plain capability) with the files they call into:
# the router's top 10 (router_top10.cu), the rope tables (native_rope.cu) and the indexer's warm-up
# (native_qsa_indexer.cu), the last two with fast math as Basalt builds them, and the fork's glue/qwen4exp_shape.cu (the
# shape table for the C++17 glue). The CUDA form of the hyper-connection
# read with the residual in BF16 (GGML_OP_HC_MIX, basalt-hc.cu, opt-in hcprompt).
set(_basalt_q4p src/models/qwen4exp)
ggml_basalt_target(ggml-basalt-prefill-kernels "${_basalt_arch}" ${_basalt_q4p}/prefill/kernels.cu
    ${_basalt_q4p}/kernels/router_top10.cu ${_basalt_q4p}/kernels/native_rope.cu
    ${_basalt_q4p}/kernels/native_qsa_indexer.cu glue/qwen4exp_shape.cu)
set_source_files_properties(${_basalt_q4p}/kernels/native_rope.cu ${_basalt_q4p}/kernels/native_qsa_indexer.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")
target_link_libraries(ggml-basalt-prefill-kernels PUBLIC ggml-basalt-kernels ggml-basalt-prompt-union
    ggml-basalt-prefill-fp4 ggml-basalt-prefill-i8)

# Round M (the prompt read's kernels): Basalt's prompt selection, the BF16 block scorer (NInfer's), the partitioned
# radix top-k and the scorers and top-k they fall back to (Basalt builds the three files in model_qwen4exp_kernels, the
# plain capability); the CUDA form of GGML_OP_QSA_SELECT (basalt-qsa-select.cu, LLAMA_QSA_SELECT=1)
ggml_basalt_target(ggml-basalt-qsa-select "${_basalt_arch}" ${_basalt_q4p}/kernels/qsa_select.cu
    ${_basalt_q4p}/kernels/qsa_topk_part.cu ${_basalt_q4p}/kernels/qsa_select_wide.cu)
# Round M: the fork's q8_0 form of Basalt's block-union prompt attention (glue/qsa_rows_q80.cu: Basalt's kernels with
# q8_0 rows staged in place of its INT8 pools); the CUDA form of the cell-ids QSA attention, opt-in qsarows
# (basalt-qsa-rows.cu)
ggml_basalt_target(ggml-basalt-qsa-rows "${_basalt_arch}" glue/qsa_rows_q80.cu)
# Round M (the decode step): the fork's q8_0 form of Basalt's verify attention (glue/qsa_dec_q80.cu: verify_attn and
# its merge from qsa_dec_attn_body.inc with q8_0 rows staged in place of its INT8 pages); the CUDA form of a decode or
# verify window's cell-ids QSA attention, opt-in qsadec (basalt-qsa-dec.cu)
ggml_basalt_target(ggml-basalt-qsa-dec "${_basalt_arch}" glue/qsa_dec_q80.cu)
# Round M (the prompt read's PLE block): Basalt's batch PLE kernels (glue/ple_batch_body.inc, copied unchanged from
# native_ple_postops_body.inc) and their launch (glue/ple_batch.cu); the op ggml_internal_ple_post, opt-in pleprompt
# (basalt-ple.cu)
ggml_basalt_target(ggml-basalt-ple "${_basalt_arch}" glue/ple_batch.cu)

set(_basalt_targets ggml-basalt-core-glue ggml-basalt-kernels ggml-basalt-kernels-tile ggml-basalt-mmq
    ggml-basalt-prefill-fp8 ggml-basalt-fp8-tma ggml-basalt-window-gemm ggml-basalt-prefill-fp4
    ggml-basalt-prefill-mxfp8 ggml-basalt-prefill-i8 ggml-basalt-prefill-q8 ggml-basalt-hc-fp8-mix
    ggml-basalt-prefill-kernels ggml-basalt-prompt-union)
# Round M (the prompt read's kernels): the selection and the q8_0 union attention, on their own line
list(APPEND _basalt_targets ggml-basalt-qsa-select ggml-basalt-qsa-rows)
# Round M (the decode step): the verify attention's q8_0 form, on its own line
list(APPEND _basalt_targets ggml-basalt-qsa-dec)
# Round M (the prompt read's PLE block), on its own line
list(APPEND _basalt_targets ggml-basalt-ple)

# Round K, design b, compiled only until its glue and its run on the card: Basalt's QSA prompt attention, whose KV_MODE 4
# reads q4_0 K and V blocks as exact int8 codes with each block's scale applied in FP32 (Basalt builds it for the
# arch-specific target, model_qwen4exp_prompt_attn). Not linked into ggml-cuda; the link check below takes it.
ggml_basalt_target(ggml-basalt-prompt-attn "${_basalt_arch_a}" src/models/qwen4exp/kernels/qsa_prompt_attn.cu)
set(_basalt_check_targets ${_basalt_targets} ggml-basalt-prompt-attn)

# Link check (not built by default): every object of every target linked whole into one program, so a symbol none of
# them defines (a part of Basalt's core not brought) fails the link by name. Build: --target ggml-basalt-link-check.
add_executable(ggml-basalt-link-check EXCLUDE_FROM_ALL glue/link_check.cpp)
target_link_libraries(ggml-basalt-link-check PRIVATE ${_basalt_check_targets} CUDA::cudart)
foreach(_t IN LISTS _basalt_check_targets)
    if (MSVC)
        target_link_options(ggml-basalt-link-check PRIVATE "/WHOLEARCHIVE:$<TARGET_FILE:${_t}>")
    else()
        target_link_options(ggml-basalt-link-check PRIVATE "LINKER:--whole-archive" "$<TARGET_FILE:${_t}>"
                            "LINKER:--no-whole-archive")
    endif()
endforeach()

set(GGML_CUDA_BASALT ON PARENT_SCOPE)
set(GGML_CUDA_BASALT_TARGETS ${_basalt_targets} PARENT_SCOPE)
# the capabilities built, for ggml-cuda's device check: bit 0 12.0, bit 1 12.1
set(_basalt_mask 0)
if ("120" IN_LIST _basalt_cc)
    math(EXPR _basalt_mask "${_basalt_mask} | 1")
endif()
if ("121" IN_LIST _basalt_cc)
    math(EXPR _basalt_mask "${_basalt_mask} | 2")
endif()
set(GGML_CUDA_BASALT_CC_MASK ${_basalt_mask} PARENT_SCOPE)
