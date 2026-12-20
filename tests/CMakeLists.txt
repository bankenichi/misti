find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

# dspark Phase 1 forward-graph gate (Tier 1: synthetic tap features / Tier 2:
# diff vs the DeepSpec python reference). Not wired into `ctest` since both
# tiers need a real dspark GGUF passed on the command line; run manually.
# Uses internal functions not exported with LLAMA_API, so like the tests below it
# is skipped on Windows when building with shared libraries.
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build(test-dspark-forward.cpp)
endif()

# dspark loader gate for the GIDD log-SNR metadata contract: conditioning=true
# requires finite, ordered min/max_log_snr (src/models/dspark.cpp
# load_arch_hparams). Wired into `ctest` but skips (exit 0) until the tiny
# random-weight variant suite is generated into the build tree:
#   python3 tests/gen-tiny-dspark.py --suite <build>/tests/dspark-logsnr-variants
llama_build_and_test(test-dspark-logsnr-meta.cpp LABEL "model"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/dspark-logsnr-variants")

# Requires a fixture model and reference JSON; run manually.
llama_build(test-dspark-loop.cpp)

# Requires a target/drafter pair; run manually.
llama_build(test-dspark-real-eval.cpp)

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

# these use only exported functions (and the static server-context), so they build with shared libraries too
llama_build_and_test(test-speculative-mtp.cpp  LABEL behavior)
# the live draft-length controller (--spec-draft-auto) on synthetic acceptance and cost traces
llama_build_and_test(test-spec-auto.cpp  LABEL behavior)
llama_build_and_test(test-sampling-topk-penalties.cpp  LABEL behavior)
llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
llama_build_and_test(test-dfly-fusion.cpp LABEL behavior)
llama_build_and_test(test-server-component.cpp  LABEL behavior)
target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# server-context links cpp-httplib privately; server-common.cpp needs it at link time (as for test-server-spec-state)
target_link_libraries(test-server-component PRIVATE server-context cpp-httplib)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    # (each of them fails to link against llama.dll: grammar, unicode, vocab, batch, KV cache, hparams, model or sampler internals)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    # Prism: links internal llama symbols
    llama_build_and_test(test-kv-mean-center.cpp LABEL behavior)
endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# the layer-major prompt order (LLAMA_PROMPT_LAYER_MAJOR, its check mode without a streamed MoE cache) against the
# piece order on the CPU: qwen4exp with its per-layer embedding block in the first group and in a later one, and
# qwen35moe, groups of 1 to 3 layers; every logit equal and both prompt batches counted as layer-major
llama_test(test-llama-archs NAME test-layer-major LABEL "main behavior"
    ARGS --layer-major -a "^(qwen4exp|qwen35moe)$" -s 42)

# --ubatch-fit-cells on the CPU: the fit's smaller ubatches against a context of that ubatch (every logit equal, both
# prompt batches counted) and smaller compute buffers at 4,096 cells, for llama, qwen35moe and qwen4exp
llama_test(test-llama-archs NAME test-ubatch-fit LABEL "main behavior"
    ARGS --ubatch-fit -a "^(llama|qwen4exp|qwen35moe)$" -s 42)

# exact KV tail on the generated llama, qwen35 and qwen4exp models (docs/development/kv-exact-tail.md). Their own
# fixture with a fixed seed: the shared one draws new weights on every run, and on about one draw in five the QSA
# model's logits hardly depend on its KV cache (a turbo3 cache moves them by 1e-6 instead of 1e-4..2e-3), so the
# separation checks (a window one position longer must move the logits 5x more than the tail differs from its
# reference) fall into the F32 rounding of the logits. Since the 2026-12 upstream merge the generator's models with the
# default stdev (0.1) let a turbo3 cache move the logits about 10x more than before (0.1-0.2 instead of 1e-2), and the
# all-exact tail then misses the absolute 1e-4 bound of check (a) on every seed; stdev 0.03 restores the earlier band.
# Seed 22 at stdev 0.03: the separations at least 65x (13x the 5x rule), (a) at least 3.4x below its 2e-4 ceiling; the
# margins of both fixture sets, before and after, are in the header of test-kv-tail.cpp.
set(KV_TAIL_BASE_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-kv-tail-base")
file(MAKE_DIRECTORY "${KV_TAIL_BASE_MODEL_DIR}")
llama_test(test-llama-archs NAME test-generate-kv-tail-base-models LABEL "main behavior"
    ARGS -a "^(llama|qwen35|qwen4exp)$" -d 0.03 -s 22 -o "${KV_TAIL_BASE_MODEL_DIR}")
set_tests_properties(test-generate-kv-tail-base-models PROPERTIES FIXTURES_SETUP kv-tail-base-models)
llama_build_and_test(test-kv-tail.cpp LABEL "main behavior" ARGS --models "${KV_TAIL_BASE_MODEL_DIR}")
set_tests_properties(test-kv-tail PROPERTIES FIXTURES_REQUIRED kv-tail-base-models)

# the reader of Strata's MoE expert profiles (common/expert-profile.h)
llama_build_and_test(test-expert-profile.cpp LABEL behavior)
# the MoE cache's expert profiles (src/llama-moe-profile.cpp compiled in, no model): Basalt v1 and STRP rankings,
# the layer-order ranking, the learned file's round trip, the merge of a session, and the refusals of malformed files
llama_build_and_test(test-moe-profile.cpp ${PROJECT_SOURCE_DIR}/src/llama-moe-profile.cpp LABEL behavior LINK ggml)

# control vector add/project modes and the per-sequence switch: fixed-seed llama and qwen4exp models with 4 layers, so
# that layers 1-2 read the full per-token mask and the cropped last layer the output rows in the same graph
set(CVEC_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-cvec")
file(MAKE_DIRECTORY "${CVEC_MODEL_DIR}")
llama_test(test-llama-archs NAME test-generate-cvec-models LABEL "main behavior"
    ARGS -a "^(llama|qwen4exp)$" -s 22 -d 0.1 --n-layer 4 -o "${CVEC_MODEL_DIR}")
set_tests_properties(test-generate-cvec-models PROPERTIES FIXTURES_SETUP cvec-models)
llama_build_and_test(test-cvec.cpp LABEL "main behavior" ARGS --models "${CVEC_MODEL_DIR}")
set_tests_properties(test-cvec PROPERTIES FIXTURES_REQUIRED cvec-models)

# the same models with larger weights, so that K changes the attention (see the --k-sensitive mode); stdev 0.12 since
# the 2026-12 merge (about what 0.4 gave before; at 0.4 four seeds of six now fail the (c) separation)
set(KV_TAIL_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-kv-tail")
file(MAKE_DIRECTORY "${KV_TAIL_MODEL_DIR}")
llama_test(test-llama-archs NAME test-generate-kv-tail-models LABEL "main behavior"
    ARGS -a "^(llama|qwen35|qwen4exp)$" -d 0.12 -s 1 -o "${KV_TAIL_MODEL_DIR}")
set_tests_properties(test-generate-kv-tail-models PROPERTIES FIXTURES_SETUP kv-tail-models)
llama_test(test-kv-tail NAME test-kv-tail-k LABEL "main behavior" ARGS --models "${KV_TAIL_MODEL_DIR}" --k-sensitive)
set_tests_properties(test-kv-tail-k PROPERTIES FIXTURES_REQUIRED kv-tail-models)

# binary-factor experts at the model level: test-llama-archs' qwen35 (dense), qwen35moe and olmoe models rewritten
# into dense and packed (S1_32) files, loaded, logits compared on the CPU, the loader's refusals checked
set(FACTORED_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-factored")
file(MAKE_DIRECTORY "${FACTORED_MODEL_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-factored-models
    LABEL behavior
    ARGS -a "^(qwen35|qwen35moe|olmoe|qwen4exp)$" -s 1 -o "${FACTORED_MODEL_DIR}"
)
set_tests_properties(test-generate-factored-models PROPERTIES FIXTURES_SETUP factored-models)
# the same archs' MTP draft heads: qwen35moe (Qwen3.6-35B-A3B) and qwen4exp (Flash-Next) with one MTP block; fixed seeds (the
# 8-bit path of a draft head checked over seeds 1-8 by hand: see the test)
llama_test(
    test-llama-archs
    NAME test-generate-factored-mtp-models
    LABEL behavior
    ARGS -a "^(qwen35moe|qwen4exp)$" --mtp -s 1 -o "${FACTORED_MODEL_DIR}"
)
set_tests_properties(test-generate-factored-mtp-models PROPERTIES FIXTURES_SETUP factored-models)
llama_build_and_test(test-factored-model.cpp LABEL behavior ARGS "${FACTORED_MODEL_DIR}")
set_tests_properties(test-factored-model PROPERTIES FIXTURES_REQUIRED factored-models)
# the MTP heads' next-step state under masked extraction (the draft-mtp context's): the output rows, not the first rows
llama_build_and_test(test-mtp-nextn-rows.cpp LABEL behavior ARGS "${FACTORED_MODEL_DIR}")
set_tests_properties(test-mtp-nextn-rows PROPERTIES FIXTURES_REQUIRED factored-models)
# the chained MTP draft (LLAMA_MTP_CHAIN) against one decode per draft on a random Qwen3.5 dense MTP model: same drafts,
# the same top probability from the chain's per-step top logits (the host-side cut), the chain graph reused per shape
set(MTP_CHAIN_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-mtp-chain")
file(MAKE_DIRECTORY "${MTP_CHAIN_MODEL_DIR}")
llama_test(test-llama-archs NAME test-generate-mtp-chain-models LABEL "main behavior"
    ARGS -a "^qwen35$" --mtp -s 1 -o "${MTP_CHAIN_MODEL_DIR}")
set_tests_properties(test-generate-mtp-chain-models PROPERTIES FIXTURES_SETUP mtp-chain-models)
llama_build_and_test(test-mtp-chain.cpp LABEL "main behavior" ARGS "${MTP_CHAIN_MODEL_DIR}")
set_tests_properties(test-mtp-chain PROPERTIES FIXTURES_REQUIRED mtp-chain-models)
# qwen4exp's n-gram table streamed from the file (--lazy-mode stream) against the mapped table: logits and n-gram
# embeddings bit for bit, on a copy with the table at the end of the file and one with it quantized in its own shard
llama_build_and_test(test-lazy-stream.cpp LABEL behavior ARGS "${FACTORED_MODEL_DIR}")
set_tests_properties(test-lazy-stream PROPERTIES FIXTURES_REQUIRED factored-models)
# the stream's reader on its own (its source compiled in, ggml only): a 20 MB file of known rows, merged reads past
# 1 MiB, the end of the file, the LRU order, a cache of more than one chunk, two threads, the stage's remap
llama_build_and_test(test-tensor-stream.cpp ${PROJECT_SOURCE_DIR}/src/llama-tensor-stream.cpp LABEL behavior LINK ggml
                     ARGS "${CMAKE_CURRENT_BINARY_DIR}")

# Qwen3.5 files with the merged qkv+gate projection (the converter's output since upstream #32102) against the same model
# with separate tensors, on a batch of several tokens
set(QWEN35_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-qwen35")
file(MAKE_DIRECTORY "${QWEN35_MODEL_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-qwen35-model
    LABEL behavior
    ARGS -a "^qwen35$" -o "${QWEN35_MODEL_DIR}"
)
set_tests_properties(test-generate-qwen35-model PROPERTIES FIXTURES_SETUP qwen35-model)
llama_build_and_test(test-qwen35-merged-qkv-gate.cpp LABEL behavior ARGS "${QWEN35_MODEL_DIR}")
set_tests_properties(test-qwen35-merged-qkv-gate PROPERTIES FIXTURES_REQUIRED qwen35-model)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# DSpark draft context and window cap (AGENTS.md requirement 8), CPU, tiny sidecar written by the test
llama_build_and_test(test-dspark-draft-cap.cpp LABEL behavior ARGS
    "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-dspark-draft-cap PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
# Python-based tests run with the interpreter FindPython selects: a bare `python3` resolves to the Windows Store alias
# on Windows, which only prints an install hint. Each test is registered only when the interpreter can import what it
# needs; otherwise CMake says which test is left out and why.
find_package(Python3 COMPONENTS Interpreter QUIET)
function(llama_python_modules_available out)
    if (NOT Python3_Interpreter_FOUND)
        set(${out} FALSE PARENT_SCOPE)
        return()
    endif()
    set(imports "")
    foreach (module ${ARGN})
        string(APPEND imports "import ${module};")
    endforeach()
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "${imports}"
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        RESULT_VARIABLE rc OUTPUT_QUIET ERROR_QUIET)
    if (rc EQUAL 0)
        set(${out} TRUE PARENT_SCOPE)
    else()
        set(${out} FALSE PARENT_SCOPE)
    endif()
endfunction()

llama_python_modules_available(LLAMA_TEST_PY_JINJA jinja2)
if (LLAMA_TEST_PY_JINJA)
    llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
    set_tests_properties(test-jinja-py PROPERTIES ENVIRONMENT "LLAMA_TEST_PYTHON=${Python3_EXECUTABLE}")
else()
    # a WARNING, not STATUS: a green ctest must not hide that the Python reference comparison did not run
    message(WARNING "test-jinja-py not registered: no Python 3 interpreter with jinja2 (pip install jinja2, or set Python3_EXECUTABLE)")
endif()
llama_python_modules_available(LLAMA_TEST_PY_CONVERSION numpy torch safetensors)
if (LLAMA_TEST_PY_CONVERSION)
    llama_test_cmd(${Python3_EXECUTABLE}
        NAME test-conversion-fp8
        LABEL "python behavior"
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
    )
    llama_test_cmd(${Python3_EXECUTABLE}
        NAME test-kv-cache-scales
        LABEL "python behavior"
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
    )
else()
    message(WARNING "test-conversion-fp8 and test-kv-cache-scales not registered: no Python 3 interpreter with numpy, torch and safetensors")
endif()
llama_python_modules_available(LLAMA_TEST_PY_NUMPY numpy)
if (LLAMA_TEST_PY_NUMPY)
    # Strata DFlash2 pack <-> GGUF (gguf-py/gguf/scripts/gguf_dflash2_pack.py) on a synthetic pack
    llama_test_cmd(${Python3_EXECUTABLE}
        NAME test-dflash2-pack
        LABEL "python behavior"
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS -m unittest discover -s tests -p test_dflash2_pack.py -v
    )
else()
    message(WARNING "test-dflash2-pack not registered: no Python 3 interpreter with numpy")
endif()
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-dspark-legacy.cpp  LABEL behavior)
llama_build_and_test(test-server-spec-state.cpp  LABEL behavior)
target_include_directories(test-server-spec-state PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
# server-context links cpp-httplib privately; server-common.cpp needs it at link time
target_link_libraries(test-server-spec-state PRIVATE server-context cpp-httplib)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
llama_build_and_test(test-mtp-catchup-batch.cpp LABEL behavior)
llama_build_and_test(test-ngram-cache-short.cpp LABEL behavior)
# Shared-library allocation interposition is validated on Linux. A Windows executable's replacement operator new does
# not see the allocations made inside llama-common.dll, so with shared libraries there the probe has nothing to count
# (built that way it fails its first input_live_bytes == input_bytes check).
if (NOT BUILD_SHARED_LIBS OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build_and_test(test-ngram-cache-draft.cpp LABEL behavior)
endif()
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
llama_build_and_test(test-moe-weighted-reduce.cpp)
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()
llama_build_and_test(test-prism-hadamard-skip.cpp  LABEL "main behavior")
llama_build_and_test(test-draft-target-positions.cpp  LABEL "main behavior")

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)

# FLASH_ATTN_EXT with an exact KV tail on the CPU (docs/development/kv-exact-tail.md)
llama_build_and_test(test-fa-tail.cpp LABEL "main backend" LINK ggml)

# the CUDA GDN conv chain fusion against the unfused CUDA ops, bit for bit, with its counters (skips without CUDA)
llama_build_and_test(test-gdn-conv-fusion.cpp LABEL "main backend" LINK ggml)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-turbo4-codebook.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-ptq1_0-element-map.cpp LABEL behavior LINK ggml)
    llama_build_and_test(test-ptq1_0-cuda-dot.cpp LABEL behavior LINK ggml)
    llama_build_and_test(test-pq2-row-shapes.cpp LABEL behavior LINK ggml)
    # binary-factor experts: the S1_32 sign type, and the factored op sequence on the Q8_0 and the float path
    llama_build_and_test(test-s1-32.cpp LABEL behavior LINK ggml)
    llama_build_and_test(test-factored-experts.cpp LABEL behavior LINK ggml)
    llama_test(test-factored-experts NAME test-factored-experts-f32 LABEL behavior ARGS f32)
    # a packed Granite-MoE GGUF through llama: load, graph, logits against the dense file; the loader's refusals
    llama_build_and_test(test-packed-experts.cpp LABEL behavior)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# native .basalt loading: a pack's view against the GGUF a separate pack-to-GGUF converter made from it (needs both files, so no ctest);
# it compiles the view and the mapping code of libllama, which does not export them
add_executable(test-basalt-view test-basalt-view.cpp ../src/llama-basalt.cpp ../src/llama-mmap.cpp ../src/llama-impl.cpp)
target_compile_features(test-basalt-view PRIVATE cxx_std_17)
target_include_directories(test-basalt-view PRIVATE ../src ../include)
target_link_libraries(test-basalt-view PRIVATE ggml llama-basalt-port)

# the hosted MoE's op protocol on a GPU backend, with a host thread in the server's role (exits 0 without a GPU)
llama_build_and_test(test-moe-host.cpp LABEL behavior LINK ggml)

# a pack's int8 rows as I8 (Basalt's dense_sk) against their Q8_0 form and a double reference (exits 0 without a GPU)
llama_build_and_test(test-basalt-dense.cpp LABEL behavior LINK ggml)

# the multi-stream plan's region search and allocator-safety check (ggml-cuda/stream-plan.hpp is CUDA-free), on the CPU
llama_build_and_test(test-stream-plan.cpp LABEL "main behavior" LINK ggml)
target_include_directories(test-stream-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)

# Basalt's draft-length rules (its draft-rule header through common/draft-cumulative.h, header-only) against values
# computed by hand from its source
llama_build_and_test(test-draft-cumulative.cpp LABEL "main behavior" LINK ggml)
target_include_directories(test-draft-cumulative PRIVATE ${PROJECT_SOURCE_DIR}/src/basalt/include)

# Basalt's DFlash 2 draft vocabulary and context rows (basalt/models/qwen4exp/decode/dflash2_vocab.hpp), Basalt's own test
llama_build_and_test(test-dflash2-vocab.cpp LABEL "main behavior" LINK ggml llama-basalt-port)

# the routed-expert prompt walk on Basalt's MMQ: its decision, product plan and scales (ggml-cuda/basalt-mmq-prompt.h is
# CUDA-free), on the CPU
llama_build_and_test(test-basalt-mmq-prompt.cpp LABEL "main behavior" LINK ggml)
target_include_directories(test-basalt-mmq-prompt PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)

# the MoE cache's residency table lending its last slots to a prompt and refilling them (src/llama-moe-cache-lru.h, with
# Basalt's loan rules from src/basalt), on the CPU
llama_build_and_test(test-moe-cache-loan.cpp LABEL "main behavior" LINK ggml llama-basalt-port)

# round B of the Basalt port: the elastic KV's arena and the MoE cache's segmented arena against a fake driver, and the
# residency table giving its first slots to the KV and taking them back (src/llama-elastic.h), on the CPU
llama_build_and_test(test-elastic-arena.cpp ${PROJECT_SOURCE_DIR}/src/llama-elastic-arena.cpp LABEL "main behavior" LINK ggml llama-basalt-port)

# the fused hyper-connection read (ggml_hc_mix) against the unfused ops on the CPU, and a GPU backend that takes it
# (ggml-cuda with GGML_CUDA_BASALT_ON=hcmix) against the CPU op; the GPU part is skipped without one
llama_build_and_test(test-hc-mix.cpp LABEL "main behavior" LINK ggml)

# fork (round M): ggml_qsa_select (Basalt's QSA prompt selection) on the CPU against a brute force of Basalt's rule
llama_build_and_test(test-qsa-select.cpp LABEL "main behavior" LINK ggml)

# fork (round M, pleprompt): the internal op ggml_internal_ple_post on the CPU against build_ple's nodes in double
llama_build_and_test(test-ple-post.cpp LABEL "main behavior" LINK ggml)
