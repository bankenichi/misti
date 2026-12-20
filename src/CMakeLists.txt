llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-basalt.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-host-rows.cpp
    llama-impl.cpp
    llama-elastic.cpp
    llama-elastic-arena.cpp
    llama-crash-trace.cpp
    llama-decode-step.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-moe-profile.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-tensor-stream.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

# code ported from Basalt (src/basalt/PORTED.md)
add_subdirectory(basalt)
target_link_libraries(llama PRIVATE llama-basalt-port)
if (LLAMA_BASALT_CPU_POOL)
    # the hosted MoE (llama-moe-host.cpp) computes the experts in host memory with Basalt's CPU expert pool, whose
    # headers are C++20: the file is compiled on its own as C++20 and its objects go into llama, which stays C++17;
    # so is the ranking of the cache's adaptive tier (llama-moe-tier.cpp, Basalt's tier_rank.hpp)
    add_library(llama-moe-host OBJECT llama-moe-host.cpp llama-moe-tier.cpp)
    target_include_directories(llama-moe-host PRIVATE . ../include)
    target_compile_features(llama-moe-host PRIVATE cxx_std_20)
    target_link_libraries(llama-moe-host PRIVATE ggml llama-basalt-cpu)
    target_compile_definitions(llama-moe-host PRIVATE LLAMA_BASALT_CPU_POOL)
    set_target_properties(llama-moe-host PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if (BUILD_SHARED_LIBS)
        target_compile_definitions(llama-moe-host PRIVATE LLAMA_BUILD LLAMA_SHARED)
    endif()
    target_sources(llama PRIVATE $<TARGET_OBJECTS:llama-moe-host>)
    target_link_libraries(llama PRIVATE llama-basalt-cpu)
else()
    # without the pool, llama-moe-host.cpp only holds the create() that reports the hosted MoE as unavailable, and
    # llama-moe-tier.cpp the one that reports the adaptive tier so
    target_sources(llama PRIVATE llama-moe-host.cpp llama-moe-tier.cpp)
    set_source_files_properties(llama-moe-host.cpp llama-moe-tier.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
