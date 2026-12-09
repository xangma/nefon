cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
project(nefon LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(PCRE2_INCLUDE_DIR "" CACHE PATH "Optional explicit path to PCRE2 include directory")
set(PCRE2_LIBRARY "" CACHE FILEPATH "Optional explicit path to PCRE2 library")
option(PCRE2_STATIC "Define PCRE2_STATIC when linking static PCRE2" OFF)
if(PCRE2_INCLUDE_DIR AND PCRE2_LIBRARY)
    set(PCRE2_INCLUDE_DIRS "${PCRE2_INCLUDE_DIR}")
    set(PCRE2_LIBRARIES "${PCRE2_LIBRARY}")
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(PCRE2 REQUIRED libpcre2-8)
endif()

set(NEFON_CXX_MARCH "native" CACHE STRING "Target x86/CPU -march flag for C++ compilation")
if(MSVC)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/O2;/EHsc;/bigobj;/utf-8;/DNOMINMAX;/DWIN32_LEAN_AND_MEAN;/D_WIN32_WINNT=0x0A00>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--expt-relaxed-constexpr;-Xcompiler=/EHsc,/utf-8,/bigobj,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN,/D_WIN32_WINNT=0x0A00>"
    )
else()
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-march=${NEFON_CXX_MARCH};-Wall;-Wextra;-Wno-unused-parameter>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wno-unused-parameter>"
    )
endif()

set(NEFON_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${PCRE2_INCLUDE_DIRS}
)

set(NEFON_CORE_SOURCES
    csrc/runtime/arena_allocator.cu
    csrc/runtime/host_hugepage_dma.cu
    csrc/runtime/safetensors_loader.cpp
    csrc/runtime/model_weights.cu
    csrc/runtime/prefix_ring_cache.cu
    csrc/runtime/engine.cu
    csrc/exl3_sm86/moe_trellis_verify.cu
    csrc/exl3_sm86/gemm_trellis_prefill.cu
    csrc/exl3_sm86/fused_hc_rmsnorm_wht128.cu
    csrc/attention/ple_engram.cu
    csrc/attention/gated_deltanet_verify.cu
    csrc/attention/qsa_paged_int8.cu
    csrc/attention/tier2_cold_kv.cu
    csrc/photon/post_l2_chunker.cu
    csrc/spec_decode/sampler_248k.cu
    csrc/spec_decode/mtp_drafter.cu
    csrc/spec_decode/dfly2_graph_runner.cu
    csrc/tokenizer/qwen4_tokenizer.cpp
    csrc/tokenizer/qwen4_chat_encoder.cpp
    csrc/server/http_server.cpp
)

set_source_files_properties(
    csrc/exl3_sm86/moe_trellis_verify.cu
    PROPERTIES COMPILE_OPTIONS "--maxrregcount=128"
)

set(LLGUIDANCE_INCLUDE_DIR "" CACHE PATH "Path to llguidance header directory (llguidance.h)")
set(LLGUIDANCE_LIB "" CACHE FILEPATH "Path to libllguidance.a static library")

add_library(nefon_core STATIC ${NEFON_CORE_SOURCES})
target_include_directories(nefon_core PUBLIC ${NEFON_INCLUDE_DIRS})
if(PCRE2_STATIC)
    target_compile_definitions(nefon_core PUBLIC PCRE2_STATIC=1)
endif()
target_link_libraries(nefon_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    ${PCRE2_LIBRARIES}
    Threads::Threads
)
if(WIN32)
    target_link_libraries(nefon_core PUBLIC ws2_32)
endif()
if(LLGUIDANCE_INCLUDE_DIR AND LLGUIDANCE_LIB)
    target_include_directories(nefon_core PUBLIC ${LLGUIDANCE_INCLUDE_DIR})
    target_compile_definitions(nefon_core PUBLIC NEFON_HAVE_LLGUIDANCE=1)
    if(WIN32)
        target_link_libraries(nefon_core PUBLIC ${LLGUIDANCE_LIB} ws2_32 bcrypt userenv ntdll advapi32)
    else()
        target_link_libraries(nefon_core PUBLIC ${LLGUIDANCE_LIB} dl m)
    endif()
endif()

add_executable(nefon-serve csrc/server/main_serve.cpp)
target_link_libraries(nefon-serve PRIVATE nefon_core)

# ---------------------------------------------------------------------------
# Tests. `ctest` in the build dir runs every test that needs no model weights.
#   NEFON_TEST_MODEL_DIR: when set, the model-backed tests are registered as well
#   (they also need the PHOTON / DFly2 adapters, see the test file headers).
#   tests/test_photon_prefix_e2e.py is a client for a running nefon-serve and is run
#   by hand: python3 tests/test_photon_prefix_e2e.py --url http://127.0.0.1:8902
# ---------------------------------------------------------------------------
include(CTest)
set(NEFON_TEST_MODEL_DIR "" CACHE PATH
    "Qwen4-35B-A3B EXL3 model directory; when set, model-backed tests are registered in ctest")
if(BUILD_TESTING)
    add_executable(test_prefix_hash_chain tests/test_prefix_hash_chain.cpp)
    target_link_libraries(test_prefix_hash_chain PRIVATE nefon_core)
    add_test(NAME prefix_hash_chain COMMAND test_prefix_hash_chain)

    # Tool-call parameter decoding (CPU).
    add_executable(test_tool_call_params tests/test_tool_call_params.cpp)
    target_link_libraries(test_tool_call_params PRIVATE nefon_core)
    add_test(NAME tool_call_params COMMAND test_tool_call_params)

    # CPD OpenAI compatibility: tool_choice, response_format, llguidance, reasoning.effort (CPU-only, no CUDA driver needed).
    add_executable(test_cpd_compat
        tests/test_cpd_compat.cpp
        csrc/tokenizer/qwen4_tokenizer.cpp
        csrc/tokenizer/qwen4_chat_encoder.cpp
    )
    target_include_directories(test_cpd_compat PRIVATE ${NEFON_INCLUDE_DIRS})
    if(PCRE2_STATIC)
        target_compile_definitions(test_cpd_compat PRIVATE PCRE2_STATIC=1)
    endif()
    target_link_libraries(test_cpd_compat PRIVATE ${PCRE2_LIBRARIES} Threads::Threads)
    if(LLGUIDANCE_INCLUDE_DIR AND LLGUIDANCE_LIB)
        target_include_directories(test_cpd_compat PRIVATE ${LLGUIDANCE_INCLUDE_DIR})
        target_compile_definitions(test_cpd_compat PRIVATE NEFON_HAVE_LLGUIDANCE=1)
        if(WIN32)
            target_link_libraries(test_cpd_compat PRIVATE ${LLGUIDANCE_LIB} ws2_32 bcrypt userenv ntdll advapi32)
        else()
            target_link_libraries(test_cpd_compat PRIVATE ${LLGUIDANCE_LIB} dl m)
        endif()
    endif()
    add_test(NAME cpd_compat COMMAND test_cpd_compat)

    add_executable(test_prefix_ring_cache tests/test_prefix_ring_cache.cu)
    target_link_libraries(test_prefix_ring_cache PRIVATE nefon_core)
    add_test(NAME prefix_ring_cache COMMAND test_prefix_ring_cache)
    set_tests_properties(prefix_ring_cache PROPERTIES LABELS "gpu")

    # CPU-only sweep over the PHOTON prefix layout guards (front anchor, split, leaf).
    add_executable(test_photon_prefix_layout tests/test_photon_prefix_layout.cpp)
    target_include_directories(test_photon_prefix_layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME photon_prefix_layout COMMAND test_photon_prefix_layout)

    # A test may only use API that this checkout has. The flags are detected from the
    # headers so the same test files build before and after the change that added
    # the API; checks for a missing feature report SKIP instead of failing.
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/prefix_ring_cache.cuh" _nefon_prefix_ring_cuh)
    if(_nefon_prefix_ring_cuh MATCHES "capture_kv_only_boundary")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_KV_ONLY_CAPTURE=1)
    endif()
    if(_nefon_prefix_ring_cuh MATCHES "LeafInfo")
        target_compile_definitions(test_prefix_ring_cache PRIVATE NEFON_HAS_LEAF_INFO=1)
    endif()

    add_executable(test_photon_prefix_capture tests/test_photon_prefix_capture.cu)
    target_link_libraries(test_photon_prefix_capture PRIVATE nefon_core)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/hyperfold_config.hpp" _nefon_hyperfold_config_hpp)
    if(_nefon_hyperfold_config_hpp MATCHES "prefix_ring_gib")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PREFIX_RING_GIB=1)
    endif()
    if(_nefon_hyperfold_config_hpp MATCHES "photon_front_exact")
        target_compile_definitions(test_photon_prefix_capture PRIVATE NEFON_HAS_PHOTON_FRONT=1)
    endif()
    if(NEFON_TEST_MODEL_DIR)
        add_test(NAME photon_prefix_capture COMMAND test_photon_prefix_capture ${NEFON_TEST_MODEL_DIR})
        set_tests_properties(photon_prefix_capture PROPERTIES LABELS "gpu;model" TIMEOUT 1800)
    endif()
endif()
