cmake_minimum_required(VERSION 3.25)
project(pllm VERSION 0.1.0 LANGUAGES CXX)

# ---- options -----------------------------------------------------------------
option(PLLM_CUDA  "Build the CUDA backend"                         OFF)
option(PLLM_METAL "Build the Metal backend (Apple GPUs)"          ${APPLE})
option(PLLM_TRACE "Build with the RingTracer instead of NullTracer" OFF)
option(PLLM_BUILD_TESTS "Build unit and golden tests (GoogleTest)" ON)

set(CMAKE_CXX_STANDARD 23)  # host code; .cu files stay C++20 below (nvcc 12.x max)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(PLLM_CUDA)
  # nvcc 12.8 works with GCC 14 as its host compiler. The C++23 code must use the same standard library.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)  # RTX 4090 (Ada). H100: -DCMAKE_CUDA_ARCHITECTURES=90
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)  # headers included by backend.cu must stay C++20 (scripts/check_cuda.sh)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
endif()

if(PLLM_METAL)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 23)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
endif()

find_package(Threads REQUIRED)

# ---- warnings ----------------------------------------------------------------
add_library(pllm_warnings INTERFACE)
target_compile_options(pllm_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion>
  # Designated initializers like {.weights = kInt8} leave the other fields at their defaults on purpose; clang 18
  # (Ubuntu 24.04) still warns about that, newer clangs don't.
  $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>
  # The dot-product loop pins its vectorization with a pragma; in release, a failure to honor it warns
  # (a guard against silently losing SIMD). Debug builds (-O1) don't run the vectorizer, so silence it there.
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-Wno-pass-failed>)

# ---- engine library ----------------------------------------------------------
add_library(pllm_engine STATIC
  src/core/json.cpp
  src/core/safetensors.cpp
  src/core/config.cpp
  src/core/thread_pool.cpp
  src/kernels/cpu/kernels.cpp
  src/model/qwen3.cpp
  src/perf/roofline.cpp
  src/runtime/tokenizer.cpp
  src/runtime/sampler.cpp
  src/runtime/receipt.cpp
  src/runtime/trace_events.cpp
  src/trace/chrome_json.cpp
  src/server/http.cpp
  src/server/openai.cpp
)
if(PLLM_CUDA)
  target_sources(pllm_engine PRIVATE src/kernels/cuda/backend.cu)
  target_link_libraries(pllm_engine PUBLIC CUDA::cudart)
endif()
if(PLLM_METAL)
  # The kernels become a string in the program, compiled for the GPU at start-up: building them here would need all of Xcode.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/kernels/metal/kernels.metal)
  file(READ src/kernels/metal/kernels.metal PLLM_METAL_SOURCE)
  file(CONFIGURE OUTPUT generated/kernels_metal.inc CONTENT "R\"METAL(@PLLM_METAL_SOURCE@)METAL\"" @ONLY)
  target_sources(pllm_engine PRIVATE src/kernels/metal/backend.mm)
  set_source_files_properties(src/kernels/metal/backend.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-Wall;-Wextra;-Wshadow")
  target_include_directories(pllm_engine PRIVATE ${CMAKE_BINARY_DIR}/generated)
  target_link_libraries(pllm_engine PUBLIC "-framework Metal" "-framework Foundation")
endif()
# No fused multiply-adds but the ones the source asks for: the results have the same bits on every CPU.
set(cpu_kernel_options -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  list(APPEND cpu_kernel_options -march=x86-64-v3)  # AVX2 and FMA: any x86 CPU since 2013
endif()
set_source_files_properties(src/kernels/cpu/kernels.cpp PROPERTIES COMPILE_OPTIONS "${cpu_kernel_options}")
target_include_directories(pllm_engine PUBLIC src)
target_link_libraries(pllm_engine PUBLIC Threads::Threads PRIVATE pllm_warnings)
target_compile_definitions(pllm_engine PUBLIC
  PLLM_TRACE=$<BOOL:${PLLM_TRACE}>
  PLLM_CUDA=$<BOOL:${PLLM_CUDA}>
  PLLM_METAL=$<BOOL:${PLLM_METAL}>)

# ---- CLI ---------------------------------------------------------------------
add_executable(pllm tools/pllm_main.cpp tools/serve.cpp)
target_link_libraries(pllm PRIVATE pllm_engine pllm_warnings)

# ---- benchmarks --------------------------------------------------------------
add_executable(matmul_bench bench/matmul_bench.cpp)
target_link_libraries(matmul_bench PRIVATE pllm_engine pllm_warnings)
add_executable(attention_bench bench/attention_bench.cpp)
target_link_libraries(attention_bench PRIVATE pllm_engine pllm_warnings)
add_executable(draft_agreement bench/draft_agreement.cpp)
target_link_libraries(draft_agreement PRIVATE pllm_engine pllm_warnings)
if(PLLM_CUDA)
  add_executable(cuda_bench bench/cuda_bench.cpp)
  target_link_libraries(cuda_bench PRIVATE pllm_engine pllm_warnings)
endif()

# ---- tests -------------------------------------------------------------------
if(PLLM_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)

  # pllm_test(<name> [SERIAL] <sources...>). SERIAL is for tests that load the 2.4 GB model.
  function(pllm_test name)
    cmake_parse_arguments(T "SERIAL" "" "" ${ARGN})
    add_executable(${name} ${T_UNPARSED_ARGUMENTS})
    target_link_libraries(${name} PRIVATE pllm_engine pllm_warnings GTest::gtest_main)
    target_include_directories(${name} PRIVATE tests)
    target_compile_definitions(${name} PRIVATE PLLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    gtest_discover_tests(${name} DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT 900 RUN_SERIAL ${T_SERIAL})
  endfunction()

  set(metal_unit_tests "")
  set(metal_golden_tests "")
  if(PLLM_METAL)
    set(metal_unit_tests tests/unit/test_metal_ops.cpp)
    set(metal_golden_tests tests/golden/test_metal_golden.cpp)
  endif()
  set(cuda_unit_tests "")
  set(cuda_golden_tests "")
  if(PLLM_CUDA)
    set(cuda_unit_tests tests/unit/test_cuda_ops.cpp)
    set(cuda_golden_tests tests/golden/test_cuda_golden.cpp)
  endif()
  pllm_test(unit_tests
    ${cuda_unit_tests}
    ${metal_unit_tests}
    tests/unit/test_json.cpp
    tests/unit/test_config.cpp
    tests/unit/test_safetensors.cpp
    tests/unit/test_thread_pool.cpp
    tests/unit/test_kernels.cpp
    tests/unit/test_kv_cache.cpp
    tests/unit/test_pretokenize.cpp
    tests/unit/test_eval.cpp
    tests/unit/test_draft.cpp
    tests/unit/test_sampler.cpp
    tests/unit/test_roofline.cpp
    tests/unit/test_trace.cpp
    tests/unit/test_receipt.cpp
    tests/unit/test_server.cpp)
  pllm_test(golden_tests SERIAL
    ${cuda_golden_tests}
    ${metal_golden_tests}
    tests/golden/test_qwen3_golden.cpp
    tests/golden/test_tokenizer.cpp
    tests/golden/test_engine.cpp
    tests/golden/test_determinism.cpp
    tests/golden/test_receipt_golden.cpp
    tests/golden/test_tiny_untied.cpp)
endif()
