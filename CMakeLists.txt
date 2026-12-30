cmake_minimum_required(VERSION 3.24)
# Must be set before project(), which would otherwise pick a default.
# "native" compiles for the GPU(s) in this machine. Override to cross-compile:
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89   (Ada), 90 (Hopper), 80 (Ampere), 121 (GB10)...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
# Kernels use bf16 tensor cores and cp.async: sm_80 (Ampere) or newer.
project(minivllm LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# minivllm: an educational, vLLM-style LLM inference engine written entirely
# in C++ (host side) and CUDA C++ (device side). No Python, no Triton, no
# third-party GPU libraries: every kernel lives in src/kernels.
# ---------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()


find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -lineinfo")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

add_library(minivllm STATIC
  # common utilities
  src/common/json.cpp
  # model loading
  src/model/config.cpp
  src/model/safetensors.cpp
  src/model/model.cpp
  src/model/granite_moe.cu
  src/model/deepseek_v3.cu
  # tokenizer
  src/tokenizer/tokenizer.cpp
  src/tokenizer/chat_template.cpp
  # CUDA kernels
  src/kernels/elementwise.cu
  src/kernels/gemm.cu
  src/kernels/attention.cu
  src/kernels/moe.cu
  src/kernels/mla.cu
  src/kernels/sampling.cu
  # engine
  src/engine/block_manager.cpp
  src/engine/scheduler.cpp
  src/engine/model_runner.cu
  src/engine/llm_engine.cpp
  # server
  src/server/http_server.cpp
  src/server/api_server.cpp
)
target_include_directories(minivllm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(minivllm PUBLIC CUDA::cudart Threads::Threads)
set_target_properties(minivllm PROPERTIES CUDA_SEPARABLE_COMPILATION OFF
                                          POSITION_INDEPENDENT_CODE ON)

# Executables -----------------------------------------------------------------
add_executable(generate apps/generate.cpp)
target_link_libraries(generate PRIVATE minivllm)

add_executable(serve apps/serve.cpp)
target_link_libraries(serve PRIVATE minivllm)

add_executable(bench apps/bench.cpp)
target_link_libraries(bench PRIVATE minivllm)

add_executable(tokenize apps/tokenize.cpp)
target_link_libraries(tokenize PRIVATE minivllm)

# Tests -----------------------------------------------------------------------
enable_testing()
add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE minivllm)
add_test(NAME kernels COMMAND test_kernels)

add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE minivllm)
add_test(NAME engine COMMAND test_engine)

add_executable(test_loader tests/test_loader.cpp)
target_link_libraries(test_loader PRIVATE minivllm)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE minivllm)

# Course labs ------------------------------------------------------------------
# One ctest entry per lab, labelled so students can run e.g. `ctest -L lab03`.
# Tests run from the source directory, where models/ and tests/golden/ live.
function(course_lab lab name)
  add_test(NAME ${lab}_${name} COMMAND ${ARGN} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(${lab}_${name} PROPERTIES LABELS "${lab};labs" SKIP_RETURN_CODE 77)
endfunction()
course_lab(lab01 loader test_loader)
course_lab(lab02 tokenizer test_tokenizer)
course_lab(lab03 elementwise test_kernels elementwise)

# Course tooling: builds the student starter repository from this tree.
add_executable(make_starter tools/make_starter.cpp)

# Week 1: GPU properties and measured memory bandwidth (never part of a lab).
add_executable(gpu_info tools/gpu_info.cu)

add_executable(bench_kernels tests/bench_kernels.cu)
target_link_libraries(bench_kernels PRIVATE minivllm)
