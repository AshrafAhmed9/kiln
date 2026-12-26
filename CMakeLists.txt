cmake_minimum_required(VERSION 3.20)
project(kiln LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KILN_SANITIZE "Build with ASan+UBSan" OFF)
option(KILN_BUILD_PYBIND "Build the kiln._C pybind11 extension" ON)
option(KILN_BUILD_CUDA "Build the CUDA kernel validation suite" OFF)
set(KILN_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA compute capability, for example 75 for a T4 or 60 for a P100")

# Apple's SDK ships a partial ICU header set. Prefer Homebrew's full headers so
# FindICU doesn't pair them with Homebrew's libraries.
if(APPLE AND NOT ICU_INCLUDE_DIR)
  find_program(HOMEBREW_EXECUTABLE brew)
  if(HOMEBREW_EXECUTABLE)
    execute_process(
      COMMAND "${HOMEBREW_EXECUTABLE}" --prefix icu4c
      RESULT_VARIABLE HOMEBREW_ICU_RESULT
      OUTPUT_VARIABLE HOMEBREW_ICU_ROOT
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(HOMEBREW_ICU_RESULT EQUAL 0
       AND EXISTS "${HOMEBREW_ICU_ROOT}/include/unicode/regex.h")
      set(ICU_ROOT "${HOMEBREW_ICU_ROOT}" CACHE PATH "Homebrew ICU root")
      set(ICU_INCLUDE_DIR "${HOMEBREW_ICU_ROOT}/include" CACHE PATH
          "ICU include directory")
    endif()
  endif()
endif()

add_compile_options(-Wall -Wextra -Wpedantic)
if(KILN_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

find_package(nlohmann_json 3.10 REQUIRED)

# macOS: Homebrew's ICU isn't on CMake's search path (Apple Silicon and Intel paths).
if(APPLE)
  foreach(prefix /opt/homebrew/opt/icu4c /usr/local/opt/icu4c)
    if(IS_DIRECTORY ${prefix})
      list(APPEND CMAKE_PREFIX_PATH ${prefix})
    endif()
  endforeach()
endif()
find_package(ICU REQUIRED COMPONENTS i18n uc)

# Compute layer, everything below the pybind11 boundary. Static lib so tests
# link it without Python.
add_library(kiln_cpp STATIC
  csrc/loader/safetensors.cpp
  csrc/tokenizer/bpe.cpp
  csrc/executor/gemm.cpp
  csrc/executor/rmsnorm.cpp
  csrc/executor/rope.cpp
  csrc/executor/attention.cpp
  csrc/executor/swiglu.cpp
  csrc/executor/model.cpp
  csrc/kv/kv_cache.cpp
  csrc/kv/paged_kv_cache.cpp
  csrc/executor/paged_attention.cpp
  csrc/executor/sampler.cpp
  csrc/quant/quantize.cpp
)
target_include_directories(kiln_cpp PUBLIC csrc)
target_link_libraries(kiln_cpp PUBLIC nlohmann_json::nlohmann_json ICU::i18n ICU::uc)

# Linked into the _C shared module as well as the test binaries, so it needs
# PIC. Missing it only fails on Linux.
set_target_properties(kiln_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(kiln_prefix_benchmark EXCLUDE_FROM_ALL bench/prefix_cache.cpp)
target_link_libraries(kiln_prefix_benchmark PRIVATE kiln_cpp)

if(KILN_BUILD_CUDA)
  if(NOT KILN_CUDA_ARCHITECTURES)
    message(FATAL_ERROR
      "Set KILN_CUDA_ARCHITECTURES to the assigned GPU capability (for example 75)")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(kiln_cuda STATIC
    csrc/executor/cuda_model.cu
    csrc/kernels/cuda/attention.cu
    csrc/kernels/cuda/gemm.cu
    csrc/kernels/cuda/int8_gemm.cu
    csrc/kernels/cuda/elementwise.cu
    csrc/kernels/cuda/rmsnorm.cu
    csrc/kernels/cuda/rope.cu
  )
  target_include_directories(kiln_cuda PUBLIC csrc)
  target_link_libraries(kiln_cuda PUBLIC CUDA::cudart CUDA::cublas)
  set_target_properties(kiln_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES ${KILN_CUDA_ARCHITECTURES}
  )

  add_executable(kiln_int8_gemm_cuda_benchmark bench/int8_gemm_cuda_benchmark.cu)
  target_link_libraries(kiln_int8_gemm_cuda_benchmark PRIVATE kiln_cuda CUDA::cudart CUDA::cublas)
  target_include_directories(kiln_int8_gemm_cuda_benchmark PRIVATE csrc)
  set_target_properties(kiln_int8_gemm_cuda_benchmark PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES ${KILN_CUDA_ARCHITECTURES}
  )
endif()

if(KILN_BUILD_PYBIND)
  find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    include(FetchContent)
    FetchContent_Declare(
      pybind11
      URL https://github.com/pybind/pybind11/archive/refs/tags/v2.13.6.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(pybind11)
  endif()

  # Only file that sees both sides of the pybind11 boundary.
  pybind11_add_module(_C csrc/bindings.cpp)
  target_link_libraries(_C PRIVATE kiln_cpp)
  if(KILN_BUILD_CUDA)
    # CUDA executor is bound only in CUDA builds; the default extension stays CPU-buildable.
    target_link_libraries(_C PRIVATE kiln_cuda)
    target_compile_definitions(_C PRIVATE KILN_BUILD_CUDA=1)
  endif()
  set_target_properties(_C PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/kiln_py
  )
endif()

enable_testing()
add_subdirectory(tests/cpp)
