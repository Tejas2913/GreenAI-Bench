cmake_minimum_required(VERSION 3.16)
project(tflm_har_runner LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

set(TFLM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tflite-micro" CACHE PATH "Path to official tflite-micro checkout")
set(TFLM_DOWNLOADS "${TFLM_ROOT}/tensorflow/lite/micro/tools/make/downloads")
set(GENERATED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/generated")

if(NOT EXISTS "${TFLM_ROOT}/tensorflow/lite/micro/micro_interpreter.h")
  message(FATAL_ERROR "TFLite Micro source tree not found at ${TFLM_ROOT}. Run scripts/setup_tflm.py first.")
endif()
if(NOT EXISTS "${TFLM_DOWNLOADS}/flatbuffers/include/flatbuffers/flatbuffers.h")
  message(FATAL_ERROR "TFLM flatbuffers dependency not found at ${TFLM_DOWNLOADS}. Run scripts/setup_tflm.py first.")
endif()
if(NOT EXISTS "${GENERATED_DIR}/model_data.cc")
  message(FATAL_ERROR "Generated model_data.cc not found at ${GENERATED_DIR}. Run scripts/convert_model_to_cc.py first.")
endif()

file(GLOB TFLM_MICRO_ROOT_SRCS "${TFLM_ROOT}/tensorflow/lite/micro/*.cc")
file(GLOB TFLM_ARENA_SRCS "${TFLM_ROOT}/tensorflow/lite/micro/arena_allocator/*.cc")
file(GLOB TFLM_PLANNER_SRCS "${TFLM_ROOT}/tensorflow/lite/micro/memory_planner/*.cc")
file(GLOB TFLM_INTERNAL_SRCS "${TFLM_ROOT}/tensorflow/lite/micro/kernels/internal/*.cc")

set(TFLM_CORE_SRCS
  ${TFLM_MICRO_ROOT_SRCS}
  ${TFLM_ARENA_SRCS}
  ${TFLM_PLANNER_SRCS}
  ${TFLM_INTERNAL_SRCS}
  "${TFLM_ROOT}/tensorflow/lite/micro/kernels/fully_connected.cc"
  "${TFLM_ROOT}/tensorflow/lite/micro/kernels/fully_connected_common.cc"
  "${TFLM_ROOT}/tensorflow/lite/micro/kernels/softmax.cc"
  "${TFLM_ROOT}/tensorflow/lite/micro/kernels/softmax_common.cc"
  "${TFLM_ROOT}/tensorflow/lite/micro/kernels/kernel_util.cc"
)

# Exclude test files, mock helpers, and non-runtime debug/test utilities
list(FILTER TFLM_CORE_SRCS EXCLUDE REGEX ".*_test\\.cc$")
list(FILTER TFLM_CORE_SRCS EXCLUDE REGEX ".*test_helpers.*\\.cc$")
list(FILTER TFLM_CORE_SRCS EXCLUDE REGEX ".*/fake_micro_context\\.cc$")
list(FILTER TFLM_CORE_SRCS EXCLUDE REGEX ".*/mock_micro_graph\\.cc$")

add_library(tflm_core STATIC ${TFLM_CORE_SRCS})

target_include_directories(tflm_core PUBLIC
  "${TFLM_ROOT}"
  "${TFLM_DOWNLOADS}/flatbuffers/include"
  "${TFLM_DOWNLOADS}/kissfft"
  "${TFLM_DOWNLOADS}/eyalroz_printf/src"
)

target_compile_definitions(tflm_core PUBLIC
  TFLM_REMOVE_VIRTUAL_DELETE
  TF_LITE_DISABLE_X86_NEON
  TF_LITE_USE_CTIME
  FLATBUFFERS_LOCALE_INDEPENDENT=0
  FLATBUFFERS_PREFER_PRINTF=1
  KERNELS_OPTIMIZED_FOR_SPEED
  NDEBUG
)

target_compile_options(tflm_core PRIVATE
  -O2
  -fno-rtti
  -fno-exceptions
  -fno-threadsafe-statics
  -fno-unwind-tables
  -fno-asynchronous-unwind-tables
  -ffunction-sections
  -fdata-sections
  -Wno-unused-parameter
)

add_executable(tflm_har_runner
  "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
  "${GENERATED_DIR}/model_data.cc"
)

target_include_directories(tflm_har_runner PRIVATE
  "${GENERATED_DIR}"
)

target_link_libraries(tflm_har_runner PRIVATE tflm_core)

target_compile_options(tflm_har_runner PRIVATE
  -O2
  -fno-rtti
  -fno-exceptions
  -fno-threadsafe-statics
  -Wall
  -Wextra
  -Wno-unused-parameter
)
