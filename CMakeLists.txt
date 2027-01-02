cmake_minimum_required(VERSION 3.25)

project(gewell VERSION 0.3.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
option(GEWELL_ENABLE_CUDA "Build the CUDA (SM80+/SM120) runtime and GPU tests" ON)
option(GEWELL_BUILD_DIAGNOSTICS "Build fixed oracle and profiling runners" ON)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat>=62.3 libavcodec>=62.11 libavutil>=60.8 libswscale>=9.1 libswresample>=6.1)

add_library(gewell_gemma4_image_processor STATIC src/models/gemma4/text/image_processor.cc)
target_include_directories(gewell_gemma4_image_processor PUBLIC include)
target_compile_features(gewell_gemma4_image_processor PUBLIC cxx_std_17)
target_link_libraries(gewell_gemma4_image_processor PRIVATE PNG::PNG JPEG::JPEG)
add_library(gewell_embeddinggemma2_video STATIC src/models/embeddinggemma2/video.cc)
target_include_directories(gewell_embeddinggemma2_video PUBLIC include)
target_compile_features(gewell_embeddinggemma2_video PUBLIC cxx_std_17)
target_link_libraries(gewell_embeddinggemma2_video PUBLIC gewell_gemma4_image_processor PRIVATE PkgConfig::FFMPEG OpenSSL::Crypto)
add_library(gewell_embeddinggemma2_audio_processor STATIC src/models/embeddinggemma2/audio_processor.cc)
target_include_directories(gewell_embeddinggemma2_audio_processor PUBLIC include)
target_compile_features(gewell_embeddinggemma2_audio_processor PUBLIC cxx_std_17)
target_link_libraries(gewell_embeddinggemma2_audio_processor PRIVATE PkgConfig::FFMPEG OpenSSL::Crypto)
add_library(gewell_vision_contract STATIC src/models/gemma4/31b/sm120/vision/engine.cc)
target_include_directories(gewell_vision_contract PUBLIC include)
target_compile_features(gewell_vision_contract PUBLIC cxx_std_17)

add_library(gewell_text_codec STATIC
  src/tokenizer.cc
  src/chat_codec.cc
  src/stop_matcher.cc
  src/models/gemma4/31b/serving_assets.cc
  src/models/gemma4/26b_a4b/serving_assets.cc
  src/models/gemma4/text/contract.cc
  src/models/gemma4/text/chat_template.cc
  src/text_codec_cli.cc
)
target_include_directories(gewell_text_codec PUBLIC include)
target_include_directories(gewell_text_codec SYSTEM PUBLIC vendor/nlohmann)
target_compile_features(gewell_text_codec PUBLIC cxx_std_17)
target_link_libraries(gewell_text_codec PUBLIC OpenSSL::Crypto)

# Build only XGrammar's native library. Its top-level configuration enables
# Python bindings and changes global build flags, neither of which we need.
include(FetchContent)
find_program(GEWELL_PATCH_EXECUTABLE patch REQUIRED)
FetchContent_Declare(xgrammar
  URL https://files.pythonhosted.org/packages/26/38/0c38a8a7614bc02edad2834fa60365fc70f5451ccf1ba713c11dfa69ae8c/xgrammar-0.2.5.post1.tar.gz
  URL_HASH SHA256=bcb977d2e6801e51fc4d2b48b83820e6cef7a0a81894928b9df0e12bd801ba64
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  PATCH_COMMAND "${GEWELL_PATCH_EXECUTABLE}" -p1 --input "${CMAKE_CURRENT_SOURCE_DIR}/vendor/xgrammar/unicode-escapes.patch"
  SOURCE_SUBDIR gewell-native-only
)
FetchContent_MakeAvailable(xgrammar)
file(GLOB_RECURSE GEWELL_XGRAMMAR_SOURCES CONFIGURE_DEPENDS "${xgrammar_SOURCE_DIR}/cpp/*.cc")
list(FILTER GEWELL_XGRAMMAR_SOURCES EXCLUDE REGEX "/tvm_ffi/")
add_library(gewell_xgrammar STATIC ${GEWELL_XGRAMMAR_SOURCES})
target_include_directories(gewell_xgrammar SYSTEM PUBLIC
  "${xgrammar_SOURCE_DIR}/include"
  "${xgrammar_SOURCE_DIR}/3rdparty/dlpack/include"
)
target_include_directories(gewell_xgrammar SYSTEM PRIVATE "${xgrammar_SOURCE_DIR}/3rdparty/picojson")
target_compile_features(gewell_xgrammar PUBLIC cxx_std_17)
target_compile_options(gewell_xgrammar PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-O3>)
target_compile_definitions(gewell_xgrammar PRIVATE XGRAMMAR_ENABLE_CPPTRACE=0 XGRAMMAR_ENABLE_INTERNAL_CHECK=0)
target_link_libraries(gewell_xgrammar PUBLIC Threads::Threads)

add_library(gewell_json_constraint STATIC src/json_constraint.cc)
target_link_libraries(gewell_json_constraint PUBLIC gewell_text_codec PRIVATE gewell_xgrammar)
target_compile_features(gewell_json_constraint PUBLIC cxx_std_17)

add_library(gewell_console STATIC src/console.cc)
target_include_directories(gewell_console PUBLIC include)
target_include_directories(gewell_console SYSTEM PUBLIC vendor/nlohmann)
target_compile_features(gewell_console PUBLIC cxx_std_17)

add_library(gewell_offline_io STATIC src/app/offline_io.cc)
target_include_directories(gewell_offline_io PUBLIC src include)
target_compile_features(gewell_offline_io PUBLIC cxx_std_17)

add_library(gewell_metrics STATIC src/metrics.cc)
target_include_directories(gewell_metrics PUBLIC include)
target_include_directories(gewell_metrics SYSTEM PUBLIC vendor/nlohmann)
target_compile_features(gewell_metrics PUBLIC cxx_std_17)

add_library(gewell_steering STATIC src/steering.cc)
target_include_directories(gewell_steering PUBLIC include)
target_include_directories(gewell_steering SYSTEM PRIVATE vendor/nlohmann)
target_compile_features(gewell_steering PUBLIC cxx_std_17)

add_library(gewell_http STATIC src/http_api.cc src/embedding_api.cc src/http_server.cc src/models/gemma4/text/tool_output.cc)
target_link_libraries(gewell_http PUBLIC gewell_text_codec gewell_json_constraint gewell_console gewell_metrics gewell_steering Threads::Threads)
if(WIN32)
  target_link_libraries(gewell_http PRIVATE ws2_32)
endif()
target_compile_features(gewell_http PUBLIC cxx_std_17)

# These libraries and tests configure without a CUDA toolkit.
add_library(gewell_component_weights STATIC src/component_weights.cc)
target_include_directories(gewell_component_weights PUBLIC include)
target_include_directories(gewell_component_weights SYSTEM PRIVATE vendor/nlohmann)
target_compile_features(gewell_component_weights PUBLIC cxx_std_17)

add_library(gewell_embeddinggemma2_contract STATIC src/models/embeddinggemma2/contract.cc src/models/embeddinggemma2/text.cc src/models/embeddinggemma2/vision_contract.cc src/models/embeddinggemma2/audio_contract.cc)
target_include_directories(gewell_embeddinggemma2_contract PUBLIC include)
target_include_directories(gewell_embeddinggemma2_contract SYSTEM PUBLIC vendor/nlohmann)
target_link_libraries(gewell_embeddinggemma2_contract PUBLIC gewell_component_weights gewell_text_codec gewell_vision_contract gewell_embeddinggemma2_audio_processor)
target_link_libraries(gewell_http PUBLIC gewell_embeddinggemma2_contract PRIVATE gewell_embeddinggemma2_video)
if(BUILD_TESTING)
  add_executable(gewell_embeddinggemma2_contract_test tests/embeddinggemma2_contract.cc)
  target_link_libraries(gewell_embeddinggemma2_contract_test PRIVATE gewell_embeddinggemma2_contract OpenSSL::Crypto)
endif()

add_library(gewell_artifact STATIC src/models/gemma4/31b/artifact.cc src/models/gemma4/31b/component_weights.cc)
target_include_directories(gewell_artifact PUBLIC include)
target_include_directories(gewell_artifact SYSTEM PRIVATE vendor/nlohmann)
target_compile_features(gewell_artifact PUBLIC cxx_std_17)
target_link_libraries(gewell_artifact PUBLIC OpenSSL::Crypto gewell_component_weights)

add_library(gewell_gemma4_26b_artifact STATIC src/models/gemma4/26b_a4b/artifact.cc src/models/gemma4/26b_a4b/component_weights.cc src/models/gemma4/26b_a4b/weight_qdq.cc)
target_include_directories(gewell_gemma4_26b_artifact PUBLIC include)
target_compile_features(gewell_gemma4_26b_artifact PUBLIC cxx_std_17)
target_link_libraries(gewell_gemma4_26b_artifact PUBLIC OpenSSL::Crypto gewell_component_weights)

add_library(gewell_cache STATIC src/compact_cache_geometry.cc src/kv_cache.cc src/prefix_index.cc src/pending_prefix.cc)
target_include_directories(gewell_cache PUBLIC include)
target_compile_features(gewell_cache PUBLIC cxx_std_17)

add_library(gewell_runtime STATIC src/runtime/cache.cc src/runtime/scheduler.cc src/runtime/image.cc src/runtime/mtp_stats.cc src/runtime/mtp_capture.cc src/runtime/mtp_head.cc)
target_include_directories(gewell_runtime PUBLIC include)
target_include_directories(gewell_runtime SYSTEM PUBLIC vendor/nlohmann)
target_compile_features(gewell_runtime PUBLIC cxx_std_17)
target_link_libraries(gewell_runtime PUBLIC gewell_cache gewell_json_constraint gewell_metrics gewell_console gewell_steering Threads::Threads PRIVATE OpenSSL::Crypto)

add_library(gewell_gemma4_31b_cache_config STATIC
  src/models/gemma4/31b/sm120/cache_config.cc)
target_include_directories(gewell_gemma4_31b_cache_config PRIVATE src)
target_compile_features(gewell_gemma4_31b_cache_config PUBLIC cxx_std_17)
target_link_libraries(gewell_gemma4_31b_cache_config PUBLIC gewell_cache)

if(BUILD_TESTING)
  add_executable(gewell_gemma4_26b_qdq_test tests/gemma4_26b_qdq_test.cc)
  target_link_libraries(gewell_gemma4_26b_qdq_test PRIVATE gewell_gemma4_26b_artifact)
  add_test(NAME gewell_gemma4_26b_qdq_test COMMAND gewell_gemma4_26b_qdq_test)
  add_executable(gewell_gemma4_26b_artifact_probe tests/gemma4_26b_artifact_probe.cc)
  target_link_libraries(gewell_gemma4_26b_artifact_probe PRIVATE gewell_gemma4_26b_artifact)
  add_executable(gewell_gemma4_26b_model_contract_test tests/gemma4_26b_model_contract_test.cc)
  target_include_directories(gewell_gemma4_26b_model_contract_test PRIVATE include)
  target_compile_features(gewell_gemma4_26b_model_contract_test PRIVATE cxx_std_17)
  add_test(NAME gewell_gemma4_26b_model_contract_test COMMAND gewell_gemma4_26b_model_contract_test)
  add_executable(gewell_offline_io_test tests/offline_io_test.cc)
  target_link_libraries(gewell_offline_io_test PRIVATE gewell_offline_io)
  add_test(NAME gewell_offline_io_test COMMAND gewell_offline_io_test)
  add_executable(gewell_platform_test tests/platform_test.cc)
  target_include_directories(gewell_platform_test PRIVATE include)
  target_compile_features(gewell_platform_test PRIVATE cxx_std_17)
  if(WIN32)
    target_link_libraries(gewell_platform_test PRIVATE ws2_32)
  endif()
  add_test(NAME gewell_platform_test COMMAND gewell_platform_test)
  add_executable(gewell_image_processor_test tests/image_processor_test.cc)
  target_include_directories(gewell_image_processor_test SYSTEM PRIVATE vendor/nlohmann)
  target_link_libraries(gewell_image_processor_test PRIVATE gewell_gemma4_image_processor OpenSSL::Crypto)
  add_executable(gewell_embeddinggemma2_video_test tests/embeddinggemma2_video.cc)
  target_include_directories(gewell_embeddinggemma2_video_test SYSTEM PRIVATE vendor/nlohmann)
  target_link_libraries(gewell_embeddinggemma2_video_test PRIVATE gewell_embeddinggemma2_video OpenSSL::Crypto)
  add_test(NAME gewell_embeddinggemma2_video_test COMMAND gewell_embeddinggemma2_video_test)
  add_executable(gewell_embeddinggemma2_audio_processor_test tests/embeddinggemma2_audio_processor.cc)
  target_include_directories(gewell_embeddinggemma2_audio_processor_test SYSTEM PRIVATE vendor/nlohmann)
  target_link_libraries(gewell_embeddinggemma2_audio_processor_test PRIVATE gewell_embeddinggemma2_audio_processor OpenSSL::Crypto)
  add_test(NAME gewell_embeddinggemma2_audio_processor_test COMMAND gewell_embeddinggemma2_audio_processor_test)
  add_test(NAME gewell_image_processor_test COMMAND gewell_image_processor_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/image_processor.json")
  foreach(suite IN ITEMS runtime_cache runtime_scheduler runtime_mtp_stats runtime_mtp_capture runtime_mtp_head image_identity)
    add_executable(gewell_${suite}_test tests/${suite}_test.cc)
    target_link_libraries(gewell_${suite}_test PRIVATE gewell_runtime)
    add_test(NAME gewell_${suite}_test COMMAND gewell_${suite}_test)
  endforeach()
  foreach(suite IN ITEMS artifact dense_layout kv_cache prefix_index pending_prefix model_contract metrics stop_matcher vision_engine_contract)
    add_executable(gewell_${suite}_test tests/${suite}_test.cc)
    target_link_libraries(gewell_${suite}_test PRIVATE gewell_artifact gewell_cache gewell_http)
    add_test(NAME gewell_${suite}_test COMMAND gewell_${suite}_test)
  endforeach()
  target_link_libraries(gewell_vision_engine_contract_test PRIVATE gewell_vision_contract)

  set(GEWELL_TOKENIZER_DIRECTORY
      ""
      CACHE PATH "Pinned local tokenizer assets for the CPU text codec oracle test")
  foreach(suite IN ITEMS text_codec json_constraint http_api http_server)
    add_executable(gewell_${suite}_test tests/${suite}_test.cc)
    target_link_libraries(gewell_${suite}_test PRIVATE gewell_artifact gewell_http)
  endforeach()
  add_test(NAME gewell_text_codec_test COMMAND gewell_text_codec_test
    "${GEWELL_TOKENIZER_DIRECTORY}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/text_codec.json")
  add_test(NAME gewell_json_constraint_test COMMAND gewell_json_constraint_test
    "${GEWELL_TOKENIZER_DIRECTORY}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/dsgen_schemas.json")
  add_test(NAME gewell_http_api_test COMMAND gewell_http_api_test "${GEWELL_TOKENIZER_DIRECTORY}")
  set_tests_properties(gewell_text_codec_test gewell_json_constraint_test gewell_http_api_test
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

if(NOT GEWELL_ENABLE_CUDA)
  return()
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_path(CUDNN_INCLUDE_DIR cudnn.h HINTS ${CUDNN_ROOT} ENV CUDNN_ROOT PATH_SUFFIXES include REQUIRED)
find_library(CUDNN_LIBRARY NAMES cudnn cudnn64_9 libcudnn.so.9 HINTS ${CUDNN_ROOT} ENV CUDNN_ROOT PATH_SUFFIXES lib lib64 lib/x64 bin REQUIRED)
file(STRINGS "${CUDNN_INCLUDE_DIR}/cudnn_version.h" CUDNN_MAJOR_DEFINITION REGEX "^#define CUDNN_MAJOR +[0-9]+")
if(NOT CUDNN_MAJOR_DEFINITION MATCHES "^#define CUDNN_MAJOR +9$")
  message(FATAL_ERROR "EmbeddingGemma 2 audio requires cuDNN 9 headers")
endif()
add_library(CUDNN::cudnn UNKNOWN IMPORTED)
set_target_properties(CUDNN::cudnn PROPERTIES IMPORTED_LOCATION "${CUDNN_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${CUDNN_INCLUDE_DIR}")

# Only headers are needed for the fixed SM120 GEMM instantiations.
FetchContent_Declare(cutlass
  URL https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.5.0
  URL_HASH SHA256=d1ce5d785ba45e2ec1bbfc0fad64b5542878b8329a7d7dfdbfa681a545d35295
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  SOURCE_SUBDIR gewell-headers-only
)
FetchContent_MakeAvailable(cutlass)
set_property(SOURCE src/nvfp4_linear.cu src/fp8_linear.cu
  src/models/gemma4/26b_a4b/sm120/moe.cu
  src/models/gemma4/31b/sm120/kernels/prefill_fp8_attention.cu
  src/models/gemma4/31b/sm120/vision/attention.cu
  src/models/embeddinggemma2/sm120/attention.cu APPEND PROPERTY
  INCLUDE_DIRECTORIES "${cutlass_SOURCE_DIR}/include" "${cutlass_SOURCE_DIR}/tools/util/include")
set_property(SOURCE src/nvfp4_linear.cu src/fp8_linear.cu
  src/models/gemma4/26b_a4b/sm120/moe.cu
  src/models/gemma4/31b/sm120/kernels/prefill_fp8_attention.cu
  src/models/gemma4/31b/sm120/vision/attention.cu
  src/models/embeddinggemma2/sm120/attention.cu APPEND PROPERTY
  COMPILE_OPTIONS --expt-relaxed-constexpr)
set_property(SOURCE src/models/gemma4/31b/sm120/vision/attention.cu
  src/models/embeddinggemma2/sm120/attention.cu APPEND PROPERTY
  INCLUDE_DIRECTORIES "${cutlass_SOURCE_DIR}/examples/41_fused_multi_head_attention")

function(gewell_cuda_target target)
  target_include_directories(${target} PRIVATE include src)
  target_compile_features(${target} PRIVATE cxx_std_17 cuda_std_17)
  target_compile_definitions(${target} PRIVATE GEWELL_CUDA_ARCHITECTURE="120a-real")
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  if(MSVC)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>)
  endif()
  set_target_properties(${target} PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
    CUDA_ARCHITECTURES "120a-real" CUDA_RUNTIME_LIBRARY Shared CUDA_SEPARABLE_COMPILATION OFF)
endfunction()

function(gewell_cuda_dual_arch_target target)
  target_include_directories(${target} PRIVATE include src)
  target_compile_features(${target} PRIVATE cxx_std_17 cuda_std_17)
  target_compile_definitions(${target} PRIVATE GEWELL_CUDA_ARCHITECTURE="80,86-real,89-real,90,120a-real")
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  if(MSVC)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>)
  endif()
  set_target_properties(${target} PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
    CUDA_ARCHITECTURES "80;86-real;89-real;90;120a-real" CUDA_RUNTIME_LIBRARY Shared CUDA_SEPARABLE_COMPILATION OFF)
endfunction()

add_library(gewell_embeddinggemma2_sm120 STATIC src/models/embeddinggemma2/sm120/encoder.cu
  src/models/embeddinggemma2/sm120/attention.cu)
gewell_cuda_target(gewell_embeddinggemma2_sm120)
target_compile_options(gewell_embeddinggemma2_sm120 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(gewell_embeddinggemma2_sm120 PUBLIC gewell_embeddinggemma2_contract CUDA::cudart CUDA::cublas)
target_link_libraries(gewell_embeddinggemma2_sm120 PRIVATE CUDNN::cudnn)
if(BUILD_TESTING)
  add_executable(gewell_embeddinggemma2_encoder_test tests/embeddinggemma2_encoder.cc)
  target_link_libraries(gewell_embeddinggemma2_encoder_test PRIVATE gewell_embeddinggemma2_sm120)
  add_executable(gewell_embeddinggemma2_images_test tests/embeddinggemma2_images.cc)
  target_link_libraries(gewell_embeddinggemma2_images_test PRIVATE gewell_embeddinggemma2_sm120 gewell_gemma4_image_processor)
  add_executable(gewell_embeddinggemma2_audios_test tests/embeddinggemma2_audios.cc)
  target_link_libraries(gewell_embeddinggemma2_audios_test PRIVATE gewell_embeddinggemma2_sm120)
endif()
if(GEWELL_BUILD_DIAGNOSTICS)
  add_executable(gewell_embeddinggemma2 src/diagnostics/embeddinggemma2.cc)
  target_link_libraries(gewell_embeddinggemma2 PRIVATE gewell_embeddinggemma2_sm120 gewell_embeddinggemma2_video)
endif()

add_library(gewell_cuda_sampling STATIC src/runtime/sampling.cu)
gewell_cuda_dual_arch_target(gewell_cuda_sampling)
target_link_libraries(gewell_cuda_sampling PUBLIC CUDA::cudart)

add_library(gewell_cuda_cache STATIC src/runtime/physical_cache.cu)
gewell_cuda_dual_arch_target(gewell_cuda_cache)
target_link_libraries(gewell_cuda_cache PUBLIC gewell_cache CUDA::cudart)

add_library(gewell_cuda_quantized_linear STATIC src/nvfp4_linear.cu src/fp8_linear.cu)
gewell_cuda_target(gewell_cuda_quantized_linear)
target_link_libraries(gewell_cuda_quantized_linear PUBLIC CUDA::cudart CUDA::cublasLt)

add_library(gewell_gemma4_26b_a4b_sm120 STATIC
  src/models/gemma4/26b_a4b/weight_qdq.cu
  src/models/gemma4/26b_a4b/sm120/runtime_backend.cu
  src/models/gemma4/26b_a4b/sm120/executor.cu
  src/models/gemma4/26b_a4b/sm120/batched_executor.cu
  src/models/gemma4/26b_a4b/sm120/projection.cu
  src/models/gemma4/26b_a4b/sm120/attention.cu
  src/models/gemma4/26b_a4b/sm120/mtp_target.cu
  src/models/gemma4/26b_a4b/sm120/mtp_staging.cu
  src/models/gemma4/26b_a4b/sm120/kv_write.cu
  src/models/gemma4/26b_a4b/sm120/moe.cu)
gewell_cuda_target(gewell_gemma4_26b_a4b_sm120)
target_compile_options(gewell_gemma4_26b_a4b_sm120 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(gewell_gemma4_26b_a4b_sm120 PUBLIC gewell_gemma4_31b_sm120 gewell_gemma4_26b_artifact gewell_runtime gewell_cuda_cache gewell_cuda_sampling gewell_cuda_quantized_linear CUDA::cudart CUDA::cublas)
add_executable(gewell_gemma4_26b_qdq_device EXCLUDE_FROM_ALL tests/gemma4_26b_qdq_device.cu)
gewell_cuda_target(gewell_gemma4_26b_qdq_device)
target_compile_options(gewell_gemma4_26b_qdq_device PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(gewell_gemma4_26b_qdq_device PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_projection EXCLUDE_FROM_ALL tests/gemma4_26b_projection.cu)
gewell_cuda_target(gewell_gemma4_26b_projection)
target_link_libraries(gewell_gemma4_26b_projection PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_horizon EXCLUDE_FROM_ALL tests/gemma4_26b_horizon.cu)
add_executable(gewell_gemma4_26b_rope EXCLUDE_FROM_ALL tests/gemma4_26b_rope.cu)
gewell_cuda_target(gewell_gemma4_26b_rope)
target_compile_options(gewell_gemma4_26b_rope PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(gewell_gemma4_26b_rope PRIVATE gewell_gemma4_26b_a4b_sm120)
gewell_cuda_target(gewell_gemma4_26b_horizon)
target_link_libraries(gewell_gemma4_26b_horizon PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_runtime EXCLUDE_FROM_ALL tests/gemma4_26b_runtime.cu)
gewell_cuda_target(gewell_gemma4_26b_runtime)
target_link_libraries(gewell_gemma4_26b_runtime PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_mtp_verifier EXCLUDE_FROM_ALL tests/gemma4_26b_mtp_verifier.cu)
gewell_cuda_target(gewell_gemma4_26b_mtp_verifier)
target_link_libraries(gewell_gemma4_26b_mtp_verifier PRIVATE gewell_gemma4_26b_a4b_sm120 gewell_gemma4_31b_sm120)
add_executable(gewell_gemma4_26b_packed EXCLUDE_FROM_ALL tests/gemma4_26b_packed.cu)
gewell_cuda_target(gewell_gemma4_26b_packed)
target_link_libraries(gewell_gemma4_26b_packed PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_batch EXCLUDE_FROM_ALL tests/gemma4_26b_batch.cu)
gewell_cuda_target(gewell_gemma4_26b_batch)
target_link_libraries(gewell_gemma4_26b_batch PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_forward EXCLUDE_FROM_ALL tests/gemma4_26b_forward.cc)
target_link_libraries(gewell_gemma4_26b_forward PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_attention EXCLUDE_FROM_ALL tests/gemma4_26b_attention.cu)
gewell_cuda_target(gewell_gemma4_26b_attention)
target_link_libraries(gewell_gemma4_26b_attention PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_attention_batch EXCLUDE_FROM_ALL tests/gemma4_26b_attention_batch.cu)
gewell_cuda_target(gewell_gemma4_26b_attention_batch)
target_link_libraries(gewell_gemma4_26b_attention_batch PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_moe_quantized EXCLUDE_FROM_ALL tests/gemma4_26b_moe_quantized.cu)
gewell_cuda_target(gewell_gemma4_26b_moe_quantized)
target_link_libraries(gewell_gemma4_26b_moe_quantized PRIVATE gewell_gemma4_26b_a4b_sm120)
add_executable(gewell_gemma4_26b_moe EXCLUDE_FROM_ALL tests/gemma4_26b_moe.cu)
gewell_cuda_target(gewell_gemma4_26b_moe)
target_link_libraries(gewell_gemma4_26b_moe PRIVATE gewell_gemma4_26b_a4b_sm120)


# SM120 FP8 prefill attention helper used by prefill_tensor_attention.cu.
add_library(gewell_gemma4_31b_fp8_attention STATIC
  src/models/gemma4/31b/sm120/kernels/prefill_fp8_attention.cu
)
gewell_cuda_target(gewell_gemma4_31b_fp8_attention)
target_link_libraries(gewell_gemma4_31b_fp8_attention PUBLIC CUDA::cudart CUDA::cublasLt)

# Shared 31B BF16/attention/prefill kernels compiled for both SM86 and SM120a.
add_library(gewell_gemma4_31b_kernels STATIC
  src/models/gemma4/31b/sm120/kernels/embedding.cu
  src/models/gemma4/31b/sm120/kernels/norm.cu
  src/models/gemma4/31b/sm120/kernels/rope.cu
  src/models/gemma4/31b/sm120/kernels/kv_write.cu
  src/models/gemma4/31b/sm120/kernels/attention.cu
  src/models/gemma4/31b/sm120/kernels/activation.cu
  src/models/gemma4/31b/sm120/kernels/sampling.cu
  src/models/gemma4/31b/sm120/kernels/prefill_rope.cu
  src/models/gemma4/31b/sm120/kernels/prefill_kv_write.cu
  src/models/gemma4/31b/sm120/kernels/prefill_attention.cu
  src/models/gemma4/31b/sm120/kernels/prefill_tensor_attention.cu
)
gewell_cuda_dual_arch_target(gewell_gemma4_31b_kernels)
target_link_libraries(gewell_gemma4_31b_kernels PUBLIC gewell_gemma4_31b_fp8_attention CUDA::cudart CUDA::cublas)

# Shared 31B vision tower compiled for both SM86 and SM120a.
add_library(gewell_gemma4_31b_vision STATIC
  src/models/gemma4/31b/sm120/vision/executor.cu
  src/models/gemma4/31b/sm120/vision/attention.cu
  src/models/gemma4/31b/sm120/vision/primitives.cu
  src/models/gemma4/31b/sm120/vision/prepared_image.cu
)
gewell_cuda_dual_arch_target(gewell_gemma4_31b_vision)
target_link_libraries(gewell_gemma4_31b_vision PUBLIC
  gewell_artifact gewell_gemma4_26b_artifact gewell_gemma4_31b_kernels
  gewell_gemma4_31b_g32_projection
  gewell_vision_contract gewell_console
  CUDA::cudart CUDA::cublas CUDA::cublasLt)

# Shared SM86/SM120 G32/W8 projection kernels.
add_library(gewell_gemma4_31b_g32_projection STATIC
  src/models/gemma4/31b/g32/projection.cu
)
gewell_cuda_dual_arch_target(gewell_gemma4_31b_g32_projection)
set_property(SOURCE src/models/gemma4/31b/g32/projection.cu APPEND PROPERTY
  COMPILE_OPTIONS --fmad=false)
target_link_libraries(gewell_gemma4_31b_g32_projection PUBLIC CUDA::cudart)

# Shared 31B MTP assistant, attention, commit, cycle, and depth head compiled for both SM86 and SM120a.
add_library(gewell_gemma4_31b_mtp STATIC
  src/models/gemma4/31b/sm120/mtp/assistant.cu
  src/models/gemma4/31b/sm120/mtp/attention.cu
  src/models/gemma4/31b/sm120/mtp/commit.cu
  src/models/gemma4/31b/sm120/mtp/cycle.cu
  src/models/gemma4/31b/sm120/mtp/head.cu
)
gewell_cuda_dual_arch_target(gewell_gemma4_31b_mtp)
target_link_libraries(gewell_gemma4_31b_mtp PUBLIC
  gewell_artifact gewell_gemma4_26b_artifact gewell_gemma4_31b_kernels
  gewell_gemma4_31b_g32_projection
  gewell_cuda_cache gewell_cuda_sampling gewell_runtime gewell_console
  CUDA::cudart CUDA::cublas CUDA::cublasLt)

# G32 u8 backend compiled for both SM86 (RTX 3090) and SM120a (Blackwell).
add_library(gewell_gemma4_31b_g32 STATIC
  src/models/gemma4/31b/g32/runtime_backend.cu
)
gewell_cuda_dual_arch_target(gewell_gemma4_31b_g32)
target_link_libraries(gewell_gemma4_31b_g32 PUBLIC
  gewell_artifact gewell_gemma4_31b_cache_config gewell_gemma4_31b_kernels
  gewell_gemma4_31b_g32_projection
  gewell_gemma4_31b_vision gewell_gemma4_31b_mtp
  gewell_cuda_cache gewell_cuda_sampling gewell_runtime gewell_console
  CUDA::cudart CUDA::cublas CUDA::cublasLt)

# Test bodies and fixed-fixture runners are excluded from this library.
add_library(gewell_gemma4_31b_sm120 STATIC
  src/models/gemma4/31b/sm120/runtime_backend.cu
  src/models/gemma4/31b/sm120/kernels/linear.cu
  src/models/gemma4/31b/sm120/mtp/target.cu
  src/models/gemma4/31b/sm120/mtp/cycle_sm120.cu
  src/replay_metrics.cu
  src/weight_qdq.cu
)
gewell_cuda_target(gewell_gemma4_31b_sm120)
target_link_libraries(gewell_gemma4_31b_sm120 PUBLIC
  gewell_artifact gewell_gemma4_26b_artifact gewell_gemma4_31b_cache_config gewell_gemma4_31b_kernels
  gewell_gemma4_31b_vision gewell_gemma4_31b_mtp
  gewell_cuda_cache gewell_cuda_sampling gewell_runtime gewell_console gewell_cuda_quantized_linear gewell_vision_contract
  CUDA::cudart CUDA::cublas CUDA::cublasLt)

add_executable(gewell src/app/runner.cu src/app/main.cu)
target_sources(gewell PRIVATE src/app/offline_runner.cu src/app/model_selection.cc src/app/embedding_server.cc)
target_compile_definitions(gewell PRIVATE GEWELL_VERSION="${PROJECT_VERSION}")
install(TARGETS gewell RUNTIME DESTINATION bin)
target_link_libraries(gewell PRIVATE gewell_offline_io gewell_gemma4_26b_a4b_sm120)
gewell_cuda_dual_arch_target(gewell)
target_link_libraries(gewell PRIVATE gewell_gemma4_31b_g32 gewell_gemma4_31b_sm120 gewell_http gewell_gemma4_image_processor gewell_embeddinggemma2_sm120)

if(GEWELL_BUILD_DIAGNOSTICS)
  add_executable(gewell_diagnostics
    src/diagnostics/main.cc src/diagnostics/bos_runner.cu
    src/diagnostics/pair_fixtures.cu src/diagnostics/vision_runner.cu)
  gewell_cuda_target(gewell_diagnostics)
  target_link_libraries(gewell_diagnostics PRIVATE gewell_gemma4_31b_sm120)
endif()

if(BUILD_TESTING)
  add_executable(gewell_gemma4_26b_kv_test tests/gemma4_26b_kv_test.cu)
  gewell_cuda_target(gewell_gemma4_26b_kv_test)
  target_link_libraries(gewell_gemma4_26b_kv_test PRIVATE gewell_gemma4_26b_a4b_sm120)
  add_test(NAME gewell_gemma4_26b_kv_test COMMAND gewell_gemma4_26b_kv_test)
  set_tests_properties(gewell_gemma4_26b_kv_test PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)
  foreach(suite IN ITEMS fp8_kv fp8_linear nvfp4_linear replay_metrics vision_primitives
      mtp_sampling mtp_assistant mtp_target mtp_attention mtp_norm
      bf16_primitives weight_qdq cuda_target bos_runner app steering)
    add_executable(gewell_${suite}_test tests/${suite}_test.cu)
    if(suite STREQUAL "mtp_sampling" OR suite STREQUAL "steering")
      gewell_cuda_dual_arch_target(gewell_${suite}_test)
    else()
      gewell_cuda_target(gewell_${suite}_test)
    endif()
    target_link_libraries(gewell_${suite}_test PRIVATE gewell_gemma4_31b_sm120)
    add_test(NAME gewell_${suite}_test COMMAND gewell_${suite}_test)
    set_tests_properties(gewell_${suite}_test PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)
  endforeach()
  target_sources(gewell_app_test PRIVATE src/app/model_selection.cc)
  target_link_libraries(gewell_app_test PRIVATE gewell_http gewell_gemma4_image_processor gewell_gemma4_26b_a4b_sm120 gewell_gemma4_31b_g32)
  add_test(NAME gewell_weight_qdq_device_test COMMAND gewell_weight_qdq_test --device)
  set_tests_properties(gewell_weight_qdq_device_test PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)
  add_executable(gewell_prefill_primitive_self_test tests/prefill_primitives_test.cu)
  gewell_cuda_target(gewell_prefill_primitive_self_test)
  target_link_libraries(gewell_prefill_primitive_self_test PRIVATE gewell_gemma4_31b_sm120)
  add_test(NAME gewell_prefill_primitive_self_test COMMAND gewell_prefill_primitive_self_test)
  set_tests_properties(gewell_prefill_primitive_self_test PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)

  # Actual-weight oracle is opt-in; its fixture is generated locally.
  target_link_libraries(gewell_fp8_kv_test PRIVATE gewell_gemma4_26b_a4b_sm120)
  add_executable(gewell_mtp_assistant_oracle tests/mtp_assistant_oracle.cu)
  gewell_cuda_target(gewell_mtp_assistant_oracle)
  target_link_libraries(gewell_mtp_assistant_oracle PRIVATE gewell_gemma4_31b_sm120)
  add_executable(gewell_mtp_head_oracle tests/mtp_head_oracle.cu)
  gewell_cuda_target(gewell_mtp_head_oracle)
  target_link_libraries(gewell_mtp_head_oracle PRIVATE gewell_gemma4_31b_sm120)
  foreach(benchmark IN ITEMS compact_attention prefill_chunk mtp_sampling mtp_oracle)
    add_executable(gewell_${benchmark}_benchmark EXCLUDE_FROM_ALL tests/${benchmark}_benchmark.cu)
    gewell_cuda_target(gewell_${benchmark}_benchmark)
    target_link_libraries(gewell_${benchmark}_benchmark PRIVATE gewell_gemma4_31b_sm120)
  endforeach()
  add_executable(gewell_teacher_replay_benchmark EXCLUDE_FROM_ALL tests/teacher_replay_benchmark.cu)
  gewell_cuda_target(gewell_teacher_replay_benchmark)
  target_link_libraries(gewell_teacher_replay_benchmark PRIVATE gewell_gemma4_31b_sm120 gewell_gemma4_26b_a4b_sm120)
endif()

# Local research targets are omitted from the public source export.
include(experiments/CMakeLists.txt OPTIONAL)
