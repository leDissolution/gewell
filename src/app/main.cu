#include "cuda_target.cuh"
#include "gewell/console.h"
#include "gewell/models/gemma4/31b/artifact.h"
#include "gewell/models/gemma4/31b/model.h"
#include "gewell/models/gemma4/31b/sm120/execution_config.h"
#include "gewell/http_server.h"
#include "gewell/embedding_server.h"
#include "gewell/app.h"
#include "gewell/offline_runner.h"
#include "gewell/text_codec_cli.h"
#include "model_selection.h"
#include "gewell/models/gemma4/31b/serving_assets.h"
#include "gewell/models/gemma4/26b_a4b/serving_assets.h"
#include "gewell/vision_engine.h"
#include "gewell/mtp_sampling.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef GEWELL_CUDA_ARCHITECTURE
#error "GEWELL_CUDA_ARCHITECTURE must name the configured CUDA target"
#endif

namespace console = gewell::console;
namespace artifact = gewell::artifact;
namespace model = gewell::gemma4_31b;
namespace app = gewell::app;

namespace {

std::uint32_t parse_positive_u32(std::string_view text,
                                 std::string_view label) {
  std::uint32_t value = 0;
  const char* const begin = text.data();
  const char* const end = begin + text.size();
  const auto parsed = std::from_chars(begin, end, value);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != end ||
      value == 0) {
    throw std::runtime_error(std::string(label) +
                             " must be an integer in 1..4294967295");
  }
  return value;
}

std::uint64_t parse_nonnegative_u64(std::string_view text,
                                    std::string_view label) {
  std::uint64_t value = 0;
  const char* const begin = text.data();
  const char* const end = begin + text.size();
  const auto parsed = std::from_chars(begin, end, value);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != end) {
    throw std::runtime_error(std::string(label) +
                             " must be an integer in 0..18446744073709551615");
  }
  return value;
}

std::uint32_t parse_mtp_depth(std::string_view text, std::string_view option = "--mtp-depth") {
  std::uint32_t value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || parsed.ec != std::errc{} ||
      parsed.ptr != text.data() + text.size() || value > gewell::mtp_sampling::kMaxDraftTokens) {
    throw std::runtime_error(std::string(option) + " must be an integer in 0.." +
                             std::to_string(gewell::mtp_sampling::kMaxDraftTokens));
  }
  return value;
}

std::uint32_t parse_decode_width(std::string_view text) {
  const auto value = parse_nonnegative_u64(text, "--decode-width");
  if (value > std::numeric_limits<std::uint32_t>::max())
    throw std::runtime_error("--decode-width must be in 0..4294967295");
  return static_cast<std::uint32_t>(value);
}

std::uint32_t parse_prefill_chunk_tokens(std::string_view text) {
  const auto value = parse_positive_u32(text, "--prefill-chunk-tokens");
  if (value > gewell::gemma4_31b::sm120::kMaxPrefillChunkTokens)
    throw std::runtime_error("--prefill-chunk-tokens must be in 1..4096");
  return value;
}

std::uint32_t parse_prefill_batch_tokens(std::string_view text) {
  const auto value = parse_positive_u32(text, "--prefill-batch-tokens");
  if (value > gewell::gemma4_31b::sm120::kMaxRequestedPrefillBatchTokens)
    throw std::runtime_error("--prefill-batch-tokens must be in 1..8192");
  return value;
}

std::uint32_t parse_prefill_budget_tokens(std::string_view text) {
  const auto value = parse_nonnegative_u64(text, "--prefill-budget-tokens");
  if (value > std::numeric_limits<std::uint32_t>::max())
    throw std::runtime_error("--prefill-budget-tokens must be in 0..4294967295");
  return static_cast<std::uint32_t>(value);
}

gewell::nvfp4::ActivationPolicy parse_nvfp4_activation_policy(std::string_view text) {
  if (text == "always") return gewell::nvfp4::ActivationPolicy::always;
  if (text == "prefill") return gewell::nvfp4::ActivationPolicy::prefill;
  throw std::runtime_error("--nvfp4-activation-policy must be always or prefill");
}

gewell::kv_cache::Format parse_kv_format(std::string_view text) {
  if (text == "bf16") return gewell::kv_cache::Format::bf16;
  if (text == "fp8") return gewell::kv_cache::Format::fp8;
  throw std::runtime_error("KV format must be bf16 or fp8");
}

gewell::attention::Compute parse_attention_compute(std::string_view text) {
  if (text == "bf16") return gewell::attention::Compute::bf16;
  if (text == "fp8") return gewell::attention::Compute::fp8;
  throw std::runtime_error("Attention compute must be bf16 or fp8");
}

float parse_sampling_float(const char* text, const char* option) {
  char* end = nullptr;
  const float value = std::strtof(text, &end);
  if (end == text || *end || !std::isfinite(value) || value < 0)
    throw std::runtime_error(std::string(option) + " requires a finite nonnegative number");
  return value;
}

std::vector<std::uint32_t> parse_capture_layers(std::string_view value) {
  std::vector<std::uint32_t> layers;
  while (true) {
    const auto comma = value.find(',');
    const auto layer = parse_positive_u32(value.substr(0, comma), "--mtp-capture-layers");
    if (!layers.empty() && layer <= layers.back())
      throw std::runtime_error("--mtp-capture-layers must be increasing positive completed-layer counts");
    layers.push_back(layer);
    if (comma == std::string_view::npos) break;
    value.remove_prefix(comma + 1);
  }
  return layers;
}

bool parse_runtime_option(std::string_view option, std::string_view value,
                          app::RuntimeSettings& settings) {
  if (option == "--attention-local-compute") {
    settings.local_attention_compute = parse_attention_compute(value);
  } else if (option == "--attention-global-compute") {
    settings.global_attention_compute = parse_attention_compute(value);
  } else if (option == "--kv-local-format") {
    settings.local_kv_format = parse_kv_format(value);
  } else if (option == "--kv-global-format") {
    settings.global_kv_format = parse_kv_format(value);
  } else if (option == "--mtp-depth") {
    settings.mtp_depth = parse_mtp_depth(value);
  } else if (option == "--mtp-min-depth") {
    settings.mtp_min_depth = parse_mtp_depth(value, option);
  } else if (option == "--decode-width") {
    settings.decode_width = parse_decode_width(value);
  } else if (option == "--mtp-head") {
    if (value.empty() || value.substr(0, 2) == "--") throw std::runtime_error("--mtp-head requires a checkpoint directory");
    settings.mtp_head.path = value;
  } else if (option == "--steering-dir") {
    if (value.empty() || value.substr(0, 2) == "--") throw std::runtime_error("--steering-dir requires a directory path");
    settings.steering_dir = value;
  } else if (option == "--mtp-head-threshold") {
    settings.mtp_head.threshold = parse_sampling_float(std::string(value).c_str(), "--mtp-head-threshold");
    if (settings.mtp_head.threshold > 1) throw std::runtime_error("--mtp-head-threshold must be in [0,1]");
  } else if (option == "--mtp-head-tail-fraction") {
    settings.mtp_head.tail_fraction = parse_sampling_float(std::string(value).c_str(), "--mtp-head-tail-fraction");
    if (settings.mtp_head.tail_fraction > 1) throw std::runtime_error("--mtp-head-tail-fraction must be in [0,1]");
  } else if (option == "--mtp-stats") {
    if (value.empty() || value.substr(0, 2) == "--") throw std::runtime_error("--mtp-stats requires a path");
    settings.mtp_stats_path = value;
  } else if (option == "--mtp-capture") {
    if (value.empty() || value.substr(0, 2) == "--") throw std::runtime_error("--mtp-capture requires a path");
    settings.mtp_capture.path = value;
  } else if (option == "--mtp-capture-layers") {
    settings.mtp_capture.layers = parse_capture_layers(value);
  } else if (option == "--mtp-capture-every") {
    settings.mtp_capture.every = parse_positive_u32(value, option);
  } else if (option == "--mtp-capture-max-samples") {
    settings.mtp_capture.max_samples = parse_positive_u32(value, option);
  } else if (option == "--mtp-stats-window") {
    settings.mtp_stats_window = parse_positive_u32(value, option);
  } else if (option == "--prefill-chunk-tokens") {
    settings.prefill_chunk_tokens = parse_prefill_chunk_tokens(value);
  } else if (option == "--prefill-batch-tokens") {
    settings.prefill_batch_tokens = parse_prefill_batch_tokens(value);
  } else if (option == "--prefill-budget-tokens") {
    settings.prefill_budget_tokens = parse_prefill_budget_tokens(value);
  } else if (option == "--nvfp4-activation-policy") {
    settings.nvfp4_activation_policy = parse_nvfp4_activation_policy(value);
  } else if (option == "--kv-cache-gpu-mib") {
    settings.kv_cache_gpu_mib =
        parse_nonnegative_u64(value, "--kv-cache-gpu-mib");
  } else if (option == "--kv-cache-cpu-mib") {
    settings.kv_cache_cpu_mib =
        parse_nonnegative_u64(value, "--kv-cache-cpu-mib");
  } else if (option == "--kv-checkpoint-interval-tokens") {
    settings.kv_checkpoint_interval_tokens = parse_nonnegative_u64(
        value, "--kv-checkpoint-interval-tokens");
  } else if (option == "--kv-cache-index-mib") {
    settings.kv_cache_index_mib =
        parse_nonnegative_u64(value, "--kv-cache-index-mib");
  } else {
    return false;
  }
  return true;
}

void validate_runtime_settings(const app::RuntimeSettings& settings) {
  if (settings.kv_cache_gpu_mib == 0) {
    throw std::runtime_error(
        "GPU KV budget must be positive");
  }
  if (settings.kv_cache_index_mib == 0) {
    throw std::runtime_error("--kv-cache-index-mib must be positive");
  }
}

app::RuntimeSettings parse_runtime_settings(int argc, char** argv,
                                           int first_option,
                                           app::RuntimeSettings settings = {}) {
  for (int index = first_option; index < argc; index += 2) {
    if (index + 1 >= argc) {
      throw std::runtime_error(std::string(argv[index]) +
                               " requires a value");
    }
    const std::string_view option(argv[index]);
    if (!parse_runtime_option(option, argv[index + 1], settings)) {
      throw std::runtime_error("unknown runtime option: " +
                               std::string(option));
    }
  }
  validate_runtime_settings(settings);
  return settings;
}

std::uint16_t parse_port(std::string_view text) {
  const std::uint32_t value = parse_positive_u32(text, "--port");
  if (value > 65'535) {
    throw std::runtime_error("--port must be an integer in 1..65535");
  }
  return static_cast<std::uint16_t>(value);
}

void print_artifact_metadata(const artifact::ArtifactFile& file,
                             std::string_view validation) {
  const artifact::Header& header = file.header();
  console::section("Artifact");
  console::field("artifact", file.path());
  console::field("weight_format", header.native_g32 ? "gemma4-31b-g32-v1" :
                     header.native_mixed ? "gemma4-31b-mixed-v2" : header.native_nvfp4
                     ? "gemma4-31b-nvfp4-w4a4-v2" : "gemma4-31b-bf16-v4");
  console::field("validation", validation);
  console::field("physical_tensors", header.physical_tensor_count);
  console::field("logical_tensors", header.logical_tensor_count);
  console::field("aliases", header.alias_count);
  console::field("logical_data_bytes", header.logical_data_bytes);
  console::field("payload_bytes", header.payload_bytes);
  console::field("file_bytes", header.file_bytes);
  console::field("lm_head_logical_id", header.lm_head_logical_id);
  console::field("lm_head_target_physical_id", header.lm_head_target_id);
}

int artifact_command26(const std::string& path, std::string_view command) {
  namespace m = gewell::gemma4_26b_a4b;
  auto file = m::ArtifactFile::Open(path);
  const auto payload_bytes = file.file_bytes() - m::kArtifactDataOffset;
  std::uint64_t logical_bytes = 0;
  for (const auto& entry : file.entries()) logical_bytes += entry.bytes;
  const bool verify = command == "verify" || command == "probe";
  const auto started = std::chrono::steady_clock::now();
  if (verify) file.VerifyFull();
  console::section("Artifact");
  console::field("artifact", path);
  console::field("architecture", "gemma4_26b_a4b");
  console::field("weight_format", file.is_mixed() ? "gemma4-26b-a4b-mixed-v1" : "gemma4-26b-a4b-bf16-v1");
  console::field("validation", verify ? "full" : "header+table (payload not scanned)");
  console::field("physical_tensors", m::kTextPhysicalTensorCount);
  console::field("logical_tensors", m::kTextPhysicalTensorCount + 1);
  console::field("aliases", 1);
  console::field("logical_data_bytes", logical_bytes);
  console::field("payload_bytes", payload_bytes);
  console::field("file_bytes", file.file_bytes());
  console::field("lm_head_logical_id", m::kLmHeadLogicalId);
  console::field("lm_head_target_physical_id", m::kLmHeadPhysicalId);
  if (verify) {
    console::field("verification_seconds", std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count());
    console::field("payload_sha256", artifact::digest_hex(file.payload_hash()));
  }
  if (command == "inspect" || command == "verify") return 0;
  if (!validate_cuda_target(true)) return 1;
  if (command == "probe") {
    std::size_t scalar = 0;
    while (scalar < m::kTextPhysicalTensorCount &&
        !(m::kTextTensors[scalar].role == m::TensorRole::layer_scalar && m::kTextTensors[scalar].layer == 0)) ++scalar;
    if (scalar == m::kTextPhysicalTensorCount) throw std::runtime_error("missing26B probe scalar");
    const auto norm = m::kFinalNormPhysicalId;
    const auto scalar_bytes = file.entries()[scalar].bytes;
    const auto norm_bytes = file.entries()[norm].bytes;
    std::vector<std::uint8_t> expected(scalar_bytes + norm_bytes), actual(expected.size());
    std::memcpy(expected.data(), file.tensor_data(scalar), scalar_bytes);
    std::memcpy(expected.data() + scalar_bytes, file.tensor_data(norm), norm_bytes);
    DeviceAllocation device(expected.size());
    require_cuda(cudaMemcpy(device.data(), expected.data(), expected.size(), cudaMemcpyHostToDevice), "probe host-to-device copy");
    require_cuda(cudaMemcpy(actual.data(), device.data(), actual.size(), cudaMemcpyDeviceToHost), "probe device-to-host copy");
    if (actual != expected) throw std::runtime_error("probe byte roundtrip mismatch");
    console::section("GPU roundtrip probe");
    console::field("probe", "passed");
    console::field("probe_physical_tensor_ids", nlohmann::json::array({scalar, norm}));
    console::field("probe_roundtrip_bytes", expected.size());
    return 0;
  }
  std::size_t free_before = 0, total = 0;
  require_cuda(cudaMemGetInfo(&free_before, &total), "cudaMemGetInfo before load");
  DeviceAllocation arena(payload_bytes);
  auto* destination = static_cast<std::uint8_t*>(arena.data());
  const auto* source = file.tensor_data(m::kEmbeddingPhysicalId);
  for (std::size_t copied = 0; copied < payload_bytes;) {
    const auto chunk = std::min<std::size_t>(artifact::kIoChunkBytes, payload_bytes - copied);
    require_cuda(cudaMemcpy(destination + copied, source + copied, chunk, cudaMemcpyHostToDevice), "payload host-to-device copy");
    copied += chunk;
  }
  std::array<const void*, m::kTextPhysicalTensorCount + 1> pointers{};
  for (std::size_t id = 0; id < file.entries().size(); ++id)
    pointers[id] = destination + (file.entries()[id].offset - m::kArtifactDataOffset);
  pointers[m::kLmHeadLogicalId] = pointers[m::kLmHeadPhysicalId];
  if (pointers[m::kLmHeadLogicalId] != pointers[m::kEmbeddingPhysicalId])
    throw std::runtime_error("lm_head device pointer is not tied to embedding");
  std::size_t free_after = 0, total_after = 0;
  require_cuda(cudaMemGetInfo(&free_after, &total_after), "cudaMemGetInfo after load");
  if (total_after != total || free_after > free_before) throw std::runtime_error("inconsistent CUDA memory after load");
  console::section("GPU weight load");
  console::field("load", "passed");
  console::field("gpu_total_bytes", total);
  console::field("gpu_free_before_bytes", free_before);
  console::field("gpu_free_after_load_bytes", free_after);
  console::field("device_arena_bytes", arena.size());
  console::field("device_arena_address_mod_4096", reinterpret_cast<std::uintptr_t>(arena.data()) % 4096);
  console::field("device_free_delta_bytes", free_before - free_after);
  console::field("lm_head_pointer_tied", true);
  return 0;
}

int inspect_artifact(const std::string& path) {
  if (app::artifact_model(path) == app::ModelKind::gemma4_26b_a4b) return artifact_command26(path, "inspect");
  artifact::ArtifactFile file = artifact::ArtifactFile::Open(path);
  print_artifact_metadata(file, "header+table (payload not scanned)");
  return 0;
}

artifact::Verification verify_and_report(artifact::ArtifactFile& file) {
  console::message("Verifying " + console::bytes(file.header().payload_bytes) +
                   " of payload with SHA-256...");
  const auto started = std::chrono::steady_clock::now();
  const artifact::Verification verification = file.VerifyFull();
  const auto elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started);
  print_artifact_metadata(file, "full");
  console::field("verification_seconds", elapsed.count());
  console::field("payload_sha256", artifact::digest_hex(verification.payload_sha256));
  return verification;
}

int verify_artifact(const std::string& path) {
  if (app::artifact_model(path) == app::ModelKind::gemma4_26b_a4b) return artifact_command26(path, "verify");
  artifact::ArtifactFile file = artifact::ArtifactFile::Open(path);
  verify_and_report(file);
  return 0;
}

const artifact::TensorEntry& find_entry(const artifact::ArtifactFile& file,
                                        model::TensorRole role,
                                        std::int16_t layer) {
  for (const artifact::TensorEntry& entry : file.entries()) {
    if (entry.role == role && entry.layer == layer) {
      return entry;
    }
  }
  throw std::runtime_error("required probe tensor is absent from contract");
}

int probe_artifact(const std::string& path) {
  if (app::artifact_model(path) == app::ModelKind::gemma4_26b_a4b) return artifact_command26(path, "probe");
  artifact::ArtifactFile file = artifact::ArtifactFile::Open(path);
  verify_and_report(file);
  if (!validate_cuda_target(true)) {
    return 1;
  }

  const artifact::TensorEntry& scalar =
      find_entry(file, model::TensorRole::layer_scalar, 0);
  const artifact::TensorEntry& final_norm =
      find_entry(file, model::TensorRole::final_norm, model::kNoLayer);
  const std::size_t scalar_bytes = static_cast<std::size_t>(scalar.byte_length);
  const std::size_t norm_bytes = static_cast<std::size_t>(final_norm.byte_length);
  const std::size_t subset_bytes = scalar_bytes + norm_bytes;
  std::vector<std::uint8_t> expected(subset_bytes);
  std::vector<std::uint8_t> actual(subset_bytes);
  std::memcpy(expected.data(), file.tensor_data(scalar.physical_id),
              scalar_bytes);
  std::memcpy(expected.data() + scalar_bytes,
              file.tensor_data(final_norm.physical_id), norm_bytes);

  DeviceAllocation device(subset_bytes);
  require_cuda(cudaMemcpy(device.data(), expected.data(), subset_bytes,
                          cudaMemcpyHostToDevice),
               "probe host-to-device copy");
  require_cuda(cudaMemcpy(actual.data(), device.data(), subset_bytes,
                          cudaMemcpyDeviceToHost),
               "probe device-to-host copy");
  if (actual != expected) {
    throw std::runtime_error("probe byte roundtrip mismatch");
  }
  console::section("GPU roundtrip probe");
  console::field("probe", "passed");
  console::field("probe_physical_tensor_ids",
                 nlohmann::json::array({scalar.physical_id, final_norm.physical_id}));
  console::field("probe_roundtrip_bytes", subset_bytes);
  return 0;
}

int load_artifact(const std::string& path) {
  if (app::artifact_model(path) == app::ModelKind::gemma4_26b_a4b) return artifact_command26(path, "load");
  artifact::ArtifactFile file = artifact::ArtifactFile::Open(path);
  print_artifact_metadata(file, "header+table (payload not scanned)");
  if (!validate_cuda_target(true)) {
    return 1;
  }

  std::size_t free_before = 0;
  std::size_t total_bytes = 0;
  require_cuda(cudaMemGetInfo(&free_before, &total_bytes),
               "cudaMemGetInfo before load");
  const std::size_t payload_bytes =
      static_cast<std::size_t>(file.header().payload_bytes);
  DeviceAllocation arena(payload_bytes);
  const auto* source = file.payload_data();
  auto* destination = static_cast<std::uint8_t*>(arena.data());
  std::size_t copied = 0;
  while (copied < payload_bytes) {
    const std::size_t chunk =
        std::min(artifact::kIoChunkBytes, payload_bytes - copied);
    require_cuda(cudaMemcpy(destination + copied, source + copied, chunk,
                            cudaMemcpyHostToDevice),
                 "payload host-to-device copy");
    copied += chunk;
  }

  const std::size_t pointer_count = std::max<std::size_t>(
      file.layout().logical_tensor_count(), file.entries().size());
  std::vector<const void*> tensor_pointers(pointer_count, nullptr);
  for (const artifact::TensorEntry& entry : file.entries()) {
    const std::uint64_t arena_offset =
        entry.file_offset - file.header().data_offset;
    tensor_pointers[entry.physical_id] = destination + arena_offset;
  }
  const bool lm_head_tied = !file.header().native_g32;
  tensor_pointers[file.header().lm_head_logical_id] =
      tensor_pointers[file.header().lm_head_target_id];
  if (lm_head_tied) {
    if (tensor_pointers[file.header().lm_head_logical_id] !=
        tensor_pointers[model::kEmbeddingPhysicalId]) {
      throw std::runtime_error("lm_head device pointer is not tied to embedding");
    }
  } else if (tensor_pointers[file.header().lm_head_logical_id] == nullptr) {
    throw std::runtime_error("quantized lm_head device pointer is missing");
  }

  std::size_t free_after = 0;
  std::size_t total_after = 0;
  require_cuda(cudaMemGetInfo(&free_after, &total_after),
               "cudaMemGetInfo after load");
  if (total_after != total_bytes) {
    throw std::runtime_error("CUDA total memory changed during load");
  }
  if (free_after > free_before) {
    throw std::runtime_error("CUDA free memory increased during load");
  }
  console::section("GPU weight load");
  console::field("load", "passed");
  console::field("gpu_total_bytes", total_bytes);
  console::field("gpu_free_before_bytes", free_before);
  console::field("gpu_free_after_load_bytes", free_after);
  console::field("device_arena_bytes", arena.size());
  console::field("device_arena_address_mod_4096", (reinterpret_cast<std::uintptr_t>(arena.data()) %
                model::kStorageAlignment));
  console::field("device_free_delta_bytes", free_before - free_after);
  console::field("lm_head_pointer_tied", lm_head_tied);

  arena.FreeChecked();
  std::size_t free_after_release = 0;
  require_cuda(cudaMemGetInfo(&free_after_release, &total_after),
               "cudaMemGetInfo after release");
  console::field("gpu_free_after_release_bytes", free_after_release);
  return 0;
}

void print_usage(const char* executable) {
  console::message(std::string("Usage: ") + executable + R"( [--log-format human|json] COMMAND ...

Serving
  serve-http --model-dir DIR --max-batch N --kv-cache-gpu-mib N [options]
  serve-embeddings MODEL_DIR [options]

Generation
  generate ARTIFACT PROMPT.u32 NEW_TOKENS OUTPUT.u32 [LOGITS.bf16]
  caption ARTIFACT PROMPT.u32 PIXELS.f32 POSITIONS.i32
          MAX_NEW_TOKENS OUTPUT.u32 [LOGITS.bf16]
  run-jobs ARTIFACT MAX_BATCH KV_MIB [runtime options]  # local JSONL stdin/stdout
  generate-batch ARTIFACT REQUESTS.tsv MAX_BATCH KV_MIB OUTPUT_DIR [EVENTS.tsv]
  replay-rollout ARTIFACT REQUESTS.tsv CHUNK_ROWS HEAD_ROWS OUTPUT_DIR

Inspection and validation
  inspect PATH                       Show artifact metadata
  verify PATH                        Verify artifact hashes
  probe PATH                         Check tensor access
  load PATH                          Measure GPU weight loading
  text-codec MODEL_DIR                Run the JSONL tokenizer protocol

Options
  --version                          Print the version and exit
  --log-format human|json             Readable console (default) or JSON Lines;
                                     accepted before or after the command
  --assistant PATH                   Assistant model.safetensors (BF16 or H256 W8); loaded only for positive MTP depth
  --vision PATH                      Extracted vision + projector safetensors (BF16 or H128 W8); omission disables image input
  --steering-dir DIR                 Directory of .safetensors steering vectors (serve, Gemma 4 31B SM120 & G32, decode-only)
  --mtp-depth N                      Maximum proposal depth, 0..4095 (default 0 disables MTP);
                                     warns and falls back to 0 without --assistant
  --mtp-min-depth N                  Minimum adaptive proposal depth (default 0, <= --mtp-depth)
  --decode-width N                   Target pending + proposal rows per decode batch;
                                     0 (default) disables width limit; batch commands only
                                     with --mtp-head, share width by predicted survival
  --mtp-stats PATH                   Append windowed MTP statistics to a JSONL file (batch commands)
  --mtp-stats-window N               Decode cycles per request window (default 64, positive)
  --mtp-head DIR                     Trained acceptance head checkpoint (batch commands, opt-in)
  --mtp-head-threshold P             Minimum predicted P(accepted >= k), in [0,1] (default 0.5)
  --mtp-head-tail-fraction F         Minimum batch fraction at deepest draft step after redistribution;
                                     0 disables (default), range 0..1, requires positive decode width
  --mtp-capture DIR                  Append sampled training pairs in a directory (batch commands)
  --mtp-capture-every N              Capture approximately 1/N MTP rounds (default 32, positive)
  --mtp-capture-max-samples N        Capture attempts per launch (default 250000, positive)
  --mtp-capture-layers LIST          Completed target layers to probe (loaded model defaults/bounds)
  --prefill-chunk-tokens N            Per-prompt text chunk cap, 1..4096 (default 26B 4096, 31B 1024)
  --prefill-batch-tokens N            Combined text GEMM rows, 1..8192 (26B; 31B 4096; default 26B 4096, 31B 2048, >= chunk cap)
  --prefill-budget-tokens N           Prefill tokens between batch decodes (0: each forward/head)
  --nvfp4-activation-policy POLICY   always (default) or prefill; prefill keeps NVFP4 decode/MTP activations BF16
  --attention-local-compute bf16|fp8 Local text attention, including MTP (default bf16)
  --attention-global-compute bf16|fp8 Global text attention, including MTP (default bf16)
  --kv-local-format bf16|fp8          Local KV storage (default bf16)
  --kv-global-format bf16|fp8         Compact global KV storage (default bf16)
  --kv-cache-cpu-mib N                Host prefix-cache budget
  --kv-cache-index-mib N              Host cache-index budget (default 512 MiB)
  --kv-checkpoint-interval-tokens N   Periodic checkpoint spacing (0 disables it)

Embedding options (after serve-embeddings MODEL_DIR)
  --vision                           Load the bundle's vision component; enables image/video content
  --audio                            Load the bundle's audio component; enables audio content
  --max-inputs N                     Inputs per request, 1..256 (default 32)
  --max-pending N                    Active + queued requests, 1..256 (default 8)
  --max-batch-tokens N               Scratch and per-input token limit, 3..8192 (default 8192)
                                     Short inputs are packed together; images share vision forwards
  --max-body-total-bytes N           Bodies plus prepared media (default 1 GiB in this mode)
  Also accepts shared host, port, model, connection, body, output and timeout options below.

HTTP options (after serve-http)
  --verbose                          Print received prompts to the console (default off)
  --host HOST                        IPv4 bind address (default 127.0.0.1)
  --port N                           HTTP port (default 6311)
  --model NAME                       Public model name
  --image-max-soft-tokens N           Default tokens per image: 70, 140, 280 (default), 560, 1120
  --max-connections N                 Accepted connection limit
  --max-body-bytes N                  Per-request input limit
  --max-body-total-bytes N            Combined input limit
  --max-output-bytes N                Buffered output limit
  --socket-timeout-seconds N          Connection timeout
  --qdq-mask PATH                     Weight quantization mask

Generation options (before generate/caption)
  --temperature T  --top-p P  --top-k K  --seed S  --mtp-depth N
  Batch and server sampling settings belong to individual requests.
  --mtp-depth, --mtp-min-depth, --decode-width, and prefill options may precede batching commands.
  Images always prefill as one whole span (up to 1120 rows) regardless of --prefill-chunk-tokens.
  --qdq-mask PATH precedes generate/generate-batch/run-jobs/replay-rollout.

KV storage: compact-global BF16
See docs/cli.md and README.md for command examples and cache semantics.
)");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    // Console format is global, including commands whose remaining arguments are positional.
    std::string assistant_path, vision_path;
    bool embedding_command = false;
    int remaining = 1;
    for (int index = 1; index < argc; ++index) {
      if (std::string_view(argv[index]) == "--log-format") {
        if (index + 1 == argc) throw std::runtime_error("--log-format requires a value");
        console::set_format(argv[++index]);
      } else if (std::string_view(argv[index]) == "--assistant" ||
                 (std::string_view(argv[index]) == "--vision" && !embedding_command)) {
        const std::string option(argv[index]);
        if (index + 1 == argc || !argv[index + 1][0] || std::string_view(argv[index + 1]).substr(0, 2) == "--")
          throw std::runtime_error(option + " requires a path");
        auto& path = option == "--assistant" ? assistant_path : vision_path;
        if (!path.empty()) throw std::runtime_error(option + " was supplied more than once");
        path = argv[++index];
      } else {
        if (remaining==1 && std::string_view(argv[index])=="serve-embeddings") embedding_command=true;
        argv[remaining++] = argv[index];
      }
    }
    argc = remaining;
    argv[argc] = nullptr;
    const bool version_only = argc == 2 && std::string_view(argv[1]) == "--version";
    // Keep the startup banner off stdout, which also carries JSONL protocols.
    console::event("version", {{"version", GEWELL_VERSION}},
                   "gewell " GEWELL_VERSION, !version_only);
    if (version_only) return 0;
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
      print_usage(argv[0]);
      return 0;
    }
    if (argc >= 2 && std::string_view(argv[1]) == "serve-embeddings") {
      if (!assistant_path.empty() || !vision_path.empty())
        throw std::runtime_error("serve-embeddings does not accept --assistant or global --vision PATH; use --vision after MODEL_DIR");
      return app::serve_embeddings(argc - 2, argv + 2);
    }
    app::GenerationSettings generation_settings;
    generation_settings.assistant_path = assistant_path;
    generation_settings.vision_path = vision_path;
    bool generation_options = false;
    bool replay_incompatible_options = false;
    bool batch_sampling_options = false;
    bool prefill_budget_option = false;
    bool prefill_batch_option = false;
    bool adaptive_depth_options = false;
    bool mtp_stats_options = false;
    bool mtp_capture_options = false;
    bool mtp_head_options = false;
    while (argc >= 2) {
      const std::string_view option(argv[1]);
      if (option != "--mtp-depth" && option != "--mtp-min-depth" && option != "--decode-width" &&
          option != "--mtp-head" && option != "--mtp-head-threshold" && option != "--mtp-head-tail-fraction" &&
          option != "--mtp-stats" && option != "--mtp-stats-window" &&
          option != "--mtp-capture" && option != "--mtp-capture-every" && option != "--mtp-capture-max-samples" && option != "--mtp-capture-layers" &&
          option != "--temperature" && option != "--top-p" &&
          option != "--top-k" && option != "--seed" && option != "--prefill-chunk-tokens" && option != "--prefill-batch-tokens" && option != "--prefill-budget-tokens" &&
          option != "--nvfp4-activation-policy" && option != "--kv-local-format" &&
          option != "--kv-global-format" && option != "--attention-local-compute" && option != "--attention-global-compute") break;
      if (argc < 3) throw std::runtime_error(std::string(option) + " requires a value");
      generation_options = true;
      replay_incompatible_options |= option != "--nvfp4-activation-policy";
      prefill_budget_option |= option == "--prefill-budget-tokens";
      prefill_batch_option |= option == "--prefill-batch-tokens";
      adaptive_depth_options |= option == "--mtp-min-depth" || option == "--decode-width";
      mtp_stats_options |= option == "--mtp-stats" || option == "--mtp-stats-window";
      const bool capture_option = option == "--mtp-capture" || option == "--mtp-capture-every" || option == "--mtp-capture-max-samples" || option == "--mtp-capture-layers";
      mtp_capture_options |= capture_option;
      const bool head_option = option == "--mtp-head" || option == "--mtp-head-threshold" || option == "--mtp-head-tail-fraction";
      mtp_head_options |= head_option;
      batch_sampling_options |= !head_option && !capture_option && option != "--mtp-stats" && option != "--mtp-stats-window" &&
          option != "--mtp-depth" && option != "--mtp-min-depth" && option != "--decode-width" && option != "--prefill-chunk-tokens" && option != "--prefill-batch-tokens" && option != "--prefill-budget-tokens" && option != "--nvfp4-activation-policy" && option != "--kv-local-format" && option != "--kv-global-format" && option != "--attention-local-compute" && option != "--attention-global-compute";
      if (option == "--nvfp4-activation-policy") generation_settings.nvfp4_activation_policy = parse_nvfp4_activation_policy(argv[2]);
      if (option == "--prefill-chunk-tokens") generation_settings.prefill_chunk_tokens = parse_prefill_chunk_tokens(argv[2]);
      if (option == "--prefill-batch-tokens") generation_settings.prefill_batch_tokens = parse_prefill_batch_tokens(argv[2]);
      if (option == "--prefill-budget-tokens") generation_settings.prefill_budget_tokens = parse_prefill_budget_tokens(argv[2]);
      if (option == "--attention-local-compute") generation_settings.local_attention_compute = parse_attention_compute(argv[2]);
      if (option == "--attention-global-compute") generation_settings.global_attention_compute = parse_attention_compute(argv[2]);
      if (option == "--kv-local-format") generation_settings.local_kv_format = parse_kv_format(argv[2]);
      if (option == "--kv-global-format") generation_settings.global_kv_format = parse_kv_format(argv[2]);
      if (option == "--mtp-depth") generation_settings.mtp_depth = parse_mtp_depth(argv[2]);
      if (option == "--mtp-min-depth") generation_settings.mtp_min_depth = parse_mtp_depth(argv[2], option);
      if (option == "--decode-width") generation_settings.decode_width = parse_decode_width(argv[2]);
      if (option == "--mtp-head") {
        if (std::string_view(argv[2]).empty() || std::string_view(argv[2]).substr(0, 2) == "--")
          throw std::runtime_error("--mtp-head requires a checkpoint directory");
        generation_settings.mtp_head.path = argv[2];
      }
      if (option == "--mtp-head-threshold") {
        generation_settings.mtp_head.threshold = parse_sampling_float(argv[2], "--mtp-head-threshold");
        if (generation_settings.mtp_head.threshold > 1) throw std::runtime_error("--mtp-head-threshold must be in [0,1]");
      }
      if (option == "--mtp-head-tail-fraction") {
        generation_settings.mtp_head.tail_fraction = parse_sampling_float(argv[2], "--mtp-head-tail-fraction");
        if (generation_settings.mtp_head.tail_fraction > 1) throw std::runtime_error("--mtp-head-tail-fraction must be in [0,1]");
      }
      if (option == "--mtp-stats-window") generation_settings.mtp_stats_window = parse_positive_u32(argv[2], option);
      if (option == "--mtp-capture-layers") generation_settings.mtp_capture.layers = parse_capture_layers(argv[2]);
      if (option == "--mtp-capture-every") generation_settings.mtp_capture.every = parse_positive_u32(argv[2], option);
      if (option == "--mtp-capture-max-samples") generation_settings.mtp_capture.max_samples = parse_positive_u32(argv[2], option);
      if (option == "--mtp-capture") {
        if (!argv[2][0] || std::string_view(argv[2]).substr(0, 2) == "--")
          throw std::runtime_error("--mtp-capture requires a path");
        generation_settings.mtp_capture.path = argv[2];
      }
      if (option == "--mtp-stats") {
        if (!argv[2][0] || std::string_view(argv[2]).substr(0, 2) == "--")
          throw std::runtime_error("--mtp-stats requires a path");
        generation_settings.mtp_stats_path = argv[2];
      }
      if (option == "--temperature") generation_settings.temperature = parse_sampling_float(argv[2], "--temperature");
      if (option == "--top-p") {
        generation_settings.top_p = parse_sampling_float(argv[2], "--top-p");
        if (generation_settings.top_p > 1) throw std::runtime_error("--top-p must be in [0,1]");
      }
      if (option == "--top-k") {
        const auto k = parse_nonnegative_u64(argv[2], "--top-k");
        if (k > model::kVocabSize) throw std::runtime_error("--top-k exceeds vocabulary");
        generation_settings.top_k = static_cast<std::uint32_t>(k);
      }
      if (option == "--seed") generation_settings.seed = parse_nonnegative_u64(argv[2], "--seed");
      argc -= 2; argv += 2;
    }
    std::string qdq_mask;
    if (argc >= 2 && std::string_view(argv[1]) == "--qdq-mask") {
      if (argc < 4) throw std::runtime_error("--qdq-mask requires a path and command");
      qdq_mask = argv[2];
      argc -= 2; argv += 2;
    }
    if (generation_options && argc >= 2) {
      const std::string_view command(argv[1]);
      if (mtp_head_options && command != "generate-batch" && command != "serve-http" && command != "run-jobs")
        throw std::runtime_error("--mtp-head options require a batching command");
      if (mtp_capture_options && command != "generate-batch" &&
          command != "serve-http" && command != "run-jobs")
        throw std::runtime_error("--mtp-capture options require a batching command");
      if (mtp_stats_options && command != "generate-batch" &&
          command != "serve-http" && command != "run-jobs")
        throw std::runtime_error("--mtp-stats and --mtp-stats-window require a batching command");
      if (adaptive_depth_options && command != "generate-batch" &&
          command != "serve-http" && command != "run-jobs")
        throw std::runtime_error("--mtp-min-depth and --decode-width require a batching command");
      if (prefill_batch_option && command != "generate-batch" && command != "run-jobs" && command != "serve-http")
        throw std::runtime_error("--prefill-batch-tokens requires a batch command");
      if (prefill_budget_option && command != "generate-batch" &&
          command != "serve-http" && command != "run-jobs")
        throw std::runtime_error("--prefill-budget-tokens requires a batching command");
      if (command == "replay-rollout" && replay_incompatible_options)
        throw std::runtime_error("only --nvfp4-activation-policy generation settings apply to replay-rollout");
      if (command != "generate" && command != "caption" && command != "generate-batch" &&
          command != "serve-http" && command != "run-jobs" && command != "replay-rollout")
        throw std::runtime_error("generation options precede generate/caption or batching commands");
    }
    if (!qdq_mask.empty() && argc >= 2) {
      const std::string_view command(argv[1]);
      if (command != "generate" && command != "generate-batch" && command != "run-jobs" &&
          command != "serve-http" && command != "replay-rollout")
        throw std::runtime_error("--qdq-mask requires generate, generate-batch, run-jobs, serve-http or replay-rollout");
    }
    if (argc == 3) {
      const std::string_view command = argv[1];
      if (command == "text-codec") {
        if (app::serving_model(argv[2]) == app::ModelKind::gemma4_26b_a4b) {
          const auto assets = gewell::gemma4_26b_a4b::ServingAssets::Open(argv[2]);
          return gewell::text::run_text_codec(assets.tokenizer);
        }
        const auto assets = gewell::gemma4_31b::ServingAssets::Open(argv[2]);
        return gewell::text::run_text_codec(assets.tokenizer);
      }
      if (command == "inspect") {
        return inspect_artifact(argv[2]);
      }
      if (command == "verify") {
        return verify_artifact(argv[2]);
      }
      if (command == "probe") {
        return probe_artifact(argv[2]);
      }
      if (command == "load") {
        return load_artifact(argv[2]);
      }
    }
    if ((argc == 7 || argc == 8) && std::string_view(argv[1]) == "generate-batch") {
      if (batch_sampling_options) throw std::runtime_error("batch sampling belongs in REQUESTS.tsv");
      return app::run_generate_batch(argv[2], argv[3],
          parse_positive_u32(argv[4], "MAX_BATCH"),
          parse_nonnegative_u64(argv[5], "KV_MIB"), argv[6], qdq_mask, generation_settings.mtp_depth,
          argc == 8 ? argv[7] : "", generation_settings.prefill_chunk_tokens, generation_settings.prefill_batch_tokens, generation_settings.nvfp4_activation_policy,
          generation_settings.local_kv_format, generation_settings.global_kv_format,
          generation_settings.local_attention_compute, generation_settings.global_attention_compute, assistant_path, vision_path,
          generation_settings.prefill_budget_tokens, generation_settings.mtp_min_depth, generation_settings.decode_width,
          generation_settings.mtp_stats_path, generation_settings.mtp_stats_window, generation_settings.mtp_capture, generation_settings.mtp_head);
    }
    if (argc >= 2 && std::string_view(argv[1]) == "serve-http") {
      if (batch_sampling_options) throw std::runtime_error("serve-http sampling settings belong to each request");
      app::RuntimeSettings settings;
      settings.assistant_path = assistant_path;
      settings.vision_path = vision_path;
      settings.mtp_depth = generation_settings.mtp_depth;
      settings.mtp_min_depth = generation_settings.mtp_min_depth;
      settings.decode_width = generation_settings.decode_width;
      settings.mtp_stats_path = generation_settings.mtp_stats_path;
      settings.mtp_stats_window = generation_settings.mtp_stats_window;
      settings.mtp_capture = generation_settings.mtp_capture;
      settings.mtp_head = generation_settings.mtp_head;
      settings.prefill_chunk_tokens = generation_settings.prefill_chunk_tokens;
      settings.prefill_batch_tokens = generation_settings.prefill_batch_tokens;
      settings.prefill_budget_tokens = generation_settings.prefill_budget_tokens;
      settings.nvfp4_activation_policy = generation_settings.nvfp4_activation_policy;
      settings.local_attention_compute = generation_settings.local_attention_compute;
      settings.global_attention_compute = generation_settings.global_attention_compute;
      settings.local_kv_format = generation_settings.local_kv_format;
      settings.global_kv_format = generation_settings.global_kv_format;
      gewell::http::Settings http_settings;
      http_settings.model = "gewell-gemma-4-31b-bf16";
      std::string model_directory;
      std::uint32_t max_batch = 0;
      bool has_gpu_budget = false;
      std::string mask = qdq_mask;
      for (int index = 2; index < argc; ++index) {
        const std::string_view option(argv[index]);
        if (option == "--verbose") {
          http_settings.verbose = true;
          continue;
        }
        if (index + 1 >= argc) throw std::runtime_error(std::string(option) + " requires a value");
        if (option == "--model-dir") model_directory = argv[index + 1];
        else if (option == "--host") http_settings.host = argv[index + 1];
        else if (option == "--port") http_settings.port = parse_port(argv[index + 1]);
        else if (option == "--max-batch") max_batch = parse_positive_u32(argv[index + 1], "--max-batch");
        else if (option == "--model") http_settings.model = argv[index + 1];
        else if (option == "--image-max-soft-tokens") {
          settings.image_max_soft_tokens = parse_positive_u32(argv[index + 1], option);
          if (!gewell::vision_engine::is_supported_soft_token_capacity(settings.image_max_soft_tokens))
            throw std::runtime_error("--image-max-soft-tokens must be one of 70, 140, 280, 560, 1120");
        }
        else if (option == "--qdq-mask") mask = argv[index + 1];
        else if (option == "--max-connections") http_settings.max_connections = parse_positive_u32(argv[index + 1], "--max-connections");
        else if (option == "--max-body-bytes") http_settings.max_body_bytes = parse_positive_u32(argv[index + 1], "--max-body-bytes");
        else if (option == "--max-body-total-bytes") http_settings.max_body_total_bytes = parse_positive_u32(argv[index + 1], "--max-body-total-bytes");
        else if (option == "--max-output-bytes") http_settings.max_output_bytes = parse_positive_u32(argv[index + 1], "--max-output-bytes");
        else if (option == "--socket-timeout-seconds") http_settings.socket_timeout_seconds = parse_positive_u32(argv[index + 1], "--socket-timeout-seconds");
        else {
          if (!parse_runtime_option(option, argv[index + 1], settings))
            throw std::runtime_error("unknown serve-http option: " + std::string(option));
          has_gpu_budget |= option == "--kv-cache-gpu-mib";
        }
        ++index;
      }
      if (model_directory.empty()) throw std::runtime_error("--model-dir is required for serve-http");
      if (!max_batch) throw std::runtime_error("--max-batch is required for serve-http");
      if (!has_gpu_budget)
        throw std::runtime_error("--kv-cache-gpu-mib is required for serve-http");
      validate_runtime_settings(settings);
      return app::run_http_server(model_directory, max_batch,
          settings, http_settings, mask);
    }
    if (argc >= 5 && std::string_view(argv[1]) == "run-jobs") {
      if (batch_sampling_options) throw std::runtime_error("run-jobs sampling belongs to each job");
      app::RuntimeSettings settings;
      settings.assistant_path = assistant_path;
      settings.vision_path = vision_path;
      settings.kv_cache_gpu_mib = parse_nonnegative_u64(argv[4], "KV_MIB");
      settings.mtp_depth = generation_settings.mtp_depth;
      settings.mtp_min_depth = generation_settings.mtp_min_depth;
      settings.decode_width = generation_settings.decode_width;
      settings.mtp_stats_path = generation_settings.mtp_stats_path;
      settings.mtp_stats_window = generation_settings.mtp_stats_window;
      settings.mtp_capture = generation_settings.mtp_capture;
      settings.mtp_head = generation_settings.mtp_head;
      settings.prefill_chunk_tokens = generation_settings.prefill_chunk_tokens;
      settings.prefill_batch_tokens = generation_settings.prefill_batch_tokens;
      settings.prefill_budget_tokens = generation_settings.prefill_budget_tokens;
      settings.nvfp4_activation_policy = generation_settings.nvfp4_activation_policy;
      settings.local_attention_compute = generation_settings.local_attention_compute;
      settings.global_attention_compute = generation_settings.global_attention_compute;
      settings.local_kv_format = generation_settings.local_kv_format;
      settings.global_kv_format = generation_settings.global_kv_format;
      for (int index = 5; index < argc; index += 2) {
        if (index + 1 >= argc) throw std::runtime_error(std::string(argv[index]) + " requires a value");
        if (std::string_view(argv[index]) == "--qdq-mask") qdq_mask = argv[index + 1];
        else settings = parse_runtime_settings(2, argv + index, 0, settings);
      }
      return app::run_jobs(argv[2], parse_positive_u32(argv[3], "MAX_BATCH"), settings, qdq_mask);
    }
    if (argc == 7 && std::string_view(argv[1]) == "replay-rollout") {
      return app::run_replay_rollout(argv[2], argv[3],
          parse_positive_u32(argv[4], "CHUNK_ROWS"),
          parse_positive_u32(argv[5], "HEAD_ROWS"), argv[6], generation_settings.nvfp4_activation_policy, qdq_mask);
    }
    if ((argc == 6 || argc == 7) && std::string_view(argv[1]) == "generate") {
      return app::run_generate(argv[2], argv[3], parse_positive_u32(argv[4], "NEW_TOKENS"),
          argv[5], argc == 7 ? argv[6] : "", qdq_mask, generation_settings);
    }
    if ((argc == 8 || argc == 9) && std::string_view(argv[1]) == "caption") {
      return app::run_caption(argv[2], argv[3], argv[4], argv[5],
          parse_positive_u32(argv[6], "MAX_NEW_TOKENS"), argv[7],
          argc == 9 ? argv[8] : "", generation_settings);
    }
    print_usage(argv[0]);
    return 2;
  } catch (const std::exception& error) {
    console::message(error.what(), true);
    return 1;
  }
}
