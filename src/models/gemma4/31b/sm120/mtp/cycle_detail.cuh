#pragma once

#include "gewell/mtp_cycle.h"

#include "gewell/mtp_assistant.h"
#include "gewell/models/gemma4/26b_a4b/model.h"
#include "cuda.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace gewell::mtp_cycle::detail {

namespace model = gemma4_31b;
using mtp_cuda::check;
constexpr std::size_t kVocabulary = model::kVocabSize;
constexpr std::size_t kMaskWords = mtp_sampling::mask_words(kVocabulary);
static_assert(mtp_sampling::kMaxDraftTokens == mtp_target::kMaxDepth);

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(std::string("MTP cycle: ") + message);
  }
}

inline std::uint32_t batch_capacity(std::uint32_t capacity, std::uint32_t depth,
                                    void* staging, std::size_t bytes, std::size_t stride) {
  require(capacity > 0 && depth > 0 && depth <= mtp_target::kMaxDepth &&
              std::uint64_t(capacity) * (depth + 1) <= mtp_target::kMaxVerifierRows,
          "batch verification exceeds the verifier row limit");
  require(staging && bytes / capacity >= stride,
          "batch staging is too small");
  return capacity;
}

class Event final {
 public:
  Event() { check(cudaEventCreate(&event_), "create MTP phase event"); }
  ~Event() { cudaEventDestroy(event_); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  void record(cudaStream_t stream) const {
    check(cudaEventRecord(event_, stream), "record MTP phase event");
  }

  float elapsed_until(const Event& end) const {
    float milliseconds{};
    check(cudaEventElapsedTime(&milliseconds, event_, end.event_),
          "measure MTP phase duration");
    return milliseconds;
  }

  void synchronize() const {
    check(cudaEventSynchronize(event_), "wait for MTP draft block");
  }

 private:
  cudaEvent_t event_{};
};

class PinnedWords final {
 public:
  explicit PinnedWords(std::size_t count) : bytes_(count * sizeof(std::uint32_t)) {
    check(cudaMallocHost(reinterpret_cast<void**>(&data_), bytes_),
          "allocate MTP pinned host scratch");
  }
  ~PinnedWords() { cudaFreeHost(data_); }
  PinnedWords(const PinnedWords&) = delete;
  PinnedWords& operator=(const PinnedWords&) = delete;
  std::uint32_t* data() const { return data_; }
  std::size_t size() const { return bytes_; }

 private:
  std::uint32_t* data_{};
  std::size_t bytes_{};
};

struct ConstraintBuffers {
  PinnedWords tokens, masks;
  mtp_cuda::Buffer device_masks;
  Event copied;

  explicit ConstraintBuffers(std::uint32_t rows)
      : tokens(rows), masks(std::size_t(rows) * kMaskWords),
        device_masks(masks.size()) {}

  std::size_t host_bytes() const { return tokens.size() + masks.size(); }

  void download(const std::uint32_t* ids, std::uint32_t rows, cudaStream_t stream) {
    check(cudaMemcpyAsync(tokens.data(), ids, std::size_t(rows) * sizeof(*ids),
                          cudaMemcpyDeviceToHost, stream),
          "download MTP draft block for constraints");
    copied.record(stream);
  }

  void initialize(std::uint32_t rows) {
    copied.synchronize();
    std::fill_n(masks.data(), std::size_t(rows) * kMaskWords, UINT32_MAX);
  }

  void fill(const ConstraintMask& callback, std::uint32_t offset,
            std::uint32_t depth) {
    const auto* drafts = tokens.data() + offset + 1;
    auto* rows = masks.data() + std::size_t(offset) * kMaskWords;
    callback(drafts, depth, rows);
    for (std::uint32_t index = 0; index < depth; ++index) {
      const auto token = drafts[index];
      require(token < kVocabulary, "constraint draft token exceeds vocabulary");
      if (!(rows[std::size_t(index) * kMaskWords + token / 32] &
            (std::uint32_t{1} << (token % 32)))) {
        std::fill_n(rows + std::size_t(index + 1) * kMaskWords,
                    std::size_t(depth - index) * kMaskWords, UINT32_MAX);
        break;
      }
    }
  }

  void upload(std::uint32_t rows, cudaStream_t stream) {
    check(cudaMemcpyAsync(device_masks.data(), masks.data(),
                          std::size_t(rows) * kMaskWords * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice, stream),
          "upload MTP target constraint masks");
  }

  const std::uint32_t* row(std::uint32_t index) const {
    return device_masks.at<std::uint32_t>() + std::size_t(index) * kMaskWords;
  }
};

constexpr std::size_t global_k_norm_id() {
  for (std::size_t id = 0; id < model::kTextPhysicalTensorCount; ++id) {
    const auto& tensor = model::kPhysicalTensors[id];
    if (tensor.layer == 59 && tensor.role == model::TensorRole::k_norm) {
      return id;
    }
  }
  return model::kPhysicalTensorCount;
}
static_assert(global_k_norm_id() < model::kTextPhysicalTensorCount);
static_assert(!model::is_global_layer(58) && model::is_global_layer(59));

inline mtp_assistant::Weights assistant_weights(
    const mtp_target::Weights& weights,
    const model::Layout& layout = model::standard_layout()) {
  require(layout.supports_mtp(), "MTP requires at least one local and one global layer");
  require(weights.size() == layout.logical_tensor_count(),
          "MTP assistant weights do not match model layout");
  mtp_assistant::Weights result{};
  result.target_embedding = weights[model::kEmbeddingPhysicalId];
  result.target_global_k_norm =
      weights[layout.weights()[layout.last_global_layer()].k_norm];
  std::copy_n(weights.begin() + layout.assistant_begin(),
              result.assistant.size(), result.assistant.begin());
  return result;
}

template<class Caches>
inline mtp_assistant::FrozenCache frozen_cache(const Caches& caches,
                                               std::uint32_t processed,
                                               std::uint32_t local_layer,
                                               std::uint32_t global_layer) {
  const auto& local = caches[local_layer];
  const auto& global = caches[global_layer];
  mtp_assistant::FrozenCache frozen{};
  frozen.local_key = local.key;
  frozen.local_format = local.format;
  frozen.global_format = global.format;
  frozen.local_value = local.value;
  frozen.global = {global.page_pool,
                   global.page_offsets,
                   global.page_tokens,
                   global.page_count,
                   global.page_stride_elements,
                   global.layer_offset_elements, global.format};
  frozen.global_compact = global.page_pool == nullptr ? global.key : nullptr;
  frozen.global_capacity = global.capacity;
  frozen.processed_tokens = processed;
  return frozen;
}

struct Layout {
  std::size_t target_probs;
  std::size_t draft_probs;
  std::size_t sampling;
  std::size_t sampling_bytes;
  std::size_t input_ids{};
  std::size_t output_ids{};
  std::size_t greedy_ids;
  std::size_t assistant_logits{};
  std::size_t feedback{};
  std::size_t uniforms{};
  std::size_t status{};
  std::size_t result{};
  std::size_t bytes{};

  explicit Layout(std::uint32_t depth, unsigned hidden_width = model::kHiddenSize,
                  bool single_request = true) {
    require(depth > 0 && depth <= mtp_target::kMaxDepth,
            "maximum depth exceeds the verifier row limit");
    const auto add = [this](std::size_t length) {
      require(length <= std::numeric_limits<std::size_t>::max() - bytes - 255,
              "device scratch size overflows");
      const std::size_t offset = bytes;
      bytes = mtp_cuda::align(bytes + length);
      return offset;
    };
    target_probs = add((static_cast<std::size_t>(depth) + 1) * kVocabulary *
                       sizeof(float));
    draft_probs = add(static_cast<std::size_t>(depth) * kVocabulary * sizeof(float));
    sampling_bytes = mtp_sampling::scratch_bytes(kVocabulary);
    sampling = add(sampling_bytes);
    greedy_ids = add((static_cast<std::size_t>(depth) + 1) * sizeof(std::uint32_t));
    if (!single_request) return;
    input_ids = add((static_cast<std::size_t>(depth) + 1) * sizeof(std::uint32_t));
    output_ids = add((static_cast<std::size_t>(depth) + 1) * sizeof(std::uint32_t));
    assistant_logits = add(kVocabulary * sizeof(mtp_target::BFloat16));
    feedback = add(hidden_width * sizeof(mtp_target::BFloat16));
    uniforms = add((2 * static_cast<std::size_t>(depth) + 1) * sizeof(float));
    status = add(sizeof(mtp_sampling::Status));
    result = add(sizeof(mtp_sampling::Result));
  }
};

inline void build_probability_row(
    const mtp_target::BFloat16* logits, float temperature, float top_p,
    std::uint32_t top_k, float* rows, std::uint32_t row,
    std::uint32_t compact_size, void* scratch, std::size_t scratch_size,
    mtp_sampling::Status* status, cudaStream_t stream,
    const std::uint32_t* allowed = nullptr) {
  if (compact_size)
    mtp_sampling::build_compact_distribution(
        logits, kVocabulary, temperature, top_p, compact_size,
        reinterpret_cast<mtp_sampling::TokenProbability*>(rows) +
            std::size_t(row) * compact_size,
        scratch, scratch_size, status, stream, allowed);
  else
    mtp_sampling::build_distribution(
        logits, kVocabulary, temperature, top_p, top_k,
        rows + std::size_t(row) * kVocabulary, scratch, scratch_size,
        status, stream, allowed);
}

inline void sample_probability_row(
    const float* rows, std::uint32_t row, std::uint32_t compact_size,
    const float* uniform, std::uint32_t* output, void* scratch,
    std::size_t scratch_size, mtp_sampling::Status* status, cudaStream_t stream) {
  if (compact_size)
    mtp_sampling::sample_compact_distribution(
        reinterpret_cast<const mtp_sampling::TokenProbability*>(rows) +
            std::size_t(row) * compact_size,
        compact_size, kVocabulary, uniform, output, status, stream);
  else
    mtp_sampling::sample_distribution(rows + std::size_t(row) * kVocabulary,
        kVocabulary, uniform, output, scratch, scratch_size, status, stream);
}

inline void verify_probability_rows(
    const float* target, const float* draft, const std::uint32_t* draft_ids,
    std::uint32_t depth, std::uint32_t compact_size, const float* uniforms,
    const float* final_uniform, std::uint32_t* output,
    mtp_sampling::Result* result, void* scratch, std::size_t scratch_size,
    mtp_sampling::Status* status, cudaStream_t stream) {
  if (compact_size)
    mtp_sampling::verify_compact_sequence(
        reinterpret_cast<const mtp_sampling::TokenProbability*>(target),
        reinterpret_cast<const mtp_sampling::TokenProbability*>(draft),
        draft_ids, depth, compact_size, kVocabulary, uniforms, final_uniform,
        output, result, status, stream);
  else
    mtp_sampling::verify_sequence(target, draft, draft_ids, depth, kVocabulary,
        uniforms, final_uniform, output, result, scratch, scratch_size,
        status, stream);
}

inline __global__ void copy_safe_token(const std::uint32_t* source,
                                       std::uint32_t* destination,
                                       mtp_sampling::Status* status) {
  const std::uint32_t token = *source;
  if (*status != mtp_sampling::Status::success) {
    *destination = 0;
  } else if (token >= model::kVocabSize) {
    *status = mtp_sampling::Status::invalid_draft_token;
    *destination = 0;
  } else {
    *destination = token;
  }
}

}  // namespace gewell::mtp_cycle::detail
