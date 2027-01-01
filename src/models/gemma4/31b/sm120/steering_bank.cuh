#pragma once

#include "resources.cuh"
#include "gewell/bf16_primitives.h"
#include "gewell/models/gemma4/31b/model.h"
#include "gewell/steering.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gewell::gemma4_31b::sm120 {

// Resident GPU bank of named sparse per-layer BF16 steering vectors for 31B SM120.
class SteeringBank {
 public:
  SteeringBank(const steering::Library& library, std::uint32_t layer_count,
               std::uint32_t max_rows)
      : layer_count_(layer_count), max_rows_(max_rows) {
    if (library.empty()) return;
    if (!layer_count || !max_rows)
      fail("steering bank", "invalid layer count or row capacity");

    std::size_t total_layer_tensors = 0;
    for (const auto& vec : library.vectors()) {
      if (vec.hidden_size != model::kHiddenSize)
        fail("steering bank", "vector '" + vec.name + "' hidden size mismatch");
      total_layer_tensors += vec.layers.size();
    }
    if (!total_layer_tensors) return;

    constexpr std::size_t kLayerBytes =
        std::size_t(model::kHiddenSize) * sizeof(BFloat16);
    static_assert(kLayerBytes % 16 == 0, "BF16 steering row must be 16-byte aligned");

    const std::size_t tensor_bytes = total_layer_tensors * kLayerBytes;
    tensors_ = std::make_unique<DeviceAllocation>(tensor_bytes);
    std::vector<std::uint16_t> staging(total_layer_tensors * model::kHiddenSize);

    std::size_t slot = 0;
    auto* device_base = static_cast<BFloat16*>(tensors_->data());
    for (const auto& vec : library.vectors()) {
      std::vector<const BFloat16*> layer_ptrs(layer_count_, nullptr);
      for (const auto& [layer, values] : vec.layers) {
        if (layer >= layer_count_)
          fail("steering bank", "vector '" + vec.name + "' layer " +
                                    std::to_string(layer) + " exceeds model layers");
        std::memcpy(staging.data() + slot * model::kHiddenSize,
                    values.data(), kLayerBytes);
        layer_ptrs[layer] = device_base + slot * model::kHiddenSize;
        ++slot;
      }
      vectors_.emplace(vec.name, std::move(layer_ptrs));
    }
    check_cuda(cudaMemcpy(tensors_->data(), staging.data(), tensor_bytes,
                          cudaMemcpyHostToDevice),
               "upload steering vectors");

    const std::size_t descriptor_bytes =
        std::size_t(layer_count_) * max_rows_ * sizeof(bf16_primitives::RowSteering);
    host_descriptors_ = std::make_unique<PinnedHostAllocation>(descriptor_bytes);
    device_descriptors_ = std::make_unique<DeviceAllocation>(descriptor_bytes);
    vector_count_ = library.size();
    tensor_count_ = total_layer_tensors;
  }

  bool empty() const { return vectors_.empty(); }
  std::size_t vector_count() const { return vector_count_; }
  std::size_t tensor_count() const { return tensor_count_; }
  std::size_t device_bytes() const {
    return (tensors_ ? tensors_->size() : 0) +
           (device_descriptors_ ? device_descriptors_->size() : 0);
  }

  // Returns per-layer device pointers (size == layer_count_; nullptr for
  // unsteered layers), or an empty vector when no row in this batch is steered.
  std::vector<const bf16_primitives::RowSteering*> prepare(
      const std::vector<const std::vector<steering::Term>*>& row_terms,
      cudaStream_t stream) {
    bool any_steered = false;
    for (const auto* terms : row_terms) {
      if (terms && !terms->empty()) {
        any_steered = true;
        break;
      }
    }
    if (!any_steered) return {};
    if (empty()) fail("steering bank", "steering requested but no vectors are loaded");
    const std::size_t rows = row_terms.size();
    if (rows > max_rows_)
      fail("steering bank", "batch rows exceed steering descriptor capacity");

    // Resolve each row's terms once to their vector layer tables.
    struct ResolvedTerm {
      const std::vector<const BFloat16*>* layers{};
      float scale{};
    };
    std::vector<std::vector<ResolvedTerm>> resolved(rows);
    std::vector<bool> layer_active(layer_count_, false);
    for (std::size_t r = 0; r < rows; ++r) {
      const auto* terms = row_terms[r];
      if (!terms || terms->empty()) continue;
      if (terms->size() > steering::kMaxTermsPerRequest)
        fail("steering bank", "too many steering terms on one row");
      resolved[r].reserve(terms->size());
      for (const auto& term : *terms) {
        if (term.scale == 0.0F) continue;
        const auto it = vectors_.find(term.name);
        if (it == vectors_.end())
          fail("steering bank", "unknown steering vector '" + term.name + "'");
        resolved[r].push_back({&it->second, term.scale});
        for (std::uint32_t l = 0; l < layer_count_; ++l) {
          if (it->second[l] != nullptr) layer_active[l] = true;
        }
      }
    }

    std::vector<const bf16_primitives::RowSteering*> result(layer_count_, nullptr);
    auto* host_base =
        static_cast<bf16_primitives::RowSteering*>(host_descriptors_->data());
    auto* device_base =
        static_cast<bf16_primitives::RowSteering*>(device_descriptors_->data());

    std::size_t active_slots = 0;
    for (std::uint32_t l = 0; l < layer_count_; ++l) {
      if (!layer_active[l]) continue;
      auto* host_layer = host_base + active_slots * rows;
      for (std::size_t r = 0; r < rows; ++r) {
        bf16_primitives::RowSteering desc{};
        for (const auto& term : resolved[r]) {
          const BFloat16* vec = (*term.layers)[l];
          if (vec) {
            desc.vectors[desc.count] = vec;
            desc.scales[desc.count] = term.scale;
            ++desc.count;
          }
        }
        host_layer[r] = desc;
      }
      result[l] = device_base + active_slots * rows;
      ++active_slots;
    }

    if (!active_slots) return {};
    check_cuda(
        cudaMemcpyAsync(device_base, host_base,
                        active_slots * rows * sizeof(bf16_primitives::RowSteering),
                        cudaMemcpyHostToDevice, stream),
        "upload per-row steering descriptors");
    return result;
  }

 private:
  std::uint32_t layer_count_{};
  std::uint32_t max_rows_{};
  std::size_t vector_count_{};
  std::size_t tensor_count_{};
  std::unique_ptr<DeviceAllocation> tensors_;
  std::unique_ptr<PinnedHostAllocation> host_descriptors_;
  std::unique_ptr<DeviceAllocation> device_descriptors_;
  std::map<std::string, std::vector<const BFloat16*>, std::less<>> vectors_;
};

}  // namespace gewell::gemma4_31b::sm120
