#pragma once

#include "gewell/models/gemma4/31b/model.h"

#include <limits>
#include <stdexcept>
#include <vector>

namespace gewell::gemma4_31b {

struct LayerWeightIds {
  std::size_t input_norm{}, q_proj{}, k_proj{};
  std::size_t v_proj{std::numeric_limits<std::size_t>::max()};
  std::size_t q_norm{}, k_norm{}, o_proj{}, post_attention_norm{};
  std::size_t pre_feedforward_norm{}, gate_proj{}, up_proj{}, down_proj{};
  std::size_t post_feedforward_norm{}, layer_scalar{};
};

// Dimensions and operations belong to the two supported blocks. Only their
// sequence varies between dense Gemma checkpoints.
class Layout {
 public:
  explicit Layout(std::vector<AttentionKind> kinds) : kinds_(std::move(kinds)) {
    if (kinds_.empty()) throw std::invalid_argument("dense Gemma layout is empty");
    specs_.push_back(kPhysicalTensors[kEmbeddingPhysicalId]);
    for (std::size_t layer = 0; layer < kinds_.size(); ++layer) {
      const bool global = is_global(layer);
      if (kinds_[layer] != AttentionKind::local && kinds_[layer] != AttentionKind::global)
        throw std::invalid_argument("unsupported dense Gemma attention kind");
      slots_.push_back(global ? globals_++ : locals_++);
      const auto base = specs_.size();
      // The first local block and first global block define the two shapes.
      const std::size_t prototype = global ? 71 : 1;
      const std::size_t count = global ? 13 : 14;
      for (std::size_t i = 0; i < count; ++i) {
        auto spec = kPhysicalTensors[prototype + i];
        spec.layer = static_cast<std::int16_t>(layer);
        specs_.push_back(spec);
      }
      std::size_t id = base;
      LayerWeightIds ids;
      ids.input_norm = id++; ids.q_proj = id++; ids.k_proj = id++;
      if (!global) ids.v_proj = id++;
      ids.q_norm = id++; ids.k_norm = id++; ids.o_proj = id++;
      ids.post_attention_norm = id++; ids.pre_feedforward_norm = id++;
      ids.gate_proj = id++; ids.up_proj = id++; ids.down_proj = id++;
      ids.post_feedforward_norm = id++; ids.layer_scalar = id++;
      weights_.push_back(ids);
    }
    specs_.push_back(kPhysicalTensors[kFinalNormPhysicalId]);
    text_count_ = specs_.size();
    // Tensor IDs on disk are uint16. Include component slots and aliases.
    if (text_count_ + kVisionPhysicalTensorCount + kAssistantPhysicalTensorCount + 2 > 65536)
      throw std::invalid_argument("dense Gemma layout exceeds tensor ID capacity");
    specs_.insert(specs_.end(), kPhysicalTensors.begin() + kTextPhysicalTensorCount,
                  kPhysicalTensors.end());
  }

  std::size_t layer_count() const { return kinds_.size(); }
  bool is_global(std::size_t layer) const { return kinds_.at(layer) == AttentionKind::global; }
  std::size_t cache_slot(std::size_t layer) const { return slots_.at(layer); }
  std::uint32_t local_layers() const { return locals_; }
  std::uint32_t global_layers() const { return globals_; }
  std::size_t text_tensor_count() const { return text_count_; }
  std::size_t final_norm_id() const { return text_count_ - 1; }
  std::size_t vision_begin() const { return text_count_; }
  std::size_t assistant_begin() const { return text_count_ + kVisionPhysicalTensorCount; }
  std::size_t lm_head_id() const { return specs_.size(); }
  std::size_t logical_tensor_count() const { return specs_.size() + 2; }
  const auto& kinds() const { return kinds_; }
  const auto& specs() const { return specs_; }
  const auto& weights() const { return weights_; }
  bool supports_mtp() const { return locals_ > 0 && globals_ > 0; }
  std::size_t last_local_layer() const {
    for (std::size_t i = kinds_.size(); i-- > 0;)
      if (!is_global(i)) return i;
    throw std::invalid_argument("dense Gemma layout has no local layers");
  }
  std::size_t last_global_layer() const {
    for (std::size_t i = kinds_.size(); i-- > 0;)
      if (is_global(i)) return i;
    throw std::invalid_argument("dense Gemma layout has no global layers");
  }
  bool standard() const {
    if (layer_count() != kLayerCount) return false;
    for (std::size_t i = 0; i < layer_count(); ++i)
      if (is_global(i) != is_global_layer(i)) return false;
    return true;
  }

 private:
  std::vector<AttentionKind> kinds_;
  std::vector<std::size_t> slots_;
  std::vector<TensorSpec> specs_;
  std::vector<LayerWeightIds> weights_;
  std::size_t text_count_{};
  std::uint32_t locals_{}, globals_{};
};

inline const Layout& standard_layout() {
  static const Layout layout([] {
    std::vector<AttentionKind> kinds;
    for (std::uint32_t i = 0; i < kLayerCount; ++i) kinds.push_back(attention_kind(i));
    return kinds;
  }());
  return layout;
}

}  // namespace gewell::gemma4_31b
