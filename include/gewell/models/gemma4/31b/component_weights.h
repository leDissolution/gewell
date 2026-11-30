#pragma once
#include "gewell/component_weights.h"

namespace gewell::gemma4_31b {
enum class Component { assistant, vision };
inline constexpr const char* kAssistantW8Format = "gewell-mtp-assistant-h256-w8-v1";
inline constexpr const char* kVisionW8Format = "gewell-vision-h128-w8-v1";
inline constexpr std::uint32_t kVisionMlpPaddedSize = 4352;
std::vector<component::TensorSpec> component_specs(Component kind);
std::vector<component::TensorSpec> assistant_w8_specs();
std::vector<component::TensorSpec> vision_w8_specs();
}  // namespace gewell::gemma4_31b
