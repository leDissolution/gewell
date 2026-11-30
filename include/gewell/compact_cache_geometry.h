#pragma once
#include "gewell/kv_cache.h"
#include <vector>

namespace gewell::kv_cache {
// Both supported Gemma4 decoders use 256-wide local heads and compact
// [Krot128,V512] global rows. Layer order is independent of cache slot order.
struct CompactGeometry {
  std::uint32_t layers, local_heads, global_heads, hidden_width;
  CompactGeometry(std::vector<bool> global, std::uint32_t local_heads,
                  std::uint32_t global_heads, std::uint32_t hidden_width)
      : layers(global.size()), local_heads(local_heads), global_heads(global_heads),
        hidden_width(hidden_width), global_(std::move(global)) {
    for (bool value : global_) slots_.push_back(value ? globals_++ : locals_++);
  }
  CompactGeometry(std::uint32_t count, std::uint32_t local_heads,
                  std::uint32_t global_heads, std::uint32_t hidden_width)
      : CompactGeometry(periodic(count), local_heads, global_heads, hidden_width) {}
  std::uint32_t global_layers() const { return globals_; }
  std::uint32_t local_layers() const { return locals_; }
  bool is_global(std::size_t layer) const { return global_.at(layer); }
  std::size_t slot(std::size_t layer) const { return slots_.at(layer); }
 private:
  static std::vector<bool> periodic(std::uint32_t count) {
    std::vector<bool> result(count);
    for (std::uint32_t i = 0; i < count; ++i) result[i] = i % 6 == 5;
    return result;
  }
  std::vector<bool> global_;
  std::vector<std::uint32_t> slots_;
  std::uint32_t globals_{}, locals_{};
};
PoolConfig compact_pool_config(CompactGeometry geometry, std::size_t gpu_bytes,
    std::size_t cpu_bytes = 0, std::size_t index_bytes = kDefaultIndexBytes,
    Format local = Format::bf16, Format global = Format::bf16);
}  // namespace gewell::kv_cache
