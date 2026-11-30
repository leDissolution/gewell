#pragma once

#include "gewell/compact_cache_geometry.h"
#include "gewell/models/gemma4/31b/layout.h"

namespace gewell::gemma4_31b::sm120 {

inline const kv_cache::CompactGeometry kCacheGeometry{
    gemma4_31b::kLayerCount, gemma4_31b::kLocalKvHeadCount,
    gemma4_31b::kGlobalKvHeadCount, gemma4_31b::kHiddenSize};

inline kv_cache::CompactGeometry cache_geometry(const gemma4_31b::Layout& layout) {
  std::vector<bool> global;
  for (std::size_t i = 0; i < layout.layer_count(); ++i) global.push_back(layout.is_global(i));
  return {std::move(global), gemma4_31b::kLocalKvHeadCount,
          gemma4_31b::kGlobalKvHeadCount, gemma4_31b::kHiddenSize};
}

inline std::size_t hidden_slot_capacity(const kv_cache::PoolConfig& config) {
  // Every execution owns a ring and page table, but may share global pages.
  // Reserve enough terminal slots for all executions the remaining KV budget
  // can admit, including when the local ring is only a placeholder.
  const auto bytes = config.local_ring_bytes + config.page_table_bytes +
                     config.terminal_hidden_bytes;
  return config.gpu_bytes / bytes + (config.gpu_bytes % bytes != 0);
}

inline constexpr std::uint32_t kGlobalPageTokens = 256;
inline constexpr std::uint32_t kLocalWindowTokens = 1'024;
inline constexpr std::uint32_t kMaximumContextTokens = 262'144;

// The ledger accounts for these explicit physical sizes without model knowledge.
kv_cache::PoolConfig compact_pool_config(
    std::size_t gpu_bytes, std::size_t cpu_bytes = 0,
    std::size_t index_bytes = kv_cache::kDefaultIndexBytes,
    kv_cache::Format local = kv_cache::Format::bf16,
    kv_cache::Format global = kv_cache::Format::bf16);

}  // namespace gewell::gemma4_31b::sm120
