#include "gewell/models/gemma4/31b/layout.h"
#include "gewell/compact_cache_geometry.h"
#include "../src/models/gemma4/31b/sm120/cache_config.h"

#include <iostream>
#include <stdexcept>

namespace m = gewell::gemma4_31b;
namespace kv = gewell::kv_cache;

void check(bool value) {
  if (!value) throw std::runtime_error("dense layout assertion failed");
}

int main() {
  try {
    const auto& standard = m::standard_layout();
    check(standard.standard() && standard.layer_count() == 60);
    check(standard.supports_mtp() && standard.last_local_layer() == 58 &&
          standard.last_global_layer() == 59);
    check(standard.text_tensor_count() == m::kTextPhysicalTensorCount);
    check(standard.lm_head_id() == m::kLmHeadLogicalId);
    for (std::size_t i = 0; i < m::kPhysicalTensorCount; ++i) {
      const auto& actual = standard.specs()[i];
      const auto& expected = m::kPhysicalTensors[i];
      check(actual.role == expected.role && actual.layer == expected.layer &&
            actual.shape.rank == expected.shape.rank &&
            actual.shape.dimensions == expected.shape.dimensions);
    }
    std::vector<std::vector<bool>> cases{{false}, {true}, {true, false, true, true, false},
                                        std::vector<bool>(72)};
    for (std::size_t i = 0; i < 72; ++i) cases.back()[i] = i % 6 == 5;
    for (const auto& global : cases) {
      std::vector<m::AttentionKind> kinds;
      for (bool value : global) kinds.push_back(value ? m::AttentionKind::global : m::AttentionKind::local);
      const m::Layout layout(kinds);
      const kv::CompactGeometry geometry(global, 16, 4, 5376);
      std::size_t locals = 0, globals = 0, cursor = 1;
      for (std::size_t i = 0; i < global.size(); ++i) {
        const auto slot = global[i] ? globals++ : locals++;
        check(layout.cache_slot(i) == slot && geometry.slot(i) == slot);
        check(geometry.is_global(i) == global[i] && layout.is_global(i) == global[i]);
        const auto& ids = layout.weights()[i];
        check(ids.input_norm == cursor && ids.q_proj == cursor + 1);
        check(layout.specs()[ids.q_proj].shape.dimensions[0] == (global[i] ? 16384 : 8192));
        check(layout.specs()[ids.k_proj].shape.dimensions[0] == (global[i] ? 2048 : 4096));
        check(layout.specs()[ids.layer_scalar].role == m::TensorRole::layer_scalar);
        if (!global[i]) check(layout.specs()[ids.v_proj].role == m::TensorRole::v_proj);
        cursor += global[i] ? 13 : 14;
      }
      check(layout.final_norm_id() == cursor && layout.vision_begin() == cursor + 1);
      check(layout.local_layers() == locals && layout.global_layers() == globals);
      check(layout.supports_mtp() == (locals > 0 && globals > 0));
      if (layout.supports_mtp()) {
        check(!layout.is_global(layout.last_local_layer()));
        check(layout.is_global(layout.last_global_layer()));
        if (global.size() == 72)
          check(layout.last_local_layer() == 70 && layout.last_global_layer() == 71);
      }
      for (auto format : {kv::Format::bf16, kv::Format::fp8}) {
        const auto pool = kv::compact_pool_config(geometry, 1ULL << 30, 0, 64ULL << 20, format, format);
        check(pool.local_bytes_per_token == (locals ? locals * 16 * 2 * kv::row_bytes(256, format) : 1));
        check(pool.global_page_bytes == (globals ? globals * 4 * 256 * kv::row_bytes(640, format, 2) : 256));
        pool.validate();
        const auto slots = m::sm120::hidden_slot_capacity(pool);
        const auto hidden = slots * pool.terminal_hidden_bytes;
        check(hidden < pool.gpu_bytes);
        // Even executions sharing every global page must fit the hidden arena.
        check((pool.gpu_bytes - hidden) / (pool.local_ring_bytes + pool.page_table_bytes) <= slots);
      }
    }
    std::cout << "dense layout and cache geometry: ok\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
