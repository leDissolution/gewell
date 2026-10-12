#include "mtp_staging.cuh"
#include "kv_write.cuh"
#include "cuda_memory.cuh"
#include "gewell/models/gemma4/26b_a4b/model.h"
#include <cstdint>
#include <stdexcept>

namespace gewell::gemma4_26b_a4b::sm120 {
namespace {
using B = __nv_bfloat16;
constexpr std::size_t layer_width(unsigned layer) {
  return is_global_layer(layer) ? kGlobalKvHeadCount * kGlobalHeadSize
                               : kLocalKvHeadCount * kLocalHeadSize;
}
B* layer_key(const MtpStaging& staging, unsigned layer) {
  std::size_t offset = 0;
  for (unsigned l = 0; l < layer; ++l) offset += 2 * layer_width(l);
  return staging.data + offset * staging.capacity_rows;
}

constexpr unsigned kStageTiles = 64;
struct StageTile {
  const uint4 *key, *value;
  uint4 *key_destination, *value_destination;
  unsigned end;
};
struct StageBatch { StageTile tiles[kStageTiles]; };
// One block per row; blockIdx.y selects K or V. Vectors is the row width in uint4.
template <unsigned Vectors>
__global__ void stage_rows(const __grid_constant__ StageBatch batch) {
  unsigned index = 0;
  while (blockIdx.x >= batch.tiles[index].end) ++index;
  const auto& tile = batch.tiles[index];
  const auto row = blockIdx.x - (index ? batch.tiles[index - 1].end : 0);
  const auto offset = std::size_t(row) * Vectors + threadIdx.x;
  if (blockIdx.y) tile.value_destination[offset] = tile.value[offset];
  else tile.key_destination[offset] = tile.key[offset];
}
}  // namespace

std::size_t mtp_staging_bytes(unsigned rows) {
  if (!rows) throw std::invalid_argument("26B MTP staging capacity must be positive");
  return std::size_t(rows) * 2 * sizeof(B) *
      (kLocalLayerCount * kLocalKvHeadCount * kLocalHeadSize +
       kGlobalLayerCount * kGlobalKvHeadCount * kGlobalHeadSize);
}
void validate_mtp_staging(const MtpStaging& staging, unsigned rows) {
  const auto required = mtp_staging_bytes(staging.capacity_rows);
  if (!staging.data || !rows || rows > staging.capacity_rows || staging.bytes < required)
    throw std::invalid_argument("26B MTP staging does not cover verifier rows");
}
void stage_mtp_layer(const std::vector<MtpStageInput>& inputs, unsigned layer,
                     cudaStream_t stream) {
  if (layer >= kLayerCount) throw std::invalid_argument("26B MTP invalid layer");
  for (const auto& input : inputs) {
    validate_mtp_staging(input.staging, input.rows);
    if (!input.key || !input.value) throw std::invalid_argument("26B MTP invalid layer KV input");
    if ((reinterpret_cast<std::uintptr_t>(input.staging.data) | reinterpret_cast<std::uintptr_t>(input.key) |
         reinterpret_cast<std::uintptr_t>(input.value)) % alignof(uint4))
      throw std::invalid_argument("26B MTP staging requires 16-byte aligned K/V");
  }
  const auto width = layer_width(layer);
  StageBatch batch{};
  unsigned count = 0, rows = 0;
  const auto flush = [&] {
    if (!count) return;
    if (is_global_layer(layer))
      stage_rows<kGlobalKvHeadCount * kGlobalHeadSize * sizeof(B) / sizeof(uint4)>
          <<<dim3(rows, 2), kGlobalKvHeadCount * kGlobalHeadSize * sizeof(B) / sizeof(uint4), 0, stream>>>(batch);
    else
      stage_rows<kLocalKvHeadCount * kLocalHeadSize * sizeof(B) / sizeof(uint4)>
          <<<dim3(rows, 2), kLocalKvHeadCount * kLocalHeadSize * sizeof(B) / sizeof(uint4), 0, stream>>>(batch);
    cuda_detail::check_cuda(cudaGetLastError(), "stage 26B MTP K/V");
    count = rows = 0;
  };
  for (const auto& input : inputs) {
    auto* key = layer_key(input.staging, layer);
    rows += input.rows;
    batch.tiles[count++] = {reinterpret_cast<const uint4*>(input.key),
        reinterpret_cast<const uint4*>(input.value), reinterpret_cast<uint4*>(key),
        reinterpret_cast<uint4*>(key + input.staging.capacity_rows * width), rows};
    if (count == kStageTiles) flush();
  }
  flush();
}
void commit_mtp_rows(const std::vector<MtpCommit>& inputs, cudaStream_t stream) {
  if (inputs.empty()) throw std::invalid_argument("26B MTP empty commit batch");
  for (const auto& input : inputs) {
    validate_mtp_staging(input.staging, input.source_rows);
    if (input.accepted_rows > input.source_rows ||
        std::uint64_t(input.position) + input.source_rows > kMaxPositions)
      throw std::invalid_argument("26B MTP invalid accepted prefix");
    if (!input.accepted_rows) continue;
    for (unsigned l = 0; l < kLayerCount; ++l)
      validate_cache_view(input.cache[l], is_global_layer(l), input.position + input.accepted_rows);
  }
  std::vector<CacheWriteInput> writes;
  writes.reserve(inputs.size());
  for (unsigned l = 0; l < kLayerCount; ++l) {
    writes.clear();
    for (const auto& input : inputs) {
      if (!input.accepted_rows) continue;
      const auto* key = layer_key(input.staging, l);
      writes.push_back({key, key + input.staging.capacity_rows * layer_width(l), input.cache[l],
          input.position, input.accepted_rows});
    }
    write_cache_batch(writes, is_global_layer(l), stream);
  }
}
}  // namespace gewell::gemma4_26b_a4b::sm120
