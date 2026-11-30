#include "kv_storage.cuh"
#include "gewell/mtp_target.h"

#include "gewell/bf16_primitives.h"
#include "cuda.cuh"

#include <algorithm>
#include <stdexcept>

namespace gewell::mtp_target {
namespace {
namespace m = gemma4_31b;
namespace p = bf16_primitives;
using namespace mtp_cuda;

std::uint32_t valid_rows(std::uint32_t rows) {
  if (!rows || rows > kMaxVerifierRows)
    throw std::invalid_argument("MTP verification rows exceed the verifier row limit");
  return rows;
}

__global__ void commit_local(const BFloat16* key, const BFloat16* value,
                             kv_cache::DeviceView cache, std::uint32_t base,
                             std::uint32_t source_rows, std::uint32_t count) {
  if (cache.format == kv_cache::Format::fp8) {
    const unsigned head = blockIdx.x % 16, row = blockIdx.x / 16;
    if (row >= count || row + 1024 < count) return;
    const unsigned position = base + row;
    const auto* source_key = key + (std::size_t(head) * source_rows + row) * 256;
    const auto* source_value = value + (std::size_t(row) * 16 + head) * 256;
    const auto index = std::size_t(head) * 1024 + position % 1024;
    kv_storage::store_separate<256>(
        kv_storage::row(cache.key, index, 256, cache.format),
        kv_storage::row(cache.value, index, 256, cache.format), source_key, source_value);
    return;
  }

  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(count) * 4096) return;
  const auto d = i % 256, head = (i / 256) % 16, row = i / 4096;
  if (row + 1024 < count) return;  // Only the final writer to each ring slot commits.
  const auto dest = (head * 1024 + (base + row) % 1024) * 256 + d;
  cache.key[dest] = key[(head * source_rows + row) * 256 + d];
  cache.value[dest] = value[i];
}

__global__ void commit_global(const BFloat16* key, const BFloat16* value,
                              kv_cache::DeviceView cache, std::uint32_t base,
                              std::uint32_t source_rows, std::uint32_t count) {
  if (cache.format == kv_cache::Format::fp8) {
    const unsigned head = blockIdx.x % 4, row = blockIdx.x / 4;
    if (row >= count) return;
    const unsigned position = base + row;
    const auto* source_key = key + (std::size_t(head) * source_rows + row) * 512;
    const auto* source_value = value + (std::size_t(row) * 4 + head) * 512;
    auto* dest = cache.page_pool ? compact_global_cache::paged_row(
        cache.page_pool, cache.page_offsets, cache.page_tokens,
        cache.layer_offset_elements, head, position, cache.format)
        : kv_storage::row(cache.key, std::size_t(head) * cache.capacity + position,
                           640, cache.format, 2);
    kv_storage::store_compact(dest, source_key, source_value);
    return;
  }

  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(count) * 4 * 640) return;
  const auto d = i % 640, head = (i / 640) % 4, row = i / (640 * 4),
             position = base + row;
  BFloat16* dest =
      cache.page_pool
          ? compact_global_cache::paged_row(
                cache.page_pool, cache.page_offsets, cache.page_tokens,
                cache.layer_offset_elements, head, position)
          : cache.key + (head * cache.capacity + position) * 640;
  if (d < 128) {
    const auto kd = d < 64 ? d : d + 192;
    dest[d] = key[(head * source_rows + row) * 512 + kd];
  } else
    dest[d] = value[(row * 4 + head) * 512 + d - 128];
}

constexpr unsigned kCommitBatchEntries = 32;
struct CommitJob {
  const BFloat16* key{};
  const BFloat16* value{};
  kv_cache::DeviceView cache{};
  std::uint32_t base{}, source_rows{}, count{};
};
struct CommitBatch { CommitJob jobs[kCommitBatchEntries]; };

__global__ void commit_local_batch(const __grid_constant__ CommitBatch batch) {
  const auto& job = batch.jobs[blockIdx.y];

  if (job.cache.format == kv_cache::Format::fp8) {
    const unsigned head = blockIdx.x % 16, row = blockIdx.x / 16;
    if (row >= job.count || row + 1024 < job.count) return;
    const unsigned position = job.base + row;
    const auto* source_key = job.key + (std::size_t(head) * job.source_rows + row) * 256;
    const auto* source_value = job.value + (std::size_t(row) * 16 + head) * 256;
    const auto index = std::size_t(head) * 1024 + position % 1024;
    kv_storage::store_separate<256>(
        kv_storage::row(job.cache.key, index, 256, job.cache.format),
        kv_storage::row(job.cache.value, index, 256, job.cache.format), source_key, source_value);
    return;
  }
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(job.count) * 4096) return;
  const auto d = i % 256, head = (i / 256) % 16, row = i / 4096;
  if (row + 1024 < job.count) return;
  const auto dest = (head * 1024 + (job.base + row) % 1024) * 256 + d;
  job.cache.key[dest] =
      job.key[(head * job.source_rows + row) * 256 + d];
  job.cache.value[dest] = job.value[i];
}

__global__ void commit_global_batch(const __grid_constant__ CommitBatch batch) {
  const auto& job = batch.jobs[blockIdx.y];

  if (job.cache.format == kv_cache::Format::fp8) {
    const unsigned head = blockIdx.x % 4, row = blockIdx.x / 4;
    if (row >= job.count) return;
    const unsigned position = job.base + row;
    const auto* source_key = job.key + (std::size_t(head) * job.source_rows + row) * 512;
    const auto* source_value = job.value + (std::size_t(row) * 4 + head) * 512;
    auto* dest = job.cache.page_pool ? compact_global_cache::paged_row(
        job.cache.page_pool, job.cache.page_offsets, job.cache.page_tokens,
        job.cache.layer_offset_elements, head, position, job.cache.format)
        : kv_storage::row(job.cache.key, std::size_t(head) * job.cache.capacity + position,
                           640, job.cache.format, 2);
    kv_storage::store_compact(dest, source_key, source_value);
    return;
  }
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(job.count) * 4 * 640) return;
  const auto d = i % 640, head = (i / 640) % 4, row = i / (640 * 4),
             position = job.base + row;
  BFloat16* dest =
      job.cache.page_pool
          ? compact_global_cache::paged_row(
                job.cache.page_pool, job.cache.page_offsets,
                job.cache.page_tokens, job.cache.layer_offset_elements,
                head, position)
          : job.cache.key +
                (head * job.cache.capacity + position) * 640;
  if (d < 128) {
    const auto kd = d < 64 ? d : d + 192;
    dest[d] = job.key[(head * job.source_rows + row) * 512 + kd];
  } else {
    dest[d] = job.value[(row * 4 + head) * 512 + d - 128];
  }
}

void validate_commit(const Caches& caches, std::uint32_t base,
                     std::uint32_t source_rows,
                     std::uint32_t capacity_rows, const void* staging,
                     std::size_t staging_size, std::uint32_t count,
                     const m::Layout& layout) {
  valid_rows(source_rows);
  valid_rows(capacity_rows);
  if (!staging || !count || count > source_rows ||
      source_rows > capacity_rows ||
      caches.size() != layout.layer_count() ||
      staging_size < Verifier::staging_bytes(capacity_rows, layout) ||
      std::uint64_t(base) + count > p::kMaxContextTokenCount)
    throw std::invalid_argument("MTP staged commit outside capacity");
  const std::uint64_t end = std::uint64_t(base) + count;
  for (std::uint32_t i = 0; i < layout.layer_count(); ++i) {
    const auto& cache = caches[i];
    if (!layout.is_global(i)) {
      if (!cache.key || !cache.value || cache.capacity != 1024)
        throw std::invalid_argument(
            "MTP local commit requires separate 1024-row rings");
    } else if (cache.page_pool) {
      const std::size_t layer_elements = 4 * 256 * kv_cache::row_words(640, cache.format, 2);
      if (!cache.page_offsets || cache.page_tokens != 256 ||
          (end + 255) / 256 > cache.page_count ||
          cache.layer_offset_elements > cache.page_stride_elements ||
          layer_elements >
              cache.page_stride_elements - cache.layer_offset_elements)
        throw std::invalid_argument(
            "MTP paged commit does not cover accepted rows");
    } else if (!cache.key || end > cache.capacity) {
      throw std::invalid_argument(
          "MTP contiguous commit does not cover accepted rows");
    }
  }
}
}  // namespace

std::size_t Verifier::staging_bytes(std::uint32_t rows,
                                    std::uint32_t local_layers,
                                    std::uint32_t global_layers) {
  valid_rows(rows);
  return std::size_t(rows) * 2 *
         (std::size_t(local_layers) * 4096 + std::size_t(global_layers) * 2048) *
         sizeof(BFloat16);
}

std::size_t Verifier::staging_bytes(std::uint32_t rows, const m::Layout& layout) {
  return staging_bytes(rows, layout.local_layers(), layout.global_layers());
}

void commit_staged_rows(const Caches& caches, std::uint32_t base,
                         std::uint32_t source_rows,
                         std::uint32_t capacity_rows, const void* staging,
                         std::size_t staging_size, std::uint32_t count,
                         cudaStream_t stream, const m::Layout& layout) {
  validate_commit(caches, base, source_rows, capacity_rows, staging,
                  staging_size, count, layout);
  const auto* staged = static_cast<const BFloat16*>(staging);
  std::size_t offset = 0;
  for (std::uint32_t i = 0; i < layout.layer_count(); ++i) {
    const bool global = layout.is_global(i);
    const auto elements = global ? 2048 : 4096;
    const auto* key = staged + offset;
    const auto* value = key + std::size_t(capacity_rows) * elements;
    if (global)
      commit_global<<<(std::size_t(count) * 2560 + 255) / 256, 256, 0, stream>>>(
          key, value, caches[i], base, source_rows, count);
    else
      commit_local<<<(std::size_t(count) * 4096 + 255) / 256, 256, 0, stream>>>(
          key, value, caches[i], base, source_rows, count);
    check(cudaGetLastError(), "MTP accepted KV commit");
    offset += 2 * std::size_t(capacity_rows) * elements;
  }
}

void commit_staged_rows_batch(const std::vector<CommitInput>& inputs,
                              cudaStream_t stream, const m::Layout& layout) {
  if (inputs.empty())
    throw std::invalid_argument("MTP staged commit batch is empty");
  for (const auto& input : inputs) {
    if (!input.caches)
      throw std::invalid_argument("MTP staged commit has null caches");
    validate_commit(*input.caches, input.base_position, input.source_rows,
                    input.capacity_rows, input.staging, input.staging_size,
                    input.commit_rows, layout);
  }

  std::vector<std::size_t> offsets(inputs.size());
  for (std::uint32_t layer = 0; layer < layout.layer_count(); ++layer) {
    const bool global = layout.is_global(layer);
    const std::size_t elements = global ? 2048 : 4096;
    for (std::size_t first = 0; first < inputs.size();
         first += kCommitBatchEntries) {
      const auto count = static_cast<unsigned>(std::min<std::size_t>(
          kCommitBatchEntries, inputs.size() - first));
      CommitBatch batch{};
      std::uint32_t max_rows = 0;
      for (unsigned i = 0; i < count; ++i) {
        const auto index = first + i;
        const auto& input = inputs[index];
        const auto* key = static_cast<const BFloat16*>(input.staging) +
                          offsets[index];
        batch.jobs[i] = {
            key,
            key + std::size_t(input.capacity_rows) * elements,
            (*input.caches)[layer],
            input.base_position,
            input.source_rows,
            input.commit_rows,
        };
        max_rows = std::max(max_rows, input.commit_rows);
      }
      const auto blocks = static_cast<unsigned>(
          (std::size_t(max_rows) * (global ? 2560 : 4096) + 255) / 256);
      if (global)
        commit_global_batch<<<dim3(blocks, count), 256, 0, stream>>>(batch);
      else
        commit_local_batch<<<dim3(blocks, count), 256, 0, stream>>>(batch);
      check(cudaGetLastError(), "MTP accepted KV batch commit");
    }
    for (std::size_t i = 0; i < inputs.size(); ++i)
      offsets[i] += 2 * std::size_t(inputs[i].capacity_rows) * elements;
  }
}

}  // namespace gewell::mtp_target
