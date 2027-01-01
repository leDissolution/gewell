#pragma once

#include "gewell/bf16_primitives.h"
#include "gewell/models/gemma4/31b/model.h"
#include <cuda_bf16.h>

#include <cmath>
#include <cstddef>

namespace gewell::mtp_target::detail {
using BFloat16 = __nv_bfloat16;

// Each thread keeps eight contiguous residual values in registers across the
// two normalizations; rows, branches and weights must be 16-byte aligned.
// BF16 rounding boundaries match the separate primitives; the FP32 reduction
// order differs.
constexpr unsigned kHidden = gemma4_31b::kHiddenSize;
constexpr unsigned kNormValues = 8;
constexpr unsigned kNormThreads = kHidden / kNormValues;
constexpr unsigned kNormWarps = kNormThreads / 32;
static_assert(kHidden % kNormValues == 0 && kNormThreads % 32 == 0 && kNormWarps <= 32);

__device__ inline float inverse_rms(const float (&values)[kNormValues], float* sums) {
  float sum = 0.0F;
#pragma unroll
  for (unsigned i = 0; i < kNormValues; ++i) sum += values[i] * values[i];
#pragma unroll
  for (unsigned offset = 16; offset; offset /= 2) sum += __shfl_xor_sync(~0U, sum, offset);
  if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = sum;
  __syncthreads();
  const unsigned lane = threadIdx.x % 32;
  float total = lane < kNormWarps ? sums[lane] : 0.0F;
#pragma unroll
  for (unsigned offset = 16; offset; offset /= 2) total += __shfl_xor_sync(~0U, total, offset);
  __syncthreads();  // All threads consume sums before another reduction.
  return powf(total / float(kHidden) + 1e-6F, -0.5F);
}

__device__ inline void load8(const BFloat16* source, float (&values)[kNormValues]) {
  const uint4 packed = *reinterpret_cast<const uint4*>(source);
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
  for (unsigned i = 0; i < kNormValues / 2; ++i) {
    const float2 pair = __bfloat1622float2(pairs[i]);
    values[2 * i] = pair.x;
    values[2 * i + 1] = pair.y;
  }
}

__device__ inline void store8(BFloat16* destination, const BFloat16 (&values)[kNormValues]) {
  uint4 packed;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
  for (unsigned i = 0; i < kNormValues / 2; ++i)
    pairs[i] = __halves2bfloat162(values[2 * i], values[2 * i + 1]);
  *reinterpret_cast<uint4*>(destination) = packed;
}

// The verifier uses disjoint h0/h1/h2 slices and read-only model weights.
// Expose that contract so stores to branch cannot serialize later input loads.
template <bool Scale, bool Steered = false>
__global__ void __launch_bounds__(kNormThreads) residual_norm(
    BFloat16* __restrict__ branch, const BFloat16* __restrict__ post_weight,
    const BFloat16* __restrict__ residual, const BFloat16* __restrict__ scalar,
    const BFloat16* __restrict__ next_weight, BFloat16* __restrict__ normalized,
    const bf16_primitives::RowSteering* row_steering = nullptr) {
  __shared__ float sums[kNormWarps];
  const std::size_t offset = std::size_t(blockIdx.x) * kHidden + threadIdx.x * kNormValues;
  const unsigned d = threadIdx.x * kNormValues;
  float values[kNormValues], post[kNormValues], base[kNormValues];
  load8(branch + offset, values);
  load8(post_weight + d, post);
  load8(residual + offset, base);
  const float scale = Scale ? __bfloat162float(*scalar) : 1.0F;
  const float post_inverse = inverse_rms(values, sums);
  BFloat16 updated[kNormValues];
#pragma unroll
  for (unsigned i = 0; i < kNormValues; ++i) {
    const BFloat16 normalized_branch = __float2bfloat16_rn(values[i] * post_inverse * post[i]);
    BFloat16 value = __float2bfloat16_rn(base[i] + __bfloat162float(normalized_branch));
    if constexpr (Scale) value = __float2bfloat16_rn(__bfloat162float(value) * scale);
    updated[i] = value;
    values[i] = __bfloat162float(value);
  }
  if constexpr (Steered) {
    const auto steering = row_steering[blockIdx.x];
    if (steering.count) {
      for (std::uint32_t t = 0; t < steering.count; ++t) {
        float delta[kNormValues];
        load8(steering.vectors[t] + d, delta);
        const float s = steering.scales[t];
#pragma unroll
        for (unsigned i = 0; i < kNormValues; ++i) values[i] += s * delta[i];
      }
#pragma unroll
      for (unsigned i = 0; i < kNormValues; ++i) {
        updated[i] = __float2bfloat16_rn(values[i]);
        values[i] = __bfloat162float(updated[i]);
      }
    }
  }
  store8(branch + offset, updated);
  float next[kNormValues];
  load8(next_weight + d, next);
  const float next_inverse = inverse_rms(values, sums);
  BFloat16 output[kNormValues];
#pragma unroll
  for (unsigned i = 0; i < kNormValues; ++i)
    output[i] = __float2bfloat16_rn(values[i] * next_inverse * next[i]);
  store8(normalized + offset, output);
}

}  // namespace gewell::mtp_target::detail
