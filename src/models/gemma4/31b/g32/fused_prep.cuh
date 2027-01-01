#pragma once

#include "gewell/bf16_primitives.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace gewell::gemma4_31b::g32 {

using BF16 = __nv_bfloat16;

__device__ __forceinline__ float exact_tree_sum_256(float sum, float* sums) {
  const int t = threadIdx.x;
  sums[t] = sum;
  __syncthreads();
  if (t < 128) sums[t] += sums[t + 128];
  __syncthreads();
  if (t < 64) sums[t] += sums[t + 64];
  __syncthreads();
  if (t < 32) {
    float s = sums[t] + sums[t + 32];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      s += __shfl_down_sync(0xffffffffu, s, offset);
    if (!t) sums[0] = s;
  }
  __syncthreads();
  return sums[0];
}

__device__ __forceinline__ float block_max_256(float maximum, float* warp_max) {
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  #pragma unroll
  for (int step = 16; step; step >>= 1)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, step));
  if (!lane) warp_max[warp] = maximum;
  __syncthreads();
  if (warp == 0) {
    float wm = lane < 8 ? warp_max[lane] : 0.f;
    #pragma unroll
    for (int step = 4; step; step >>= 1)
      wm = fmaxf(wm, __shfl_down_sync(0xffffffffu, wm, step));
    if (!lane) warp_max[0] = wm;
  }
  __syncthreads();
  return warp_max[0];
}

__device__ __forceinline__ float rotate256_block(float v, float* smem) {
  const int t = threadIdx.x;
  const int lane = t & 31;
  {
    const int digit = lane & 3;
    const int base = lane - digit;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float s = __shfl_sync(0xffffffffu, v, base + j);
      sum += (j == 3 - digit ? -s : s);
    }
    v = __fmul_rn(sum, .5f);
  }
  {
    const int digit = (lane >> 2) & 3;
    const int base = lane - digit * 4;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float s = __shfl_sync(0xffffffffu, v, base + j * 4);
      sum += (j == 3 - digit ? -s : s);
    }
    v = __fmul_rn(sum, .5f);
  }
  smem[t] = v;
  __syncthreads();
  {
    const int digit = (t >> 4) & 3;
    const int base = t - digit * 16;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      sum += (j == 3 - digit ? -smem[base + j * 16] : smem[base + j * 16]);
    __syncthreads();
    smem[t] = __fmul_rn(sum, .5f);
    __syncthreads();
  }
  {
    const int digit = (t >> 6) & 3;
    const int base = t - digit * 64;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      sum += (j == 3 - digit ? -smem[base + j * 64] : smem[base + j * 64]);
    __syncthreads();
    return __fmul_rn(sum, .5f);
  }
}

__device__ __forceinline__ signed char quantize_elem_a8(float xf, float scale, float inv_scale,
                                                        bool fast_ok) {
  int qi;
  if (fast_ok) {
    const float qf = __fmul_rn(xf, inv_scale);
    const float qr = rintf(qf);
    if (fabsf(qf) <= 128.f && fabsf(qf - qr) <= 0.4999f) qi = static_cast<int>(qr);
    else qi = __double2int_rn(double(xf) / double(scale));
  } else {
    qi = __double2int_rn(double(xf) / double(scale));
  }
  return static_cast<signed char>(max(-127, min(127, qi)));
}

__device__ __forceinline__ float gelu_tanh_mul_bf16(float gate, float up) {
  const float cube = gate * gate * gate;
  const float inner = 0.7978845608028654F * (gate + 0.044715F * cube);
  const float activated = 0.5F * gate * (1.0F + tanhf(inner));
  const auto rounded = __float2bfloat16_rn(activated);
  return __bfloat162float(__float2bfloat16_rn(__bfloat162float(rounded) * up));
}

template<bool ApplyGelu>
__global__ void rotate256_max_kernel(
    const BF16* __restrict__ in0, const BF16* __restrict__ in1,
    BF16* __restrict__ rotated, unsigned* __restrict__ row_max_bits, int k) {
  __shared__ float smem[256];
  const int t = threadIdx.x;
  const int row = blockIdx.y;
  const int blk = blockIdx.x;
  const std::size_t off = std::size_t(row) * k + std::size_t(blk) * 256 + t;
  const float v = ApplyGelu
      ? gelu_tanh_mul_bf16(__bfloat162float(in0[off]), __bfloat162float(in1[off]))
      : __bfloat162float(in0[off]);
  const BF16 rot = __float2bfloat16_rn(rotate256_block(v, smem));
  rotated[off] = rot;
  const float bmax = block_max_256(fabsf(__bfloat162float(rot)), smem);
  if (!t && bmax > 0.f) atomicMax(row_max_bits + row, __float_as_uint(bmax));
}

static __global__ void quantize_from_max_kernel(
    const BF16* __restrict__ rotated, const unsigned* __restrict__ row_max_bits,
    unsigned* __restrict__ next_max_bits, unsigned max_stride,
    signed char* __restrict__ codes, float* __restrict__ scales, int k) {
  const int row = blockIdx.y;
  const int t = threadIdx.x;
  const float row_max = __uint_as_float(row_max_bits[row]);
  const float scale = row_max == 0.f ? 1.f
      : fmaxf(float(double(row_max) / 127.0), __int_as_float(1));
  if (blockIdx.x == 0 && t == 0) scales[row] = scale;
  if (blockIdx.x == 0 && row == 0) {
    for (unsigned r = t; r < max_stride; r += 256) next_max_bits[r] = 0;
  }
  const float inv_scale = __fdiv_rn(1.f, scale);
  const bool fast_ok = isfinite(inv_scale) && inv_scale > 0.f;

  const auto* r4 = reinterpret_cast<const uint4*>(rotated + std::size_t(row) * k);
  auto* q2 = reinterpret_cast<uint2*>(codes + std::size_t(row) * k);
  const int n8 = k >> 3;
  const int j = blockIdx.x * 256 + t;
  if (j < n8) {
    const uint4 v = r4[j];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    signed char out8[8];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float2 f = __bfloat1622float2(p[u]);
      out8[2 * u] = quantize_elem_a8(f.x, scale, inv_scale, fast_ok);
      out8[2 * u + 1] = quantize_elem_a8(f.y, scale, inv_scale, fast_ok);
    }
    q2[j] = *reinterpret_cast<const uint2*>(out8);
  }
}

template<bool EmitQuantized>
__global__ void fused_rms_prep_5376_kernel(
    const BF16* __restrict__ input, const BF16* __restrict__ weight,
    BF16* __restrict__ norm_out, signed char* __restrict__ codes,
    float* __restrict__ scales) {
  constexpr int K = 5376;
  constexpr int CHUNKS = K / 256;
  __shared__ float smem[256];
  const int t = threadIdx.x;
  const std::size_t row_off = std::size_t(blockIdx.x) * K;
  const BF16* in_row = input + row_off;

  float vals[CHUNKS];
  float sum = 0.f;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const float v = __bfloat162float(in_row[j * 256 + t]);
    vals[j] = v;
    sum += v * v;
  }
  const float inv_rms = powf(exact_tree_sum_256(sum, smem) / static_cast<float>(K) + 1.0e-6f, -0.5f);

  if constexpr (EmitQuantized) {
    float maximum = 0.f;
    #pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
      const int idx = j * 256 + t;
      const BF16 normed = __float2bfloat16_rn((vals[j] * inv_rms) * __bfloat162float(weight[idx]));
      const BF16 rot = __float2bfloat16_rn(rotate256_block(__bfloat162float(normed), smem));
      const float rf = __bfloat162float(rot);
      vals[j] = rf;
      maximum = fmaxf(maximum, fabsf(rf));
    }
    const float row_max = block_max_256(maximum, smem);
    const float scale = row_max == 0.f ? 1.f
        : fmaxf(float(double(row_max) / 127.0), __int_as_float(1));
    if (!t) scales[blockIdx.x] = scale;
    const float inv_scale = __fdiv_rn(1.f, scale);
    const bool fast_ok = isfinite(inv_scale) && inv_scale > 0.f;
    signed char* out_q = codes + row_off;
    #pragma unroll
    for (int j = 0; j < CHUNKS; ++j)
      out_q[j * 256 + t] = quantize_elem_a8(vals[j], scale, inv_scale, fast_ok);
  } else {
    BF16* n_row = norm_out + row_off;
    #pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
      const int idx = j * 256 + t;
      n_row[idx] = __float2bfloat16_rn((vals[j] * inv_rms) * __bfloat162float(weight[idx]));
    }
  }
}

template<bool Feedforward, bool EmitQuantized, bool Steered = false>
__global__ void fused_residual_norm_prep_5376_kernel(
    BF16* __restrict__ branch_state, const BF16* __restrict__ post_weight,
    const BF16* __restrict__ residual, const BF16* __restrict__ scalar,
    const BF16* __restrict__ next_weight, BF16* __restrict__ norm_out,
    signed char* __restrict__ codes, float* __restrict__ scales,
    const bf16_primitives::RowSteering* row_steering = nullptr) {
  constexpr int K = 5376;
  constexpr int CHUNKS = K / 256;
  __shared__ float smem[256];
  const int t = threadIdx.x;
  const std::size_t row_off = std::size_t(blockIdx.x) * K;
  BF16* b_row = branch_state + row_off;
  const BF16* r_row = residual + row_off;
  bf16_primitives::RowSteering steering{};
  if constexpr (Steered) {
    steering = row_steering[blockIdx.x];
  }

  float vals[CHUNKS];
  float sum1 = 0.f;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const float v = __bfloat162float(b_row[j * 256 + t]);
    vals[j] = v;
    sum1 += v * v;
  }
  const float inv_rms1 = powf(exact_tree_sum_256(sum1, smem) / static_cast<float>(K) + 1.0e-6f, -0.5f);
  const float layer_scale = Feedforward ? __bfloat162float(scalar[0]) : 1.f;

  float sum2 = 0.f;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const int idx = j * 256 + t;
    const BF16 post = __float2bfloat16_rn((vals[j] * inv_rms1) * __bfloat162float(post_weight[idx]));
    BF16 state = __float2bfloat16_rn(__bfloat162float(r_row[idx]) + __bfloat162float(post));
    if constexpr (Feedforward)
      state = __float2bfloat16_rn(__bfloat162float(state) * layer_scale);
    if constexpr (Steered) {
      if (steering.count) {
        float acc = __bfloat162float(state);
        for (std::uint32_t k = 0; k < steering.count; ++k) {
          acc += steering.scales[k] * __bfloat162float(steering.vectors[k][idx]);
        }
        state = __float2bfloat16_rn(acc);
      }
    }
    b_row[idx] = state;
    const float sf = __bfloat162float(state);
    vals[j] = sf;
    sum2 += sf * sf;
  }
  const float inv_rms2 = powf(exact_tree_sum_256(sum2, smem) / static_cast<float>(K) + 1.0e-6f, -0.5f);

  if constexpr (EmitQuantized) {
    float maximum = 0.f;
    #pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
      const int idx = j * 256 + t;
      const BF16 normed = __float2bfloat16_rn((vals[j] * inv_rms2) * __bfloat162float(next_weight[idx]));
      const BF16 rot = __float2bfloat16_rn(rotate256_block(__bfloat162float(normed), smem));
      const float rf = __bfloat162float(rot);
      vals[j] = rf;
      maximum = fmaxf(maximum, fabsf(rf));
    }
    const float row_max = block_max_256(maximum, smem);
    const float scale = row_max == 0.f ? 1.f
        : fmaxf(float(double(row_max) / 127.0), __int_as_float(1));
    if (!t) scales[blockIdx.x] = scale;
    const float inv_scale = __fdiv_rn(1.f, scale);
    const bool fast_ok = isfinite(inv_scale) && inv_scale > 0.f;
    signed char* out_q = codes + row_off;
    #pragma unroll
    for (int j = 0; j < CHUNKS; ++j)
      out_q[j * 256 + t] = quantize_elem_a8(vals[j], scale, inv_scale, fast_ok);
  } else {
    BF16* n_row = norm_out + row_off;
    #pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
      const int idx = j * 256 + t;
      n_row[idx] = __float2bfloat16_rn((vals[j] * inv_rms2) * __bfloat162float(next_weight[idx]));
    }
  }
}

inline void parallel_rotate_quantize(const BF16* in0, const BF16* in1, bool apply_gelu,
    BF16* rotated, unsigned* max_buf, unsigned& max_slot, unsigned max_stride,
    signed char* codes, float* scales, unsigned rows, unsigned k, cudaStream_t stream) {
  unsigned* cur_max = max_buf + std::size_t(max_slot) * max_stride;
  unsigned* nxt_max = max_buf + std::size_t(1U - max_slot) * max_stride;
  max_slot ^= 1U;
  const dim3 rot_grid(k / 256, rows);
  if (apply_gelu) {
    rotate256_max_kernel<true><<<rot_grid, 256, 0, stream>>>(in0, in1, rotated, cur_max, k);
  } else {
    rotate256_max_kernel<false><<<rot_grid, 256, 0, stream>>>(in0, nullptr, rotated, cur_max, k);
  }
  const unsigned n8 = k >> 3;
  const dim3 q_grid((n8 + 255) / 256, rows);
  quantize_from_max_kernel<<<q_grid, 256, 0, stream>>>(
      rotated, cur_max, nxt_max, max_stride, codes, scales, k);
}

inline void rms_rotate_quantize_5376(const BF16* input, const BF16* weight, BF16* h1_tmp,
    BF16* rotated, unsigned* max_buf, unsigned& max_slot, unsigned max_stride,
    signed char* codes, float* scales, unsigned rows, cudaStream_t stream) {
  if (rows <= 2) {
    fused_rms_prep_5376_kernel<false><<<rows, 256, 0, stream>>>(input, weight, h1_tmp, nullptr, nullptr);
    parallel_rotate_quantize(h1_tmp, nullptr, false, rotated, max_buf, max_slot, max_stride,
                             codes, scales, rows, 5376, stream);
  } else {
    fused_rms_prep_5376_kernel<true><<<rows, 256, 0, stream>>>(input, weight, nullptr, codes, scales);
  }
}

inline void post_attn_residual_pre_ffn_prep_5376(BF16* branch, const BF16* post_weight,
    const BF16* residual, const BF16* pre_weight, BF16* h1_tmp, BF16* rotated,
    unsigned* max_buf, unsigned& max_slot, unsigned max_stride,
    signed char* codes, float* scales, unsigned rows, cudaStream_t stream) {
  if (rows <= 2) {
    fused_residual_norm_prep_5376_kernel<false, false><<<rows, 256, 0, stream>>>(
        branch, post_weight, residual, nullptr, pre_weight, h1_tmp, nullptr, nullptr);
    parallel_rotate_quantize(h1_tmp, nullptr, false, rotated, max_buf, max_slot, max_stride,
                             codes, scales, rows, 5376, stream);
  } else {
    fused_residual_norm_prep_5376_kernel<false, true><<<rows, 256, 0, stream>>>(
        branch, post_weight, residual, nullptr, pre_weight, nullptr, codes, scales);
  }
}

inline void post_ffn_residual_scalar_next_prep_5376(BF16* branch, const BF16* post_weight,
    const BF16* residual, const BF16* scalar, const BF16* next_weight, BF16* norm_out,
    BF16* rotated, unsigned* max_buf, unsigned& max_slot, unsigned max_stride,
    signed char* codes, float* scales, unsigned rows, cudaStream_t stream,
    const bf16_primitives::RowSteering* row_steering = nullptr) {
  if (!codes) {
    if (row_steering) {
      fused_residual_norm_prep_5376_kernel<true, false, true><<<rows, 256, 0, stream>>>(
          branch, post_weight, residual, scalar, next_weight, norm_out, nullptr, nullptr, row_steering);
    } else {
      fused_residual_norm_prep_5376_kernel<true, false, false><<<rows, 256, 0, stream>>>(
          branch, post_weight, residual, scalar, next_weight, norm_out, nullptr, nullptr);
    }
  } else if (rows <= 2) {
    if (row_steering) {
      fused_residual_norm_prep_5376_kernel<true, false, true><<<rows, 256, 0, stream>>>(
          branch, post_weight, residual, scalar, next_weight, norm_out, nullptr, nullptr, row_steering);
    } else {
      fused_residual_norm_prep_5376_kernel<true, false, false><<<rows, 256, 0, stream>>>(
          branch, post_weight, residual, scalar, next_weight, norm_out, nullptr, nullptr);
    }
    parallel_rotate_quantize(norm_out, nullptr, false, rotated, max_buf, max_slot, max_stride,
                             codes, scales, rows, 5376, stream);
  } else {
    if (row_steering) {
      fused_residual_norm_prep_5376_kernel<true, true, true><<<rows, 256, 0, stream>>>(
          branch, post_weight, residual, scalar, next_weight, nullptr, codes, scales, row_steering);
    } else {
      fused_residual_norm_prep_5376_kernel<true, true, false><<<rows, 256, 0, stream>>>(
          branch, post_weight, residual, scalar, next_weight, nullptr, codes, scales);
    }
  }
}

inline void gelu_rotate_quantize_21504(const BF16* gate, const BF16* up, BF16* rotated,
    unsigned* max_buf, unsigned& max_slot, unsigned max_stride,
    signed char* codes, float* scales, unsigned rows, cudaStream_t stream) {
  parallel_rotate_quantize(gate, up, true, rotated, max_buf, max_slot, max_stride,
                           codes, scales, rows, 21504, stream);
}

inline void rotate_quantize_o_proj(const BF16* input, BF16* rotated,
    unsigned* max_buf, unsigned& max_slot, unsigned max_stride,
    signed char* codes, float* scales, unsigned rows, unsigned k, cudaStream_t stream) {
  parallel_rotate_quantize(input, nullptr, false, rotated, max_buf, max_slot, max_stride,
                           codes, scales, rows, k, stream);
}

}  // namespace gewell::gemma4_31b::g32
