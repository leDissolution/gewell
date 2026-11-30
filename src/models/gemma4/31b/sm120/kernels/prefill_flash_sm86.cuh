#pragma once

#include "prefill_common.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace gewell::prefill_primitives::flash_sm86 {
namespace detail {

using BF16 = __nv_bfloat16;

__device__ __forceinline__ unsigned swizzle_col(unsigned row, unsigned col8) {
  return (col8 ^ (row & 7U)) * 8U;
}

__device__ __forceinline__ __half2 bf162_to_half2(__nv_bfloat162 x) {
  return __float22half2_rn(__bfloat1622float2(x));
}

__device__ __forceinline__ uint4 bf16_eight_to_half_eight(uint4 x) {
  uint4 out;
  const auto* in_p = reinterpret_cast<const __nv_bfloat162*>(&x);
  auto* out_p = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) out_p[i] = bf162_to_half2(in_p[i]);
  return out;
}

__device__ __forceinline__ uint4 load_bf16_eight_as_half(const BF16* src) {
  uint4 raw;
  if ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0) {
    raw = *reinterpret_cast<const uint4*>(src);
  } else {
    auto* dst = reinterpret_cast<BF16*>(&raw);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) dst[i] = src[i];
  }
  return bf16_eight_to_half_eight(raw);
}

__device__ __forceinline__ void prefetch_l2(const void* addr) {
  const auto global = __cvta_generic_to_global(addr);
  asm volatile("prefetch.global.L2 [%0];" : : "l"(global) : "memory");
}

__device__ __forceinline__ uint4 unpack_fp8_eight_as_half(uint2 packed, __half2 scale_h2) {
  uint4 out;
  auto* pairs = reinterpret_cast<__half2*>(&out);
  pairs[0] = __hmul2(kv_storage::e4m3x2_to_half2(packed.x, false), scale_h2);
  pairs[1] = __hmul2(kv_storage::e4m3x2_to_half2(packed.x, true), scale_h2);
  pairs[2] = __hmul2(kv_storage::e4m3x2_to_half2(packed.y, false), scale_h2);
  pairs[3] = __hmul2(kv_storage::e4m3x2_to_half2(packed.y, true), scale_h2);
  return out;
}

// Unpack 8 FP8 E4M3 values directly to 8 FP16 values with FP32 scale.
__device__ __forceinline__ uint4 load_kv_eight_as_half(
    const BF16* record, unsigned d, unsigned elements,
    kv_cache::Format format, unsigned split = 0) {
  if (format == kv_cache::Format::bf16) {
    return load_bf16_eight_as_half(record + d);
  }
  const auto* bytes = reinterpret_cast<const unsigned char*>(record);
  const float scale = __ldg(reinterpret_cast<const float*>(bytes + elements) +
                            (split && d >= split ? 1 : 0));
  const __half2 scale_h2 = __float2half2_rn(scale);
  if (!(reinterpret_cast<std::uintptr_t>(bytes + d) & 7U) &&
      !(split && d < split && d + 8 > split)) {
    const auto packed = __ldg(reinterpret_cast<const uint2*>(bytes + d));
    return unpack_fp8_eight_as_half(packed, scale_h2);
  }
  uint4 out;
  auto* vals = reinterpret_cast<__half*>(&out);
  const __half scale_h = __float2half_rn(scale);
#pragma unroll
  for (unsigned i = 0; i < 8; ++i)
    vals[i] = __hmul(kv_storage::e4m3_to_half(bytes[d + i]), scale_h);
  return out;
}

__device__ __forceinline__ void ldmatrix_a(unsigned (&a)[4], const __half* smem) {
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr));
}

template <bool Trans>
__device__ __forceinline__ void ldmatrix_b(unsigned (&b)[2], const __half* smem) {
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  if constexpr (Trans) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
  }
}

__device__ __forceinline__ void mma_f32_f16(
    float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16_f16(
    unsigned (&c)[2], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ============================================================================
// Fused FlashAttention-2 for Local Sliding-Window Attention (D=256, W=1024)
// Br=128 (8 warps x 16 Q rows), Bc=64, 256 threads, 96 KB dynamic smem.
// QK: FP16 inputs, FP32 accumulate; PV: FP16 inputs, FP16 accumulate (142 TFLOPS).
// ============================================================================
__global__ __launch_bounds__(256, 1) void flash_local_256_kernel(
    const BF16* __restrict__ query_head_major,
    const BF16* __restrict__ current_key_head_major,
    const BF16* __restrict__ current_value_token_major,
    const BF16* __restrict__ key_cache,
    const BF16* __restrict__ value_cache,
    std::uint32_t base_position, std::uint32_t token_count,
    std::uint32_t cache_capacity,
    BF16* __restrict__ context_token_major,
    kv_cache::Format format) {
  constexpr unsigned D = 256, Br = 128, Bc = 64;
  constexpr unsigned KvHeads = 16, QHeads = 32, Repeats = QHeads / KvHeads;
  constexpr unsigned Window = gemma4_31b::kLocalWindowSize;

  extern __shared__ __align__(16) unsigned char smem[];
  auto* smem_q = reinterpret_cast<__half*>(smem);                 // 128 * 256 * 2 = 64 KB
  auto* smem_kv = smem_q + Br * D;                                // 64 * 256 * 2 = 32 KB

  const unsigned q_head = blockIdx.x;
  const unsigned q_block = gridDim.y - 1U - blockIdx.y;
  const unsigned kv_head = q_head / Repeats;
  const unsigned warp = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  const unsigned q_start = q_block * Br;
  if (q_start >= token_count) return;
  const unsigned q_rows = min(Br, token_count - q_start);

  // Stage Q[Br x 256] into swizzled shared memory once.
  for (unsigned vec = threadIdx.x; vec < Br * (D / 8); vec += 256) {
    const unsigned r = vec / (D / 8);
    const unsigned c8 = vec % (D / 8);
    uint4 v{};
    if (r < q_rows) {
      const auto* src = query_head_major +
          (std::size_t(q_head) * token_count + q_start + r) * D + c8 * 8;
      v = load_bf16_eight_as_half(src);
    }
    *reinterpret_cast<uint4*>(smem_q + r * D + swizzle_col(r, c8)) = v;
  }
  __syncthreads();

  const std::uint64_t abs_q_first = std::uint64_t(base_position) + q_start;
  const std::uint64_t abs_q_last = std::uint64_t(base_position) + q_start + q_rows - 1;
  const std::uint64_t visible_begin = abs_q_first >= Window - 1 ? abs_q_first - (Window - 1) : 0;
  const std::uint64_t visible_end = abs_q_last + 1;

  // Per-warp accumulators: 16 Q rows x 256 D = 32 tiles of (16x8) in FP32 (128 regs).
  // Per-tile PV runs in FP16 MMA (142 TFLOPS) and folds into FP32 acc.
  float acc[32][4]{};
  float row_max[2]{-CUDART_INF_F, -CUDART_INF_F};
  float row_sum[2]{0.0F, 0.0F};

  const unsigned warp_q0 = warp * 16;
  const std::uint64_t my_q_abs0 = std::uint64_t(base_position) + q_start + warp_q0 + lane / 4;
  const std::uint64_t my_q_abs1 = my_q_abs0 + 8;

  for (std::uint64_t kv_start = visible_begin; kv_start < visible_end; kv_start += Bc) {
    const std::uint64_t rem = visible_end - kv_start;
    const unsigned kv_count = rem < Bc ? static_cast<unsigned>(rem) : Bc;
    const unsigned slot0 = static_cast<unsigned>(kv_start % Window);
    const bool fast_fp8 = (kv_start + Bc <= base_position) &&
                          (slot0 + Bc <= Window) &&
                          (format == kv_cache::Format::fp8);
    const unsigned row_bytes_fp8 = kv_cache::row_bytes(D, kv_cache::Format::fp8, 1);

    // 1. Stage K[Bc x 256] into smem_kv (swizzled).
    if (fast_fp8) {
      const auto* base_bytes = reinterpret_cast<const unsigned char*>(
          kv_storage::row(key_cache, std::size_t(kv_head) * cache_capacity + slot0, D, format));
      const unsigned c8 = threadIdx.x & 31U;
      const unsigned d = c8 * 8;
      const unsigned t_base = threadIdx.x >> 5;  // 0..7, stride 8 -> 8 tokens per thread
      uint2 packed_buf[8];
      float scale_buf[8];
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned t = t_base + i * 8;
        const auto* rec = base_bytes + std::size_t(t) * row_bytes_fp8;
        packed_buf[i] = __ldg(reinterpret_cast<const uint2*>(rec + d));
        scale_buf[i] = __ldg(reinterpret_cast<const float*>(rec + D));
      }
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned t = t_base + i * 8;
        *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) =
            unpack_fp8_eight_as_half(packed_buf[i], __float2half2_rn(scale_buf[i]));
      }
    } else {
      for (unsigned vec = threadIdx.x; vec < Bc * (D / 8); vec += 256) {
        const unsigned t = vec / (D / 8);
        const unsigned c8 = vec % (D / 8);
        uint4 k_val{};
        if (t < kv_count) {
          const std::uint64_t pos = kv_start + t;
          if (pos >= base_position) {
            const auto* src = current_key_head_major +
                (std::size_t(kv_head) * token_count + static_cast<unsigned>(pos - base_position)) * D + c8 * 8;
            k_val = load_bf16_eight_as_half(src);
          } else {
            const unsigned slot = static_cast<unsigned>(pos % Window);
            const auto* rec = kv_storage::row(
                key_cache, std::size_t(kv_head) * cache_capacity + slot, D, format);
            k_val = load_kv_eight_as_half(rec, c8 * 8, D, format);
          }
        }
        *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) = k_val;
      }
    }
    __syncthreads();

    // 2. QK: each warp computes [16 x 64] scores in FP16 MMA (142 TFLOPS), then widens to FP32.
    unsigned scores_h[8][2]{};
#pragma unroll 4
    for (unsigned k = 0; k < D / 16; ++k) {
      unsigned q_frag[4];
      const unsigned q_row = warp_q0 + (lane % 16);
      const unsigned q_c8 = k * 2 + (lane / 16);
      ldmatrix_a(q_frag, smem_q + q_row * D + swizzle_col(q_row, q_c8));
#pragma unroll
      for (unsigned n = 0; n < Bc / 8; ++n) {
        unsigned k_frag[2];
        const unsigned k_row = n * 8 + (lane % 8);
        const unsigned k_c8 = k * 2 + ((lane / 8) % 2);
        ldmatrix_b<false>(k_frag, smem_kv + k_row * D + swizzle_col(k_row, k_c8));
        mma_f16_f16(scores_h[n], q_frag, k_frag);
      }
    }
    float scores[8][4];
#pragma unroll
    for (unsigned n = 0; n < Bc / 8; ++n) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&scores_h[n][0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&scores_h[n][1]));
      scores[n][0] = f0.x; scores[n][1] = f0.y;
      scores[n][2] = f1.x; scores[n][3] = f1.y;
    }

    // 3. Causal + sliding-window mask & online softmax.
    const bool need_mask = (kv_start + Bc > my_q_abs0) ||
                           (my_q_abs1 >= Window && kv_start < my_q_abs1 - (Window - 1)) ||
                           (kv_count < Bc);
    float tile_max[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
    for (unsigned n = 0; n < Bc / 8; ++n) {
      const unsigned t0 = n * 8 + (lane % 4) * 2;
      const unsigned t1 = t0 + 1;
      if (need_mask) {
        const std::uint64_t p0 = kv_start + t0, p1 = kv_start + t1;
        const std::uint64_t lo0 = my_q_abs0 >= Window - 1 ? my_q_abs0 - (Window - 1) : 0;
        const std::uint64_t lo1 = my_q_abs1 >= Window - 1 ? my_q_abs1 - (Window - 1) : 0;
        if (t0 >= kv_count || p0 > my_q_abs0 || p0 < lo0) scores[n][0] = -CUDART_INF_F;
        if (t1 >= kv_count || p1 > my_q_abs0 || p1 < lo0) scores[n][1] = -CUDART_INF_F;
        if (t0 >= kv_count || p0 > my_q_abs1 || p0 < lo1) scores[n][2] = -CUDART_INF_F;
        if (t1 >= kv_count || p1 > my_q_abs1 || p1 < lo1) scores[n][3] = -CUDART_INF_F;
      }
      tile_max[0] = fmaxf(tile_max[0], fmaxf(scores[n][0], scores[n][1]));
      tile_max[1] = fmaxf(tile_max[1], fmaxf(scores[n][2], scores[n][3]));
    }
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 1));
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 2));
    }
    const float next_max0 = fmaxf(row_max[0], tile_max[0]);
    const float next_max1 = fmaxf(row_max[1], tile_max[1]);
    const float alpha0 = next_max0 == -CUDART_INF_F ? 1.0F : __expf(row_max[0] - next_max0);
    const float alpha1 = next_max1 == -CUDART_INF_F ? 1.0F : __expf(row_max[1] - next_max1);
    row_max[0] = next_max0;
    row_max[1] = next_max1;

    // Compute probabilities and pack directly into MMA A-fragments (4 k-steps of 16).
    // Scale P by 1/Bc so per-tile FP16 PV stays bounded by max(|V|) without overflow.
    constexpr float kInvBc = 1.0F / static_cast<float>(Bc);
    unsigned p_frag[4][4];
    float local_sum0 = 0.0F, local_sum1 = 0.0F;
#pragma unroll
    for (unsigned kk = 0; kk < 4; ++kk) {
      const float p00 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][0] - next_max0);
      const float p01 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][1] - next_max0);
      const float p10 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][2] - next_max1);
      const float p11 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][3] - next_max1);
      const float p02 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][0] - next_max0);
      const float p03 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][1] - next_max0);
      const float p12 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][2] - next_max1);
      const float p13 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][3] - next_max1);
      local_sum0 += p00 + p01 + p02 + p03;
      local_sum1 += p10 + p11 + p12 + p13;
      const __half2 h0 = __floats2half2_rn(p00 * kInvBc, p01 * kInvBc);
      const __half2 h1 = __floats2half2_rn(p10 * kInvBc, p11 * kInvBc);
      const __half2 h2 = __floats2half2_rn(p02 * kInvBc, p03 * kInvBc);
      const __half2 h3 = __floats2half2_rn(p12 * kInvBc, p13 * kInvBc);
      p_frag[kk][0] = *reinterpret_cast<const unsigned*>(&h0);
      p_frag[kk][1] = *reinterpret_cast<const unsigned*>(&h1);
      p_frag[kk][2] = *reinterpret_cast<const unsigned*>(&h2);
      p_frag[kk][3] = *reinterpret_cast<const unsigned*>(&h3);
    }
    local_sum0 += __shfl_xor_sync(0xffffffffU, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffU, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffU, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffU, local_sum1, 2);
    row_sum[0] = fmaf(row_sum[0], alpha0, local_sum0);
    row_sum[1] = fmaf(row_sum[1], alpha1, local_sum1);

    // 4. Stage V[Bc x 256] into smem_kv (reusing K buffer after all warps finish QK).
    __syncthreads();
    if (fast_fp8) {
      const auto* base_bytes = reinterpret_cast<const unsigned char*>(
          kv_storage::row(value_cache, std::size_t(kv_head) * cache_capacity + slot0, D, format));
      const unsigned c8 = threadIdx.x & 31U;
      const unsigned d = c8 * 8;
      const unsigned t_base = threadIdx.x >> 5;
      uint2 packed_buf[8];
      float scale_buf[8];
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned t = t_base + i * 8;
        const auto* rec = base_bytes + std::size_t(t) * row_bytes_fp8;
        packed_buf[i] = __ldg(reinterpret_cast<const uint2*>(rec + d));
        scale_buf[i] = __ldg(reinterpret_cast<const float*>(rec + D));
      }
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned t = t_base + i * 8;
        *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) =
            unpack_fp8_eight_as_half(packed_buf[i], __float2half2_rn(scale_buf[i]));
      }
    } else {
      for (unsigned vec = threadIdx.x; vec < Bc * (D / 8); vec += 256) {
        const unsigned t = vec / (D / 8);
        const unsigned c8 = vec % (D / 8);
        uint4 v_val{};
        if (t < kv_count) {
          const std::uint64_t pos = kv_start + t;
          if (pos >= base_position) {
            const auto* src = current_value_token_major +
                (std::size_t(static_cast<unsigned>(pos - base_position)) * KvHeads + kv_head) * D + c8 * 8;
            v_val = load_bf16_eight_as_half(src);
          } else {
            const unsigned slot = static_cast<unsigned>(pos % Window);
            const auto* rec = kv_storage::row(
                value_cache, std::size_t(kv_head) * cache_capacity + slot, D, format);
            v_val = load_kv_eight_as_half(rec, c8 * 8, D, format);
          }
        }
        *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) = v_val;
      }
    }
    __syncthreads();

    // 5. PV: per-tile FP16 MMA (142 TFLOPS) folded into FP32 cross-tile accumulator.
#pragma unroll
    for (unsigned n = 0; n < D / 8; ++n) {
      unsigned tile_o[2]{0U, 0U};
#pragma unroll
      for (unsigned kk = 0; kk < 4; ++kk) {
        const unsigned v_row = kk * 16 + (lane % 16);
        unsigned v_frag[2];
        ldmatrix_b<true>(v_frag, smem_kv + v_row * D + swizzle_col(v_row, n));
        mma_f16_f16(tile_o, p_frag[kk], v_frag);
      }
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[1]));
      constexpr float kBcF = static_cast<float>(Bc);
      acc[n][0] = fmaf(acc[n][0], alpha0, f0.x * kBcF);
      acc[n][1] = fmaf(acc[n][1], alpha0, f0.y * kBcF);
      acc[n][2] = fmaf(acc[n][2], alpha1, f1.x * kBcF);
      acc[n][3] = fmaf(acc[n][3], alpha1, f1.y * kBcF);
    }
    __syncthreads();
  }

  // Finalize and store token-major BF16 output.
  const float inv0 = row_sum[0] > 0.0F ? 1.0F / row_sum[0] : 0.0F;
  const float inv1 = row_sum[1] > 0.0F ? 1.0F / row_sum[1] : 0.0F;
  const unsigned out_row0 = q_start + warp_q0 + lane / 4;
  const unsigned out_row1 = out_row0 + 8;
#pragma unroll
  for (unsigned n = 0; n < D / 8; ++n) {
    const unsigned d = n * 8 + (lane % 4) * 2;
    if (out_row0 < token_count) {
      auto* dst = context_token_major + (std::size_t(out_row0) * QHeads + q_head) * D + d;
      dst[0] = __float2bfloat16_rn(acc[n][0] * inv0);
      dst[1] = __float2bfloat16_rn(acc[n][1] * inv0);
    }
    if (out_row1 < token_count) {
      auto* dst = context_token_major + (std::size_t(out_row1) * QHeads + q_head) * D + d;
      dst[0] = __float2bfloat16_rn(acc[n][2] * inv1);
      dst[1] = __float2bfloat16_rn(acc[n][3] * inv1);
    }
  }
}

// ============================================================================
// Fused FlashAttention-2 for Global Compact Attention (D=512)
// Br=64 (4 warp-groups x 16 Q rows) x 2 warps along D (256 dims each) = 256 threads.
// Bc=32, 96 KB dynamic smem: Q[64x512] (64 KB) + KV[32x512] (32 KB).
// S_reduce[64x32] (8 KB) aliases KV buffer between QK and V-staging.
// ============================================================================
template <bool Paged, bool Compact>
__global__ __launch_bounds__(256, 1) void flash_global_512_kernel(
    const BF16* __restrict__ query_head_major,
    const BF16* __restrict__ current_key_head_major,
    const BF16* __restrict__ current_value_token_major,
    const BF16* __restrict__ key_cache,
    const BF16* __restrict__ value_cache,
    const std::uint64_t* __restrict__ page_offsets,
    const BF16* __restrict__ global_k_norm_scale,
    std::uint32_t page_tokens, std::size_t layer_offset_elements,
    std::uint32_t base_position, std::uint32_t token_count,
    std::uint32_t cache_capacity,
    BF16* __restrict__ context_token_major,
    kv_cache::Format format) {
  constexpr unsigned D = 512, Br = 64, Bc = 32;
  constexpr unsigned KvHeads = 4, QHeads = 32, Repeats = QHeads / KvHeads;

  extern __shared__ __align__(16) unsigned char smem[];
  auto* smem_q = reinterpret_cast<__half*>(smem);                 // 64 * 512 * 2 = 64 KB
  auto* smem_kv = smem_q + Br * D;                                // 32 * 512 * 2 = 32 KB
  auto* smem_s = reinterpret_cast<float*>(smem_kv);               // 64 * 32 * 4 = 8 KB (aliases smem_kv)
  __shared__ __half shared_k_norm[D];

  const unsigned q_head = blockIdx.x;
  const unsigned q_block = gridDim.y - 1U - blockIdx.y;
  const unsigned kv_head = q_head / Repeats;
  const unsigned warp = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  const unsigned q_warp = warp / 2;       // 0..3 -> 16 Q rows each
  const unsigned d_half = warp & 1U;      // 0..1 -> 256 dims each
  const unsigned q_start = q_block * Br;
  if (q_start >= token_count) return;
  const unsigned q_rows = min(Br, token_count - q_start);

  if constexpr (Compact) {
    for (unsigned d = threadIdx.x; d < D; d += 256)
      shared_k_norm[d] = __float2half_rn(__bfloat162float(global_k_norm_scale[d]));
    __syncthreads();
  }

  // Stage Q[Br x 512] into swizzled shared memory once.
  // For Compact global, pre-multiply unrotated Q dims by k_norm once so the KV loop
  // stages raw V directly (avoiding k_norm muls and 75% of V reloads/unpacks per tile).
  for (unsigned vec = threadIdx.x; vec < Br * (D / 8); vec += 256) {
    const unsigned r = vec / (D / 8);
    const unsigned c8 = vec % (D / 8);
    const unsigned d = c8 * 8;
    uint4 v{};
    if (r < q_rows) {
      const auto* src = query_head_major +
          (std::size_t(q_head) * token_count + q_start + r) * D + d;
      v = load_bf16_eight_as_half(src);
      if constexpr (Compact) {
        const bool rotated = (d < 64) || (d >= 256 && d < 320);
        if (!rotated) {
          auto* qp = reinterpret_cast<__half2*>(&v);
          const auto* np = reinterpret_cast<const __half2*>(shared_k_norm + d);
#pragma unroll
          for (unsigned p = 0; p < 4; ++p) qp[p] = __hmul2(qp[p], np[p]);
        }
      }
    }
    *reinterpret_cast<uint4*>(smem_q + r * D + swizzle_col(r, c8)) = v;
  }
  __syncthreads();

  const unsigned abs_q_last = base_position + q_start + q_rows - 1;
  const unsigned visible_end = abs_q_last + 1;

  // Each warp holds 16 Q rows x 256 D = 32 tiles of (16x8) in FP32 (128 regs).
  // Per-tile PV runs in FP16 MMA (142 TFLOPS) and folds into FP32 acc.
  float acc[32][4]{};
  float row_max[2]{-CUDART_INF_F, -CUDART_INF_F};
  float row_sum[2]{0.0F, 0.0F};

  const unsigned warp_q0 = q_warp * 16;
  const unsigned my_q_abs0 = base_position + q_start + warp_q0 + lane / 4;
  const unsigned my_q_abs1 = my_q_abs0 + 8;

  for (unsigned kv_start = 0; kv_start < visible_end; kv_start += Bc) {
    const unsigned kv_count = min(Bc, visible_end - kv_start);
    // Hoist the page/row pointer ONCE per tile (Bc=32 never crosses a 256-token page).
    const bool all_committed = (kv_start + Bc <= base_position);
    const BF16* const tile_base_rec = (Compact && all_committed)
        ? prefill_primitives::detail::compact_global_cache_row<Paged>(
              key_cache, page_offsets, page_tokens, layer_offset_elements,
              kv_head, kv_start, cache_capacity, format)
        : nullptr;
    const bool fast_fp8 = Compact && all_committed &&
                          format == kv_cache::Format::fp8 &&
                          ((reinterpret_cast<std::uintptr_t>(tile_base_rec) & 7U) == 0);
    const unsigned row_bytes_fp8 = kv_cache::row_bytes(640, kv_cache::Format::fp8, 2);

    // 1. Stage K[Bc x 512] into smem_kv (swizzled).
    // For Compact global, unrotated dims store raw V (Q is already scaled by k_norm),
    // so 384/512 dims of V remain resident in smem_kv for PV!
    if (fast_fp8) {
      const auto* base_bytes = reinterpret_cast<const unsigned char*>(tile_base_rec);
      const unsigned c8 = threadIdx.x & 63U;
      const unsigned d = c8 * 8;
      const bool rotated = (d < 64) || (d >= 256 && d < 320);
      const unsigned col = rotated ? (d < 64 ? d : d - 192) : (128 + d);
      const unsigned t_base = threadIdx.x >> 6;  // 0..3, stride 4 -> 8 tokens per thread
      uint2 packed_buf[8];
      float scale_buf[8];
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned t = t_base + i * 4;
        const auto* rec = base_bytes + std::size_t(t) * row_bytes_fp8;
        packed_buf[i] = __ldg(reinterpret_cast<const uint2*>(rec + col));
        scale_buf[i] = __ldg(reinterpret_cast<const float*>(rec + 640) + (rotated ? 0 : 1));
      }
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned t = t_base + i * 4;
        *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) =
            unpack_fp8_eight_as_half(packed_buf[i], __float2half2_rn(scale_buf[i]));
      }
      // Prefetch next tile's compact FP8 cache lines into L2 while QK/softmax/PV runs.
      const unsigned next_kv = kv_start + Bc;
      if (next_kv + Bc <= base_position && next_kv < visible_end) {
        const auto* next_rec = reinterpret_cast<const unsigned char*>(
            prefill_primitives::detail::compact_global_cache_row<Paged>(
                key_cache, page_offsets, page_tokens, layer_offset_elements,
                kv_head, next_kv, cache_capacity, format));
        const unsigned off = threadIdx.x * 128U;
        if (off < Bc * row_bytes_fp8) prefetch_l2(next_rec + off);
      }
    } else {
      for (unsigned vec = threadIdx.x; vec < Bc * (D / 8); vec += 256) {
        const unsigned t = vec / (D / 8);
        const unsigned c8 = vec % (D / 8);
        const unsigned d = c8 * 8;
        uint4 k_val{};
        if (t < kv_count) {
          const unsigned pos = kv_start + t;
          if constexpr (Compact) {
            const bool rotated = (d < 64) || (d >= 256 && d < 320);
            if (pos >= base_position) {
              if (rotated) {
                k_val = load_bf16_eight_as_half(
                    current_key_head_major +
                    (std::size_t(kv_head) * token_count + pos - base_position) * D + d);
              } else {
                k_val = load_bf16_eight_as_half(
                    current_value_token_major +
                    (std::size_t(pos - base_position) * KvHeads + kv_head) * D + d);
              }
            } else {
              const auto* rec = all_committed
                  ? tile_base_rec + std::size_t(t) * kv_cache::row_words(640, format, 2)
                  : prefill_primitives::detail::compact_global_cache_row<Paged>(
                        key_cache, page_offsets, page_tokens, layer_offset_elements,
                        kv_head, pos, cache_capacity, format);
              const unsigned col = rotated ? (d < 64 ? d : d - 192) : (128 + d);
              k_val = load_kv_eight_as_half(rec, col, 640, format, 128);
            }
          } else {
            if (pos >= base_position) {
              k_val = load_bf16_eight_as_half(
                  current_key_head_major +
                  (std::size_t(kv_head) * token_count + pos - base_position) * D + d);
            } else {
              const auto* rec = kv_storage::row(
                  key_cache, std::size_t(kv_head) * cache_capacity + pos, D, format);
              k_val = load_kv_eight_as_half(rec, d, D, format);
            }
          }
        }
        *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) = k_val;
      }
    }
    __syncthreads();

    // 2. Partial QK: each warp computes [16 x 32] over its 256-dim half in FP16 MMA (142 TFLOPS).
    unsigned scores_h[4][2]{};
    const unsigned k_begin = d_half * 16;
#pragma unroll 4
    for (unsigned ki = 0; ki < 16; ++ki) {
      const unsigned k = k_begin + ki;
      unsigned q_frag[4];
      const unsigned q_row = warp_q0 + (lane % 16);
      const unsigned q_c8 = k * 2 + (lane / 16);
      ldmatrix_a(q_frag, smem_q + q_row * D + swizzle_col(q_row, q_c8));
#pragma unroll
      for (unsigned n = 0; n < Bc / 8; ++n) {
        unsigned k_frag[2];
        const unsigned k_row = n * 8 + (lane % 8);
        const unsigned k_c8 = k * 2 + ((lane / 8) % 2);
        ldmatrix_b<false>(k_frag, smem_kv + k_row * D + swizzle_col(k_row, k_c8));
        mma_f16_f16(scores_h[n], q_frag, k_frag);
      }
    }

    // 3. Reduce partial scores across the 2 d_half warps in 1 sync.
    // For Compact global, write FP16 partial scores into the rotated K columns
    // (0..63 and 256..319) of smem_kv so the 384 unrotated V dims stay untouched!
    float scores[4][4];
    __syncthreads();
    if constexpr (Compact) {
      const unsigned my_col_base = d_half * 256U;
      const unsigned peer_col_base = (1U - d_half) * 256U;
      const unsigned r0 = warp_q0 + lane / 4;
      const unsigned r1 = r0 + 8;
      const unsigned sr0 = r0 >> 1, sc0 = ((r0 & 1U) << 5);
      const unsigned sr1 = r1 >> 1, sc1 = ((r1 & 1U) << 5);
#pragma unroll
      for (unsigned n = 0; n < 4; ++n) {
        const unsigned t0 = n * 8 + (lane % 4) * 2;
        *reinterpret_cast<unsigned*>(smem_kv + sr0 * D + my_col_base + sc0 + t0) = scores_h[n][0];
        *reinterpret_cast<unsigned*>(smem_kv + sr1 * D + my_col_base + sc1 + t0) = scores_h[n][1];
      }
      __syncthreads();
#pragma unroll
      for (unsigned n = 0; n < 4; ++n) {
        const unsigned t0 = n * 8 + (lane % 4) * 2;
        const unsigned peer0 = *reinterpret_cast<const unsigned*>(smem_kv + sr0 * D + peer_col_base + sc0 + t0);
        const unsigned peer1 = *reinterpret_cast<const unsigned*>(smem_kv + sr1 * D + peer_col_base + sc1 + t0);
        const float2 m0 = __half22float2(*reinterpret_cast<const __half2*>(&scores_h[n][0]));
        const float2 m1 = __half22float2(*reinterpret_cast<const __half2*>(&scores_h[n][1]));
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&peer0));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&peer1));
        scores[n][0] = m0.x + p0.x; scores[n][1] = m0.y + p0.y;
        scores[n][2] = m1.x + p1.x; scores[n][3] = m1.y + p1.y;
      }
    } else {
      float* my_s = smem_s + d_half * (Br * Bc);
      const float* peer_s = smem_s + (1U - d_half) * (Br * Bc);
#pragma unroll
      for (unsigned n = 0; n < 4; ++n) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&scores_h[n][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&scores_h[n][1]));
        scores[n][0] = f0.x; scores[n][1] = f0.y;
        scores[n][2] = f1.x; scores[n][3] = f1.y;
        const unsigned r0 = warp_q0 + lane / 4;
        const unsigned t0 = n * 8 + (lane % 4) * 2;
        my_s[r0 * Bc + t0] = f0.x;
        my_s[r0 * Bc + t0 + 1] = f0.y;
        my_s[(r0 + 8) * Bc + t0] = f1.x;
        my_s[(r0 + 8) * Bc + t0 + 1] = f1.y;
      }
      __syncthreads();
#pragma unroll
      for (unsigned n = 0; n < 4; ++n) {
        const unsigned r0 = warp_q0 + lane / 4;
        const unsigned t0 = n * 8 + (lane % 4) * 2;
        scores[n][0] += peer_s[r0 * Bc + t0];
        scores[n][1] += peer_s[r0 * Bc + t0 + 1];
        scores[n][2] += peer_s[(r0 + 8) * Bc + t0];
        scores[n][3] += peer_s[(r0 + 8) * Bc + t0 + 1];
      }
    }

    // 4. Causal mask & online softmax (both d_half warps compute identical P).
    const bool need_mask = (kv_start + Bc > my_q_abs0) || (kv_count < Bc);
    float tile_max[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
    for (unsigned n = 0; n < 4; ++n) {
      const unsigned t0 = n * 8 + (lane % 4) * 2;
      const unsigned t1 = t0 + 1;
      if (need_mask) {
        const unsigned p0 = kv_start + t0, p1 = kv_start + t1;
        if (t0 >= kv_count || p0 > my_q_abs0) scores[n][0] = -CUDART_INF_F;
        if (t1 >= kv_count || p1 > my_q_abs0) scores[n][1] = -CUDART_INF_F;
        if (t0 >= kv_count || p0 > my_q_abs1) scores[n][2] = -CUDART_INF_F;
        if (t1 >= kv_count || p1 > my_q_abs1) scores[n][3] = -CUDART_INF_F;
      }
      tile_max[0] = fmaxf(tile_max[0], fmaxf(scores[n][0], scores[n][1]));
      tile_max[1] = fmaxf(tile_max[1], fmaxf(scores[n][2], scores[n][3]));
    }
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 1));
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 2));
    }
    const float next_max0 = fmaxf(row_max[0], tile_max[0]);
    const float next_max1 = fmaxf(row_max[1], tile_max[1]);
    const float alpha0 = next_max0 == -CUDART_INF_F ? 1.0F : __expf(row_max[0] - next_max0);
    const float alpha1 = next_max1 == -CUDART_INF_F ? 1.0F : __expf(row_max[1] - next_max1);
    row_max[0] = next_max0;
    row_max[1] = next_max1;

    constexpr float kInvBc = 1.0F / static_cast<float>(Bc);
    unsigned p_frag[2][4];
    float local_sum0 = 0.0F, local_sum1 = 0.0F;
#pragma unroll
    for (unsigned kk = 0; kk < 2; ++kk) {
      const float p00 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][0] - next_max0);
      const float p01 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][1] - next_max0);
      const float p10 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][2] - next_max1);
      const float p11 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2][3] - next_max1);
      const float p02 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][0] - next_max0);
      const float p03 = next_max0 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][1] - next_max0);
      const float p12 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][2] - next_max1);
      const float p13 = next_max1 == -CUDART_INF_F ? 0.0F : __expf(scores[kk * 2 + 1][3] - next_max1);
      local_sum0 += p00 + p01 + p02 + p03;
      local_sum1 += p10 + p11 + p12 + p13;
      const __half2 h0 = __floats2half2_rn(p00 * kInvBc, p01 * kInvBc);
      const __half2 h1 = __floats2half2_rn(p10 * kInvBc, p11 * kInvBc);
      const __half2 h2 = __floats2half2_rn(p02 * kInvBc, p03 * kInvBc);
      const __half2 h3 = __floats2half2_rn(p12 * kInvBc, p13 * kInvBc);
      p_frag[kk][0] = *reinterpret_cast<const unsigned*>(&h0);
      p_frag[kk][1] = *reinterpret_cast<const unsigned*>(&h1);
      p_frag[kk][2] = *reinterpret_cast<const unsigned*>(&h2);
      p_frag[kk][3] = *reinterpret_cast<const unsigned*>(&h3);
    }
    local_sum0 += __shfl_xor_sync(0xffffffffU, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffU, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffU, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffU, local_sum1, 2);
    row_sum[0] = fmaf(row_sum[0], alpha0, local_sum0);
    row_sum[1] = fmaf(row_sum[1], alpha1, local_sum1);

    // 5. Stage V into smem_kv. For Compact global, the 384 unrotated dims are ALREADY
    // in smem_kv, so we only load the 128 rotated dims (0..63 and 256..319) — 4x less work!
    __syncthreads();
    if constexpr (Compact) {
      if (fast_fp8) {
        const auto* base_bytes = reinterpret_cast<const unsigned char*>(tile_base_rec);
        // 32 tokens x 16 vectors (128 dims / 8) = 512 vectors -> 2 per thread!
        const unsigned rot_c8 = threadIdx.x & 15U;  // 0..7 -> c8=0..7, 8..15 -> c8=32..39
        const unsigned c8 = rot_c8 < 8U ? rot_c8 : (rot_c8 + 24U);
        const unsigned d = c8 * 8;
        const unsigned t0 = threadIdx.x >> 4;       // 0..15
        const unsigned t1 = t0 + 16U;
        const auto* rec0 = base_bytes + std::size_t(t0) * row_bytes_fp8;
        const auto* rec1 = base_bytes + std::size_t(t1) * row_bytes_fp8;
        const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(rec0 + 128 + d));
        const float s0 = __ldg(reinterpret_cast<const float*>(rec0 + 640) + 1);
        const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(rec1 + 128 + d));
        const float s1 = __ldg(reinterpret_cast<const float*>(rec1 + 640) + 1);
        *reinterpret_cast<uint4*>(smem_kv + t0 * D + swizzle_col(t0, c8)) =
            unpack_fp8_eight_as_half(p0, __float2half2_rn(s0));
        *reinterpret_cast<uint4*>(smem_kv + t1 * D + swizzle_col(t1, c8)) =
            unpack_fp8_eight_as_half(p1, __float2half2_rn(s1));
      } else {
        for (unsigned vec = threadIdx.x; vec < Bc * 16U; vec += 256) {
          const unsigned t = vec >> 4;
          const unsigned rot_c8 = vec & 15U;
          const unsigned c8 = rot_c8 < 8U ? rot_c8 : (rot_c8 + 24U);
          const unsigned d = c8 * 8;
          uint4 v_val{};
          if (t < kv_count) {
            const unsigned pos = kv_start + t;
            if (pos >= base_position) {
              v_val = load_bf16_eight_as_half(
                  current_value_token_major +
                  (std::size_t(pos - base_position) * KvHeads + kv_head) * D + d);
            } else {
              const auto* rec = all_committed
                  ? tile_base_rec + std::size_t(t) * kv_cache::row_words(640, format, 2)
                  : prefill_primitives::detail::compact_global_cache_row<Paged>(
                        key_cache, page_offsets, page_tokens, layer_offset_elements,
                        kv_head, pos, cache_capacity, format);
              v_val = load_kv_eight_as_half(rec, 128 + d, 640, format, 128);
            }
          }
          *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) = v_val;
        }
      }
    } else {
      for (unsigned vec = threadIdx.x; vec < Bc * (D / 8); vec += 256) {
        const unsigned t = vec / (D / 8);
        const unsigned c8 = vec % (D / 8);
        const unsigned d = c8 * 8;
        uint4 v_val{};
        if (t < kv_count) {
          const unsigned pos = kv_start + t;
          if (pos >= base_position) {
            v_val = load_bf16_eight_as_half(
                current_value_token_major +
                (std::size_t(pos - base_position) * KvHeads + kv_head) * D + d);
          } else {
            const auto* rec = kv_storage::row(
                value_cache, std::size_t(kv_head) * cache_capacity + pos, D, format);
            v_val = load_kv_eight_as_half(rec, d, D, format);
          }
        }
        *reinterpret_cast<uint4*>(smem_kv + t * D + swizzle_col(t, c8)) = v_val;
      }
    }
    __syncthreads();

    // 6. PV: per-tile FP16 MMA (142 TFLOPS) folded into FP32 cross-tile accumulator.
    const unsigned n_base = d_half * 32;
#pragma unroll
    for (unsigned n = 0; n < 32; ++n) {
      unsigned tile_o[2]{0U, 0U};
#pragma unroll
      for (unsigned kk = 0; kk < 2; ++kk) {
        const unsigned v_row = kk * 16 + (lane % 16);
        unsigned v_frag[2];
        ldmatrix_b<true>(v_frag, smem_kv + v_row * D + swizzle_col(v_row, n_base + n));
        mma_f16_f16(tile_o, p_frag[kk], v_frag);
      }
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[0]));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&tile_o[1]));
      constexpr float kBcF = static_cast<float>(Bc);
      acc[n][0] = fmaf(acc[n][0], alpha0, f0.x * kBcF);
      acc[n][1] = fmaf(acc[n][1], alpha0, f0.y * kBcF);
      acc[n][2] = fmaf(acc[n][2], alpha1, f1.x * kBcF);
      acc[n][3] = fmaf(acc[n][3], alpha1, f1.y * kBcF);
    }
    __syncthreads();
  }

  // Finalize and store token-major BF16 output.
  const float inv0 = row_sum[0] > 0.0F ? 1.0F / row_sum[0] : 0.0F;
  const float inv1 = row_sum[1] > 0.0F ? 1.0F / row_sum[1] : 0.0F;
  const unsigned out_row0 = q_start + warp_q0 + lane / 4;
  const unsigned out_row1 = out_row0 + 8;
  const unsigned d_base = d_half * 256;
#pragma unroll
  for (unsigned n = 0; n < 32; ++n) {
    const unsigned d = d_base + n * 8 + (lane % 4) * 2;
    if (out_row0 < token_count) {
      auto* dst = context_token_major + (std::size_t(out_row0) * QHeads + q_head) * D + d;
      dst[0] = __float2bfloat16_rn(acc[n][0] * inv0);
      dst[1] = __float2bfloat16_rn(acc[n][1] * inv0);
    }
    if (out_row1 < token_count) {
      auto* dst = context_token_major + (std::size_t(out_row1) * QHeads + q_head) * D + d;
      dst[0] = __float2bfloat16_rn(acc[n][2] * inv1);
      dst[1] = __float2bfloat16_rn(acc[n][3] * inv1);
    }
  }
}

}  // namespace detail

inline bool is_sm86_device() {
  static const int sm = []() {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
      return 0;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
      return 0;
    return major * 10 + minor;
  }();
  return sm >= 80 && sm != 120;
}

inline void launch_local_256(
    const __nv_bfloat16* query_head_major,
    const __nv_bfloat16* current_key_head_major,
    const __nv_bfloat16* current_value_token_major,
    const __nv_bfloat16* key_cache, const __nv_bfloat16* value_cache,
    std::uint32_t base_position, std::uint32_t token_count,
    std::uint32_t cache_capacity, __nv_bfloat16* context_token_major,
    cudaStream_t stream, kv_cache::Format format) {
  constexpr unsigned kSmem = (128 * 256 + 64 * 256) * sizeof(__half);  // 96 KB
  static const auto attr = cudaFuncSetAttribute(
      detail::flash_local_256_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  if (attr != cudaSuccess)
    throw std::runtime_error(std::string("flash_local_256 smem: ") + cudaGetErrorString(attr));
  const dim3 grid(32, (token_count + 127) / 128);
  detail::flash_local_256_kernel<<<grid, 256, kSmem, stream>>>(
      query_head_major, current_key_head_major, current_value_token_major,
      key_cache, value_cache, base_position, token_count, cache_capacity,
      context_token_major, format);
}

template <bool Paged, bool Compact>
inline void launch_global_512(
    const __nv_bfloat16* query_head_major,
    const __nv_bfloat16* current_key_head_major,
    const __nv_bfloat16* current_value_token_major,
    const __nv_bfloat16* key_cache, const __nv_bfloat16* value_cache,
    const std::uint64_t* page_offsets, const __nv_bfloat16* global_k_norm_scale,
    std::uint32_t page_tokens, std::size_t layer_offset_elements,
    std::uint32_t base_position, std::uint32_t token_count,
    std::uint32_t cache_capacity, __nv_bfloat16* context_token_major,
    cudaStream_t stream, kv_cache::Format format) {
  constexpr unsigned kSmem = (64 * 512 + 32 * 512) * sizeof(__half);  // 96 KB
  static const auto attr = cudaFuncSetAttribute(
      detail::flash_global_512_kernel<Paged, Compact>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  if (attr != cudaSuccess)
    throw std::runtime_error(std::string("flash_global_512 smem: ") + cudaGetErrorString(attr));
  const dim3 grid(32, (token_count + 63) / 64);
  detail::flash_global_512_kernel<Paged, Compact><<<grid, 256, kSmem, stream>>>(
      query_head_major, current_key_head_major, current_value_token_major,
      key_cache, value_cache, page_offsets, global_k_norm_scale,
      page_tokens, layer_offset_elements, base_position, token_count,
      cache_capacity, context_token_major, format);
}

}  // namespace gewell::prefill_primitives::flash_sm86
