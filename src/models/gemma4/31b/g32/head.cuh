#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gewell::gemma4_31b::g32 {

// Batched Group-32 W4A16 output head (for H256-rotated inputs):
// signed INT4 nibbles [-7, 7], uint8 group scales * FP32 per-row scales,
// BF16 reconstructed weights, FP32 dots.
// Grid: dim3(262144 / 4, rows), Block: 128.
__global__ void q4_head_u8_kernel(const __nv_bfloat16* __restrict__ input,
                                  const unsigned char* __restrict__ codes,
                                  const unsigned char* __restrict__ u8_scales,
                                  const float* __restrict__ row_scales,
                                  __nv_bfloat16* __restrict__ output) {
  const unsigned lane = threadIdx.x & 31;
  const unsigned vocab_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const unsigned token_row = blockIdx.y;
  const __nv_bfloat16* in_row = input + std::size_t(token_row) * 5376;
  const float rscale = row_scales[vocab_row];
  const unsigned char* row_codes = codes + std::size_t(vocab_row) * (5376 / 2);
  const unsigned char* row_u8 = u8_scales + std::size_t(vocab_row) * (5376 / 32);
  float sum = 0.0f;
  for (unsigned group = 0; group < 5376 / 32; ++group) {
    const unsigned k = group * 32 + lane;
    const float scale = float(row_u8[group]) * rscale;
    const unsigned char byte = row_codes[k >> 1];
    const int nibble = (k & 1) ? (byte >> 4) : (byte & 15);
    const int signed_q = (nibble >= 8) ? (nibble - 16) : nibble;
    const auto weight = __float2bfloat16_rn(float(signed_q) * scale);
    sum += __bfloat162float(weight) * __bfloat162float(in_row[k]);
  }
  #pragma unroll
  for (unsigned offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if (lane == 0) {
    output[std::size_t(token_row) * 262144 + vocab_row] = __float2bfloat16_rn(sum);
  }
}

template <int M>
__global__ void q4_head_u8_multi_kernel(const __nv_bfloat16* __restrict__ input,
                                        const unsigned char* __restrict__ codes,
                                        const unsigned char* __restrict__ u8_scales,
                                        const float* __restrict__ row_scales,
                                        __nv_bfloat16* __restrict__ output) {
  const unsigned lane = threadIdx.x & 31;
  const unsigned vocab_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const float rscale = row_scales[vocab_row];
  const unsigned char* row_codes = codes + std::size_t(vocab_row) * (5376 / 2);
  const unsigned char* row_u8 = u8_scales + std::size_t(vocab_row) * (5376 / 32);
  float sum[M];
  #pragma unroll
  for (int r = 0; r < M; ++r) sum[r] = 0.0f;
  for (unsigned group = 0; group < 5376 / 32; ++group) {
    const unsigned k = group * 32 + lane;
    const float scale = float(row_u8[group]) * rscale;
    const unsigned char byte = row_codes[k >> 1];
    const int nibble = (k & 1) ? (byte >> 4) : (byte & 15);
    const int signed_q = (nibble >= 8) ? (nibble - 16) : nibble;
    const float wf = __bfloat162float(__float2bfloat16_rn(float(signed_q) * scale));
    #pragma unroll
    for (int r = 0; r < M; ++r) {
      sum[r] += wf * __bfloat162float(input[std::size_t(r) * 5376 + k]);
    }
  }
  #pragma unroll
  for (int r = 0; r < M; ++r) {
    float s = sum[r];
    #pragma unroll
    for (unsigned offset = 16; offset; offset >>= 1)
      s += __shfl_down_sync(0xffffffffu, s, offset);
    if (lane == 0) {
      output[std::size_t(r) * 262144 + vocab_row] = __float2bfloat16_rn(s);
    }
  }
}

inline void launch_q4_head_u8(const __nv_bfloat16* rotated_hidden,
                              const unsigned char* codes,
                              const unsigned char* u8_scales,
                              const float* row_scales,
                              __nv_bfloat16* logits,
                              unsigned rows,
                              cudaStream_t stream) {
  switch (rows) {
    case 2: q4_head_u8_multi_kernel<2><<<262144 / 4, 128, 0, stream>>>(rotated_hidden, codes, u8_scales, row_scales, logits); return;
    case 3: q4_head_u8_multi_kernel<3><<<262144 / 4, 128, 0, stream>>>(rotated_hidden, codes, u8_scales, row_scales, logits); return;
    case 4: q4_head_u8_multi_kernel<4><<<262144 / 4, 128, 0, stream>>>(rotated_hidden, codes, u8_scales, row_scales, logits); return;
    case 5: q4_head_u8_multi_kernel<5><<<262144 / 4, 128, 0, stream>>>(rotated_hidden, codes, u8_scales, row_scales, logits); return;
    case 6: q4_head_u8_multi_kernel<6><<<262144 / 4, 128, 0, stream>>>(rotated_hidden, codes, u8_scales, row_scales, logits); return;
    case 7: q4_head_u8_multi_kernel<7><<<262144 / 4, 128, 0, stream>>>(rotated_hidden, codes, u8_scales, row_scales, logits); return;
    case 8: q4_head_u8_multi_kernel<8><<<262144 / 4, 128, 0, stream>>>(rotated_hidden, codes, u8_scales, row_scales, logits); return;
    default:
      q4_head_u8_kernel<<<dim3(262144 / 4, rows), 128, 0, stream>>>(
          rotated_hidden, codes, u8_scales, row_scales, logits);
      return;
  }
}

}  // namespace gewell::gemma4_31b::g32
