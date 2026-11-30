#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gewell::gemma4_31b::g32 {

// Scratch bytes required for W8 split-K partial sums (M <= 128).
std::size_t w8_partial_bytes(int m, int n);

// H256 regular Hadamard rotation in FP32 with one final BF16 rounding.
// Used to prepare final-normed hidden states for the H256 W4 G32 u8 output head.
void rotate_h256(const __nv_bfloat16* input, __nv_bfloat16* output,
                 int rows, int k, cudaStream_t stream);

// Repack row-major disk W4 G32 u8 weights into the [padded_N/8, K/32, 8, 4]
// execution layout. Inputs and outputs must be disjoint; allocates nothing.
void repack_g32_u8(const unsigned char* weight, const unsigned char* u8_scales,
                   const float* row_scales, unsigned char* packed,
                   unsigned char* packed_scales, float* packed_row_scales,
                   int n, int k, cudaStream_t stream);

// Symmetric W4 G32 u8 projection with per-token INT8 activations.
void project_g32_u8(const signed char* codes, const unsigned char* weight,
                    const float* activation_scales,
                    const unsigned char* weight_scales,
                    const float* row_scales, __nv_bfloat16* output,
                    int m, int n, int k, cudaStream_t stream);

// Symmetric W8 per-row FP32-scale projection with per-token INT8 activations.
void project_w8(const signed char* codes, const unsigned char* weight,
                const float* activation_scales, const float* weight_scales,
                __nv_bfloat16* output, int* partials,
                int m, int n, int k, cudaStream_t stream);

}  // namespace gewell::gemma4_31b::g32
