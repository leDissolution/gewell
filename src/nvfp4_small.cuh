#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace gewell::nvfp4::detail {

// Weight-streaming NVFP4 GEMM for verifier-sized row counts (one M16 tile), where
// cuBLASLt's stream-K kernel reaches only 1.0-1.3 TB/s. A block owns 16
// output columns and walks K in 1024-element chunks through a cp.async
// pipeline. Each warp copies one contiguous 512-byte run of one weight row
// per chunk (DRAM-page friendly), then computes one K64 step of the chunk;
// partials are summed in shared memory. Inputs use the packed activations
// and swizzled scales of nvfp4::Plan.
constexpr unsigned kSmallWarps = 16;
constexpr unsigned kSmallColumns = 16;
constexpr unsigned kSmallChunk = 1024;
constexpr unsigned kSmallStages = 3;

// Beyond 16 rows the per-chunk input traffic outweighs the weight-streaming
// gain over cuBLASLt (measured on the 31B down and o_proj shapes).
inline bool small_selected(unsigned rows, unsigned k, unsigned n) {
  return rows <= 16 && n <= 16384 && n % kSmallColumns == 0 && k % kSmallChunk == 0;
}

__device__ __forceinline__ std::size_t small_scale_offset(unsigned row, unsigned block,
                                                          unsigned k) {
  return (std::size_t(row / 128) * (k / 64) + block / 4) * 512 +
         (row % 32) * 16 + ((row % 128) / 32) * 4 + block % 4;
}

__device__ __forceinline__ void small_mma(float* d, const unsigned* a, unsigned b0,
                                          unsigned b1, unsigned sa, unsigned sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ void small_copy16(void* shared, const void* global) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global));
}

__device__ __forceinline__ void small_copy4(void* shared, const void* global) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
               :: "r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global));
}

// One pipeline stage: 16 weight rows then 16 input rows of a K chunk,
// followed by their K16 scales. The 16-byte row padding and odd scale stride
// keep fragment reads bank-conflict free.
struct SmallLayout {
  static constexpr unsigned steps = kSmallChunk / 64;
  static constexpr unsigned stride = kSmallChunk / 2 + 16;
  static constexpr unsigned scale_stride = steps + 1;
  static constexpr unsigned data = 32 * stride;
  static constexpr unsigned stage = data + 32 * scale_stride * 4;
  static constexpr std::size_t bytes = std::size_t(stage) * kSmallStages;
};

__global__ __launch_bounds__(kSmallWarps * 32) void small_gemm(
    const std::uint8_t* __restrict__ input, const std::uint8_t* __restrict__ input_scales,
    const std::uint8_t* __restrict__ weight, const std::uint8_t* __restrict__ weight_scales,
    float alpha, unsigned rows, unsigned k, unsigned n, __nv_bfloat16* __restrict__ output) {
  using L = SmallLayout;
  static_assert(L::steps == kSmallWarps && L::bytes >= kSmallWarps * 8 * 32 * sizeof(float));
  extern __shared__ __align__(16) std::uint8_t shared[];
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned t = lane % 4, g = lane / 4;
  const unsigned column = blockIdx.x * kSmallColumns;
  const unsigned chunks = k / kSmallChunk;

  // Staged row r < 16 is weight row column + r; row 16 + r is input row r.
  auto load = [&](unsigned chunk, unsigned buffer) {
    std::uint8_t* stage = shared + buffer * L::stage;
    auto* scales = reinterpret_cast<unsigned*>(stage + L::data);
    const std::size_t offset = std::size_t(chunk) * (kSmallChunk / 2) + lane * 16;
    for (unsigned r = warp; r < 16 + rows; r += kSmallWarps) {
      const auto* source = r < 16 ? weight + std::size_t(column + r) * (k / 2)
                                  : input + std::size_t(r - 16) * (k / 2);
      small_copy16(stage + r * L::stride + lane * 16, source + offset);
    }
    for (unsigned i = threadIdx.x; i < (16 + rows) * L::steps; i += blockDim.x) {
      const unsigned r = i / L::steps, block = (chunk * L::steps + i % L::steps) * 4;
      const auto* source = r < 16 ? weight_scales + small_scale_offset(column + r, block, k)
                                  : input_scales + small_scale_offset(r - 16, block, k);
      small_copy4(scales + r * L::scale_stride + i % L::steps, source);
    }
  };

#pragma unroll
  for (unsigned s = 0; s + 1 < kSmallStages; ++s) {
    if (s < chunks) load(s, s);
    asm volatile("cp.async.commit_group;");
  }
  float accum[8]{};
  for (unsigned chunk = 0; chunk < chunks; ++chunk) {
    asm volatile("cp.async.wait_group %0;" :: "n"(kSmallStages - 2));
    __syncthreads();
    const unsigned next = chunk + kSmallStages - 1;
    if (next < chunks) load(next, next % kSmallStages);
    asm volatile("cp.async.commit_group;");

    // Warp w computes K64 step w of the chunk.
    const std::uint8_t* stage = shared + (chunk % kSmallStages) * L::stage;
    const auto* scales = reinterpret_cast<const unsigned*>(stage + L::data);
    auto word = [&](unsigned r, unsigned byte) {
      return *reinterpret_cast<const unsigned*>(stage + r * L::stride + warp * 32 + byte);
    };
    const unsigned r0 = g, r1 = g + 8, rs = g + (lane % 2) * 8;
    const unsigned a[4] = {
        r0 < rows ? word(16 + r0, t * 4) : 0u, r1 < rows ? word(16 + r1, t * 4) : 0u,
        r0 < rows ? word(16 + r0, 16 + t * 4) : 0u, r1 < rows ? word(16 + r1, 16 + t * 4) : 0u};
    const unsigned sa = rs < rows ? scales[(16 + rs) * L::scale_stride + warp] : 0u;
#pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
      const unsigned wr = h * 8 + g;
      small_mma(accum + h * 4, a, word(wr, t * 4), word(wr, 16 + t * 4), sa,
                scales[wr * L::scale_stride + warp]);
    }
  }
  asm volatile("cp.async.wait_all;");
  __syncthreads();
  auto* partial = reinterpret_cast<float*>(shared);
#pragma unroll
  for (unsigned s = 0; s < 8; ++s) partial[(warp * 8 + s) * 32 + lane] = accum[s];
  __syncthreads();
  if (threadIdx.x < 8 * 32) {
    const unsigned s = threadIdx.x / 32, l = threadIdx.x % 32;
    float sum = 0.0F;
#pragma unroll
    for (unsigned w = 0; w < kSmallWarps; ++w) sum += partial[(w * 8 + s) * 32 + l];
    // Slot s = h * 4 + i holds element i of the mma fragment for columns h*8..h*8+7.
    const unsigned h = s / 4, i = s % 4;
    const unsigned row = l / 4 + (i / 2) * 8;
    const unsigned col = column + h * 8 + (l % 4) * 2 + i % 2;
    if (row < rows) output[std::size_t(row) * n + col] = __float2bfloat16(__fmul_rn(sum, alpha));
  }
}

// Must be called once outside graph capture before run_small_gemm.
inline cudaError_t configure_small_gemm() {
  return cudaFuncSetAttribute(small_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              int(SmallLayout::bytes));
}

inline void run_small_gemm(const std::uint8_t* input, const std::uint8_t* input_scales,
                           const std::uint8_t* weight, const std::uint8_t* weight_scales,
                           float alpha, unsigned rows, unsigned k, unsigned n,
                           __nv_bfloat16* output, cudaStream_t stream) {
  small_gemm<<<n / kSmallColumns, kSmallWarps * 32, SmallLayout::bytes, stream>>>(
      input, input_scales, weight, weight_scales, alpha, rows, k, n, output);
}

}  // namespace gewell::nvfp4::detail
