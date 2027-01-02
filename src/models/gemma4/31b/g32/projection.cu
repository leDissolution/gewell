#include "projection.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace gewell::gemma4_31b::g32 {
namespace {

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void rotate256_kernel(const __nv_bfloat16* __restrict__ x,
                                 __nv_bfloat16* __restrict__ y) {
  __shared__ float values[256];
  const int t = threadIdx.x;
  const int lane = t & 31;
  const std::size_t i = std::size_t(blockIdx.x) * 256 + t;
  float v = __bfloat162float(x[i]);
  {
    const int digit = lane & 3;
    const int base = lane - digit;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float s = __shfl_sync(0xffffffffu, v, base + j);
      sum += (j == 3 - digit ? -s : s);
    }
    v = sum * .5f;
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
    v = sum * .5f;
  }
  values[t] = v;
  __syncthreads();
  {
    const int digit = (t >> 4) & 3;
    const int base = t - digit * 16;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      sum += (j == 3 - digit ? -values[base + j * 16] : values[base + j * 16]);
    __syncthreads();
    values[t] = sum * .5f;
    __syncthreads();
  }
  {
    const int digit = (t >> 6) & 3;
    const int base = t - digit * 64;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      sum += (j == 3 - digit ? -values[base + j * 64] : values[base + j * 64]);
    y[i] = __float2bfloat16_rn(sum * .5f);
  }
}

__device__ __forceinline__ unsigned load_four(const signed char* p, int row, int col, int k) {
  if (k % 4 == 0 && col + 3 < k)
    return *reinterpret_cast<const unsigned*>(p + std::size_t(row) * k + col);
  unsigned word = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j)
    if (col + j < k)
      word |= unsigned(static_cast<unsigned char>(p[std::size_t(row) * k + col + j])) << (8 * j);
  return word;
}

__device__ __forceinline__ unsigned expand_four_lo(unsigned packed) {
  unsigned t = __byte_perm(packed, 0, 0x4140);
  unsigned bytes = (t & 0x000f000fu) | ((t << 4) & 0x0f000f00u);
  return bytes + (bytes & 0x08080808u) * 30u;
}

__device__ __forceinline__ unsigned expand_four_hi(unsigned packed) {
  unsigned t = __byte_perm(packed, 0, 0x4342);
  unsigned bytes = (t & 0x000f000fu) | ((t << 4) & 0x0f000f00u);
  return bytes + (bytes & 0x08080808u) * 30u;
}

__device__ __forceinline__ std::size_t grouped_word(int col, int kk, int k) {
  return (std::size_t(col / 8) * (k / 32) + kk / 32) * 32 + (col % 8) * 4 + (kk % 16) / 4;
}

__device__ __forceinline__ std::size_t grouped_scale(int col, int g, int groups) {
  return (std::size_t(col / 8) * groups + g) * 8 + col % 8;
}

__global__ void repack_grouped_codes(const unsigned char* input, unsigned* output, int n, int k) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t((n + 7) / 8) * 8 * k / 8) return;
  const int lane = i % 32, tile = i / 32;
  const int col = tile / (k / 32) * 8 + lane / 4;
  const int kk = tile % (k / 32) * 32 + (lane % 4) * 4;
  const auto* row = reinterpret_cast<const uint16_t*>(input + std::size_t(col) * k / 2);
  output[i] = col < n ? unsigned(row[kk / 4]) | (unsigned(row[kk / 4 + 4]) << 16) : 0;
}

__global__ void repack_grouped_scales_u8(const unsigned char* input, unsigned char* output,
                                         int n, int groups) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t((n + 7) / 8) * 8 * groups) return;
  const int col = i / (groups * 8) * 8 + i % 8, g = (i / 8) % groups;
  output[i] = col < n ? input[std::size_t(col) * groups + g] : 0;
}

__global__ void repack_row_scales_f32(const float* input, float* output, int n, int padded_n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= padded_n) return;
  output[i] = i < n ? input[i] : 0.0f;
}

__global__ void g32_u8_decode(const signed char* __restrict__ a,
                              const unsigned char* __restrict__ b,
                              const float* __restrict__ sa,
                              const unsigned char* __restrict__ sw,
                              const float* __restrict__ row_scales,
                              __nv_bfloat16* __restrict__ out,
                              int n, int k) {
  const int row = blockIdx.y, col = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (col >= n) return;
  float total = 0.0f;
  const int groups = k / 32;
  for (int g = lane; g < groups; g += 32) {
    const int kk = g * 32;
    const uint4 w = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned*>(b) + grouped_word(col, kk, k));
    const uint4 x0 = *reinterpret_cast<const uint4*>(a + std::size_t(row) * k + kk);
    const uint4 x1 = *reinterpret_cast<const uint4*>(a + std::size_t(row) * k + kk + 16);
    int dot = 0;
    dot = __dp4a(int(x0.x), int(expand_four_lo(w.x)), dot);
    dot = __dp4a(int(x0.y), int(expand_four_lo(w.y)), dot);
    dot = __dp4a(int(x0.z), int(expand_four_lo(w.z)), dot);
    dot = __dp4a(int(x0.w), int(expand_four_lo(w.w)), dot);
    dot = __dp4a(int(x1.x), int(expand_four_hi(w.x)), dot);
    dot = __dp4a(int(x1.y), int(expand_four_hi(w.y)), dot);
    dot = __dp4a(int(x1.z), int(expand_four_hi(w.z)), dot);
    dot = __dp4a(int(x1.w), int(expand_four_hi(w.w)), dot);
    const float gs = float(sw[grouped_scale(col, g, groups)]);
    total = __fmaf_rn(float(dot), gs, total);
  }
  #pragma unroll
  for (int i = 16; i; i /= 2) total += __shfl_down_sync(0xffffffffu, total, i);
  if (!lane) {
    out[std::size_t(row) * n + col] = __float2bfloat16_rn((total * sa[row]) * row_scales[col]);
  }
}

template <int M>
__global__ void g32_u8_decode_multi(const signed char* __restrict__ a,
                                    const unsigned char* __restrict__ b,
                                    const float* __restrict__ sa,
                                    const unsigned char* __restrict__ sw,
                                    const float* __restrict__ row_scales,
                                    __nv_bfloat16* __restrict__ out,
                                    int n, int k) {
  const int col = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (col >= n) return;
  float total[M];
  #pragma unroll
  for (int r = 0; r < M; ++r) total[r] = 0.0f;
  const int groups = k / 32;
  for (int g = lane; g < groups; g += 32) {
    const int kk = g * 32;
    const uint4 w = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned*>(b) + grouped_word(col, kk, k));
    const int wl0 = int(expand_four_lo(w.x));
    const int wl1 = int(expand_four_lo(w.y));
    const int wl2 = int(expand_four_lo(w.z));
    const int wl3 = int(expand_four_lo(w.w));
    const int wh0 = int(expand_four_hi(w.x));
    const int wh1 = int(expand_four_hi(w.y));
    const int wh2 = int(expand_four_hi(w.z));
    const int wh3 = int(expand_four_hi(w.w));
    const float gs = float(sw[grouped_scale(col, g, groups)]);
    #pragma unroll
    for (int r = 0; r < M; ++r) {
      const uint4 x0 = *reinterpret_cast<const uint4*>(a + std::size_t(r) * k + kk);
      const uint4 x1 = *reinterpret_cast<const uint4*>(a + std::size_t(r) * k + kk + 16);
      int dot = 0;
      dot = __dp4a(int(x0.x), wl0, dot);
      dot = __dp4a(int(x0.y), wl1, dot);
      dot = __dp4a(int(x0.z), wl2, dot);
      dot = __dp4a(int(x0.w), wl3, dot);
      dot = __dp4a(int(x1.x), wh0, dot);
      dot = __dp4a(int(x1.y), wh1, dot);
      dot = __dp4a(int(x1.z), wh2, dot);
      dot = __dp4a(int(x1.w), wh3, dot);
      total[r] = __fmaf_rn(float(dot), gs, total[r]);
    }
  }
  const float rs = row_scales[col];
  #pragma unroll
  for (int r = 0; r < M; ++r) {
    float t = total[r];
    #pragma unroll
    for (int i = 16; i; i /= 2) t += __shfl_down_sync(0xffffffffu, t, i);
    if (!lane) {
      out[std::size_t(r) * n + col] = __float2bfloat16_rn((t * sa[r]) * rs);
    }
  }
}

__global__ void g32_u8_gemm_fallback(const signed char* a, const unsigned char* b,
                                     const float* sa, const unsigned char* sw,
                                     const float* row_scales, __nv_bfloat16* out,
                                     int m, int n, int k) {
  constexpr int NT = 2;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row0 = blockIdx.x * 32 + (warp / 2) * 16 + lane / 4;
  const int col0 = blockIdx.y * (16 * NT) + (warp % 2) * (8 * NT);
  const int ak = (lane % 4) * 4, oc = (lane % 4) * 2;
  const float as0 = row0 < m ? sa[row0] : 0.f, as1 = row0 + 8 < m ? sa[row0 + 8] : 0.f;
  float total[NT][4] = {};
  const int groups = k / 32;
  for (int g = 0; g < groups; ++g) {
    int dot[NT][4] = {};
    const int kk = g * 32 + ak;
    const unsigned a0 = row0 < m ? load_four(a, row0, kk, k) : 0;
    const unsigned a1 = row0 + 8 < m ? load_four(a, row0 + 8, kk, k) : 0;
    const unsigned a2 = row0 < m ? load_four(a, row0, kk + 16, k) : 0;
    const unsigned a3 = row0 + 8 < m ? load_four(a, row0 + 8, kk + 16, k) : 0;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int col = col0 + j * 8 + lane / 4;
      const unsigned packed = col < n ? reinterpret_cast<const unsigned*>(b)[grouped_word(col, kk, k)] : 0;
      const unsigned b0 = expand_four_lo(packed), b1 = expand_four_hi(packed);
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+r"(dot[j][0]), "+r"(dot[j][1]), "+r"(dot[j][2]), "+r"(dot[j][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int col = col0 + j * 8 + oc;
      float s0 = 0.f, s1 = 0.f;
      if (col < n) {
        const auto* sw_u8 = sw + grouped_scale(col, g, groups);
        s0 = float(sw_u8[0]);
        s1 = float(sw_u8[1]);
      }
      total[j][0] = __fmaf_rn(float(dot[j][0]), s0, total[j][0]);
      total[j][1] = __fmaf_rn(float(dot[j][1]), s1, total[j][1]);
      total[j][2] = __fmaf_rn(float(dot[j][2]), s0, total[j][2]);
      total[j][3] = __fmaf_rn(float(dot[j][3]), s1, total[j][3]);
    }
  }
  #pragma unroll
  for (int j = 0; j < NT; ++j) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = row0 + (i / 2) * 8, col = col0 + j * 8 + oc + i % 2;
      if (row < m && col < n) {
        const float v = (total[j][i] * (i < 2 ? as0 : as1)) * row_scales[col];
        out[std::size_t(row) * n + col] = __float2bfloat16_rn(v);
      }
    }
  }
}

__device__ __forceinline__ void cp_async_ca_16(unsigned smem_addr, const void* gmem_ptr, bool valid) {
  int src_size = valid ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}
__device__ __forceinline__ void cp_async_cg_16(unsigned smem_addr, const void* gmem_ptr, bool valid) {
  int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}
__device__ __forceinline__ void cp_async_ca_4(unsigned smem_addr, const void* gmem_ptr, bool valid) {
  int src_size = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}
__device__ __forceinline__ void cp_async_ca_16_full(unsigned smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_cg_16_full(unsigned smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_ca_4_full(unsigned smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ int swizzle_a_chunk_64(int r, int c) {
  return c ^ ((r >> 1) & 3);
}

template<int BM, int BN, int WN_WARPS, int STAGES, bool FullTile>
__global__ void g32_u8_gemm_pipe(const signed char* __restrict__ a,
                                 const unsigned char* __restrict__ b,
                                 const float* __restrict__ sa,
                                 const unsigned char* __restrict__ sw,
                                 const float* __restrict__ row_scales,
                                 __nv_bfloat16* __restrict__ out,
                                 int m, int n, int k) {
  constexpr int G = 32;
  constexpr int BK = 64;
  constexpr int WM_WARPS = 1;
  constexpr int THREADS = WM_WARPS * WN_WARPS * 32;
  constexpr int WM = BM / WM_WARPS;
  constexpr int WN = BN / WN_WARPS;
  constexpr int MT = WM / 16;
  constexpr int NT = WN / 8;
  constexpr int BN8 = BN / 8;
  constexpr int BK32 = BK / 32;
  constexpr int BK16 = BK / 16;
  constexpr int GROUPS_PER_TILE = BK / G;
  constexpr int S_WORDS_PER_GROUP = 2;
  constexpr int A_CHUNKS = BM * BK16;
  constexpr int B_CHUNKS = BN8 * BK32 * 8;
  constexpr int S_CHUNKS = BN8 * GROUPS_PER_TILE * S_WORDS_PER_GROUP;
  constexpr int A_ITERS = (A_CHUNKS + THREADS - 1) / THREADS;
  constexpr int B_ITERS = (B_CHUNKS + THREADS - 1) / THREADS;
  constexpr int S_ITERS = (S_CHUNKS + THREADS - 1) / THREADS;
  constexpr unsigned STAGE_A_BYTES = BM * BK;
  constexpr unsigned STAGE_B_BYTES = BN8 * BK32 * 32 * sizeof(unsigned);
  constexpr unsigned STAGE_S_BYTES = S_CHUNKS * sizeof(unsigned);

  __shared__ __align__(16) signed char smem_a[STAGES][BM * BK];
  __shared__ __align__(16) unsigned smem_b[STAGES][BN8 * BK32 * 32];
  __shared__ __align__(16) unsigned smem_s[STAGES][S_CHUNKS];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / WN_WARPS;
  const int warp_n = warp % WN_WARPS;

  const int block_row = blockIdx.x * BM;
  const int block_n8 = blockIdx.y * BN8;
  const int padded_n8 = (n + 7) / 8;
  const int total_k32 = k / 32;
  const int total_groups = k / G;
  const int total_k_tiles = FullTile ? (k / BK) : ((k + BK - 1) / BK);
  const int oc = (lane & 3) * 2;

  const unsigned smem_a_base = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[0][0]));
  const unsigned smem_b_base = static_cast<unsigned>(__cvta_generic_to_shared(&smem_b[0][0]));
  const unsigned smem_s_base = static_cast<unsigned>(__cvta_generic_to_shared(&smem_s[0][0]));

  unsigned a_smem_off[A_ITERS];
  const signed char* a_gptr[A_ITERS];
  int a_col_k0[A_ITERS];
  bool a_row_ok[A_ITERS];
  #pragma unroll
  for (int it = 0; it < A_ITERS; ++it) {
    const int idx = tid + it * THREADS;
    if (idx < A_CHUNKS) {
      const int r = idx / BK16;
      const int c = idx % BK16;
      const int sc = swizzle_a_chunk_64(r, c);
      const int row = block_row + r;
      a_smem_off[it] = smem_a_base + static_cast<unsigned>((r * BK16 + sc) * 16);
      a_col_k0[it] = c * 16;
      a_row_ok[it] = FullTile || (row < m);
      a_gptr[it] = a_row_ok[it] ? (a + std::size_t(row) * k + c * 16) : a;
    } else {
      a_smem_off[it] = 0; a_col_k0[it] = 0; a_row_ok[it] = false; a_gptr[it] = a;
    }
  }

  unsigned b_smem_off[B_ITERS];
  const unsigned char* b_gptr[B_ITERS];
  int b_k32_0[B_ITERS];
  bool b_n8_ok[B_ITERS];
  #pragma unroll
  for (int it = 0; it < B_ITERS; ++it) {
    const int idx = tid + it * THREADS;
    if (idx < B_CHUNKS) {
      const int n8_local = idx / (BK32 * 8);
      const int rem = idx % (BK32 * 8);
      const int k32_local = rem >> 3;
      const int chunk16 = rem & 7;
      const int n8_global = block_n8 + n8_local;
      b_smem_off[it] = smem_b_base + static_cast<unsigned>(idx * 16);
      b_k32_0[it] = k32_local;
      b_n8_ok[it] = FullTile || (n8_global < padded_n8);
      b_gptr[it] = b_n8_ok[it]
          ? (b + ((std::size_t(n8_global) * total_k32 + k32_local) * 8 + chunk16) * 16)
          : b;
    } else {
      b_smem_off[it] = 0; b_k32_0[it] = 0; b_n8_ok[it] = false; b_gptr[it] = b;
    }
  }

  const auto* sw_u32 = reinterpret_cast<const unsigned*>(sw);
  unsigned s_smem_off[S_ITERS];
  const unsigned* s_gptr[S_ITERS];
  int s_g0[S_ITERS];
  bool s_n8_ok[S_ITERS];
  #pragma unroll
  for (int it = 0; it < S_ITERS; ++it) {
    const int idx = tid + it * THREADS;
    if (idx < S_CHUNKS) {
      const int n8_local = idx / (GROUPS_PER_TILE * S_WORDS_PER_GROUP);
      const int rem = idx % (GROUPS_PER_TILE * S_WORDS_PER_GROUP);
      const int g_local = rem / S_WORDS_PER_GROUP;
      const int w4 = rem % S_WORDS_PER_GROUP;
      const int n8_global = block_n8 + n8_local;
      s_smem_off[it] = smem_s_base + static_cast<unsigned>(idx * 4);
      s_g0[it] = g_local;
      s_n8_ok[it] = FullTile || (n8_global < padded_n8);
      s_gptr[it] = s_n8_ok[it]
          ? (sw_u32 + (std::size_t(n8_global) * total_groups + g_local) * S_WORDS_PER_GROUP + w4)
          : sw_u32;
    } else {
      s_smem_off[it] = 0; s_g0[it] = 0; s_n8_ok[it] = false; s_gptr[it] = sw_u32;
    }
  }

  unsigned a_ld_addr0[BK32][MT];
  #pragma unroll
  for (int k32 = 0; k32 < BK32; ++k32) {
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
      const int r_local = warp_m * WM + mi * 16 + (lane & 15);
      const int c_local = k32 * 2 + (lane >> 4);
      const int sc = swizzle_a_chunk_64(r_local, c_local);
      a_ld_addr0[k32][mi] = smem_a_base + static_cast<unsigned>((r_local * BK16 + sc) * 16);
    }
  }

#if defined(__GNUC__) || defined(__clang__)
  auto load_stage = [&](int s, int k_tile) __attribute__((always_inline)) {
#else
  auto load_stage = [&](int s, int k_tile) {
#endif
    const unsigned a_stage_off = static_cast<unsigned>(s) * STAGE_A_BYTES;
    const unsigned b_stage_off = static_cast<unsigned>(s) * STAGE_B_BYTES;
    const unsigned s_stage_off = static_cast<unsigned>(s) * STAGE_S_BYTES;
    if constexpr (FullTile) {
      #pragma unroll
      for (int it = 0; it < A_ITERS; ++it) {
        if (tid + it * THREADS < A_CHUNKS) {
          cp_async_ca_16_full(a_smem_off[it] + a_stage_off, a_gptr[it]);
          a_gptr[it] += BK;
        }
      }
      #pragma unroll
      for (int it = 0; it < B_ITERS; ++it) {
        if (tid + it * THREADS < B_CHUNKS) {
          cp_async_cg_16_full(b_smem_off[it] + b_stage_off, b_gptr[it]);
          b_gptr[it] += BK32 * 128;
        }
      }
      #pragma unroll
      for (int it = 0; it < S_ITERS; ++it) {
        if (tid + it * THREADS < S_CHUNKS) {
          cp_async_ca_4_full(s_smem_off[it] + s_stage_off, s_gptr[it]);
          s_gptr[it] += GROUPS_PER_TILE * S_WORDS_PER_GROUP;
        }
      }
    } else {
      const int k_base = k_tile * BK;
      const int k32_base = k_tile * BK32;
      const int g_base = k_tile * GROUPS_PER_TILE;
      #pragma unroll
      for (int it = 0; it < A_ITERS; ++it) {
        if (tid + it * THREADS < A_CHUNKS) {
          const bool valid = a_row_ok[it] && (k_base + a_col_k0[it] < k);
          cp_async_ca_16(a_smem_off[it] + a_stage_off,
                         valid ? static_cast<const void*>(a_gptr[it]) : static_cast<const void*>(a), valid);
          a_gptr[it] += BK;
        }
      }
      #pragma unroll
      for (int it = 0; it < B_ITERS; ++it) {
        if (tid + it * THREADS < B_CHUNKS) {
          const bool valid = b_n8_ok[it] && (k32_base + b_k32_0[it] < total_k32);
          cp_async_cg_16(b_smem_off[it] + b_stage_off,
                         valid ? static_cast<const void*>(b_gptr[it]) : static_cast<const void*>(b), valid);
          b_gptr[it] += BK32 * 128;
        }
      }
      #pragma unroll
      for (int it = 0; it < S_ITERS; ++it) {
        if (tid + it * THREADS < S_CHUNKS) {
          const bool valid = s_n8_ok[it] && (g_base + s_g0[it] < total_groups);
          cp_async_ca_4(s_smem_off[it] + s_stage_off,
                        valid ? static_cast<const void*>(s_gptr[it]) : static_cast<const void*>(sw_u32), valid);
          s_gptr[it] += GROUPS_PER_TILE * S_WORDS_PER_GROUP;
        }
      }
    }
  };

  float total[MT][NT][4] = {};

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < total_k_tiles) load_stage(s, s);
    asm volatile("cp.async.commit_group;\n" ::);
  }

  int read_stage = 0;
  int write_stage = STAGES - 1;
  for (int tile = 0; tile < total_k_tiles; ++tile) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    __syncthreads();
    const int load_tile = tile + STAGES - 1;
    if (load_tile < total_k_tiles) load_stage(write_stage, load_tile);
    asm volatile("cp.async.commit_group;\n" ::);

    const unsigned a_stage_off = static_cast<unsigned>(read_stage) * STAGE_A_BYTES;
    #pragma unroll
    for (int k32 = 0; k32 < GROUPS_PER_TILE; ++k32) {
      if constexpr (!FullTile) {
        if (tile * GROUPS_PER_TILE + k32 >= total_groups) break;
      }
      unsigned a_frag[MT][4];
      #pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        const unsigned addr = a_ld_addr0[k32][mi] + a_stage_off;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]),
                       "=r"(a_frag[mi][2]), "=r"(a_frag[mi][3])
                     : "r"(addr));
      }
      #pragma unroll
      for (int nj = 0; nj < NT; ++nj) {
        const int n8_local = warp_n * NT + nj;
        const unsigned packed = smem_b[read_stage][(n8_local * BK32 + k32) * 32 + lane];
        const unsigned b0 = expand_four_lo(packed);
        const unsigned b1 = expand_four_hi(packed);
        const unsigned u8_w = smem_s[read_stage][(n8_local * GROUPS_PER_TILE + k32) * 2 + ((lane & 3) >> 1)];
        const unsigned pair = (lane & 1) ? (u8_w >> 16) : u8_w;
        const float sx = float(pair & 0xffu);
        const float sy = float((pair >> 8) & 0xffu);
        int d[MT][4] = {};
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                       : "+r"(d[mi][0]), "+r"(d[mi][1]), "+r"(d[mi][2]), "+r"(d[mi][3])
                       : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                         "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                         "r"(b0), "r"(b1));
        }
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          total[mi][nj][0] = __fmaf_rn(float(d[mi][0]), sx, total[mi][nj][0]);
          total[mi][nj][1] = __fmaf_rn(float(d[mi][1]), sy, total[mi][nj][1]);
          total[mi][nj][2] = __fmaf_rn(float(d[mi][2]), sx, total[mi][nj][2]);
          total[mi][nj][3] = __fmaf_rn(float(d[mi][3]), sy, total[mi][nj][3]);
        }
      }
    }
    if (++read_stage == STAGES) read_stage = 0;
    if (++write_stage == STAGES) write_stage = 0;
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  float as_val[MT][2];
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
    const int r0 = block_row + warp_m * WM + mi * 16 + (lane >> 2);
    if constexpr (FullTile) {
      as_val[mi][0] = sa[r0];
      as_val[mi][1] = sa[r0 + 8];
    } else {
      as_val[mi][0] = r0 < m ? sa[r0] : 0.f;
      as_val[mi][1] = r0 + 8 < m ? sa[r0 + 8] : 0.f;
    }
  }

  #pragma unroll
  for (int nj = 0; nj < NT; ++nj) {
    const int c0 = (block_n8 + warp_n * NT + nj) * 8 + oc;
    const float rs0 = (FullTile || c0 < n) ? row_scales[c0] : 0.f;
    const float rs1 = (FullTile || c0 + 1 < n) ? row_scales[c0 + 1] : 0.f;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
      const int r0 = block_row + warp_m * WM + mi * 16 + (lane >> 2);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = r0 + (i >> 1) * 8;
        const int col = c0 + (i & 1);
        if (FullTile || (row < m && col < n)) {
          const float v = (total[mi][nj][i] * as_val[mi][i >> 1]) * ((i & 1) ? rs1 : rs0);
          out[std::size_t(row) * n + col] = __float2bfloat16_rn(v);
        }
      }
    }
  }
}

__global__ void w8_decode(const signed char* __restrict__ a,
                          const unsigned char* __restrict__ b,
                          const float* __restrict__ sa,
                          const float* __restrict__ sb,
                          __nv_bfloat16* __restrict__ out,
                          int n, int k) {
  const int row = blockIdx.y, col = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (col >= n) return;
  int sum = 0;
  const auto* a_row = a + std::size_t(row) * k;
  const auto* b_row = reinterpret_cast<const signed char*>(b) + std::size_t(col) * k;
  if ((k & 15) == 0 &&
      ((reinterpret_cast<std::uintptr_t>(a_row) & 15) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(b_row) & 15) == 0)) {
    const auto* a4 = reinterpret_cast<const uint4*>(a_row);
    const auto* b4 = reinterpret_cast<const uint4*>(b_row);
    const int n16 = k >> 4;
    for (int i = lane; i < n16; i += 32) {
      const uint4 av = a4[i];
      const uint4 bv = b4[i];
      sum = __dp4a(int(av.x), int(bv.x), sum);
      sum = __dp4a(int(av.y), int(bv.y), sum);
      sum = __dp4a(int(av.z), int(bv.z), sum);
      sum = __dp4a(int(av.w), int(bv.w), sum);
    }
  } else {
    for (int kk = lane * 4; kk < k; kk += 128)
      sum = __dp4a(int(load_four(a, row, kk, k)),
                   int(load_four(reinterpret_cast<const signed char*>(b), col, kk, k)), sum);
  }
  #pragma unroll
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if (!lane) {
    out[std::size_t(row) * n + col] = __float2bfloat16_rn((float(sum) * sa[row]) * sb[col]);
  }
}

template <int M>
__global__ void w8_decode_multi(const signed char* __restrict__ a,
                                const unsigned char* __restrict__ b,
                                const float* __restrict__ sa,
                                const float* __restrict__ sb,
                                __nv_bfloat16* __restrict__ out,
                                int n, int k) {
  const int col = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (col >= n) return;
  int sum[M];
  #pragma unroll
  for (int r = 0; r < M; ++r) sum[r] = 0;
  const auto* b_row = reinterpret_cast<const signed char*>(b) + std::size_t(col) * k;
  const auto* b4 = reinterpret_cast<const uint4*>(b_row);
  const int n16 = k >> 4;
  for (int i = lane; i < n16; i += 32) {
    const uint4 bv = b4[i];
    #pragma unroll
    for (int r = 0; r < M; ++r) {
      const uint4 av = reinterpret_cast<const uint4*>(a + std::size_t(r) * k)[i];
      sum[r] = __dp4a(int(av.x), int(bv.x), sum[r]);
      sum[r] = __dp4a(int(av.y), int(bv.y), sum[r]);
      sum[r] = __dp4a(int(av.z), int(bv.z), sum[r]);
      sum[r] = __dp4a(int(av.w), int(bv.w), sum[r]);
    }
  }
  const float ws = sb[col];
  #pragma unroll
  for (int r = 0; r < M; ++r) {
    int s = sum[r];
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
      s += __shfl_down_sync(0xffffffffu, s, offset);
    if (!lane) {
      out[std::size_t(r) * n + col] = __float2bfloat16_rn((float(s) * sa[r]) * ws);
    }
  }
}

template<int BlockM>
__global__ void w8_gemm_wmma(const signed char* a, const unsigned char* b,
                             const float* sa, const float* sb,
                             __nv_bfloat16* out, int* partials,
                             int m, int n, int k) {
  using namespace nvcuda;
  constexpr int stride = 144, words = stride / 4;
  __shared__ __align__(32) unsigned storage[(BlockM + 64) * words];
  unsigned* aw = storage;
  unsigned* bw = storage + BlockM * words;
  const auto* at = reinterpret_cast<const signed char*>(aw);
  const auto* bt = reinterpret_cast<const signed char*>(bw);
  int* ct = reinterpret_cast<int*>(storage);
  const int t = threadIdx.x, warp = t / 32;
  const int wm = (warp / 2) * 16, wn = (warp % 2) * 32;
  const int row0 = blockIdx.y * BlockM, col0 = blockIdx.x * 64;
  wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2];
  wmma::fill_fragment(acc[0], 0);
  wmma::fill_fragment(acc[1], 0);
  const auto* bs = reinterpret_cast<const signed char*>(b);
  for (int kk = blockIdx.z * 128; kk < k; kk += gridDim.z * 128) {
    for (int i = t; i < BlockM * 32; i += blockDim.x) {
      const int r = i / 32, c = (i % 32) * 4;
      aw[r * words + c / 4] = row0 + r < m && kk + c < k ? load_four(a, row0 + r, kk + c, k) : 0;
    }
    for (int i = t; i < 64 * 32; i += blockDim.x) {
      const int r = i / 32, c = (i % 32) * 4;
      bw[r * words + c / 4] = col0 + r < n && kk + c < k ? load_four(bs, col0 + r, kk + c, k) : 0;
    }
    __syncthreads();
    #pragma unroll
    for (int offset = 0; offset < 128; offset += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> af;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> bf;
      wmma::load_matrix_sync(af, at + wm * stride + offset, stride);
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::load_matrix_sync(bf, bt + (wn + j * 16) * stride + offset, stride);
        wmma::mma_sync(acc[j], af, bf, acc[j]);
      }
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(ct + wm * 64 + wn, acc[0], 64, wmma::mem_row_major);
  wmma::store_matrix_sync(ct + wm * 64 + wn + 16, acc[1], 64, wmma::mem_row_major);
  __syncthreads();
  for (int i = t; i < BlockM * 64; i += blockDim.x) {
    const int row = row0 + i / 64, col = col0 + i % 64;
    if (row < m && col < n) {
      const std::size_t index = std::size_t(row) * n + col;
      if (gridDim.z > 1) {
        partials[std::size_t(blockIdx.z) * m * n + index] = ct[i];
      } else {
        out[index] = __float2bfloat16_rn((float(ct[i]) * sa[row]) * sb[col]);
      }
    }
  }
}

__global__ void finish_split_w8(const int* partials, const float* sa, const float* sb,
                                __nv_bfloat16* out, int m, int n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t size = std::size_t(m) * n;
  if (i >= size) return;
  int sum = 0;
  #pragma unroll
  for (int s = 0; s < 4; ++s) sum += partials[std::size_t(s) * size + i];
  out[i] = __float2bfloat16_rn((float(sum) * sa[i / n]) * sb[i % n]);
}

template<int BM, int BN, int BK, int WM_WARPS, int WN_WARPS, int STAGES>
__global__ void w8_gemm_pipe(const signed char* __restrict__ a,
                             const signed char* __restrict__ b,
                             const float* __restrict__ sa,
                             const float* __restrict__ sb,
                             __nv_bfloat16* __restrict__ out,
                             int m, int n, int k) {
  static_assert(BK == 64, "BK must be 64");
  constexpr int THREADS = WM_WARPS * WN_WARPS * 32;
  constexpr int WM = BM / WM_WARPS;
  constexpr int WN = BN / WN_WARPS;
  constexpr int MT = WM / 16;
  constexpr int NT = WN / 8;
  constexpr int BK16 = BK / 16;

  __shared__ __align__(16) signed char smem_a[STAGES][BM * BK];
  __shared__ __align__(16) signed char smem_b[STAGES][BN * BK];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / WN_WARPS;
  const int warp_n = warp % WN_WARPS;
  const int block_row = blockIdx.x * BM;
  const int block_col = blockIdx.y * BN;
  const int total_k_tiles = k / BK;

  auto swizzle = [](int r, int c) -> int { return c ^ ((r >> 1) & 3); };

  auto load_stage = [&](int s, int k_tile) {
    const int k_base = k_tile * BK;
    #pragma unroll
    for (int idx = tid; idx < BM * BK16; idx += THREADS) {
      const int r = idx / BK16;
      const int c = idx % BK16;
      const int sc = swizzle(r, c);
      const int row = block_row + r;
      const bool valid = row < m;
      const void* gptr = valid ? static_cast<const void*>(a + std::size_t(row) * k + k_base + c * 16)
                               : static_cast<const void*>(a);
      unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(&smem_a[s][(r * BK16 + sc) * 16]));
      int src_size = valid ? 16 : 0;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_addr), "l"(gptr), "r"(src_size));
    }
    #pragma unroll
    for (int idx = tid; idx < BN * BK16; idx += THREADS) {
      const int r = idx / BK16;
      const int c = idx % BK16;
      const int sc = swizzle(r, c);
      const int col = block_col + r;
      const bool valid = col < n;
      const void* gptr = valid ? static_cast<const void*>(b + std::size_t(col) * k + k_base + c * 16)
                               : static_cast<const void*>(b);
      unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(&smem_b[s][(r * BK16 + sc) * 16]));
      int src_size = valid ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_addr), "l"(gptr), "r"(src_size));
    }
  };

  int acc[MT][NT][4] = {};

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < total_k_tiles) load_stage(s, s);
    asm volatile("cp.async.commit_group;\n" ::);
  }

  for (int tile = 0; tile < total_k_tiles; ++tile) {
    const int read_stage = tile % STAGES;
    const int load_tile = tile + STAGES - 1;
    const int write_stage = load_tile % STAGES;
    asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    __syncthreads();
    if (load_tile < total_k_tiles) load_stage(write_stage, load_tile);
    asm volatile("cp.async.commit_group;\n" ::);

    #pragma unroll
    for (int k32 = 0; k32 < 2; ++k32) {
      unsigned a_frag[MT][4];
      #pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        const int r_local = warp_m * WM + mi * 16 + (lane & 15);
        const int c_local = k32 * 2 + (lane >> 4);
        const int sc = swizzle(r_local, c_local);
        unsigned addr = static_cast<unsigned>(
            __cvta_generic_to_shared(&smem_a[read_stage][(r_local * BK16 + sc) * 16]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]),
                       "=r"(a_frag[mi][2]), "=r"(a_frag[mi][3])
                     : "r"(addr));
      }
      #pragma unroll
      for (int nj = 0; nj < NT; ++nj) {
        const int r_local = warp_n * WN + nj * 8 + (lane & 7);
        const int c_local = k32 * 2 + ((lane >> 3) & 1);
        const int sc = swizzle(r_local, c_local);
        unsigned addr = static_cast<unsigned>(
            __cvta_generic_to_shared(&smem_b[read_stage][(r_local * BK16 + sc) * 16]));
        unsigned b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(addr));
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                       : "+r"(acc[mi][nj][0]), "+r"(acc[mi][nj][1]),
                         "+r"(acc[mi][nj][2]), "+r"(acc[mi][nj][3])
                       : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                         "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                         "r"(b0), "r"(b1));
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  const int oc = (lane & 3) * 2;
  #pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
    const int r0 = block_row + warp_m * WM + mi * 16 + (lane >> 2);
    const float as0 = r0 < m ? sa[r0] : 0.f;
    const float as1 = r0 + 8 < m ? sa[r0 + 8] : 0.f;
    #pragma unroll
    for (int nj = 0; nj < NT; ++nj) {
      const int c0 = block_col + warp_n * WN + nj * 8 + oc;
      const float bs0 = c0 < n ? sb[c0] : 0.f;
      const float bs1 = c0 + 1 < n ? sb[c0 + 1] : 0.f;
      const int rows[4] = {r0, r0, r0 + 8, r0 + 8};
      const int cols[4] = {c0, c0 + 1, c0, c0 + 1};
      const float sas[4] = {as0, as0, as1, as1};
      const float sbs[4] = {bs0, bs1, bs0, bs1};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (rows[i] < m && cols[i] < n) {
          out[std::size_t(rows[i]) * n + cols[i]] =
              __float2bfloat16_rn((float(acc[mi][nj][i]) * sas[i]) * sbs[i]);
        }
      }
    }
  }
}

}  // namespace

std::size_t w8_partial_bytes(int m, int n) {
  return m > 2 && m <= 128 ? std::size_t(m) * n * 16 : 0;
}

void rotate_h256(const __nv_bfloat16* input, __nv_bfloat16* output,
                 int rows, int k, cudaStream_t stream) {
  if (rows <= 0 || k <= 0 || k % 256 != 0)
    throw std::invalid_argument("invalid H256 rotation shape");
  rotate256_kernel<<<std::size_t(rows) * (k / 256), 256, 0, stream>>>(input, output);
  check_cuda(cudaGetLastError());
}

void repack_g32_u8(const unsigned char* weight, const unsigned char* u8_scales,
                   const float* row_scales, unsigned char* packed,
                   unsigned char* packed_scales, float* packed_row_scales,
                   int n, int k, cudaStream_t stream) {
  if (n <= 0 || k <= 0 || k % 32 != 0)
    throw std::invalid_argument("invalid G32 u8 repack shape");
  const int padded_n = (n + 7) / 8 * 8;
  const std::size_t words = std::size_t(padded_n) * k / 8;
  repack_grouped_codes<<<(words + 255) / 256, 256, 0, stream>>>(
      weight, reinterpret_cast<unsigned*>(packed), n, k);
  const std::size_t scale_count = std::size_t(padded_n) * (k / 32);
  repack_grouped_scales_u8<<<(scale_count + 255) / 256, 256, 0, stream>>>(
      u8_scales, packed_scales, n, k / 32);
  repack_row_scales_f32<<<(padded_n + 255) / 256, 256, 0, stream>>>(
      row_scales, packed_row_scales, n, padded_n);
  check_cuda(cudaGetLastError());
}

void project_g32_u8(const signed char* codes, const unsigned char* weight,
                    const float* activation_scales,
                    const unsigned char* weight_scales,
                    const float* row_scales, __nv_bfloat16* output,
                    int m, int n, int k, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0 || k % 32 != 0)
    throw std::invalid_argument("invalid G32 u8 projection shape");
  if (m == 1) {
    g32_u8_decode<<<dim3((n + 3) / 4, 1), 128, 0, stream>>>(
        codes, weight, activation_scales, weight_scales, row_scales, output, n, k);
  } else if (m <= 8) {
    const dim3 grid((n + 3) / 4, 1);
    switch (m) {
      case 2: g32_u8_decode_multi<2><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, row_scales, output, n, k); break;
      case 3: g32_u8_decode_multi<3><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, row_scales, output, n, k); break;
      case 4: g32_u8_decode_multi<4><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, row_scales, output, n, k); break;
      case 5: g32_u8_decode_multi<5><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, row_scales, output, n, k); break;
      case 6: g32_u8_decode_multi<6><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, row_scales, output, n, k); break;
      case 7: g32_u8_decode_multi<7><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, row_scales, output, n, k); break;
      case 8: g32_u8_decode_multi<8><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, row_scales, output, n, k); break;
    }
  } else if ((reinterpret_cast<std::uintptr_t>(codes) & 15) == 0) {
    const int tiles64 = ((m + 63) / 64) * ((n + 63) / 64);
    if (tiles64 < 200 && m >= 64) {
      const dim3 grid((m + 63) / 64, (n + 47) / 48);
      if (m % 64 == 0 && n % 48 == 0 && k % 64 == 0) {
        g32_u8_gemm_pipe<64, 48, 3, 3, true><<<grid, 96, 0, stream>>>(
            codes, weight, activation_scales, weight_scales, row_scales, output, m, n, k);
      } else {
        g32_u8_gemm_pipe<64, 48, 3, 3, false><<<grid, 96, 0, stream>>>(
            codes, weight, activation_scales, weight_scales, row_scales, output, m, n, k);
      }
    } else {
      const dim3 grid((m + 63) / 64, (n + 63) / 64);
      if (m % 64 == 0 && n % 64 == 0 && k % 64 == 0) {
        g32_u8_gemm_pipe<64, 64, 4, 3, true><<<grid, 128, 0, stream>>>(
            codes, weight, activation_scales, weight_scales, row_scales, output, m, n, k);
      } else {
        g32_u8_gemm_pipe<64, 64, 4, 3, false><<<grid, 128, 0, stream>>>(
            codes, weight, activation_scales, weight_scales, row_scales, output, m, n, k);
      }
    }
  } else {
    g32_u8_gemm_fallback<<<dim3((m + 31) / 32, (n + 31) / 32), 128, 0, stream>>>(
        codes, weight, activation_scales, weight_scales, row_scales, output, m, n, k);
  }
  check_cuda(cudaGetLastError());
}

void project_w8(const signed char* codes, const unsigned char* weight,
                const float* activation_scales, const float* weight_scales,
                __nv_bfloat16* output, int* partials,
                int m, int n, int k, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0 || k % 2 != 0)
    throw std::invalid_argument("invalid W8 projection shape");
  if (m == 1) {
    w8_decode<<<dim3((n + 3) / 4, 1), 128, 0, stream>>>(
        codes, weight, activation_scales, weight_scales, output, n, k);
  } else if (m <= 8 && (k & 15) == 0 &&
             ((reinterpret_cast<std::uintptr_t>(codes) & 15) == 0) &&
             ((reinterpret_cast<std::uintptr_t>(weight) & 15) == 0)) {
    const dim3 grid((n + 3) / 4, 1);
    switch (m) {
      case 2: w8_decode_multi<2><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, output, n, k); break;
      case 3: w8_decode_multi<3><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, output, n, k); break;
      case 4: w8_decode_multi<4><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, output, n, k); break;
      case 5: w8_decode_multi<5><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, output, n, k); break;
      case 6: w8_decode_multi<6><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, output, n, k); break;
      case 7: w8_decode_multi<7><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, output, n, k); break;
      case 8: w8_decode_multi<8><<<grid, 128, 0, stream>>>(codes, weight, activation_scales, weight_scales, output, n, k); break;
    }
  } else if (m > 8 && k % 64 == 0 &&
             (reinterpret_cast<std::uintptr_t>(codes) & 15) == 0 &&
             (reinterpret_cast<std::uintptr_t>(weight) & 15) == 0) {
    w8_gemm_pipe<64, 64, 64, 2, 4, 4><<<dim3((m + 63) / 64, (n + 63) / 64), 256, 0, stream>>>(
        codes, reinterpret_cast<const signed char*>(weight), activation_scales, weight_scales,
        output, m, n, k);
  } else {
    const int splits = m <= 128 ? 4 : 1;
    if (m <= 8) {
      w8_gemm_wmma<16><<<dim3((n + 63) / 64, 1, splits), 64, 0, stream>>>(
          codes, weight, activation_scales, weight_scales, output, partials, m, n, k);
    } else {
      w8_gemm_wmma<64><<<dim3((n + 63) / 64, (m + 63) / 64, splits), 256, 0, stream>>>(
          codes, weight, activation_scales, weight_scales, output, partials, m, n, k);
    }
    if (splits > 1) {
      finish_split_w8<<<(std::size_t(m) * n + 255) / 256, 256, 0, stream>>>(
          partials, activation_scales, weight_scales, output, m, n);
    }
  }
  check_cuda(cudaGetLastError());
}

}  // namespace gewell::gemma4_31b::g32
