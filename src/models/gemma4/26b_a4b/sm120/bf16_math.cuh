#pragma once
#include "gewell/models/gemma4/26b_a4b/model.h"
#include "bf16_activation.cuh"
#include "rope_inverse_frequency.cuh"
#include "cuda_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace gewell::gemma4_26b_a4b::sm120::bf16_math {
using B = __nv_bfloat16;
using cuda_detail::pdl_trigger;
using cuda_detail::pdl_wait;
__device__ inline float value(B x) { return __bfloat162float(x); }
__device__ inline B rounded(float x) { return __float2bfloat16_rn(x); }
static __global__ void embedding(const B* weights, B* out, unsigned token) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kHiddenSize) out[i] = rounded(value(weights[std::size_t(token) * kHiddenSize + i]) * kEmbeddingScale);
}
struct NormOutput {
  const B* weight;
  B* output;
  __device__ void operator()(float x, unsigned row, unsigned column, unsigned width) const {
    output[row*width+column] = rounded(x * (weight ? value(weight[column]) : 1.f));
  }
};
struct FeedForwardNormOutput {
  const B *shared_weight, *router_weight, *expert_weight;
  B *shared, *router, *expert;
  __device__ void operator()(float x, unsigned row, unsigned column, unsigned width) const {
    const unsigned i = row*width+column;
    shared[i] = rounded(x * value(shared_weight[column]));
    expert[i] = rounded(x * value(expert_weight[column]));
    // The router rounds the unweighted norm, the weighted product, and the
    // final scale separately. Sharing the RMS must preserve all three casts.
    router[i] = rounded(value(rounded(value(rounded(x)) * value(router_weight[column]))) *
                        (1.f / sqrtf(float(kHiddenSize))));
  }
};
template<class Output>
static __global__ void norm(const B* x, Output output, unsigned width) {
  __shared__ float sums[512];
  x += blockIdx.x * width;
  // Match the pinned Torch FP32 mean: four adjacent lanes per vector,
  // independent accumulators, then a descending tree reduction.
  float partial[4] = {0, 0, 0, 0};
  for (unsigned i = threadIdx.x * 4; i < width; i += blockDim.x * 4)
    for (unsigned j = 0; j < 4; ++j) partial[j] += value(x[i+j]) * value(x[i+j]);
  float sum = partial[0];
  for (unsigned j = 1; j < 4; ++j) sum += partial[j];
  sums[threadIdx.x] = sum; __syncthreads();
  for (unsigned stride = blockDim.x/2; stride; stride /= 2) {
    if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
    __syncthreads();
  }
  // Torch specializes scalar pow(x, -0.5) to reciprocal square root on CUDA.
  float inv = rsqrtf(sums[0] * (1.f / float(width)) + kRmsEpsilon);
  for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
    output(value(x[i]) * inv, blockIdx.x, i, width);
}
// Split the four independent reference accumulators across adjacent lanes,
// then combine them in their original order. More lanes also share the output
// transform; the reduction tree still uses exactly the original logical lanes.
template<class Output>
static __global__ void norm_parallel(const B* x, Output output,
                                    unsigned width, unsigned lanes) {
  __shared__ float sums[128];
  x += blockIdx.x * width;
  const unsigned lane = threadIdx.x / 4, part = threadIdx.x % 4;
  if (lane < lanes) {
    float partial = 0;
    for (unsigned i = lane * 4 + part; i < width; i += lanes * 4)
      partial += value(x[i]) * value(x[i]);
    const unsigned first = (threadIdx.x % 32) & ~3U;
    float sum = __shfl_sync(0xffffffff, partial, first);
    sum += __shfl_sync(0xffffffff, partial, first + 1);
    sum += __shfl_sync(0xffffffff, partial, first + 2);
    sum += __shfl_sync(0xffffffff, partial, first + 3);
    if (!part) sums[lane] = sum;
  }
  __syncthreads();
  for (unsigned stride = lanes / 2; stride; stride /= 2) {
    if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
    __syncthreads();
  }
  float inv = rsqrtf(sums[0] * (1.f / float(width)) + kRmsEpsilon);
  for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
    output(value(x[i]) * inv, blockIdx.x, i, width);
}
// Logical reduction lanes of normalize_to for a launch over `rows` rows. Fused
// kernels reproduce the same FP32 order with rms_inverse.
inline unsigned norm_lanes(unsigned rows, unsigned width) {
  unsigned dim = 1, height = 1;
  while (dim * 2 <= width / 4 && dim < 512) dim *= 2;
  while (height * 2 <= rows && height < 16) height *= 2;
  return std::min(dim, 512 / height);
}
template<class Output>
inline void normalize_to(const B* x, Output output, unsigned rows, unsigned width, cudaStream_t stream) {
  const unsigned lanes = norm_lanes(rows, width);
  // The shuffle reduction requires complete warps (four threads per lane).
  if (lanes >= 8 && lanes <= 128)
    norm_parallel<<<rows,512,0,stream>>>(x,output,width,lanes);
  else
    norm<<<rows,lanes,0,stream>>>(x,output,width);
}
inline void normalize(const B* x, const B* w, B* y, unsigned rows, unsigned width, cudaStream_t stream = nullptr) {
  normalize_to(x,NormOutput{w,y},rows,width,stream);
}
inline void normalize_feedforward(const B* x, const B* shared_weight, const B* router_weight,
                                 const B* expert_weight, B* shared, B* router, B* expert,
                                 unsigned rows, cudaStream_t stream) {
  normalize_to(x,FeedForwardNormOutput{shared_weight,router_weight,expert_weight,shared,router,expert},
               rows,kHiddenSize,stream);
}
static __global__ void add(const B* a, const B* b, B* y, unsigned n) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] = rounded(value(a[i]) + value(b[i]));
}
static __global__ void scale(B* x, const B* scalar) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i < kHiddenSize) x[i] = rounded(value(x[i]) * value(*scalar));
}
static __global__ void activation(const B* gate, const B* up, B* product, unsigned n) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) product[i] = rounded(gewell::detail::gelu_tanh_multiply_bf16(value(gate[i]), value(up[i])));
}
static __global__ void router_scale(B* x, const B* w) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i < kHiddenSize) x[i] = rounded(value(rounded(value(x[i]) * value(w[i]))) * (1.f / sqrtf(float(kHiddenSize))));
}
static __global__ void rope(const B* x, B* y, unsigned heads, bool global, unsigned position) {
  unsigned d = global ? 512 : 256, half = d / 2;
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i >= heads * d) return;
  unsigned channel = i % d, frequency = channel % half;
  if (global && frequency >= 64) { y[i] = x[i]; return; }
  float inv = global ? rope_inverse_frequency::get<true>(frequency) : rope_inverse_frequency::get<false>(frequency);
  float angle = float(position) * inv;
  B cosine = rounded(cosf(angle)), sine = rounded(sinf(angle));
  float rotated = channel < half ? -value(x[i + half]) : value(x[i - half]);
  y[i] = rounded(value(rounded(value(x[i]) * value(cosine))) + value(rounded(rotated * value(sine))));
}
// Copies a 16-byte aligned row into shared memory.
template<unsigned Width>
__device__ inline void stage(const B* source, B* target) {
  static_assert(Width % 8 == 0);
  const auto* from = reinterpret_cast<const uint4*>(source);
  auto* to = reinterpret_cast<uint4*>(target);
  for (unsigned i = threadIdx.x; i < Width / 8; i += blockDim.x) to[i] = from[i];
}
// Inverse RMS of N staged rows with the exact FP32 order of norm/norm_parallel
// for `lanes` logical lanes: four strided accumulators per lane, then the
// descending tree (its last five levels as warp shuffles). Requires
// blockDim.x >= lanes and N*Capacity tree floats. All threads must call it.
template<unsigned N, unsigned Width, unsigned Capacity>
__device__ void rms_inverses(const B* const (&x)[N], unsigned lanes, float* tree, float (&inv)[N]) {
  const unsigned t = threadIdx.x;
  if (t < lanes)
    for (unsigned n = 0; n < N; ++n) {
      float partial[4] = {0, 0, 0, 0};
      for (unsigned i = t * 4; i < Width; i += lanes * 4)
        for (unsigned j = 0; j < 4; ++j) partial[j] += value(x[n][i + j]) * value(x[n][i + j]);
      float sum = partial[0];
      for (unsigned j = 1; j < 4; ++j) sum += partial[j];
      tree[n * Capacity + t] = sum;
    }
  __syncthreads();
  for (unsigned stride = lanes / 2; stride >= 32; stride /= 2) {
    if (t < stride)
      for (unsigned n = 0; n < N; ++n) tree[n * Capacity + t] += tree[n * Capacity + t + stride];
    __syncthreads();
  }
  if (t < 32) {
    const unsigned active = lanes < 32 ? lanes : 32;
    for (unsigned n = 0; n < N; ++n) {
      float sum = t < active ? tree[n * Capacity + t] : 0.f;
      for (unsigned stride = active / 2; stride; stride /= 2) sum += __shfl_down_sync(0xffffffffu, sum, stride);
      if (!t) tree[n * Capacity] = sum;
    }
  }
  __syncthreads();
  for (unsigned n = 0; n < N; ++n) inv[n] = rsqrtf(tree[n * Capacity] * (1.f / float(Width)) + kRmsEpsilon);
  __syncthreads();
}
// One warp per (row, head): q heads get q_norm + RoPE, KV heads get k_norm +
// RoPE and the unweighted V norm (raw K on global layers). Input rows hold the
// column-concatenated Q|K[|V] projection.
struct AttentionNorm {
  const B* qkv;
  unsigned stride, k_offset, v_offset;
  const B *q_weight, *k_weight;
  B *q, *k, *v;
  const unsigned* positions;
  unsigned rows, heads, q_lanes, kv_lanes;
  bool global;
};
struct alignas(8) B4 { B v[4]; };
// Warp-resident rows: lane l holds elements 4*(l+32m)+j, m < M.
template<unsigned M>
__device__ inline void load_row(const B* x, B4 (&out)[M]) {
  #pragma unroll
  for (unsigned m = 0; m < M; ++m) out[m] = reinterpret_cast<const B4*>(x)[threadIdx.x % 32 + 32 * m];
}
template<unsigned M>
__device__ inline void store_row(B* x, const B4 (&in)[M]) {
  #pragma unroll
  for (unsigned m = 0; m < M; ++m) reinterpret_cast<B4*>(x)[threadIdx.x % 32 + 32 * m] = in[m];
}
// Inverse RMS of a warp-resident row with the exact FP32 order of
// norm/norm_parallel for lanes = 32L logical lanes: four strided accumulators
// per lane, then the descending tree. Lane l holds logical lanes l+32i, whose
// k-th stride is chunk m = i+k*L.
template<unsigned M, unsigned L>
__device__ inline float warp_rms_inverse_lanes(const B4 (&x)[M]) {
  float sums[L];
  #pragma unroll
  for (unsigned i = 0; i < L; ++i) {
    float partial[4] = {0, 0, 0, 0};
    #pragma unroll
    for (unsigned m = i; m < M; m += L)
      for (unsigned j = 0; j < 4; ++j) partial[j] += value(x[m].v[j]) * value(x[m].v[j]);
    sums[i] = partial[0];
    for (unsigned j = 1; j < 4; ++j) sums[i] += partial[j];
  }
  #pragma unroll
  for (unsigned stride = L / 2; stride; stride /= 2)
    for (unsigned i = 0; i < stride; ++i) sums[i] += sums[i + stride];
  float sum = sums[0];
  for (unsigned stride = 16; stride; stride /= 2) sum += __shfl_down_sync(0xffffffffu, sum, stride);
  return rsqrtf(__shfl_sync(0xffffffffu, sum, 0) * (1.f / float(M * 128)) + kRmsEpsilon);
}
// Requires lanes to be a power of two in [32, 32*M].
template<unsigned M, unsigned L = 1>
__device__ inline float warp_rms_inverse(const B4 (&x)[M], unsigned lanes) {
  if constexpr (2 * L <= M)
    if (lanes > 32 * L) return warp_rms_inverse<M, 2 * L>(x, lanes);
  return warp_rms_inverse_lanes<M, L>(x);
}
template<unsigned D>
static __global__ void __launch_bounds__(128) attention_norm_rope(AttentionNorm p) {
  constexpr unsigned M = D / 128;
  const unsigned slots = kQueryHeadCount + p.heads, item = blockIdx.x * 4 + threadIdx.x / 32;
  if (item >= p.rows * slots) return;
  const unsigned row = item / slots, slot = item % slots, lane = threadIdx.x % 32;
  const bool query = slot < kQueryHeadCount;
  const unsigned head = query ? slot : slot - kQueryHeadCount;
  B4 weight[M], x[M];
  load_row<M>(query ? p.q_weight : p.k_weight, weight);
  pdl_wait();
  pdl_trigger();
  const B* input = p.qkv + std::size_t(row) * p.stride;
  load_row<M>(input + (query ? 0 : p.k_offset) + head * D, x);
  const float inv = warp_rms_inverse<M>(x, query ? p.q_lanes : p.kv_lanes);
  if (!query) {
    // V is the unweighted norm of V, or of raw K on global layers.
    B4 v[M];
    float v_inv = inv;
    if (p.global) {
      for (unsigned m = 0; m < M; ++m) v[m] = x[m];
    } else {
      load_row<M>(input + p.v_offset + head * D, v);
      v_inv = warp_rms_inverse<M>(v, p.kv_lanes);
    }
    for (unsigned m = 0; m < M; ++m)
      for (unsigned j = 0; j < 4; ++j) v[m].v[j] = rounded(value(v[m].v[j]) * v_inv);
    store_row<M>(p.v + (std::size_t(row) * p.heads + head) * D, v);
  }
  float n[M][4];
  for (unsigned m = 0; m < M; ++m)
    for (unsigned j = 0; j < 4; ++j) n[m][j] = value(rounded(value(x[m].v[j]) * inv * value(weight[m].v[j])));
  // Channel c+D/2 of chunk m sits in chunk m+M/2 of the same lane.
  const float position = float(p.positions[row]);
  for (unsigned m = 0; m < M; ++m)
    for (unsigned j = 0; j < 4; ++j) x[m].v[j] = rounded(n[m][j]);
  for (unsigned m = 0; m < M / 2; ++m)
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned frequency = 4 * (lane + 32 * m) + j;
      if (p.global && frequency >= 64) continue;
      const float angle = position * (p.global ? rope_inverse_frequency::get<true>(frequency)
                                               : rope_inverse_frequency::get<false>(frequency));
      const float cosine = value(rounded(cosf(angle))), sine = value(rounded(sinf(angle)));
      const float low = n[m][j], high = n[m + M / 2][j];
      x[m].v[j] = rounded(value(rounded(low * cosine)) + value(rounded(-high * sine)));
      x[m + M / 2].v[j] = rounded(value(rounded(high * cosine)) + value(rounded(low * sine)));
    }
  store_row<M>(query ? p.q + (std::size_t(row) * kQueryHeadCount + head) * D
                     : p.k + (std::size_t(row) * p.heads + head) * D, x);
}
// h += post_attention_norm(attention), then the feed-forward input norms.
// One block per row; attention may alias feedforward.shared.
struct AttentionResidual {
  const B* attention;
  const B* weight;
  B* h;
  FeedForwardNormOutput feedforward;
  unsigned lanes;
};
static __global__ void __launch_bounds__(512) attention_residual(AttentionResidual p) {
  __shared__ __align__(16) B x[kHiddenSize], h[kHiddenSize], weights[4][kHiddenSize];
  __shared__ float tree[512];
  const unsigned row = blockIdx.x;
  const auto offset = std::size_t(row) * kHiddenSize;
  stage<kHiddenSize>(p.weight, weights[0]);
  stage<kHiddenSize>(p.feedforward.shared_weight, weights[1]);
  stage<kHiddenSize>(p.feedforward.router_weight, weights[2]);
  stage<kHiddenSize>(p.feedforward.expert_weight, weights[3]);
  pdl_wait();
  pdl_trigger();
  stage<kHiddenSize>(p.attention + offset, x);
  stage<kHiddenSize>(p.h + offset, h);
  __syncthreads();
  float inv[1];
  const B* attention[1] = {x};
  rms_inverses<1, kHiddenSize, 512>(attention, p.lanes, tree, inv);
  for (unsigned i = threadIdx.x; i < kHiddenSize; i += blockDim.x) {
    const B y = rounded(value(h[i]) + value(rounded(value(x[i]) * inv[0] * value(weights[0][i]))));
    h[i] = y;
    p.h[offset + i] = y;
  }
  __syncthreads();
  const B* residual[1] = {h};
  rms_inverses<1, kHiddenSize, 512>(residual, p.lanes, tree, inv);
  const FeedForwardNormOutput output{weights[1], weights[2], weights[3],
      p.feedforward.shared, p.feedforward.router, p.feedforward.expert};
  for (unsigned i = threadIdx.x; i < kHiddenSize; i += blockDim.x)
    output(value(h[i]) * inv[0], row, i, kHiddenSize);
}
// End of layer: h = (h + norm(norm1(mlp) + norm2(routed))) * scalar, then the
// next layer's input norm (or the final norm) into normalized. routed is the
// MoE reduction: in order j=0..7, BF16 sum of BF16(down[inverse[8r+j]] * weight).
struct LayerOutput {
  const B *mlp, *down;
  const int* inverse;
  const float* routing;
  B* h;
  const B *mlp_weight, *routed_weight, *output_weight, *scalar, *next_weight;
  B* normalized;
  unsigned lanes;
};
static __global__ void __launch_bounds__(512) layer_output(LayerOutput p) {
  __shared__ __align__(16) B mlp[kHiddenSize], routed[kHiddenSize], h[kHiddenSize], weights[4][kHiddenSize];
  __shared__ float tree[2 * 512];
  const unsigned row = blockIdx.x;
  const auto offset = std::size_t(row) * kHiddenSize;
  stage<kHiddenSize>(p.mlp_weight, weights[0]);
  stage<kHiddenSize>(p.routed_weight, weights[1]);
  stage<kHiddenSize>(p.output_weight, weights[2]);
  stage<kHiddenSize>(p.next_weight, weights[3]);
  const float scalar = value(*p.scalar);
  pdl_wait();
  pdl_trigger();
  stage<kHiddenSize>(p.mlp + offset, mlp);
  stage<kHiddenSize>(p.h + offset, h);
  const B* sources[8];
  float scales[8];
  for (unsigned j = 0; j < 8; ++j) {
    sources[j] = p.down + std::size_t(p.inverse[row * 8 + j]) * kHiddenSize;
    scales[j] = p.routing[row * 8 + j];
  }
  for (unsigned i = threadIdx.x; i < kHiddenSize; i += blockDim.x) {
    B sum = rounded(0.f);
    for (unsigned j = 0; j < 8; ++j) sum = rounded(value(sum) + value(rounded(value(sources[j][i]) * scales[j])));
    routed[i] = sum;
  }
  __syncthreads();
  float branches[2];
  const B* inputs[2] = {mlp, routed};
  rms_inverses<2, kHiddenSize, 512>(inputs, p.lanes, tree, branches);
  // mlp becomes norm1(mlp) + norm2(routed) in place.
  for (unsigned i = threadIdx.x; i < kHiddenSize; i += blockDim.x)
    mlp[i] = rounded(value(rounded(value(mlp[i]) * branches[0] * value(weights[0][i]))) +
                     value(rounded(value(routed[i]) * branches[1] * value(weights[1][i]))));
  __syncthreads();
  float inv[1];
  const B* combined[1] = {mlp};
  rms_inverses<1, kHiddenSize, 512>(combined, p.lanes, tree, inv);
  for (unsigned i = threadIdx.x; i < kHiddenSize; i += blockDim.x) {
    const B y = rounded(value(rounded(value(h[i]) + value(rounded(value(mlp[i]) * inv[0] * value(weights[2][i]))))) * scalar);
    h[i] = y;
    p.h[offset + i] = y;
  }
  __syncthreads();
  const B* residual[1] = {h};
  rms_inverses<1, kHiddenSize, 512>(residual, p.lanes, tree, inv);
  for (unsigned i = threadIdx.x; i < kHiddenSize; i += blockDim.x)
    p.normalized[offset + i] = rounded(value(h[i]) * inv[0] * value(weights[3][i]));
}
// Gate and up are column-concatenated per row: [gate | up].
static __global__ void gated_activation(const B* gate_up, B* product, unsigned n) {
  pdl_wait();
  pdl_trigger();
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const unsigned row = i / kMlpSize, column = i % kMlpSize;
  const B* x = gate_up + std::size_t(row) * 2 * kMlpSize + column;
  product[i] = rounded(gewell::detail::gelu_tanh_multiply_bf16(value(x[0]), value(x[kMlpSize])));
}
static __global__ void row_rope(const B* x,B* y,unsigned heads,bool global,const unsigned* positions,unsigned rows) {
  unsigned d=global?512:256,half=d/2,i=blockIdx.x*256+threadIdx.x;
  if (i>=rows*heads*d) return;
  unsigned channel=i%d,frequency=channel%half;
  if (global && frequency>=64) { y[i]=x[i]; return; }
  float inv=global?rope_inverse_frequency::get<true>(frequency):rope_inverse_frequency::get<false>(frequency);
  float angle=float(positions[i/(heads*d)])*inv;
  B cosine=rounded(cosf(angle)),sine=rounded(sinf(angle));
  float rotated=channel<half?-value(x[i+half]):value(x[i-half]);
  y[i]=rounded(value(rounded(value(x[i])*value(cosine)))+value(rounded(rotated*value(sine))));
}
}
