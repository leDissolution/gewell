#include "gewell/mtp_assistant.h"

#include "gewell/bf16_primitives.h"
#include "gewell/mtp_attention.h"
#include "gewell/models/gemma4/26b_a4b/model.h"
#include "models/gemma4/31b/g32/fused_prep.cuh"
#include "models/gemma4/31b/g32/projection.h"
#include "cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace gewell::mtp_assistant {
namespace {

namespace model = gemma4_31b;
namespace primitives = bf16_primitives;
constexpr std::uint32_t kHidden = model::kAssistantHiddenSize;
constexpr std::uint32_t kMlp = model::kAssistantMlpSize;
static_assert(model::kAssistantPhysicalTensorCount == 48);
static_assert(model::kAssistantLayerCount == 4 && model::kAssistantLayerTensorCount == 11);
static_assert(model::kAssistantEmbeddingPhysicalId == 1188 && model::kAssistantFinalNormPhysicalId == 1233);
static_assert(model::kAssistantPreProjectionPhysicalId == 1234 && model::kAssistantPostProjectionPhysicalId == 1235);
constexpr std::uint32_t kThreads = 256;

void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(std::string("MTP assistant: ") + message);
}

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("MTP assistant ") + operation + ": " + cudaGetErrorString(status));
}

void validate_cache(const FrozenCache& cache, model::AttentionKind kind, unsigned heads = 32) {
  require(cache.processed_tokens > 0 && cache.processed_tokens < 262'144,
          "frozen prefix must leave a valid pending position");
  if (kind == model::AttentionKind::local) {
    require(cache.local_key && cache.local_value,
            "a complete separate local K/V cache view is required");
    return;
  }
  require(kind == model::AttentionKind::global, "invalid attention kind");
  const bool paged = cache.global.page_pool != nullptr;
  require(paged != (cache.global_compact != nullptr),
          "exactly one compact global cache view is required");
  if (paged) {
    require(cache.global.page_offsets && cache.global.page_tokens == 256 &&
                cache.global.page_count >= (cache.processed_tokens + 255) / 256,
            "global page table does not cover the frozen prefix");
    const std::size_t layer_elements = static_cast<std::size_t>(heads / 8) * 256 * kv_cache::row_words(640, cache.global.format, 2);
    require(cache.global.page_stride_elements >= layer_elements &&
                cache.global.layer_offset_elements <= cache.global.page_stride_elements - layer_elements,
            "global layer view exceeds a page");
  } else {
    require(cache.global_capacity >= cache.processed_tokens && cache.global_capacity <= 262'144,
            "contiguous global capacity does not cover the frozen prefix");
  }
}

kv_cache::DeviceView global_cache_view(const FrozenCache& cache) {
  kv_cache::DeviceView view{};
  view.key = const_cast<BFloat16*>(cache.global_compact);
  view.capacity = cache.global_capacity;
  view.page_pool = cache.global.page_pool;
  view.page_offsets = const_cast<std::uint64_t*>(cache.global.page_offsets);
  view.page_tokens = cache.global.page_tokens;
  view.page_count = cache.global.page_count;
  view.page_stride_elements = cache.global.page_stride_elements;
  view.layer_offset_elements = cache.global.layer_offset_elements;
  view.format = cache.global.page_pool ? cache.global.format : cache.global_format;
  return view;
}

kv_cache::DeviceView local_cache_view(const FrozenCache& cache) {
  kv_cache::DeviceView view{};
  view.key = const_cast<BFloat16*>(cache.local_key);
  view.value = const_cast<BFloat16*>(cache.local_value);
  view.capacity = 1024;
  view.format = cache.local_format;
  return view;
}

// Embedding scales are already rounded to BF16 (31B 73.5, 26B 53). The
// assistant always uses the target table, not its own tied output table.
struct EmbeddingInput {
  const std::uint32_t* token;
  const BFloat16* hidden;
  BFloat16* output;
};
constexpr unsigned kEmbeddingBatch = 128;
struct EmbeddingBatch { EmbeddingInput inputs[kEmbeddingBatch]; };

struct TokenPtrBatch { const std::uint32_t* tokens[kEmbeddingBatch]; };

__global__ void gather_token_ptrs(const __grid_constant__ TokenPtrBatch batch,
                                  std::uint32_t* out, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = *batch.tokens[i];
}

template <unsigned Width>
__global__ void staged_embedding_with_feedback(const BFloat16* staged_embed, float scale,
                                               const __grid_constant__ EmbeddingBatch batch) {
  const auto& input = batch.inputs[blockIdx.y];
  const unsigned d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= Width) return;
  input.output[d] = __float2bfloat16_rn(
      __bfloat162float(staged_embed[std::size_t(blockIdx.y) * Width + d]) * scale);
  input.output[Width + d] = input.hidden[d];
}

template <unsigned Width, unsigned Vocabulary>
__global__ void embedding_with_feedback(const BFloat16* table, float scale,
                                        const __grid_constant__ EmbeddingBatch batch) {
  const auto& input = batch.inputs[blockIdx.y];
  const unsigned d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= Width) return;
  const auto token = *input.token;
  if (token < Vocabulary)
    input.output[d] = __float2bfloat16_rn(
        __bfloat162float(table[std::size_t(token) * Width + d]) * scale);
  input.output[Width + d] = input.hidden[d];
}

__device__ float block_reduce(float value, float* values) {
  values[threadIdx.x] = value;
  __syncthreads();
  for (unsigned delta = kThreads / 2; delta; delta /= 2) {
    if (threadIdx.x < delta)
      values[threadIdx.x] += values[threadIdx.x + delta];
    __syncthreads();
  }
  return values[0];
}

__global__ void hidden_norm(const BFloat16* input, const BFloat16* scale,
                            BFloat16* output) {
  input += std::size_t(blockIdx.x) * kHidden;
  output += std::size_t(blockIdx.x) * kHidden;
  __shared__ float reduction[kThreads];
  float sum = 0.0F;
  for (unsigned i = threadIdx.x; i < kHidden; i += kThreads) {
    const float x = __bfloat162float(input[i]);
    sum += x * x;
  }
  sum = block_reduce(sum, reduction);
  const float inverse = powf(sum / static_cast<float>(kHidden) + 1.0e-6F, -0.5F);
  for (unsigned i = threadIdx.x; i < kHidden; i += kThreads)
    output[i] = __float2bfloat16_rn(__bfloat162float(input[i]) * inverse * __bfloat162float(scale[i]));
}

void norm(const BFloat16* input, const BFloat16* scale, BFloat16* output,
          unsigned rows, cudaStream_t stream) {
  hidden_norm<<<rows, kThreads, 0, stream>>>(input, scale, output);
  check_cuda(cudaGetLastError(), "hidden normalization launch");
}

__global__ void fused_rms_prep_1024_kernel(
    const BFloat16* __restrict__ input, const BFloat16* __restrict__ weight,
    signed char* __restrict__ codes, float* __restrict__ scales) {
  constexpr int K = 1024;
  constexpr int CHUNKS = K / 256;
  __shared__ float smem[256];
  const int t = threadIdx.x;
  const std::size_t row_off = std::size_t(blockIdx.x) * K;
  const BFloat16* in_row = input + row_off;

  float vals[CHUNKS];
  float sum = 0.0F;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const float v = __bfloat162float(in_row[j * 256 + t]);
    vals[j] = v;
    sum += v * v;
  }
  const float inv_rms = powf(
      gemma4_31b::g32::exact_tree_sum_256(sum, smem) / static_cast<float>(K) + 1.0e-6F, -0.5F);

  float maximum = 0.0F;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const int idx = j * 256 + t;
    const BFloat16 normed = __float2bfloat16_rn((vals[j] * inv_rms) * __bfloat162float(weight[idx]));
    const BFloat16 rot = __float2bfloat16_rn(
        gemma4_31b::g32::rotate256_block(__bfloat162float(normed), smem));
    const float rf = __bfloat162float(rot);
    vals[j] = rf;
    maximum = fmaxf(maximum, fabsf(rf));
  }
  const float row_max = gemma4_31b::g32::block_max_256(maximum, smem);
  const float scale = row_max == 0.0F ? 1.0F
      : fmaxf(float(double(row_max) / 127.0), __int_as_float(1));
  if (!t) scales[blockIdx.x] = scale;
  const float inv_scale = __fdiv_rn(1.0F, scale);
  const bool fast_ok = isfinite(inv_scale) && inv_scale > 0.0F;
  signed char* out_q = codes + row_off;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j)
    out_q[j * 256 + t] = gemma4_31b::g32::quantize_elem_a8(vals[j], scale, inv_scale, fast_ok);
}

template <bool Feedforward>
__global__ void fused_residual_norm_prep_1024_kernel(
    const BFloat16* __restrict__ branch, const BFloat16* __restrict__ post_weight,
    const BFloat16* __restrict__ residual, const BFloat16* __restrict__ scalar,
    BFloat16* __restrict__ state_out, const BFloat16* __restrict__ next_weight,
    BFloat16* __restrict__ norm_out, signed char* __restrict__ codes,
    float* __restrict__ scales) {
  constexpr int K = 1024;
  constexpr int CHUNKS = K / 256;
  __shared__ float smem[256];
  const int t = threadIdx.x;
  const std::size_t row_off = std::size_t(blockIdx.x) * K;
  const BFloat16* b_row = branch + row_off;
  const BFloat16* r_row = residual + row_off;
  BFloat16* s_row = state_out + row_off;

  float vals[CHUNKS];
  float sum1 = 0.0F;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const float v = __bfloat162float(b_row[j * 256 + t]);
    vals[j] = v;
    sum1 += v * v;
  }
  const float inv_rms1 = powf(
      gemma4_31b::g32::exact_tree_sum_256(sum1, smem) / static_cast<float>(K) + 1.0e-6F, -0.5F);
  const float layer_scale = Feedforward ? __bfloat162float(scalar[0]) : 1.0F;

  float sum2 = 0.0F;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const int idx = j * 256 + t;
    const BFloat16 post = __float2bfloat16_rn((vals[j] * inv_rms1) * __bfloat162float(post_weight[idx]));
    BFloat16 state = __float2bfloat16_rn(__bfloat162float(r_row[idx]) + __bfloat162float(post));
    if constexpr (Feedforward)
      state = __float2bfloat16_rn(__bfloat162float(state) * layer_scale);
    s_row[idx] = state;
    const float sf = __bfloat162float(state);
    vals[j] = sf;
    sum2 += sf * sf;
  }
  const float inv_rms2 = powf(
      gemma4_31b::g32::exact_tree_sum_256(sum2, smem) / static_cast<float>(K) + 1.0e-6F, -0.5F);

  BFloat16* n_row = norm_out ? (norm_out + row_off) : nullptr;
  float maximum = 0.0F;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j) {
    const int idx = j * 256 + t;
    const BFloat16 normed = __float2bfloat16_rn((vals[j] * inv_rms2) * __bfloat162float(next_weight[idx]));
    if (n_row) n_row[idx] = normed;
    const BFloat16 rot = __float2bfloat16_rn(
        gemma4_31b::g32::rotate256_block(__bfloat162float(normed), smem));
    const float rf = __bfloat162float(rot);
    vals[j] = rf;
    maximum = fmaxf(maximum, fabsf(rf));
  }
  const float row_max = gemma4_31b::g32::block_max_256(maximum, smem);
  const float scale = row_max == 0.0F ? 1.0F
      : fmaxf(float(double(row_max) / 127.0), __int_as_float(1));
  if (!t) scales[blockIdx.x] = scale;
  const float inv_scale = __fdiv_rn(1.0F, scale);
  const bool fast_ok = isfinite(inv_scale) && inv_scale > 0.0F;
  signed char* out_q = codes + row_off;
  #pragma unroll
  for (int j = 0; j < CHUNKS; ++j)
    out_q[j * 256 + t] = gemma4_31b::g32::quantize_elem_a8(vals[j], scale, inv_scale, fast_ok);
}

}  // namespace

std::size_t attention_scratch_bytes(std::uint32_t context_capacity) {
  require(context_capacity > 0 && context_capacity <= 262'144,
          "context capacity outside 1..262144");
  return std::max(mtp_attention::scratch_bytes(1, context_capacity),
      primitives::causal_gqa_attention_cached_m1_fused_scratch_bytes(1024, model::AttentionKind::local));
}

static std::size_t batch_attention_scratch_bytes(
    std::uint32_t context_capacity, std::uint32_t batch_capacity) {
  const auto local =
      primitives::causal_gqa_attention_cached_m1_fused_scratch_bytes(
          1024, model::AttentionKind::local);
  return std::max(attention_scratch_bytes(context_capacity),
                  local * std::min(batch_capacity, 32U));
}

void attend_frozen_prefix(const BFloat16* query, const FrozenCache& cache,
                         const BFloat16* target_global_k_norm,
                         model::AttentionKind kind, void* scratch,
                         BFloat16* context, cudaStream_t stream) {
  require(query && scratch && context, "null frozen attention input/output");
  validate_cache(cache, kind);
  if (kind == model::AttentionKind::global) {
    require(target_global_k_norm, "global KNorm scale is required");
    mtp_attention::run_frozen_global(query, global_cache_view(cache),
        target_global_k_norm,
        cache.processed_tokens, context, scratch,
        attention_scratch_bytes(cache.processed_tokens), stream);
  } else {
    // The last committed position is L-1. Ordinary local decode therefore
    // exposes exactly the assistant's frozen [max(0,L-1024),L) window.
    primitives::causal_gqa_attention_cached_m1_fused(query, cache.local_key,
        cache.local_value, cache.processed_tokens - 1, 1024, scratch, context,
        model::AttentionKind::local, stream, cache.local_format);
  }
  check_cuda(cudaGetLastError(), "attention finalizer launch");
}

class Executor::Impl {
 public:
  struct Plans {
    mtp_cuda::Linear pre, local_query, global_query, local_out, global_out,
        up, down, head, post;
    Plans(unsigned rows, unsigned target_hidden, unsigned heads)
        : pre(rows, 2 * target_hidden, kHidden),
          local_query(rows, kHidden, heads * 256),
          global_query(rows, kHidden, heads * 512),
          local_out(rows, heads * 256, kHidden),
          global_out(rows, heads * 512, kHidden),
          up(rows, kHidden, kMlp), down(rows, kMlp, kHidden),
          head(rows, kHidden, model::kVocabSize),
          post(rows, kHidden, target_hidden) {}
  };

  Impl(Model selected_model, cublasLtHandle_t handle, const Weights& weights, unsigned capacity,
       unsigned batch_capacity, attention::Compute local, attention::Compute global)
      : handle(handle), weights(weights), capacity(capacity), batch_capacity(batch_capacity),
        target_hidden(selected_model == Model::gemma4_26b_a4b ? gemma4_26b_a4b::kHiddenSize : model::kHiddenSize),
        heads(selected_model == Model::gemma4_26b_a4b ? gemma4_26b_a4b::kQueryHeadCount : model::kQueryHeadCount),
        local_compute(local), global_compute(global) {
    require(selected_model == Model::gemma4_31b || selected_model == Model::gemma4_26b_a4b,
            "unknown assistant model");
    require(handle && (weights.target_embedding || weights.host_target_embedding) &&
                !(weights.target_embedding && weights.host_target_embedding) &&
                weights.target_global_k_norm,
            "handle and target weight views are required");
    require(batch_capacity > 0 && batch_capacity <= mtp_target::kMaxVerifierRows,
            "invalid assistant batch capacity");
    for (const auto* weight : weights.assistant) require(weight, "incomplete assistant weight suffix");
    if (weights.host_target_embedding) {
      check_cuda(cudaMalloc(&dev_tokens, std::size_t(batch_capacity) * sizeof(std::uint32_t)),
                 "allocate host-embed token buffer");
      check_cuda(cudaMalloc(&dev_embed, std::size_t(batch_capacity) * target_hidden * sizeof(BFloat16)),
                 "allocate host-embed device buffer");
      check_cuda(cudaMallocHost(&host_tokens, std::size_t(batch_capacity) * sizeof(std::uint32_t)),
                 "allocate host-embed pinned tokens");
      check_cuda(cudaMallocHost(&host_embed, std::size_t(batch_capacity) * target_hidden * sizeof(BFloat16)),
                 "allocate host-embed pinned rows");
    }
    // Frozen batches flush when scratch fills, so size it for a full 32-tile launch.
    attention_bytes = heads == 16
        ? mtp_attention::frozen_scratch_bytes(heads, capacity) * std::min(batch_capacity, 32U)
        : batch_attention_scratch_bytes(capacity, batch_capacity);
    // Single allocation; all BF16 regions have even lengths and the attention
    // arena starts at an explicitly aligned offset.
    const std::size_t elements = 3 * target_hidden + 4 * kHidden +
        4 * heads * 512 + 3 * kMlp + 2 * (256 + 512) + model::kVocabSize;
    const std::size_t activation_bytes = mtp_cuda::align(batch_capacity * elements * sizeof(BFloat16));
    plans.emplace(batch_capacity, std::make_unique<Plans>(batch_capacity, target_hidden, heads));
    bytes = activation_bytes + attention_bytes;
    check_cuda(cudaMalloc(&arena, bytes), "allocate scratch");
    auto* cursor = static_cast<BFloat16*>(arena);
    const auto take = [&cursor, batch_capacity](std::size_t n) {
      auto* result = cursor; cursor += batch_capacity * n; return result;
    };
    combined = take(2 * target_hidden);
    hidden = take(kHidden); normalized = take(kHidden);
    branch = take(kHidden); residual = take(kHidden);
    query_raw = take(heads * 512); query_norm = take(heads * 512);
    query_rope = take(heads * 512); context = take(heads * 512);
    gate = take(kMlp); up = take(kMlp); product = take(kMlp);
    local_cos = take(256); local_sin = take(256);
    global_cos = take(512); global_sin = take(512);
    logits = take(model::kVocabSize); feedback = take(target_hidden);
    attention = static_cast<char*>(arena) + activation_bytes;

    for (const auto* scale : weights.assistant_scales) {
      if (scale != nullptr) {
        has_w8 = true;
        break;
      }
    }
    if (has_w8) {
      const unsigned max_k = std::max({2 * target_hidden, heads * 512U, kMlp, kHidden});
      check_cuda(cudaMalloc(&rot_act, std::size_t(batch_capacity) * max_k * sizeof(BFloat16)),
                 "allocate MTP rotated activation scratch");
      check_cuda(cudaMalloc(&q_act, std::size_t(batch_capacity) * max_k),
                 "allocate MTP INT8 activation scratch");
      check_cuda(cudaMalloc(&q_act_scales, std::size_t(batch_capacity) * sizeof(float)),
                 "allocate MTP INT8 activation scales");
      check_cuda(cudaMalloc(&q_max_buf, std::size_t(2) * batch_capacity * sizeof(unsigned)),
                 "allocate MTP W8 max ping-pong buffer");
      check_cuda(cudaMemset(q_max_buf, 0, std::size_t(2) * batch_capacity * sizeof(unsigned)),
                 "zero MTP W8 max ping-pong buffer");
    }
  }

  ~Impl() {
    if (q_max_buf) cudaFree(q_max_buf);
    if (q_act_scales) cudaFree(q_act_scales);
    if (q_act) cudaFree(q_act);
    if (rot_act) cudaFree(rot_act);
    if (host_embed) cudaFreeHost(host_embed);
    if (host_tokens) cudaFreeHost(host_tokens);
    if (dev_embed) cudaFree(dev_embed);
    if (dev_tokens) cudaFree(dev_tokens);
    if (arena) cudaFree(arena);
  }

  void forward(const std::vector<Input>& inputs, cudaStream_t stream, const Trace* trace);

  cublasLtHandle_t handle;
  Weights weights;
  unsigned capacity, batch_capacity, target_hidden, heads;
  attention::Compute local_compute, global_compute;
  std::map<unsigned, std::unique_ptr<Plans>> plans;
  std::size_t bytes{}, attention_bytes{};
  void* arena{};
  void* attention{};
  std::uint32_t *dev_tokens{}, *host_tokens{};
  BFloat16 *dev_embed{}, *host_embed{};
  BFloat16 *combined{}, *hidden{}, *normalized{}, *branch{}, *residual{};
  BFloat16 *query_raw{}, *query_norm{}, *query_rope{}, *context{};
  BFloat16 *gate{}, *up{}, *product{};
  BFloat16 *local_cos{}, *local_sin{}, *global_cos{}, *global_sin{};
  BFloat16 *logits{}, *feedback{};
  bool has_w8{};
  BFloat16* rot_act{};
  signed char* q_act{};
  float* q_act_scales{};
  unsigned* q_max_buf{};
  unsigned q_max_slot{};
};

Executor::Executor(Model selected_model, cublasLtHandle_t handle, const Weights& weights,
                   std::uint32_t context_capacity, std::uint32_t batch_capacity,
                   attention::Compute local_compute, attention::Compute global_compute)
    : impl_(std::make_unique<Impl>(selected_model, handle, weights, context_capacity, batch_capacity,
                                  local_compute, global_compute)) {}

Executor::~Executor() = default;

std::size_t Executor::scratch_bytes() const { return impl_->bytes; }

void Executor::forward(const std::uint32_t* token, const BFloat16* input_hidden,
                       const FrozenCache& cache, BFloat16* logits,
                       BFloat16* feedback, cudaStream_t stream, const Trace* trace) {
  const Input input{token, input_hidden, cache, logits, feedback};
  impl_->forward({input}, stream, trace);
}

void Executor::forward_batch(const std::vector<Input>& inputs, cudaStream_t stream) {
  impl_->forward(inputs, stream, nullptr);
}

void Executor::Impl::forward(const std::vector<Input>& inputs, cudaStream_t stream,
                             const Trace* trace) {
  const unsigned rows = inputs.size();
  require(rows > 0 && rows <= batch_capacity, "active assistant batch exceeds capacity");
  for (const auto& input : inputs) {
    require(input.token && input.hidden, "null forward input");
    require(input.cache.processed_tokens <= capacity, "frozen prefix exceeds allocated scratch capacity");
    validate_cache(input.cache, model::AttentionKind::local, heads);
    validate_cache(input.cache, model::AttentionKind::global, heads);
  }
  if (!plans.count(rows)) plans.emplace(rows, std::make_unique<Plans>(rows, target_hidden, heads));
  auto& p = *plans.at(rows);
  auto& s = *this;
  const auto capture = [stream](BFloat16* destination, const BFloat16* source, unsigned elements = kHidden) {
    if (destination) check_cuda(cudaMemcpyAsync(destination, source, elements * sizeof(BFloat16),
        cudaMemcpyDeviceToDevice, stream), "copy oracle trace");
  };
  std::vector<primitives::FrozenLocalAttentionInput> local_attention;
  std::vector<mtp_attention::BatchInput> global_attention;
  if (rows > 1) {
    local_attention.reserve(rows);
    global_attention.reserve(rows);
  }
  if (s.weights.host_target_embedding) {
    for (unsigned first = 0; first < rows; first += kEmbeddingBatch) {
      TokenPtrBatch ptrs{};
      const unsigned count = std::min(kEmbeddingBatch, rows - first);
      for (unsigned i = 0; i < count; ++i) ptrs.tokens[i] = inputs[first + i].token;
      gather_token_ptrs<<<1, kEmbeddingBatch, 0, stream>>>(ptrs, s.dev_tokens + first, count);
      check_cuda(cudaGetLastError(), "gather assistant host-embed token ids");
    }
    check_cuda(cudaMemcpyAsync(s.host_tokens, s.dev_tokens,
                               std::size_t(rows) * sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream),
               "download assistant token ids");
    check_cuda(cudaStreamSynchronize(stream), "sync assistant token ids");
    const std::size_t vocab = heads == 16 ? gemma4_26b_a4b::kVocabSize : model::kVocabSize;
    for (unsigned row = 0; row < rows; ++row) {
      const std::uint32_t tok = s.host_tokens[row];
      if (tok < vocab) {
        std::memcpy(s.host_embed + std::size_t(row) * target_hidden,
                    s.weights.host_target_embedding + std::size_t(tok) * target_hidden,
                    std::size_t(target_hidden) * sizeof(BFloat16));
      } else {
        std::memset(s.host_embed + std::size_t(row) * target_hidden, 0,
                    std::size_t(target_hidden) * sizeof(BFloat16));
      }
    }
    check_cuda(cudaMemcpyAsync(s.dev_embed, s.host_embed,
                               std::size_t(rows) * target_hidden * sizeof(BFloat16),
                               cudaMemcpyHostToDevice, stream),
               "upload assistant embeddings");
    for (unsigned first = 0; first < rows; first += kEmbeddingBatch) {
      EmbeddingBatch batch{};
      const unsigned count = std::min(kEmbeddingBatch, rows - first);
      for (unsigned i = 0; i < count; ++i) {
        const unsigned row = first + i;
        batch.inputs[i] = {inputs[row].token, inputs[row].hidden,
            s.combined + std::size_t(row) * 2 * target_hidden};
      }
      const dim3 grid((target_hidden + 255) / 256, count);
      if (heads == 16)
        staged_embedding_with_feedback<gemma4_26b_a4b::kHiddenSize>
            <<<grid, 256, 0, stream>>>(s.dev_embed + std::size_t(first) * target_hidden,
                                       gemma4_26b_a4b::kEmbeddingScale, batch);
      else
        staged_embedding_with_feedback<model::kHiddenSize>
            <<<grid, 256, 0, stream>>>(s.dev_embed + std::size_t(first) * target_hidden,
                                       73.5F, batch);
      check_cuda(cudaGetLastError(), "staged assistant embedding and feedback launch");
    }
  } else {
    for (unsigned first = 0; first < rows; first += kEmbeddingBatch) {
      EmbeddingBatch batch{};
      const unsigned count = std::min(kEmbeddingBatch, rows - first);
      for (unsigned i = 0; i < count; ++i) {
        const unsigned row = first + i;
        batch.inputs[i] = {inputs[row].token, inputs[row].hidden,
            s.combined + std::size_t(row) * 2 * target_hidden};
      }
      const dim3 grid((target_hidden + 255) / 256, count);
      if (heads == 16)
        embedding_with_feedback<gemma4_26b_a4b::kHiddenSize, gemma4_26b_a4b::kVocabSize>
            <<<grid, 256, 0, stream>>>(s.weights.target_embedding, gemma4_26b_a4b::kEmbeddingScale, batch);
      else
        embedding_with_feedback<model::kHiddenSize, model::kVocabSize>
            <<<grid, 256, 0, stream>>>(s.weights.target_embedding, 73.5F, batch);
      check_cuda(cudaGetLastError(), "batch embedding and feedback launch");
    }
  }
  if (heads != 16 && rows == 1) {
    primitives::generate_rope_factors_m1(
        s.local_cos, s.local_sin, s.global_cos, s.global_sin,
        inputs[0].cache.processed_tokens, stream);
  } else {
    std::vector<primitives::RopeFactorsM1Input> factors;
    factors.reserve(rows);
    for (unsigned row = 0; row < rows; ++row)
      factors.push_back({s.local_cos + row * 256, s.local_sin + row * 256,
          s.global_cos + row * 512, s.global_sin + row * 512,
          inputs[row].cache.processed_tokens});
    primitives::generate_rope_factors_m1_batch(factors, stream);
  }
  const auto prepare_w8 = [&s, rows, stream](const BFloat16* src, unsigned k) {
    gemma4_31b::g32::parallel_rotate_quantize(
        src, nullptr, false, s.rot_act, s.q_max_buf, s.q_max_slot, s.batch_capacity,
        s.q_act, s.q_act_scales, rows, k, stream);
    check_cuda(cudaGetLastError(), "prepare MTP W8 activations");
  };
  const auto prepare_w8_gelu = [&s, rows, stream](const BFloat16* gate, const BFloat16* up, unsigned k) {
    gemma4_31b::g32::parallel_rotate_quantize(
        gate, up, true, s.rot_act, s.q_max_buf, s.q_max_slot, s.batch_capacity,
        s.q_act, s.q_act_scales, rows, k, stream);
    check_cuda(cudaGetLastError(), "prepare MTP W8 GELU activations");
  };
  const auto run_w8 = [&s, rows, stream](unsigned slot, unsigned n, unsigned k, BFloat16* dst) {
    gemma4_31b::g32::project_w8(
        s.q_act, reinterpret_cast<const unsigned char*>(s.weights.assistant[slot]),
        s.q_act_scales, s.weights.assistant_scales[slot], dst, nullptr,
        static_cast<int>(rows), static_cast<int>(n), static_cast<int>(k), stream);
  };
  if (s.weights.assistant_scales[46]) {
    prepare_w8(s.combined, 2 * target_hidden);
    run_w8(46, kHidden, 2 * target_hidden, s.hidden);
  } else {
    p.pre.run(handle, s.combined, s.weights.assistant[46], s.hidden, stream);
  }
  if (trace) capture(trace->pre_projection, s.hidden);
  bool need_capture_norm = (trace != nullptr);
  for (unsigned row = 0; row < rows && !need_capture_norm; ++row)
    if (inputs[row].capture_hidden) need_capture_norm = true;
  bool q_prepped = false;
  if (s.weights.assistant_scales[2]) {
    fused_rms_prep_1024_kernel<<<rows, kThreads, 0, stream>>>(
        s.hidden, s.weights.assistant[1], s.q_act, s.q_act_scales);
    check_cuda(cudaGetLastError(), "fused MTP layer-0 q prep");
    q_prepped = true;
  }
  for (unsigned layer = 0; layer < 4; ++layer) {
    const unsigned base = 1 + 11 * layer;
    const auto* w = s.weights.assistant.data() + base;
    const bool global = layer == 3;
    const unsigned head_width = global ? 512 : 256;
    const auto kind = global ? model::AttentionKind::global : model::AttentionKind::local;
    if (s.weights.assistant_scales[base + 1]) {
      if (!q_prepped) {
        fused_rms_prep_1024_kernel<<<rows, kThreads, 0, stream>>>(
            s.hidden, w[0], s.q_act, s.q_act_scales);
        check_cuda(cudaGetLastError(), "fused MTP q prep");
      }
      run_w8(base + 1, heads * head_width, kHidden, s.query_raw);
    } else {
      norm(s.hidden, w[0], s.normalized, rows, stream);
      (global ? p.global_query : p.local_query).run(handle, s.normalized, w[1], s.query_raw, stream);
    }
    q_prepped = false;
    primitives::rms_norm(s.query_raw, w[2], s.query_norm, rows * heads, head_width, 1.0e-6F, stream);
    if (trace) capture(trace->query_norm[layer], s.query_norm, heads * head_width);
    if (rows == 1)
      primitives::apply_rope_m1(s.query_norm,
          global ? s.global_cos : s.local_cos,
          global ? s.global_sin : s.local_sin, s.query_rope, heads, kind,
          stream);
    else
      primitives::apply_rope_m1_batch(s.query_norm,
          global ? s.global_cos : s.local_cos,
          global ? s.global_sin : s.local_sin, s.query_rope, rows, heads,
          kind, stream);
    if (trace) capture(trace->query_rope[layer], s.query_rope, heads * head_width);
    if ((global ? global_compute : local_compute) == attention::Compute::fp8) {
      global_attention.clear();
      for (unsigned row = 0; row < rows; ++row) {
        const auto offset = std::size_t(row) * heads * head_width;
        global_attention.push_back({s.query_rope + offset, nullptr, nullptr,
            global ? global_cache_view(inputs[row].cache) : local_cache_view(inputs[row].cache),
            inputs[row].cache.processed_tokens, 1, s.context + offset});
      }
      mtp_attention::run_fp8_batch(heads, global_attention, s.weights.target_global_k_norm, kind,
          s.attention, s.attention_bytes, stream, true);
    } else if (heads == 16) {
      global_attention.clear();
      for (unsigned row = 0; row < rows; ++row) {
        const auto offset = std::size_t(row) * heads * head_width;
        global_attention.push_back({s.query_rope + offset, nullptr, nullptr,
            global ? global_cache_view(inputs[row].cache) : local_cache_view(inputs[row].cache),
            inputs[row].cache.processed_tokens, 1, s.context + offset});
      }
      mtp_attention::run_frozen_prefix_batch(heads, global_attention,
          s.weights.target_global_k_norm, kind, s.attention, s.attention_bytes, stream);
    } else if (rows == 1) {
      attend_frozen_prefix(s.query_rope, inputs[0].cache,
          s.weights.target_global_k_norm, kind, s.attention, s.context, stream);
    } else if (global) {
      global_attention.clear();
      for (unsigned row = 0; row < rows; ++row) {
        const auto offset = std::size_t(row) * heads * head_width;
        global_attention.push_back({s.query_rope + offset, nullptr, nullptr,
            global_cache_view(inputs[row].cache),
            inputs[row].cache.processed_tokens, 1, s.context + offset});
      }
      mtp_attention::run_frozen_global_batch(global_attention,
          s.weights.target_global_k_norm, s.attention, s.attention_bytes,
          stream);
    } else {
      local_attention.clear();
      for (unsigned row = 0; row < rows; ++row) {
        const auto offset = std::size_t(row) * heads * head_width;
        local_attention.push_back({s.query_rope + offset,
            inputs[row].cache.local_key, inputs[row].cache.local_value,
            inputs[row].cache.processed_tokens - 1, s.context + offset, inputs[row].cache.local_format});
      }
      primitives::causal_gqa_attention_cached_m1_fused_local_batch(
          local_attention, s.attention, s.attention_bytes, stream);
    }
    check_cuda(cudaGetLastError(), "attention finalizer launch");
    if (trace) capture(trace->attention[layer], s.context, heads * head_width);
    if (s.weights.assistant_scales[base + 3]) {
      prepare_w8(s.context, heads * head_width);
      run_w8(base + 3, kHidden, heads * head_width, s.branch);
    } else {
      (global ? p.global_out : p.local_out).run(handle, s.context, w[3], s.branch, stream);
    }
    if (s.weights.assistant_scales[base + 6] && s.weights.assistant_scales[base + 7]) {
      fused_residual_norm_prep_1024_kernel<false><<<rows, kThreads, 0, stream>>>(
          s.branch, w[4], s.hidden, nullptr, s.residual, w[5], nullptr, s.q_act, s.q_act_scales);
      check_cuda(cudaGetLastError(), "fused MTP post-attn/pre-mlp prep");
      run_w8(base + 6, kMlp, kHidden, s.gate);
      run_w8(base + 7, kMlp, kHidden, s.up);
    } else {
      norm(s.branch, w[4], s.normalized, rows, stream);
      primitives::residual_add(s.hidden, s.normalized, s.residual, rows * kHidden, stream);
      norm(s.residual, w[5], s.normalized, rows, stream);
      if (s.weights.assistant_scales[base + 6] || s.weights.assistant_scales[base + 7]) {
        prepare_w8(s.normalized, kHidden);
      }
      if (s.weights.assistant_scales[base + 6]) {
        run_w8(base + 6, kMlp, kHidden, s.gate);
      } else {
        p.up.run(handle, s.normalized, w[6], s.gate, stream);
      }
      if (s.weights.assistant_scales[base + 7]) {
        run_w8(base + 7, kMlp, kHidden, s.up);
      } else {
        p.up.run(handle, s.normalized, w[7], s.up, stream);
      }
    }
    if (s.weights.assistant_scales[base + 8]) {
      prepare_w8_gelu(s.gate, s.up, kMlp);
      run_w8(base + 8, kHidden, kMlp, s.branch);
    } else {
      primitives::gelu_tanh_multiply(s.gate, s.up, s.product, rows * kMlp, stream);
      p.down.run(handle, s.product, w[8], s.branch, stream);
    }
    const bool next_w8 = (layer < 3)
        ? (s.weights.assistant_scales[1 + 11 * (layer + 1) + 1] != nullptr)
        : (s.weights.assistant_scales[0] != nullptr && s.weights.assistant_scales[47] != nullptr);
    if (next_w8) {
      const BFloat16* next_w = (layer < 3) ? s.weights.assistant[1 + 11 * (layer + 1)]
                                           : s.weights.assistant[45];
      BFloat16* norm_out = (layer == 3 && need_capture_norm) ? s.normalized : nullptr;
      fused_residual_norm_prep_1024_kernel<true><<<rows, kThreads, 0, stream>>>(
          s.branch, w[9], s.residual, w[10], s.hidden, next_w, norm_out, s.q_act, s.q_act_scales);
      check_cuda(cudaGetLastError(), "fused MTP post-mlp/next-norm prep");
      q_prepped = true;
    } else {
      norm(s.branch, w[9], s.normalized, rows, stream);
      primitives::residual_add(s.residual, s.normalized, s.hidden, rows * kHidden, stream);
      primitives::trained_scalar(s.hidden, w[10], rows * kHidden, stream);
    }
    if (trace) capture(trace->layers[layer], s.hidden);
  }
  if (!q_prepped) {
    norm(s.hidden, s.weights.assistant[45], s.normalized, rows, stream);
    if (s.weights.assistant_scales[0] || s.weights.assistant_scales[47]) {
      prepare_w8(s.normalized, kHidden);
    }
  }
  if (trace) capture(trace->final_norm, s.normalized);
  for (unsigned row = 0; row < rows; ++row)
    capture(inputs[row].capture_hidden, s.normalized + std::size_t(row) * kHidden);
  if (s.weights.assistant_scales[0]) {
    run_w8(0, model::kVocabSize, kHidden, s.logits);
  } else {
    p.head.run(handle, s.normalized, s.weights.assistant[0], s.logits, stream);
  }
  if (s.weights.assistant_scales[47]) {
    run_w8(47, target_hidden, kHidden, s.feedback);
  } else {
    p.post.run(handle, s.normalized, s.weights.assistant[47], s.feedback, stream);
  }
  for (unsigned row = 0; row < rows; ++row) {
    capture(inputs[row].logits, s.logits + std::size_t(row) * model::kVocabSize, model::kVocabSize);
    capture(inputs[row].feedback, s.feedback + std::size_t(row) * target_hidden, target_hidden);
  }
}

const BFloat16* Executor::logits(std::uint32_t row) const {
  require(row < impl_->batch_capacity, "logit row exceeds batch capacity");
  return impl_->logits + std::size_t(row) * model::kVocabSize;
}

const BFloat16* Executor::feedback(std::uint32_t row) const {
  require(row < impl_->batch_capacity, "feedback row exceeds batch capacity");
  return impl_->feedback + std::size_t(row) * impl_->target_hidden;
}

}  // namespace gewell::mtp_assistant
