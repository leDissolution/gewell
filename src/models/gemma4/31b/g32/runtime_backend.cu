#include "runtime_backend.h"

#include "fused_prep.cuh"
#include "head.cuh"
#include "projection.h"

#include "cuda_memory.cuh"
#include "gewell/bf16_primitives.h"
#include "gewell/console.h"
#include "gewell/models/gemma4/31b/component_weights.h"
#include "gewell/models/gemma4/31b/sm120/execution_config.h"
#include "gewell/mtp_attention.h"
#include "gewell/mtp_cycle.h"
#include "gewell/mtp_head.h"
#include "gewell/mtp_sampling.h"
#include "gewell/mtp_target.h"
#include "gewell/prefill_primitives.h"
#include "gewell/vision_engine.h"
#include "gewell/vision_executor.h"
#include "models/gemma4/31b/sm120/cache_config.h"
#include "models/gemma4/31b/sm120/execution_cache.h"
#include "models/gemma4/31b/sm120/execution_types.h"
#include "models/gemma4/31b/sm120/mtp/head.h"
#include "models/gemma4/31b/sm120/steering_bank.cuh"
#include "models/gemma4/31b/sm120/vision/prepared_image.h"
#include "runtime/physical_cache.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gewell::gemma4_31b::g32 {
namespace {

namespace model = gewell::gemma4_31b;
namespace primitives = gewell::bf16_primitives;
namespace prefill = gewell::prefill_primitives;
namespace sm120 = gewell::gemma4_31b::sm120;
using BFloat16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(std::string_view operation, const std::string& detail) {
  throw std::runtime_error(std::string(operation) + ": " + detail);
}

void check_cuda(cudaError_t status, std::string_view operation) {
  if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void check_cublas(cublasStatus_t status, std::string_view operation) {
  if (status != CUBLAS_STATUS_SUCCESS)
    fail(operation, "cuBLAS status " + std::to_string(static_cast<int>(status)));
}

struct DeviceBuf {
  void* ptr{};
  std::size_t bytes{};
  DeviceBuf() = default;
  explicit DeviceBuf(std::size_t n) : bytes(n) {
    if (n) check_cuda(cudaMalloc(&ptr, n), "G32 cudaMalloc");
  }
  ~DeviceBuf() {
    if (ptr) cudaFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  DeviceBuf(DeviceBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (this != &o) {
      if (ptr) cudaFree(ptr);
      ptr = std::exchange(o.ptr, nullptr);
      bytes = std::exchange(o.bytes, 0);
    }
    return *this;
  }
  template <class T = BFloat16>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

struct PinnedBuf {
  void* ptr{};
  std::size_t bytes{};
  PinnedBuf() = default;
  explicit PinnedBuf(std::size_t n) : bytes(n) {
    if (n) check_cuda(cudaMallocHost(&ptr, n), "G32 cudaMallocHost");
  }
  ~PinnedBuf() {
    if (ptr) cudaFreeHost(ptr);
  }
  PinnedBuf(const PinnedBuf&) = delete;
  PinnedBuf& operator=(const PinnedBuf&) = delete;
  PinnedBuf(PinnedBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
  PinnedBuf& operator=(PinnedBuf&& o) noexcept {
    if (this != &o) {
      if (ptr) cudaFreeHost(ptr);
      ptr = std::exchange(o.ptr, nullptr);
      bytes = std::exchange(o.bytes, 0);
    }
    return *this;
  }
  template <class T = BFloat16>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

struct ProjectionView {
  const unsigned char* codes{};
  const unsigned char* u8_scales{};
  const float* row_scales{};
  std::uint32_t n{};
  std::uint32_t k{};
  bool is_w4{};
};

struct ConstraintSamplingRow {
  std::array<std::uint32_t, (model::kVocabSize + 31) / 32> mask{};
  float uniform{};
  mtp_sampling::Status status{mtp_sampling::Status::success};
};

compact_global_cache::PagedView<BFloat16> make_paged_view(const kv_cache::DeviceView& view) {
  return {view.page_pool, view.page_offsets, view.page_tokens, view.page_count,
          view.page_stride_elements, view.layer_offset_elements, view.format};
}

__global__ void softcap_logits_kernel(BFloat16* logits, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    auto x = __float2bfloat16(__bfloat162float(logits[i]) / 30.0F);
    x = __float2bfloat16(tanhf(__bfloat162float(x)));
    logits[i] = __float2bfloat16(__bfloat162float(x) * 30.0F);
  }
}

class G32RuntimeBackend final : public runtime::ExecutionBackend {
 public:
  G32RuntimeBackend(artifact::ArtifactFile file, const runtime::BatchLimits& limits,
                    const std::string& assistant_path, const std::string& vision_path,
                    const steering::Library* steering_library = nullptr)
      : file_(std::move(file)),
        layout_(file_.layout()),
        limits_{
            model::kVocabSize,
            primitives::kMaxContextTokenCount,
            sm120::kMaxBatchRows,
            layout_.supports_mtp() ? mtp_target::kMaxDepth : 0,
            mtp_target::kMaxVerifierRows,
            sm120::kMaxPrefillChunkTokens,
            sm120::kMaxPrefillBatchTokens,
            sm120::kLocalWindowTokens,
            std::size_t(model::kVocabSize) * sizeof(BFloat16),
            {sm120::kGenerationStopTokenIds.begin(), sm120::kGenerationStopTokenIds.end()},
            model::kVisionMaxSoftTokenCount,
            {model::kHiddenSize, model::kAssistantHiddenSize,
             static_cast<std::uint32_t>(layout_.layer_count()),
             layout_.standard() ? std::vector<std::uint32_t>{4, 12, 24, 40, 56}
                                : std::vector<std::uint32_t>{}},
            false,
            false},
        capacity_(limits.capacity),
        mtp_depth_(limits.mtp_depth) {
    if (!file_.header().native_g32)
      fail("G32 backend", "artifact is not in GEWG32 format");
    if (limits.local_attention_compute == attention::Compute::fp8 ||
        limits.global_attention_compute == attention::Compute::fp8)
      fail("G32 backend", "G32 backend requires BF16 attention compute");
    if (steering_library && !steering_library->empty()) {
      const std::uint32_t max_rows = std::max<std::uint32_t>(
          limits.capacity,
          limits.capacity * (limits.mtp_depth + 1));
      steering_bank_ = std::make_unique<sm120::SteeringBank>(
          *steering_library,
          static_cast<std::uint32_t>(layout_.layer_count()),
          max_rows);
      console::field("steering_vectors", steering_bank_->vector_count());
      console::field("steering_layer_tensors", steering_bank_->tensor_count());
      console::field("steering_bytes", steering_bank_->device_bytes());
    }
    if (mtp_depth_) {
      if (!layout_.supports_mtp())
        fail("G32 MTP", "MTP requires at least one local and one global layer");
      if (assistant_path.empty())
        fail("G32 MTP", "--mtp-depth requires --assistant PATH");
      if (mtp_depth_ > mtp_target::kMaxDepth ||
          std::uint64_t(capacity_) * (mtp_depth_ + 1) > mtp_target::kMaxVerifierRows)
        fail("G32 MTP", "batch size times (depth + 1) exceeds verifier row limit");
      staging_bytes_ = std::size_t(capacity_) *
                       mtp_target::Verifier::staging_bytes(mtp_depth_ + 1, layout_);
    }
    if (!limits.mtp_head.path.empty()) {
      if (!layout_.standard())
        fail("MTP head", "trained acceptance head requires the standard 60-layer layout");
      if (!mtp_depth_ || !std::isfinite(limits.mtp_head.threshold) ||
          limits.mtp_head.threshold < 0 || limits.mtp_head.threshold > 1)
        fail("MTP head", "requires positive --mtp-depth and threshold in [0,1]");
      if (!std::isfinite(limits.mtp_head.tail_fraction) || limits.mtp_head.tail_fraction < 0 ||
          limits.mtp_head.tail_fraction > 1 || (limits.mtp_head.tail_fraction > 0 && !limits.decode_width))
        fail("MTP head", "tail fraction must be in [0,1] and requires positive --decode-width");
      head_ = std::make_unique<mtp_head::Head>(limits.mtp_head.path, capacity_);
      if (mtp_depth_ > head_->max_depth())
        fail("MTP head", "--mtp-depth exceeds trained head horizon");
      head_threshold_ = limits.mtp_head.threshold;
      head_tail_fraction_ = limits.mtp_head.tail_fraction;
      head_width_ = limits.decode_width;
      head_probes_ = DeviceBuf(
          std::size_t(capacity_) * head_->layers().size() * model::kHiddenSize * sizeof(BFloat16));
      console::field("mtp_head_path", limits.mtp_head.path);
      console::field("mtp_head_threshold", head_threshold_);
      console::field("mtp_head_tail_fraction", head_tail_fraction_);
      console::field("mtp_head_bytes", head_->bytes() + head_probes_.bytes);
    }

    const auto geometry = sm120::cache_geometry(layout_);
    const auto base_config = kv_cache::compact_pool_config(
        geometry, limits.kv_bytes, 0, kv_cache::kDefaultIndexBytes,
        limits.local_kv_format, limits.global_kv_format);
    hidden_slots_ = sm120::hidden_slot_capacity(base_config);
    hidden_staging_bytes_ = hidden_slots_ * std::size_t(model::kHiddenSize) * sizeof(BFloat16);
    if (!hidden_slots_ || staging_bytes_ >= limits.kv_bytes ||
        hidden_staging_bytes_ >= limits.kv_bytes - staging_bytes_)
      fail("G32 backend", "staging exceeds GPU KV budget");
    committed_kv_bytes_ = limits.kv_bytes - staging_bytes_ - hidden_staging_bytes_;
    cache_config_ = kv_cache::compact_pool_config(
        geometry, committed_kv_bytes_, limits.cpu_bytes, limits.index_bytes,
        limits.local_kv_format, limits.global_kv_format);

    hidden_staging_ = DeviceBuf(hidden_staging_bytes_);
    hidden_used_.assign(hidden_slots_, false);

    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create G32 stream");
    check_cublas(cublasCreate(&cublas_), "create G32 cuBLAS handle");
    check_cublas(cublasSetStream(cublas_, stream_), "set G32 cuBLAS stream");
    check_cublas(cublasLtCreate(&cublas_lt_), "create G32 cuBLASLt handle");
    check_cuda(cudaEventCreate(&step_begin_), "create begin event");
    check_cuda(cudaEventCreate(&step_end_), "create end event");
    check_cuda(cudaEventCreateWithFlags(&embed_uploaded_, cudaEventDisableTiming), "create embed event");

    load_weights();
    if (mtp_depth_ && !assistant_path.empty()) {
      assistant_weights_ = load_assistant(assistant_path);
    }
    if (!vision_path.empty()) {
      vision_weights_ = load_vision(vision_path);
      const auto expected_vision_bytes =
          vision_executor::vision_weight_slice_bytes(vision_engine::Model::gemma4_31b, vision_weight_format_);
      if (vision_weights_.bytes != expected_vision_bytes)
        fail("G32 vision", "vision weight slice size mismatch");
    }

    console::section("G32 Backend");
    console::field("g32_resident_weight_bytes", resident_weight_bytes_);
    console::field("g32_host_embedding_bytes", file_.entries()[model::kEmbeddingPhysicalId].byte_length);
    console::field("assistant_weight_bytes", assistant_weights_.bytes);
    if (!assistant_format_.empty())
      console::field("assistant_format", assistant_format_);
    console::field("vision_weight_bytes", vision_weights_.bytes);
    if (!vision_format_.empty())
      console::field("vision_format", vision_format_);
    console::field("g32_repack_seconds", repack_seconds_);
    console::field("kv_local_format", kv_cache::format_name(cache_config_.local_format));
    console::field("kv_global_format", kv_cache::format_name(cache_config_.global_format));
    console::field("kv_local_ring_bytes", cache_config_.local_ring_bytes);
    console::field("kv_global_page_bytes", cache_config_.global_page_bytes);
  }

  ~G32RuntimeBackend() override {
    wait();
    batch_mtp_.reset();
    image_.reset();
    head_.reset();
    if (embed_uploaded_) cudaEventDestroy(embed_uploaded_);
    if (step_end_) cudaEventDestroy(step_end_);
    if (step_begin_) cudaEventDestroy(step_begin_);
    if (cublas_lt_) cublasLtDestroy(cublas_lt_);
    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  const runtime::BackendLimits& limits() const override { return limits_; }

  runtime::BatchMemoryPlan memory_plan() const override {
    return {staging_bytes_, hidden_slots_, hidden_staging_bytes_, committed_kv_bytes_};
  }

  kv_cache::PoolConfig cache_config() const override { return cache_config_; }

  runtime::CacheStorageFactory cache_storage_factory() const override {
    return [geometry = sm120::cache_geometry(layout_)](
               const auto& config, auto& ledger, std::size_t offsets) {
      return std::make_unique<runtime::PhysicalCache>(geometry, config, ledger, offsets);
    };
  }

  void allocate_staging() override {
    if (staging_bytes_) mtp_staging_ = DeviceBuf(staging_bytes_);
  }

  void initialize(runtime::PersistentCacheManager& cache, kv_cache::ExecutionId,
                  const runtime::BatchLimits& limits) override {
    cache_ = std::make_unique<sm120::ExecutionCache>(cache);
    max_prefill_chunk_ = limits.prefill_chunk_tokens;
    const std::uint32_t verifier_rows = mtp_depth_ ? capacity_ * (mtp_depth_ + 1) : 0;
    max_rows_ = std::max({limits.prefill_batch_tokens, limits.prefill_chunk_tokens, capacity_, verifier_rows});

    host_embed_rows_ = PinnedBuf(std::size_t(max_rows_) * model::kHiddenSize * sizeof(BFloat16));
    dev_embed_rows_ = DeviceBuf(std::size_t(max_rows_) * model::kHiddenSize * sizeof(BFloat16));

    h0_ = DeviceBuf(std::size_t(max_rows_) * model::kHiddenSize * sizeof(BFloat16));
    h1_ = DeviceBuf(h0_.bytes);
    h2_ = DeviceBuf(h0_.bytes);
    qr_ = DeviceBuf(std::size_t(max_rows_) * model::kQueryHeadCount * model::kGlobalHeadSize * sizeof(BFloat16));
    qn_ = DeviceBuf(qr_.bytes);
    qp_ = DeviceBuf(qr_.bytes);
    context_ = DeviceBuf(qr_.bytes);
    kr_ = DeviceBuf(std::size_t(max_rows_) * model::kLocalKvHeadCount * model::kLocalHeadSize * sizeof(BFloat16));
    vr_ = DeviceBuf(kr_.bytes);
    kn_ = DeviceBuf(kr_.bytes);
    vn_ = DeviceBuf(kr_.bytes);
    kp_ = DeviceBuf(kr_.bytes);
    gate_ = DeviceBuf(std::size_t(max_rows_) * model::kMlpSize * sizeof(BFloat16));
    up_ = DeviceBuf(gate_.bytes);
    rotated_ = DeviceBuf(gate_.bytes);
    codes_ = DeviceBuf(std::size_t(max_rows_) * model::kMlpSize);
    scales_ = DeviceBuf(std::size_t(max_rows_) * sizeof(float));
    max_buf_ = DeviceBuf(std::size_t(2) * max_rows_ * sizeof(unsigned));
    check_cuda(cudaMemset(max_buf_.ptr, 0, max_buf_.bytes), "zero G32 max_buf");
    partials_ = DeviceBuf(w8_partial_bytes(std::min<int>(max_rows_, 128), model::kMlpSize));

    lc_ = DeviceBuf(std::size_t(max_rows_) * model::kLocalHeadSize * sizeof(BFloat16));
    ls_ = DeviceBuf(lc_.bytes);
    gc_ = DeviceBuf(std::size_t(max_rows_) * model::kGlobalHeadSize * sizeof(BFloat16));
    gs_ = DeviceBuf(gc_.bytes);

    const std::uint32_t attn_chunk_rows = vision_weights_.ptr
        ? std::max(max_prefill_chunk_, std::min(max_rows_, model::kVisionMaxSoftTokenCount))
        : max_prefill_chunk_;
    prefill_attn_scratch_ = DeviceBuf(prefill::tensor_attention_scratch_bytes(attn_chunk_rows));
    const std::size_t global_m1 = primitives::causal_gqa_attention_cached_m1_fused_scratch_bytes(
        limits.max_horizon, model::AttentionKind::global);
    const std::size_t local_m1 = primitives::causal_gqa_attention_cached_m1_fused_scratch_bytes(
        sm120::kLocalWindowTokens, model::AttentionKind::local);
    decode_attn_scratch_ = DeviceBuf(std::max(global_m1, local_m1 * std::min<std::size_t>(capacity_, 8)));

    batch_logits_ = DeviceBuf(std::size_t(2) * capacity_ * model::kVocabSize * sizeof(BFloat16));
    batch_tokens_ = DeviceBuf(std::size_t(capacity_) * sizeof(std::uint32_t));

    sampling_scratch_ = DeviceBuf(std::max(
        primitives::sampling_scratch_bytes(model::kVocabSize),
        mtp_sampling::scratch_bytes(model::kVocabSize)));
    constraint_probabilities_ = DeviceBuf(std::size_t(model::kVocabSize) * sizeof(float));
    constraint_sampling_rows_ = DeviceBuf(std::size_t(capacity_) * sizeof(ConstraintSamplingRow));
    constraint_host_rows_ = PinnedBuf(std::size_t(capacity_) * sizeof(ConstraintSamplingRow));
    constraint_sampling_pending_.assign(capacity_, 0);

    if (mtp_depth_) {
      if (!mtp_staging_.ptr) allocate_staging();
      mtp_host_tokens_ = PinnedBuf(std::size_t(verifier_rows) * sizeof(std::uint32_t));
      verifier_logits_ = DeviceBuf(std::size_t(verifier_rows) * model::kVocabSize * sizeof(BFloat16));
      verifier_hidden_ = DeviceBuf(std::size_t(verifier_rows) * model::kHiddenSize * sizeof(BFloat16));
      mtp_attn_scratch_ = DeviceBuf(mtp_attention::scratch_bytes(verifier_rows, limits.max_horizon));
      batch_mtp_ = std::make_unique<mtp_cycle::Batch>(
          cublas_lt_, std::make_unique<G32BatchTarget>(*this), limits.max_horizon,
          capacity_, mtp_depth_, mtp_staging_.ptr, mtp_staging_.bytes,
          limits.local_attention_compute, limits.global_attention_compute);
    }
  }

  void initialize_outputs(bool captures, bool logprobs) override {
    const std::size_t output_rows = std::size_t(capacity_) * (mtp_depth_ + 1);
    host_ids_ = PinnedBuf(std::size_t(capacity_) * sizeof(std::uint32_t));
    if (captures) {
      host_logits_ = PinnedBuf(output_rows * limits_.logit_row_bytes);
    }
    if (logprobs) {
      device_logprobs_ = DeviceBuf(output_rows * sizeof(TokenLogprobs));
      host_logprobs_ = PinnedBuf(output_rows * sizeof(TokenLogprobs));
    }
  }

  runtime::CompletionContext context() const override {
    return runtime::CompletionContext(stream_);
  }

  void wait() const override {
    if (stream_) cudaStreamSynchronize(stream_);
  }

  void synchronize(std::string_view op) const override {
    check_cuda(cudaStreamSynchronize(stream_), op);
  }

  bool ready(std::string_view op) const override {
    const auto status = cudaStreamQuery(stream_);
    if (status == cudaSuccess) return true;
    if (status != cudaErrorNotReady) check_cuda(status, op);
    return false;
  }

  runtime::TerminalState acquire_hidden() override {
    const auto slot = std::find(hidden_used_.begin(), hidden_used_.end(), false);
    if (slot == hidden_used_.end()) fail("G32 prefix", "execution hidden slots exhausted");
    const auto index = static_cast<std::size_t>(slot - hidden_used_.begin());
    hidden_used_[index] = true;
    return runtime::TerminalState(hidden_staging_.as<BFloat16>() + index * model::kHiddenSize);
  }

  void release_hidden(runtime::TerminalState state) override {
    if (!state.value) return;
    const auto index = (static_cast<BFloat16*>(state.value) - hidden_staging_.as<BFloat16>()) /
                       model::kHiddenSize;
    if (index < 0 || static_cast<std::size_t>(index) >= hidden_used_.size() || !hidden_used_[index])
      fail("G32 prefix", "invalid terminal-state release");
    hidden_used_[index] = false;
  }

  std::size_t occupied_hidden_bytes() const override {
    return std::count(hidden_used_.begin(), hidden_used_.end(), true) *
           std::size_t(model::kHiddenSize) * sizeof(BFloat16);
  }

  void copy_terminal(runtime::TerminalState to, runtime::TerminalState from,
                     std::string_view op) override {
    check_cuda(cudaMemcpyAsync(to.value, from.value,
                               std::size_t(model::kHiddenSize) * sizeof(BFloat16),
                               cudaMemcpyDeviceToDevice, stream_),
               op);
  }

  void save_terminal(std::uint32_t row, runtime::TerminalState to) override {
    check_cuda(cudaMemcpyAsync(to.value, h1_.as<BFloat16>() + std::size_t(row) * model::kHiddenSize,
                               std::size_t(model::kHiddenSize) * sizeof(BFloat16),
                               cudaMemcpyDeviceToDevice, stream_),
               "save G32 batch decode terminal hidden");
  }

  void begin_step(std::string_view op) override {
    check_cuda(cudaEventRecord(step_begin_, stream_), op);
  }

  void end_step(std::string_view op) override {
    check_cuda(cudaEventRecord(step_end_, stream_), op);
  }

  float elapsed(std::string_view op) const override {
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, step_begin_, step_end_), op);
    return ms;
  }

  std::vector<bool> prefill_batch(const std::vector<runtime::BatchPrefillInput>& inputs,
                                  const std::function<bool(std::size_t)>& continue_prefill,
                                  const std::vector<runtime::BatchDecodeInput>& decode) override {
    if (!decode.empty()) fail("G32 prefill", "G32 does not support fused decode");
    if (inputs.empty() || inputs.size() > capacity_) fail("G32 prefill", "invalid segment count");

    std::size_t feature_bytes = 0;
    for (const auto& input : inputs)
      if (input.image) feature_bytes += std::size_t(input.rows) * model::kHiddenSize * sizeof(BFloat16);

    std::vector<sm120::VisionPromptSlice> images(inputs.size());
    std::vector<bool> completed(inputs.size(), true);
    std::vector<runtime::BatchPrefillInput> active_inputs;
    std::vector<sm120::VisionPromptSlice> active_images;
    if (feature_bytes) {
      if (!image_features_.ptr || image_features_.bytes < feature_bytes) {
        image_features_ = DeviceBuf{};
        image_features_ = DeviceBuf(feature_bytes);
      }
      std::size_t offset = 0;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        if (!input.image || !continue_prefill(i)) continue;
        if (!vision_weights_.ptr) fail("image prefill", "image input requires --vision PATH");
        const auto& image = *input.image;
        if (image.begin != input.position || image.end <= image.begin ||
            image.end - image.begin != input.rows || input.rows > limits_.max_image_tokens ||
            image.end > limits_.context_tokens)
          fail("image prefill", "invalid whole-image segment");
        if (image.pixels.size() != vision_engine::prepared_pixel_bytes(image.padded_patch_rows) ||
            image.positions.size() != vision_engine::prepared_position_bytes(image.padded_patch_rows))
          fail("image prefill", "prepared tensor lengths disagree with patch rows");
        vision_engine::validate_prepared_image_bytes(image.pixels.data(), image.pixels.size(),
            image.positions.data(), image.positions.size(), input.rows);
        if (!image_) {
          image_ = std::make_unique<sm120::PreparedImage>(
              vision_executor::VisionWeightSlice{
                  vision_weights_.as<BFloat16>(), vision_weights_.bytes, vision_weight_format_});
        }
        image_->prepare(image.pixels, image.positions, image.padded_patch_rows, input.rows, stream_);
        auto* features = image_features_.as<BFloat16>() + offset;
        check_cuda(cudaMemcpyAsync(features, image_->data(),
            std::size_t(input.rows) * model::kHiddenSize * sizeof(BFloat16),
            cudaMemcpyDeviceToDevice, stream_), "retain packed image features");
        images[i] = {features, image.begin, image.end};
        offset += std::size_t(input.rows) * model::kHiddenSize;
      }
      completed.assign(inputs.size(), false);
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!continue_prefill(i)) continue;
        active_inputs.push_back(inputs[i]);
        active_images.push_back(images[i]);
        completed[i] = true;
      }
      if (active_inputs.empty()) return completed;
    }

    const auto& batch_inputs = feature_bytes ? active_inputs : inputs;
    struct Segment {
      const std::uint32_t* tokens{};
      std::uint32_t position{};
      std::uint32_t rows{};
      std::uint32_t offset{};
      kv_cache::ExecutionId execution{};
      const sm120::VisionPromptSlice* vision{};
    };
    std::vector<Segment> segments;
    segments.reserve(batch_inputs.size());
    std::uint32_t total_rows = 0;
    for (std::size_t i = 0; i < batch_inputs.size(); ++i) {
      const auto& input = batch_inputs[i];
      const auto* vision = feature_bytes && active_images[i].soft_features ? &active_images[i] : nullptr;
      if (!input.execution || !input.tokens || !input.rows || !input.hidden ||
          input.rows > max_rows_ - total_rows ||
          (!vision && input.rows > max_prefill_chunk_))
        fail("G32 prefill", "invalid segment or workspace capacity");
      for (const auto& prior : segments)
        if (prior.execution == input.execution)
          fail("G32 prefill", "an execution may occur only once per forward");
      if (vision && (vision->begin != input.position || vision->end - vision->begin != input.rows))
        fail("G32 prefill", "image segment must contain exactly one whole image");
      segments.push_back({input.tokens, input.position, input.rows, total_rows, input.execution, vision});
      total_rows += input.rows;
    }

    for (const auto& seg : segments) {
      cache_->prepare_write(seg.execution, seg.position, seg.rows, stream_);
      prefill::generate_rope_factors_chunk(
          lc_.as() + std::size_t(seg.offset) * model::kLocalHeadSize,
          ls_.as() + std::size_t(seg.offset) * model::kLocalHeadSize,
          gc_.as() + std::size_t(seg.offset) * model::kGlobalHeadSize,
          gs_.as() + std::size_t(seg.offset) * model::kGlobalHeadSize,
          seg.position, seg.rows, stream_);
    }

    // Gather host BF16 embeddings for all segments in one pinned DMA transfer.
    if (embed_pending_) check_cuda(cudaEventSynchronize(embed_uploaded_), "sync embed staging");
    auto* staging = host_embed_rows_.as<BFloat16>();
    const auto* host_table = reinterpret_cast<const BFloat16*>(
        file_.tensor_data(model::kEmbeddingPhysicalId));
    std::vector<std::uint32_t> identity_indices(total_rows);
    for (const auto& seg : segments) {
      for (std::uint32_t r = 0; r < seg.rows; ++r) {
        const std::uint32_t tok = seg.tokens[r];
        if (tok >= model::kVocabSize) fail("G32 prefill", "input token out of range");
        const std::uint32_t dst_row = seg.offset + r;
        std::memcpy(staging + std::size_t(dst_row) * model::kHiddenSize,
                    host_table + std::size_t(tok) * model::kHiddenSize,
                    std::size_t(model::kHiddenSize) * sizeof(BFloat16));
        identity_indices[dst_row] = dst_row;
      }
    }
    check_cuda(cudaMemcpyAsync(dev_embed_rows_.ptr, host_embed_rows_.ptr,
                               std::size_t(total_rows) * model::kHiddenSize * sizeof(BFloat16),
                               cudaMemcpyHostToDevice, stream_),
               "upload prefill embeddings");
    check_cuda(cudaEventRecord(embed_uploaded_, stream_), "record embed upload");
    embed_pending_ = true;
    primitives::embedding_lookup_host_tokens(dev_embed_rows_.as(), identity_indices.data(),
                                             h0_.as(), total_rows, stream_);
    for (const auto& seg : segments) {
      if (const auto* vision = seg.vision) {
        check_cuda(cudaMemcpyAsync(
            h0_.as<BFloat16>() + std::size_t(seg.offset + vision->begin - seg.position) * model::kHiddenSize,
            vision->soft_features,
            std::size_t(vision->end - vision->begin) * model::kHiddenSize * sizeof(BFloat16),
            cudaMemcpyDeviceToDevice, stream_), "insert G32 vision soft features");
      }
    }

    rms_rotate_quantize_5376(h0_.as(), norm_ptr(layout_.weights()[0].input_norm), h1_.as(),
                             rotated_.as(), max_buf_.as<unsigned>(), max_slot_, max_rows_,
                             codes_.as<signed char>(), scales_.as<float>(), total_rows, stream_);

    for (std::size_t layer = 0; layer < layout_.layer_count(); ++layer) {
      const auto& ids = layout_.weights()[layer];
      const bool global = layout_.is_global(layer);
      const auto kind = global ? model::AttentionKind::global : model::AttentionKind::local;
      const std::uint32_t d = global ? model::kGlobalHeadSize : model::kLocalHeadSize;
      const std::uint32_t kv_heads = global ? model::kGlobalKvHeadCount : model::kLocalKvHeadCount;
      const std::uint32_t q_width = model::kQueryHeadCount * d;
      const std::uint32_t kv_width = kv_heads * d;

      run_linear(ids.q_proj, qr_.as(), total_rows);
      run_linear(ids.k_proj, kr_.as(), total_rows);
      if (!global) run_linear(ids.v_proj, vr_.as(), total_rows);

      primitives::rms_norm(qr_.as(), norm_ptr(ids.q_norm), qn_.as(),
                           total_rows * model::kQueryHeadCount, d, 1.0e-6f, stream_);
      primitives::rms_norm(kr_.as(), norm_ptr(ids.k_norm), kn_.as(),
                           total_rows * kv_heads, d, 1.0e-6f, stream_);
      primitives::rms_norm_unscaled(global ? kr_.as() : vr_.as(), vn_.as(),
                                    total_rows * kv_heads, d, 1.0e-6f, stream_);

      for (const auto& seg : segments) {
        const auto* cos = (global ? gc_.as() : lc_.as()) + std::size_t(seg.offset) * d;
        const auto* sin = (global ? gs_.as() : ls_.as()) + std::size_t(seg.offset) * d;
        const auto* q_seg = qn_.as() + std::size_t(seg.offset) * q_width;
        const auto* k_seg = kn_.as() + std::size_t(seg.offset) * kv_width;
        const auto* v_seg = vn_.as() + std::size_t(seg.offset) * kv_width;
        auto* ctx_seg = context_.as() + std::size_t(seg.offset) * q_width;

        prefill::apply_rope_transpose_chunk(q_seg, cos, sin, qp_.as(),
                                            model::kQueryHeadCount, seg.rows, kind, stream_);
        prefill::apply_rope_transpose_chunk(k_seg, cos, sin, kp_.as(),
                                            kv_heads, seg.rows, kind, stream_);
        const auto view = cache_->layer(seg.execution, static_cast<std::uint32_t>(layer));
        if (global) {
          const auto paged = make_paged_view(view);
          prefill::causal_gqa_attention_cached_chunk_tensor_global_compact_paged(
              cublas_, qp_.as(), kp_.as(), v_seg, paged, norm_ptr(ids.k_norm),
              seg.position, seg.rows, prefill_attn_scratch_.ptr, ctx_seg, stream_, nullptr);
          prefill::write_kv_cache_chunk_global_compact_paged(
              kp_.as(), v_seg, paged, seg.position, seg.rows, stream_);
        } else {
          prefill::causal_gqa_attention_cached_chunk_tensor(
              cublas_, qp_.as(), kp_.as(), v_seg, view.key, view.value,
              seg.position, seg.rows, sm120::kLocalWindowTokens, prefill_attn_scratch_.ptr,
              ctx_seg, kind, stream_, view.format, nullptr,
              seg.vision ? seg.vision->begin : 0, seg.vision ? seg.vision->end : 0);
          prefill::write_kv_cache_chunk(
              kp_.as(), v_seg, view.key, view.value, seg.position, seg.rows,
              sm120::kLocalWindowTokens, kind, stream_, view.format);
        }
      }

      rotate_quantize_o_proj(context_.as(), rotated_.as(), max_buf_.as<unsigned>(),
                             max_slot_, max_rows_, codes_.as<signed char>(),
                             scales_.as<float>(), total_rows, q_width, stream_);
      run_linear(ids.o_proj, h2_.as(), total_rows);

      post_attn_residual_pre_ffn_prep_5376(
          h2_.as(), norm_ptr(ids.post_attention_norm), h0_.as(),
          norm_ptr(ids.pre_feedforward_norm), h1_.as(), rotated_.as(),
          max_buf_.as<unsigned>(), max_slot_, max_rows_,
          codes_.as<signed char>(), scales_.as<float>(), total_rows, stream_);
      run_linear(ids.gate_proj, gate_.as(), total_rows);
      run_linear(ids.up_proj, up_.as(), total_rows);

      gelu_rotate_quantize_21504(gate_.as(), up_.as(), rotated_.as(),
                                 max_buf_.as<unsigned>(), max_slot_, max_rows_,
                                 codes_.as<signed char>(), scales_.as<float>(),
                                 total_rows, stream_);
      run_linear(ids.down_proj, h0_.as(), total_rows);

      const bool has_next = layer + 1 < layout_.layer_count();
      const auto next_norm_id = has_next ? layout_.weights()[layer + 1].input_norm
                                         : layout_.final_norm_id();
      post_ffn_residual_scalar_next_prep_5376(
          h0_.as(), norm_ptr(ids.post_feedforward_norm), h2_.as(),
          norm_ptr(ids.layer_scalar), norm_ptr(next_norm_id), h1_.as(), rotated_.as(),
          max_buf_.as<unsigned>(), max_slot_, max_rows_,
          has_next ? codes_.as<signed char>() : nullptr,
          has_next ? scales_.as<float>() : nullptr, total_rows, stream_);
    }

    for (std::size_t i = 0; i < segments.size(); ++i) {
      const auto& seg = segments[i];
      check_cuda(cudaMemcpyAsync(
                     batch_inputs[i].hidden.value,
                     h1_.as<BFloat16>() + std::size_t(seg.offset + seg.rows - 1) * model::kHiddenSize,
                     std::size_t(model::kHiddenSize) * sizeof(BFloat16),
                     cudaMemcpyDeviceToDevice, stream_),
                 "save prefill terminal hidden");
    }
    check_cuda(cudaGetLastError(), "G32 prefill_batch");
    return completed;
  }

  void release_image() override {}

  void prefix_head_step(kv_cache::ExecutionId execution, runtime::TerminalState hidden) override {
    if (hidden.value) {
      check_cuda(cudaMemcpyAsync(h1_.ptr, hidden.value,
                                 std::size_t(model::kHiddenSize) * sizeof(BFloat16),
                                 cudaMemcpyDeviceToDevice, stream_),
                 "restore G32 prefix terminal hidden");
    } else {
      cache_->restore_terminal_hidden(execution, h1_.as(), stream_);
    }
    rotate_h256(h1_.as(), rotated_.as(), 1, model::kHiddenSize, stream_);
    launch_q4_head_u8(rotated_.as(), head_codes_, head_u8_scales_, head_row_scales_,
                      batch_raw_logits(0), 1, stream_);
    primitives::softcap_and_argmax(batch_raw_logits(0), batch_capped_logits(0),
                                   batch_output_ids(), model::kVocabSize, 30.0F, stream_);
    check_cuda(cudaGetLastError(), "G32 prefix_head_step");
  }

  void decode_batch(const std::vector<runtime::BatchDecodeInput>& inputs) override {
    previous_probes_.clear();
    const auto rows = static_cast<std::uint32_t>(inputs.size());
    if (!rows || rows > capacity_) fail("G32 decode_batch", "invalid row count");

    for (std::uint32_t row = 0; row < rows; ++row) {
      const auto& input = inputs[row];
      cache_->prepare_write(input.execution, input.position, 1, stream_);
      primitives::generate_rope_factors_m1(
          lc_.as() + std::size_t(row) * model::kLocalHeadSize,
          ls_.as() + std::size_t(row) * model::kLocalHeadSize,
          gc_.as() + std::size_t(row) * model::kGlobalHeadSize,
          gs_.as() + std::size_t(row) * model::kGlobalHeadSize,
          input.position, stream_);
    }

    if (embed_pending_) check_cuda(cudaEventSynchronize(embed_uploaded_), "sync decode embed staging");
    auto* staging = host_embed_rows_.as<BFloat16>();
    const auto* host_table = reinterpret_cast<const BFloat16*>(
        file_.tensor_data(model::kEmbeddingPhysicalId));
    std::vector<std::uint32_t> identity_indices(rows);
    for (std::uint32_t row = 0; row < rows; ++row) {
      const std::uint32_t tok = inputs[row].token;
      if (tok >= model::kVocabSize) fail("G32 decode_batch", "input token out of range");
      std::memcpy(staging + std::size_t(row) * model::kHiddenSize,
                  host_table + std::size_t(tok) * model::kHiddenSize,
                  std::size_t(model::kHiddenSize) * sizeof(BFloat16));
      identity_indices[row] = row;
    }
    check_cuda(cudaMemcpyAsync(dev_embed_rows_.ptr, host_embed_rows_.ptr,
                               std::size_t(rows) * model::kHiddenSize * sizeof(BFloat16),
                               cudaMemcpyHostToDevice, stream_),
               "upload decode embeddings");
    check_cuda(cudaEventRecord(embed_uploaded_, stream_), "record decode embed upload");
    embed_pending_ = true;
    primitives::embedding_lookup_host_tokens(dev_embed_rows_.as(), identity_indices.data(),
                                             h0_.as(), rows, stream_);

    rms_rotate_quantize_5376(h0_.as(), norm_ptr(layout_.weights()[0].input_norm), h1_.as(),
                             rotated_.as(), max_buf_.as<unsigned>(), max_slot_, max_rows_,
                             codes_.as<signed char>(), scales_.as<float>(), rows, stream_);

    std::vector<const primitives::RowSteering*> layer_steering;
    if (steering_bank_) {
      std::vector<const std::vector<steering::Term>*> row_terms;
      row_terms.reserve(inputs.size());
      for (const auto& input : inputs) row_terms.push_back(input.steering);
      layer_steering = steering_bank_->prepare(row_terms, stream_);
    }

    std::vector<primitives::DecodeAttentionInput> attn_inputs(rows > 1 ? rows : 0);

    for (std::size_t layer = 0; layer < layout_.layer_count(); ++layer) {
      const auto& ids = layout_.weights()[layer];
      const bool global = layout_.is_global(layer);
      const auto kind = global ? model::AttentionKind::global : model::AttentionKind::local;
      const std::uint32_t d = global ? model::kGlobalHeadSize : model::kLocalHeadSize;
      const std::uint32_t kv_heads = global ? model::kGlobalKvHeadCount : model::kLocalKvHeadCount;
      const std::uint32_t q_width = model::kQueryHeadCount * d;
      const std::uint32_t kv_width = kv_heads * d;

      run_linear(ids.q_proj, qr_.as(), rows);
      run_linear(ids.k_proj, kr_.as(), rows);
      if (!global) run_linear(ids.v_proj, vr_.as(), rows);

      primitives::rms_norm(qr_.as(), norm_ptr(ids.q_norm), qn_.as(),
                           rows * model::kQueryHeadCount, d, 1.0e-6f, stream_);
      primitives::rms_norm(kr_.as(), norm_ptr(ids.k_norm), kn_.as(),
                           rows * kv_heads, d, 1.0e-6f, stream_);
      primitives::rms_norm_unscaled(global ? kr_.as() : vr_.as(), vn_.as(),
                                    rows * kv_heads, d, 1.0e-6f, stream_);

      if (rows == 1) {
        const auto& input = inputs[0];
        const auto* cos = global ? gc_.as() : lc_.as();
        const auto* sin = global ? gs_.as() : ls_.as();
        primitives::apply_rope_m1(qn_.as(), cos, sin, qp_.as(), model::kQueryHeadCount, kind, stream_);
        primitives::apply_rope_m1(kn_.as(), cos, sin, kp_.as(), kv_heads, kind, stream_);
        const auto view = cache_->layer(input.execution, static_cast<std::uint32_t>(layer));
        if (global) {
          const auto paged = make_paged_view(view);
          prefill::write_kv_cache_chunk_global_compact_paged(
              kp_.as(), vn_.as(), paged, input.position, 1, stream_);
          primitives::causal_gqa_attention_cached_m1_fused_global_compact_paged(
              qp_.as(), paged, norm_ptr(ids.k_norm), input.position,
              decode_attn_scratch_.ptr, context_.as(), stream_);
        } else {
          primitives::write_kv_cache_m1(kp_.as(), vn_.as(), view.key, view.value,
                                        input.position, sm120::kLocalWindowTokens, kind, stream_, view.format);
          primitives::causal_gqa_attention_cached_m1_fused(
              qp_.as(), view.key, view.value, input.position, sm120::kLocalWindowTokens,
              decode_attn_scratch_.ptr, context_.as(), kind, stream_, view.format);
        }
      } else {
        for (std::uint32_t row = 0; row < rows; ++row) {
          const auto& input = inputs[row];
          const auto view = cache_->layer(input.execution, static_cast<std::uint32_t>(layer));
          auto& item = attn_inputs[row];
          item.query = qn_.as() + std::size_t(row) * q_width;
          item.key = kn_.as() + std::size_t(row) * kv_width;
          item.value = vn_.as() + std::size_t(row) * kv_width;
          item.cosine = (global ? gc_.as() : lc_.as()) + std::size_t(row) * d;
          item.sine = (global ? gs_.as() : ls_.as()) + std::size_t(row) * d;
          item.rotated_query = qp_.as() + std::size_t(row) * q_width;
          item.local_key = view.key;
          item.local_value = view.value;
          item.global_cache = global ? make_paged_view(view) : compact_global_cache::PagedView<BFloat16>{};
          item.position = input.position;
          item.context = context_.as() + std::size_t(row) * q_width;
          item.format = view.format;
        }
        primitives::decode_attention_batch(
            attn_inputs, global ? norm_ptr(ids.k_norm) : nullptr,
            decode_attn_scratch_.ptr, decode_attn_scratch_.bytes, kind, stream_);
      }

      rotate_quantize_o_proj(context_.as(), rotated_.as(), max_buf_.as<unsigned>(),
                             max_slot_, max_rows_, codes_.as<signed char>(),
                             scales_.as<float>(), rows, q_width, stream_);
      run_linear(ids.o_proj, h2_.as(), rows);

      post_attn_residual_pre_ffn_prep_5376(
          h2_.as(), norm_ptr(ids.post_attention_norm), h0_.as(),
          norm_ptr(ids.pre_feedforward_norm), h1_.as(), rotated_.as(),
          max_buf_.as<unsigned>(), max_slot_, max_rows_,
          codes_.as<signed char>(), scales_.as<float>(), rows, stream_);
      run_linear(ids.gate_proj, gate_.as(), rows);
      run_linear(ids.up_proj, up_.as(), rows);

      gelu_rotate_quantize_21504(gate_.as(), up_.as(), rotated_.as(),
                                 max_buf_.as<unsigned>(), max_slot_, max_rows_,
                                 codes_.as<signed char>(), scales_.as<float>(),
                                 rows, stream_);
      run_linear(ids.down_proj, h0_.as(), rows);

      const bool has_next = layer + 1 < layout_.layer_count();
      const auto next_norm_id = has_next ? layout_.weights()[layer + 1].input_norm
                                         : layout_.final_norm_id();
      const auto* row_steering = layer < layer_steering.size() ? layer_steering[layer] : nullptr;
      post_ffn_residual_scalar_next_prep_5376(
          h0_.as(), norm_ptr(ids.post_feedforward_norm), h2_.as(),
          norm_ptr(ids.layer_scalar), norm_ptr(next_norm_id), h1_.as(), rotated_.as(),
          max_buf_.as<unsigned>(), max_slot_, max_rows_,
          has_next ? codes_.as<signed char>() : nullptr,
          has_next ? scales_.as<float>() : nullptr, rows, stream_, row_steering);
    }

    rotate_h256(h1_.as(), rotated_.as(), static_cast<int>(rows), model::kHiddenSize, stream_);
    launch_q4_head_u8(rotated_.as(), head_codes_, head_u8_scales_, head_row_scales_,
                      batch_raw_logits(0), rows, stream_);
    primitives::softcap_and_argmax_rows(batch_raw_logits(0), batch_capped_logits(0),
                                        batch_output_ids(), rows, model::kVocabSize, 30.0F, stream_);
    check_cuda(cudaGetLastError(), "G32 decode_batch");
  }

  void sample_batch_row(std::uint32_t row, const runtime::SamplingSettings& settings,
                        std::mt19937_64& rng, const std::uint32_t* allowed_mask) override {
    if (row >= capacity_ || constraint_sampling_pending_[row])
      fail("G32 sampling", "invalid row or pending constrained sample was not checked");
    const bool greedy = settings.temperature == 0 || settings.top_p == 0 || settings.top_k == 1;
    if (!allowed_mask && greedy) return;
    const float uniform = greedy
        ? 0.0F
        : std::min(std::uniform_real_distribution<float>(0, 1)(rng),
                   std::nextafter(1.0F, 0.0F));
    if (allowed_mask) {
      auto* host = constraint_host_rows_.as<ConstraintSamplingRow>() + row;
      auto* device = constraint_sampling_rows_.as<ConstraintSamplingRow>() + row;
      std::copy_n(allowed_mask, host->mask.size(), host->mask.begin());
      host->uniform = uniform;
      host->status = mtp_sampling::Status::success;
      constraint_sampling_pending_[row] = 1;
      check_cuda(cudaMemcpyAsync(device, host, sizeof(*host), cudaMemcpyHostToDevice, stream_),
                 "upload constrained sampling mask");
      auto* probabilities = constraint_probabilities_.as<float>();
      mtp_sampling::build_distribution(batch_capped_logits(row), model::kVocabSize,
          settings.temperature, settings.top_p, settings.top_k, probabilities,
          sampling_scratch_.ptr, sampling_scratch_.bytes, &device->status,
          stream_, reinterpret_cast<const std::uint32_t*>(device));
      mtp_sampling::sample_distribution(probabilities, model::kVocabSize,
          &device->uniform, batch_output_ids() + row, sampling_scratch_.ptr,
          sampling_scratch_.bytes, &device->status, stream_);
      check_cuda(cudaMemcpyAsync(&host->status, &device->status, sizeof(host->status),
                                 cudaMemcpyDeviceToHost, stream_),
                 "download constrained sampling status");
      return;
    }
    primitives::sample_top_k_top_p(batch_capped_logits(row), model::kVocabSize,
        settings.temperature, settings.top_p, settings.top_k, uniform,
        sampling_scratch_.ptr, sampling_scratch_.bytes,
        batch_output_ids() + row, stream_);
  }

  void summarize_batch_row(std::uint32_t row, const runtime::SamplingSettings& settings,
                           std::uint32_t top_logprobs, const std::uint32_t* allowed_mask) override {
    if (row >= capacity_ || !device_logprobs_.ptr || top_logprobs > kMaxTopLogprobs ||
        (allowed_mask && !constraint_sampling_pending_[row]))
      fail("G32 logprobs", "invalid probability summary request");
    auto* device = constraint_sampling_rows_.as<ConstraintSamplingRow>() + row;
    auto* host = constraint_host_rows_.as<ConstraintSamplingRow>() + row;
    auto* probabilities = constraint_probabilities_.as<float>();
    if (!allowed_mask) {
      mtp_sampling::clear_status(&device->status, stream_);
      mtp_sampling::build_distribution(batch_capped_logits(row), model::kVocabSize,
          settings.temperature, settings.top_p, settings.top_k, probabilities,
          sampling_scratch_.ptr, sampling_scratch_.bytes, &device->status, stream_);
    }
    mtp_sampling::summarize_logprobs(probabilities, batch_output_ids() + row, 1,
        model::kVocabSize, top_logprobs, device_logprobs_.as<TokenLogprobs>() + row, stream_);
    constraint_sampling_pending_[row] = 1;
    check_cuda(cudaMemcpyAsync(&host->status, &device->status, sizeof(host->status),
                               cudaMemcpyDeviceToHost, stream_),
               "download logprob status");
  }

  void check_constraint_sampling() override {
    auto error = mtp_sampling::Status::success;
    const auto* host = constraint_host_rows_.as<ConstraintSamplingRow>();
    for (std::size_t row = 0; row < constraint_sampling_pending_.size(); ++row) {
      if (!constraint_sampling_pending_[row]) continue;
      constraint_sampling_pending_[row] = 0;
      if (error == mtp_sampling::Status::success) error = host[row].status;
    }
    if (error != mtp_sampling::Status::success)
      fail("G32 constrained sampling", mtp_sampling::status_message(error));
  }

  runtime::BatchMtpOutcome run_batch_mtp(const std::vector<runtime::BatchMtpInput>& inputs,
      const std::vector<runtime::BatchPrefillInput>& prefill,
      const std::function<bool(std::size_t)>&) override {
    if (!prefill.empty()) fail("G32 MTP", "31B does not support fused prefill");
    if (!batch_mtp_) fail("G32 MTP", "MTP is not initialized");
    std::vector<mtp_cycle::BatchInput> proposals;
    proposals.reserve(inputs.size());
    for (const auto& input : inputs) {
      mtp_cycle::BatchInput proposal;
      proposal.pending_token = input.pending_token;
      proposal.target_hidden = static_cast<const BFloat16*>(input.target_hidden.value);
      proposal.position = input.position;
      proposal.depth = input.depth;
      proposal.caches.resize(layout_.layer_count());
      for (std::size_t layer = 0; layer < proposal.caches.size(); ++layer)
        proposal.caches[layer] = cache_->layer(input.execution, static_cast<std::uint32_t>(layer));
      proposal.temperature = input.temperature;
      proposal.top_p = input.top_p;
      proposal.top_k = input.top_k;
      proposal.return_probabilities = input.return_probabilities;
      proposal.constraint_mask = input.constraint_mask;
      proposal.uniforms = input.uniforms;
      proposal.capture = input.capture;
      proposal.capture_next = input.capture_next;
      if (head_) {
        proposal.depth_probes = {
            head_->layers(),
            head_probes_.as<BFloat16>() +
                proposals.size() * head_->layers().size() * model::kHiddenSize};
      }
      proposals.push_back(std::move(proposal));
    }
    mtp_layer_steering_.clear();
    if (steering_bank_) {
      std::vector<const std::vector<steering::Term>*> row_terms;
      for (const auto& input : inputs) {
        for (std::uint32_t r = 0; r <= input.depth; ++r)
          row_terms.push_back(input.steering);
      }
      mtp_layer_steering_ = steering_bank_->prepare(row_terms, stream_);
    }
    auto result = batch_mtp_->run(proposals, stream_);
    mtp_layer_steering_.clear();
    if (head_) {
      previous_probes_.assign(inputs.size(), {});
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (result.requests[i].status == mtp_sampling::Status::success) {
          previous_probes_[i] = {
              inputs[i].execution,
              inputs[i].position + static_cast<std::uint32_t>(result.requests[i].tokens.size()),
              result.requests[i].tokens.back()};
        }
      }
    }
    runtime::BatchMtpOutcome output;
    output.draft_gpu_milliseconds = result.draft_gpu_milliseconds;
    output.verify_gpu_milliseconds = result.verify_gpu_milliseconds;
    output.select_gpu_milliseconds = result.select_gpu_milliseconds;
    output.constraint_draft_downloads = result.constraint_draft_downloads;
    output.constraint_mask_uploads = result.constraint_mask_uploads;
    output.constraint_draft_bytes = result.constraint_draft_bytes;
    output.constraint_mask_bytes = result.constraint_mask_bytes;
    output.requests.reserve(result.requests.size());
    for (auto& selected : result.requests) {
      output.requests.push_back({
          {selected.verification.accepted_drafts,
           selected.verification.output_count,
           selected.verification.rejected_index},
          std::move(selected.tokens),
          selected.status == mtp_sampling::Status::success
              ? std::string{}
              : std::string("MTP cycle: ") + mtp_sampling::status_message(selected.status)});
    }
    return output;
  }

  std::vector<std::uint32_t> predict_mtp_depths(const std::vector<runtime::MtpDepthInput>& inputs) override {
    if (!head_) fail("G32 MTP", "MTP head is not loaded");
    std::vector<MtpDepthPrediction> predictions;
    std::vector<mtp_head::Input> features;
    std::vector<std::size_t> rows;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& input = inputs[i];
      predictions.push_back({input.min_depth, input.max_depth, {}});
      if (input.min_depth == input.max_depth) continue;
      for (std::size_t j = 0; j < previous_probes_.size(); ++j) {
        const auto& old = previous_probes_[j];
        if (old.execution != input.execution || old.position != input.position ||
            old.token != input.pending_token)
          continue;
        const float horizon = head_->max_depth();
        mtp_head::Input feature;
        feature.probes = head_probes_.as<BFloat16>() +
            j * head_->layers().size() * model::kHiddenSize;
        feature.final_hidden = static_cast<const BFloat16*>(input.target_hidden.value);
        feature = {feature.probes, feature.final_hidden,
            {input.sampling.temperature, input.sampling.top_p,
             float(std::log1p(input.sampling.top_k) / 16),
             float(std::log1p(input.position) / 16),
             float(std::log1p(input.output_begin) / 16),
             input.previous_accepted / horizon,
             input.previous_depth / horizon,
             float(double(input.prior_accepted) / std::max<std::uint64_t>(input.prior_proposed, 1)),
             float(std::log1p(inputs.size()) / 8)}};
        features.push_back(feature);
        rows.push_back(i);
        break;
      }
    }
    if (!features.empty()) {
      const auto probabilities = head_->predict(features, stream_);
      for (std::size_t i = 0; i < rows.size(); ++i) {
        predictions[rows[i]].survival.assign(
            probabilities.begin() + i * head_->max_depth(),
            probabilities.begin() + (i + 1) * head_->max_depth());
      }
    }
    return choose_mtp_depths(predictions, head_width_, head_threshold_, head_tail_fraction_);
  }

  void commit_batch_mtp(const std::vector<runtime::BatchMtpCommit>& inputs) override {
    if (!batch_mtp_) fail("G32 MTP", "MTP is not initialized");
    std::vector<mtp_cycle::BatchCaches> views(inputs.size(),
                                              mtp_cycle::BatchCaches(layout_.layer_count()));
    std::vector<mtp_cycle::BatchCommitInput> commits;
    commits.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& input = inputs[i];
      cache_->prepare_write(input.execution, input.position, input.count, stream_);
      for (std::size_t layer = 0; layer < views[i].size(); ++layer)
        views[i][layer] = cache_->layer(input.execution, static_cast<std::uint32_t>(layer));
      commits.push_back({static_cast<std::uint32_t>(input.row), &views[i],
                         input.count, static_cast<BFloat16*>(input.hidden.value)});
    }
    batch_mtp_->commit_batch(commits, stream_);
    for (const auto& input : inputs) {
      const auto offset = input.row * std::size_t(mtp_depth_ + 1);
      if (input.captures && host_logits_.ptr) {
        check_cuda(cudaMemcpyAsync(
                       host_logits_.as<std::uint8_t>() + offset * limits_.logit_row_bytes,
                       batch_mtp_->logits(static_cast<std::uint32_t>(input.row)),
                       std::size_t(input.count) * limits_.logit_row_bytes,
                       cudaMemcpyDeviceToHost, stream_),
                   "copy G32 batch MTP logits");
      }
      if (!input.logprobs || !device_logprobs_.ptr) continue;
      auto* dev_records = device_logprobs_.as<TokenLogprobs>() + offset;
      auto* host_records = host_logprobs_.as<TokenLogprobs>() + offset;
      batch_mtp_->summarize_logprobs(static_cast<std::uint32_t>(input.row), input.count,
                                     input.top_logprobs, dev_records, stream_);
      check_cuda(cudaMemcpyAsync(host_records, dev_records,
                                 std::size_t(input.count) * sizeof(TokenLogprobs),
                                 cudaMemcpyDeviceToHost, stream_),
                 "copy G32 batch MTP logprobs");
    }
  }

  void download_ids(std::size_t rows) override {
    check_cuda(cudaMemcpyAsync(host_ids_.ptr, batch_output_ids(),
                               rows * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, stream_),
               "download G32 batch output ids");
  }

  void download_logits(std::size_t row) override {
    check_cuda(cudaMemcpyAsync(
                   host_logits_.as<std::uint8_t>() + row * limits_.logit_row_bytes,
                   batch_capped_logits(static_cast<std::uint32_t>(row)),
                   limits_.logit_row_bytes, cudaMemcpyDeviceToHost, stream_),
               "download G32 batch logits");
  }

  void download_logprobs(std::size_t row) override {
    check_cuda(cudaMemcpyAsync(
                   host_logprobs_.as<TokenLogprobs>() + row,
                   device_logprobs_.as<TokenLogprobs>() + row,
                   sizeof(TokenLogprobs), cudaMemcpyDeviceToHost, stream_),
               "download G32 batch logprobs");
  }

  std::uint32_t output_id(std::size_t row) const override {
    return host_ids_.as<std::uint32_t>()[row];
  }

  const std::uint8_t* host_logits() const override { return host_logits_.as<std::uint8_t>(); }
  const TokenLogprobs* host_logprobs() const override { return host_logprobs_.as<TokenLogprobs>(); }

  std::size_t scratch_bytes() const override {
    return dev_embed_rows_.bytes + h0_.bytes + h1_.bytes + h2_.bytes + qr_.bytes + qn_.bytes +
           qp_.bytes + context_.bytes + kr_.bytes + vr_.bytes + kn_.bytes + vn_.bytes + kp_.bytes +
           gate_.bytes + up_.bytes + rotated_.bytes + codes_.bytes + scales_.bytes +
           max_buf_.bytes + partials_.bytes + lc_.bytes + ls_.bytes + gc_.bytes + gs_.bytes +
           prefill_attn_scratch_.bytes + decode_attn_scratch_.bytes +
           (batch_mtp_ ? batch_mtp_->scratch_bytes() : 0);
  }

  std::size_t output_bytes() const override {
    return batch_logits_.bytes + batch_tokens_.bytes + device_logprobs_.bytes;
  }

  std::size_t host_scratch_bytes() const override {
    return host_embed_rows_.bytes + host_ids_.bytes + host_logits_.bytes + host_logprobs_.bytes +
           constraint_host_rows_.bytes + mtp_host_tokens_.bytes +
           (batch_mtp_ ? batch_mtp_->host_scratch_bytes() : 0);
  }

  std::size_t sampling_scratch_bytes() const override {
    return sampling_scratch_.bytes + constraint_probabilities_.bytes + constraint_sampling_rows_.bytes;
  }

 private:
  class G32BatchTarget final : public mtp_cycle::BatchTarget {
   public:
    explicit G32BatchTarget(G32RuntimeBackend& owner) : owner_(owner) {}
    mtp_assistant::Model model() const override { return mtp_assistant::Model::gemma4_31b; }
    std::uint32_t layer_count() const override {
      return static_cast<std::uint32_t>(owner_.layout_.layer_count());
    }
    std::uint32_t assistant_local_layer() const override {
      return static_cast<std::uint32_t>(owner_.layout_.last_local_layer());
    }
    std::uint32_t assistant_global_layer() const override {
      return static_cast<std::uint32_t>(owner_.layout_.last_global_layer());
    }
    mtp_assistant::Weights assistant_weights() const override {
      mtp_assistant::Weights w{};
      w.target_embedding = nullptr;
      w.assistant = owner_.assistant_ptrs_;
      w.assistant_scales = owner_.assistant_scales_;
      w.target_global_k_norm =
          owner_.norm_ptr(owner_.layout_.weights()[owner_.layout_.last_global_layer()].k_norm);
      w.host_target_embedding = reinterpret_cast<const BFloat16*>(
          owner_.file_.tensor_data(model::kEmbeddingPhysicalId));
      return w;
    }
    std::size_t staging_bytes(std::uint32_t rows) const override {
      return mtp_target::Verifier::staging_bytes(rows, owner_.layout_);
    }
    std::size_t scratch_bytes() const override {
      return owner_.verifier_logits_.bytes + owner_.verifier_hidden_.bytes +
             owner_.mtp_attn_scratch_.bytes;
    }
    void prepare(std::uint32_t) override {}
    void run_batch(const std::uint32_t* tokens,
                   const std::vector<mtp_cycle::TargetInput>& inputs,
                   cudaStream_t stream) override {
      owner_.run_mtp_verify(tokens, inputs, stream);
    }
    void commit_batch(const std::vector<mtp_cycle::TargetCommit>& inputs,
                      cudaStream_t stream) override {
      std::vector<mtp_target::CommitInput> commits;
      commits.reserve(inputs.size());
      for (std::size_t j = 0; j < inputs.size(); ++j) {
        const auto& i = inputs[j];
        if (!i.caches || i.caches->size() != owner_.layout_.layer_count())
          fail("G32 MTP commit", "cache layer count does not match model layout");
        commits.push_back({i.caches, i.base_position, i.source_rows, i.capacity_rows,
                           i.staging, i.staging_size, i.commit_rows});
      }
      mtp_target::commit_staged_rows_batch(commits, stream, owner_.layout_);
    }
    const BFloat16* logits() const override { return owner_.verifier_logits_.as<BFloat16>(); }
    const BFloat16* hidden() const override { return owner_.verifier_hidden_.as<BFloat16>(); }

   private:
    G32RuntimeBackend& owner_;
  };

  DeviceBuf load_assistant(const std::string& path) {
    const std::string fmt = gewell::component::safetensors_format(path);
    const bool is_w8 = (fmt == model::kAssistantW8Format);
    if (!fmt.empty() && fmt != "pt" && !is_w8) {
      fail("G32 MTP", "unsupported assistant safetensors format: " + fmt);
    }
    assistant_format_ = is_w8 ? fmt : "bf16";
    const auto specs = is_w8 ? model::assistant_w8_specs()
                             : model::component_specs(model::Component::assistant);
    gewell::component::File comp(path, specs);
    DeviceBuf buf(comp.device_bytes());
    check_cuda(cudaMemset(buf.ptr, 0, buf.bytes), "zero G32 assistant weight padding");
    auto* base = static_cast<std::uint8_t*>(buf.ptr);
    std::size_t offset = 0;
    assistant_ptrs_.fill(nullptr);
    assistant_scales_.fill(nullptr);
    for (const auto& tensor : comp.tensors()) {
      check_cuda(cudaMemcpy(base + offset, tensor.data, tensor.bytes, cudaMemcpyHostToDevice),
                 "copy G32 assistant weights");
      const std::size_t slot = tensor.physical_id - model::kAssistantEmbeddingPhysicalId;
      if (slot >= assistant_ptrs_.size()) fail("G32 MTP", "assistant tensor slot out of range");
      if (tensor.dtype == gewell::component::DType::f32) {
        assistant_scales_[slot] = reinterpret_cast<const float*>(base + offset);
      } else {
        assistant_ptrs_[slot] = reinterpret_cast<const BFloat16*>(base + offset);
      }
      offset += model::align_up(tensor.bytes, model::kStorageAlignment);
    }
    return buf;
  }

  DeviceBuf load_vision(const std::string& path) {
    const std::string fmt = gewell::component::safetensors_format(path);
    const bool is_w8 = (fmt == model::kVisionW8Format);
    if (!fmt.empty() && fmt != "pt" && !is_w8) {
      fail("G32 vision", "unsupported vision safetensors format: " + fmt);
    }
    vision_format_ = is_w8 ? fmt : "bf16";
    vision_weight_format_ = is_w8 ? vision_executor::WeightFormat::w8_h128
                                  : vision_executor::WeightFormat::bf16;
    const auto specs = is_w8 ? model::vision_w8_specs()
                             : model::component_specs(model::Component::vision);
    gewell::component::File comp(path, specs);
    DeviceBuf buf(comp.device_bytes());
    check_cuda(cudaMemset(buf.ptr, 0, buf.bytes), "zero G32 vision weight padding");
    auto* base = static_cast<std::uint8_t*>(buf.ptr);
    std::size_t offset = 0;
    for (const auto& tensor : comp.tensors()) {
      check_cuda(cudaMemcpy(base + offset, tensor.data, tensor.bytes, cudaMemcpyHostToDevice),
                 "copy G32 vision weights");
      offset += model::align_up(tensor.bytes, model::kStorageAlignment);
    }
    return buf;
  }

  void run_mtp_verify(const std::uint32_t* device_tokens,
                      const std::vector<mtp_cycle::TargetInput>& inputs,
                      cudaStream_t stream) {
    if (!device_tokens || inputs.empty())
      fail("G32 MTP verify", "tokens and inputs are required");
    std::uint32_t total_rows = 0;
    bool capture_layers = false;
    for (const auto& input : inputs) {
      if (!input.rows || input.rows > max_rows_ - total_rows || !input.staging ||
          input.rows > input.staging_capacity_rows ||
          input.staging_size < mtp_target::Verifier::staging_bytes(input.staging_capacity_rows, layout_) ||
          input.caches.size() != layout_.layer_count())
        fail("G32 MTP verify", "invalid verification request or staging");
      if (!input.captures.empty()) capture_layers = true;
      total_rows += input.rows;
    }

    // Download draft token IDs (at most max_verifier_rows u32s) and upload host embeddings.
    check_cuda(cudaMemcpyAsync(mtp_host_tokens_.ptr, device_tokens,
                               std::size_t(total_rows) * sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream),
               "download G32 MTP verify tokens");
    check_cuda(cudaStreamSynchronize(stream), "sync G32 MTP verify tokens");
    if (embed_pending_) check_cuda(cudaEventSynchronize(embed_uploaded_), "sync embed staging");

    const auto* tok_ids = mtp_host_tokens_.as<std::uint32_t>();
    auto* staging = host_embed_rows_.as<BFloat16>();
    const auto* host_table = reinterpret_cast<const BFloat16*>(
        file_.tensor_data(model::kEmbeddingPhysicalId));
    std::vector<std::uint32_t> identity_indices(total_rows);
    for (std::uint32_t r = 0; r < total_rows; ++r) {
      const std::uint32_t tok = tok_ids[r];
      if (tok >= model::kVocabSize) fail("G32 MTP verify", "draft token out of range");
      std::memcpy(staging + std::size_t(r) * model::kHiddenSize,
                  host_table + std::size_t(tok) * model::kHiddenSize,
                  std::size_t(model::kHiddenSize) * sizeof(BFloat16));
      identity_indices[r] = r;
    }
    check_cuda(cudaMemcpyAsync(dev_embed_rows_.ptr, host_embed_rows_.ptr,
                               std::size_t(total_rows) * model::kHiddenSize * sizeof(BFloat16),
                               cudaMemcpyHostToDevice, stream),
               "upload G32 MTP verify embeddings");
    check_cuda(cudaEventRecord(embed_uploaded_, stream), "record verify embed upload");
    embed_pending_ = true;
    primitives::embedding_lookup_host_tokens(dev_embed_rows_.as(), identity_indices.data(),
                                             h0_.as(), total_rows, stream);

    std::uint32_t rope_row = 0;
    for (const auto& input : inputs) {
      prefill::generate_rope_factors_chunk(
          lc_.as() + std::size_t(rope_row) * model::kLocalHeadSize,
          ls_.as() + std::size_t(rope_row) * model::kLocalHeadSize,
          gc_.as() + std::size_t(rope_row) * model::kGlobalHeadSize,
          gs_.as() + std::size_t(rope_row) * model::kGlobalHeadSize,
          input.base_position, input.rows, stream);
      rope_row += input.rows;
    }

    rms_rotate_quantize_5376(h0_.as(), norm_ptr(layout_.weights()[0].input_norm), h1_.as(),
                             rotated_.as(), max_buf_.as<unsigned>(), max_slot_, max_rows_,
                             codes_.as<signed char>(), scales_.as<float>(), total_rows, stream);

    std::vector<mtp_attention::BatchInput> attn_inputs;
    attn_inputs.reserve(inputs.size());
    std::size_t staging_layer_elements = 0;

    for (std::size_t layer = 0; layer < layout_.layer_count(); ++layer) {
      const auto& ids = layout_.weights()[layer];
      const bool global = layout_.is_global(layer);
      const auto kind = global ? model::AttentionKind::global : model::AttentionKind::local;
      const std::uint32_t d = global ? model::kGlobalHeadSize : model::kLocalHeadSize;
      const std::uint32_t kv_heads = global ? model::kGlobalKvHeadCount : model::kLocalKvHeadCount;
      const std::uint32_t q_width = model::kQueryHeadCount * d;
      const std::uint32_t kv_width = kv_heads * d;

      run_linear(ids.q_proj, qr_.as(), total_rows, stream);
      run_linear(ids.k_proj, kr_.as(), total_rows, stream);
      if (!global) run_linear(ids.v_proj, vr_.as(), total_rows, stream);

      primitives::rms_norm(qr_.as(), norm_ptr(ids.q_norm), qn_.as(),
                           total_rows * model::kQueryHeadCount, d, 1.0e-6f, stream);
      primitives::rms_norm(kr_.as(), norm_ptr(ids.k_norm), kn_.as(),
                           total_rows * kv_heads, d, 1.0e-6f, stream);

      attn_inputs.clear();
      std::uint32_t first_row = 0;
      for (const auto& input : inputs) {
        const auto query_offset = std::size_t(first_row) * q_width;
        const auto kv_offset = std::size_t(first_row) * kv_width;
        const auto rope_offset = std::size_t(first_row) * d;
        const auto* cos = (global ? gc_.as() : lc_.as()) + rope_offset;
        const auto* sin = (global ? gs_.as() : ls_.as()) + rope_offset;
        auto* key = static_cast<BFloat16*>(input.staging) +
                    std::size_t(input.staging_capacity_rows) * staging_layer_elements;
        auto* value = key + std::size_t(input.staging_capacity_rows) * kv_width;
        auto* query = qp_.as() + query_offset;

        primitives::rms_norm_unscaled((global ? kr_.as() : vr_.as()) + kv_offset, value,
                                      input.rows * kv_heads, d, 1.0e-6f, stream);
        prefill::apply_rope_transpose_chunk(qn_.as() + query_offset, cos, sin, query,
                                            model::kQueryHeadCount, input.rows, kind, stream);
        prefill::apply_rope_transpose_chunk(kn_.as() + kv_offset, cos, sin, key,
                                            kv_heads, input.rows, kind, stream);
        attn_inputs.push_back({query, key, value, input.caches[layer],
                               input.base_position, input.rows,
                               context_.as() + query_offset});
        first_row += input.rows;
      }
      mtp_attention::run_batch(model::kQueryHeadCount, attn_inputs,
                               global ? norm_ptr(ids.k_norm) : nullptr, kind,
                               mtp_attn_scratch_.ptr, mtp_attn_scratch_.bytes, stream);

      rotate_quantize_o_proj(context_.as(), rotated_.as(), max_buf_.as<unsigned>(),
                             max_slot_, max_rows_, codes_.as<signed char>(),
                             scales_.as<float>(), total_rows, q_width, stream);
      run_linear(ids.o_proj, h2_.as(), total_rows, stream);

      post_attn_residual_pre_ffn_prep_5376(
          h2_.as(), norm_ptr(ids.post_attention_norm), h0_.as(),
          norm_ptr(ids.pre_feedforward_norm), h1_.as(), rotated_.as(),
          max_buf_.as<unsigned>(), max_slot_, max_rows_,
          codes_.as<signed char>(), scales_.as<float>(), total_rows, stream);
      run_linear(ids.gate_proj, gate_.as(), total_rows, stream);
      run_linear(ids.up_proj, up_.as(), total_rows, stream);

      gelu_rotate_quantize_21504(gate_.as(), up_.as(), rotated_.as(),
                                 max_buf_.as<unsigned>(), max_slot_, max_rows_,
                                 codes_.as<signed char>(), scales_.as<float>(),
                                 total_rows, stream);
      run_linear(ids.down_proj, h0_.as(), total_rows, stream);

      const bool has_next = layer + 1 < layout_.layer_count();
      const auto next_norm_id = has_next ? layout_.weights()[layer + 1].input_norm
                                         : layout_.final_norm_id();
      const auto* row_steering = layer < mtp_layer_steering_.size() ? mtp_layer_steering_[layer] : nullptr;
      post_ffn_residual_scalar_next_prep_5376(
          h0_.as(), norm_ptr(ids.post_feedforward_norm), h2_.as(),
          norm_ptr(ids.layer_scalar), norm_ptr(next_norm_id),
          has_next ? h1_.as() : verifier_hidden_.as(), rotated_.as(),
          max_buf_.as<unsigned>(), max_slot_, max_rows_,
          has_next ? codes_.as<signed char>() : nullptr,
          has_next ? scales_.as<float>() : nullptr, total_rows, stream, row_steering);

      if (capture_layers) {
        std::size_t offset = 0;
        for (const auto& input : inputs) {
          for (const auto& capture : input.captures) {
            if (capture.completed_layers == layer + 1) {
              check_cuda(cudaMemcpyAsync(
                             capture.output, h0_.as<BFloat16>() + offset * model::kHiddenSize,
                             std::size_t(input.rows) * model::kHiddenSize * sizeof(BFloat16),
                             cudaMemcpyDeviceToDevice, stream),
                         "capture G32 target layer residual");
            }
          }
          offset += input.rows;
        }
      }
      staging_layer_elements += 2 * std::size_t(kv_width);
    }

    rotate_h256(verifier_hidden_.as(), rotated_.as(), static_cast<int>(total_rows),
                model::kHiddenSize, stream);
    launch_q4_head_u8(rotated_.as(), head_codes_, head_u8_scales_, head_row_scales_,
                      verifier_logits_.as(), total_rows, stream);
    const std::size_t logit_elements = std::size_t(total_rows) * model::kVocabSize;
    softcap_logits_kernel<<<(logit_elements + 255) / 256, 256, 0, stream>>>(
        verifier_logits_.as(), logit_elements);
    check_cuda(cudaGetLastError(), "G32 MTP verify softcap");
  }

  void load_weights() {
    const auto& entries = file_.entries();
    const std::size_t count = entries.size();
    weight_buffers_.resize(count);
    norm_ptrs_.assign(count, nullptr);
    projections_.resize(count);

    // Find maximum W4 G32 projection size for a single reusable repack staging buffer.
    std::size_t max_w4_proj_bytes = 0;
    for (std::size_t id = 1; id < layout_.text_tensor_count(); ++id) {
      if (entries[id].storage_type == artifact::StorageType::int4_g32_u8) {
        max_w4_proj_bytes = std::max<std::size_t>(max_w4_proj_bytes, entries[id].byte_length);
      }
    }
    DeviceBuf repack_stage(max_w4_proj_bytes);

    auto upload_chunked = [&](void* dst, const std::uint8_t* src, std::size_t bytes) {
      std::size_t copied = 0;
      while (copied < bytes) {
        const std::size_t chunk = std::min(artifact::kIoChunkBytes, bytes - copied);
        check_cuda(cudaMemcpy(static_cast<std::uint8_t*>(dst) + copied, src + copied,
                              chunk, cudaMemcpyHostToDevice),
                   "G32 weight upload");
        copied += chunk;
      }
    };

    for (std::size_t id = 1; id < count; ++id) {
      const auto& entry = entries[id];
      const auto* src = file_.tensor_data(id);
      const std::size_t bytes = static_cast<std::size_t>(entry.byte_length);
      const bool is_head = (id == file_.header().lm_head_target_id);

      if (is_head) {
        weight_buffers_[id] = DeviceBuf(bytes);
        upload_chunked(weight_buffers_[id].ptr, src, bytes);
        const auto code_bytes = artifact::g32_u8_packed_bytes(entry.dim0, entry.dim1);
        const auto u8_bytes = artifact::g32_u8_group_scale_bytes(entry.dim0, entry.dim1);
        head_codes_ = weight_buffers_[id].as<unsigned char>();
        head_u8_scales_ = head_codes_ + code_bytes;
        head_row_scales_ = reinterpret_cast<const float*>(head_u8_scales_ + u8_bytes);
        resident_weight_bytes_ += bytes;
      } else if (entry.storage_type == artifact::StorageType::int4_g32_u8) {
        upload_chunked(repack_stage.ptr, src, bytes);
        weight_buffers_[id] = DeviceBuf(bytes);
        const auto repack_begin = Clock::now();
        const auto code_bytes = artifact::g32_u8_packed_bytes(entry.dim0, entry.dim1);
        const auto u8_bytes = artifact::g32_u8_group_scale_bytes(entry.dim0, entry.dim1);
        auto* dst = weight_buffers_[id].as<unsigned char>();
        repack_g32_u8(
            repack_stage.as<unsigned char>(),
            repack_stage.as<unsigned char>() + code_bytes,
            reinterpret_cast<const float*>(repack_stage.as<unsigned char>() + code_bytes + u8_bytes),
            dst, dst + code_bytes,
            reinterpret_cast<float*>(dst + code_bytes + u8_bytes),
            static_cast<int>(entry.dim0), static_cast<int>(entry.dim1), nullptr);
        check_cuda(cudaStreamSynchronize(nullptr), "sync G32 repack");
        repack_seconds_ += std::chrono::duration<double>(Clock::now() - repack_begin).count();
        projections_[id] = {dst, dst + code_bytes,
                            reinterpret_cast<const float*>(dst + code_bytes + u8_bytes),
                            entry.dim0, entry.dim1, true};
        resident_weight_bytes_ += bytes;
      } else if (entry.storage_type == artifact::StorageType::int8_row_fp32) {
        weight_buffers_[id] = DeviceBuf(bytes);
        upload_chunked(weight_buffers_[id].ptr, src, bytes);
        const auto code_bytes = artifact::int8_row_fp32_packed_bytes(entry.dim0, entry.dim1);
        auto* dst = weight_buffers_[id].as<unsigned char>();
        projections_[id] = {dst, nullptr, reinterpret_cast<const float*>(dst + code_bytes),
                            entry.dim0, entry.dim1, false};
        resident_weight_bytes_ += bytes;
      } else {
        weight_buffers_[id] = DeviceBuf(bytes);
        upload_chunked(weight_buffers_[id].ptr, src, bytes);
        norm_ptrs_[id] = weight_buffers_[id].as<BFloat16>();
        resident_weight_bytes_ += bytes;
      }
    }
    check_cuda(cudaDeviceSynchronize(), "finish G32 weight load");
  }

  const BFloat16* norm_ptr(std::size_t id) const { return norm_ptrs_[id]; }

  void run_linear(std::size_t id, BFloat16* output, std::uint32_t rows,
                  cudaStream_t stream = nullptr) {
    const cudaStream_t s = stream ? stream : stream_;
    const auto& p = projections_[id];
    if (p.is_w4) {
      project_g32_u8(codes_.as<signed char>(), p.codes, scales_.as<float>(),
                     p.u8_scales, p.row_scales, output,
                     static_cast<int>(rows), static_cast<int>(p.n), static_cast<int>(p.k), s);
    } else {
      project_w8(codes_.as<signed char>(), p.codes, scales_.as<float>(),
                 p.row_scales, output, partials_.as<int>(),
                 static_cast<int>(rows), static_cast<int>(p.n), static_cast<int>(p.k), s);
    }
  }

  BFloat16* batch_raw_logits(std::uint32_t row) const {
    return batch_logits_.as<BFloat16>() + std::size_t(row) * model::kVocabSize;
  }

  BFloat16* batch_capped_logits(std::uint32_t row) const {
    return batch_logits_.as<BFloat16>() + std::size_t(capacity_ + row) * model::kVocabSize;
  }

  std::uint32_t* batch_output_ids() const { return batch_tokens_.as<std::uint32_t>(); }

  artifact::ArtifactFile file_;
  model::Layout layout_;
  runtime::BackendLimits limits_;
  std::uint32_t capacity_{};
  std::uint32_t mtp_depth_{};
  std::uint32_t max_prefill_chunk_{};
  std::uint32_t max_rows_{};

  std::size_t staging_bytes_{};
  std::size_t hidden_slots_{};
  std::size_t hidden_staging_bytes_{};
  std::size_t committed_kv_bytes_{};
  kv_cache::PoolConfig cache_config_{};
  DeviceBuf mtp_staging_;
  DeviceBuf hidden_staging_;
  std::vector<bool> hidden_used_;

  cudaStream_t stream_{};
  cublasHandle_t cublas_{};
  cublasLtHandle_t cublas_lt_{};
  cudaEvent_t step_begin_{}, step_end_{}, embed_uploaded_{};
  bool embed_pending_{false};

  std::vector<DeviceBuf> weight_buffers_;
  std::vector<const BFloat16*> norm_ptrs_;
  std::vector<ProjectionView> projections_;
  DeviceBuf assistant_weights_;
  std::array<const BFloat16*, 48> assistant_ptrs_{};
  std::array<const float*, 48> assistant_scales_{};
  std::string assistant_format_;
  DeviceBuf vision_weights_;
  vision_executor::WeightFormat vision_weight_format_{vision_executor::WeightFormat::bf16};
  std::string vision_format_;
  std::unique_ptr<sm120::PreparedImage> image_;
  DeviceBuf image_features_;
  const unsigned char* head_codes_{};
  const unsigned char* head_u8_scales_{};
  const float* head_row_scales_{};
  std::size_t resident_weight_bytes_{};
  double repack_seconds_{};

  std::unique_ptr<sm120::ExecutionCache> cache_;
  std::unique_ptr<mtp_cycle::Batch> batch_mtp_;
  PinnedBuf mtp_host_tokens_;
  DeviceBuf verifier_logits_, verifier_hidden_, mtp_attn_scratch_;
  std::unique_ptr<mtp_head::Head> head_;
  DeviceBuf head_probes_;
  std::unique_ptr<sm120::SteeringBank> steering_bank_;
  std::vector<const primitives::RowSteering*> mtp_layer_steering_;
  std::vector<runtime::BatchDecodeInput> previous_probes_;
  float head_threshold_{};
  float head_tail_fraction_{};
  std::uint32_t head_width_{};

  PinnedBuf host_embed_rows_;
  DeviceBuf dev_embed_rows_;
  DeviceBuf h0_, h1_, h2_, qr_, qn_, qp_, context_, kr_, vr_, kn_, vn_, kp_;
  DeviceBuf gate_, up_, rotated_, codes_, scales_, max_buf_, partials_;
  DeviceBuf lc_, ls_, gc_, gs_;
  DeviceBuf prefill_attn_scratch_, decode_attn_scratch_;
  unsigned max_slot_{0};

  DeviceBuf batch_logits_, batch_tokens_;
  DeviceBuf sampling_scratch_, constraint_probabilities_, constraint_sampling_rows_;
  PinnedBuf constraint_host_rows_;
  std::vector<std::uint8_t> constraint_sampling_pending_;

  PinnedBuf host_ids_, host_logits_, host_logprobs_;
  DeviceBuf device_logprobs_;
};

}  // namespace

std::unique_ptr<runtime::ExecutionBackend> make_runtime_backend(
    artifact::ArtifactFile file, const runtime::BatchLimits& limits,
    const std::string& assistant_path, const std::string& vision_path,
    const steering::Library* steering_library) {
  return std::make_unique<G32RuntimeBackend>(
      std::move(file), limits, assistant_path, vision_path, steering_library);
}

}  // namespace gewell::gemma4_31b::g32
