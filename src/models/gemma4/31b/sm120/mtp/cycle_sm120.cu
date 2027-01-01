#include "cycle_detail.cuh"

namespace gewell::mtp_cycle {
using namespace detail;

struct Cycle::Impl {
  model::Layout model_layout;
  std::uint32_t context_capacity;
  std::uint32_t max_depth;
  void* staging;
  std::size_t staging_size;
  Layout layout;
  mtp_cuda::Buffer own;
  ConstraintBuffers constraints;
  mtp_assistant::Executor assistant;
  mtp_target::Verifier target;
  Event draft_begin;
  Event verify_begin;
  Event select_begin;
  Event select_end;
  bool ready_to_commit{};
  std::uint32_t last_position{};
  std::uint32_t selected_count{};

  static mtp_assistant::Weights build_assistant_weights(
      const mtp_target::Weights& weights,
      const std::array<const float*, 48>* assistant_scales,
      const model::Layout& mdl_layout) {
    auto w = assistant_weights(weights, mdl_layout);
    if (assistant_scales) w.assistant_scales = *assistant_scales;
    return w;
  }

  Impl(cublasLtHandle_t handle, const mtp_target::Weights& weights,
       std::uint32_t capacity, std::uint32_t depth, void* stage,
       std::size_t stage_size, const nvfp4::Weights* native_weights,
       nvfp4::ActivationPolicy activation_policy, const fp8::Weights* fp8_weights,
       attention::Compute local_compute, attention::Compute global_compute,
       const std::array<const float*, 48>* assistant_scales,
       const model::Layout& mdl_layout)
      : model_layout(mdl_layout),
        context_capacity(capacity),
        max_depth(depth),
        staging(stage),
        staging_size(stage_size),
        layout(depth),
        own(layout.bytes),
        constraints(depth + 1),
        assistant(mtp_assistant::Model::gemma4_31b, handle,
                  build_assistant_weights(weights, assistant_scales, model_layout),
                  capacity, 1, local_compute, global_compute),
        target(handle, weights, depth + 1, capacity, native_weights,
               activation_policy, fp8_weights, local_compute, global_compute,
               model_layout) {
    require(capacity > 0 && capacity <= 262'144,
            "context capacity is outside the model range");
    require(stage != nullptr &&
                stage_size >= mtp_target::Verifier::staging_bytes(depth + 1, model_layout),
            "KV staging does not cover maximum verification width");
  }

  template <typename T>
  T* at(std::size_t offset) const {
    return own.at<T>(offset);
  }
};

Cycle::Cycle(cublasLtHandle_t handle, const mtp_target::Weights& weights,
             std::uint32_t context_capacity, std::uint32_t max_depth,
             void* staging, std::size_t staging_size,
             const nvfp4::Weights* native_weights,
             nvfp4::ActivationPolicy activation_policy,
             const fp8::Weights* fp8_weights,
             attention::Compute local_compute, attention::Compute global_compute,
             const std::array<const float*, 48>* assistant_scales,
             const model::Layout& layout)
    : impl_(std::make_unique<Impl>(handle, weights, context_capacity, max_depth,
                                   staging, staging_size, native_weights,
                                   activation_policy, fp8_weights, local_compute, global_compute,
                                   assistant_scales, layout)) {}

Cycle::~Cycle() = default;

std::size_t Cycle::scratch_bytes() const {
  return impl_->own.size() + impl_->assistant.scratch_bytes() +
         impl_->target.scratch_bytes() + impl_->constraints.device_masks.size();
}

std::size_t Cycle::host_scratch_bytes() const {
  return impl_->constraints.host_bytes();
}

void Cycle::prepare(std::uint32_t depth) {
  require(depth <= impl_->max_depth, "requested depth exceeds allocated capacity");
  impl_->target.prepare(depth + 1);
}

Outcome Cycle::run(const std::uint32_t* pending,
                   const mtp_target::BFloat16* target_hidden, std::uint32_t L,
                   std::uint32_t depth, const mtp_target::Caches& caches,
                   float temperature, float top_p, std::uint32_t top_k,
                   const std::vector<float>& uniforms, cudaStream_t stream,
                   const ConstraintMask& constraint_mask) {
  auto& state = *impl_;
  state.ready_to_commit = false;
  require(pending != nullptr && target_hidden != nullptr,
          "pending token and target hidden row are required");
  require(L > 0 && static_cast<std::uint64_t>(L) + depth + 1 <=
                         state.context_capacity,
          "verification exceeds remaining context capacity");
  require(std::isfinite(temperature) && temperature >= 0.0F &&
              std::isfinite(top_p) && top_p >= 0.0F && top_p <= 1.0F,
          "invalid sampling settings");
  require(uniforms.size() == 2 * static_cast<std::size_t>(depth) + 1,
          "uniform count must equal 2*N+1");
  for (const float uniform : uniforms) {
    require(std::isfinite(uniform) && uniform >= 0.0F && uniform < 1.0F,
            "uniform draw is outside [0,1)");
  }
  prepare(depth);
  Outcome outcome;
  outcome.tokens.resize(static_cast<std::size_t>(depth) + 1);
  const auto& layout = state.layout;
  auto* status = state.at<mtp_sampling::Status>(layout.status);
  auto* input_ids = state.at<std::uint32_t>(layout.input_ids);
  auto* output_ids = state.at<std::uint32_t>(layout.output_ids);
  auto* device_uniforms = state.at<float>(layout.uniforms);
  auto* draft_probs = state.at<float>(layout.draft_probs);
  auto* target_probs = state.at<float>(layout.target_probs);
  const auto compact_size = mtp_sampling::compact_row_size(
      kVocabulary, temperature, top_p, top_k);
  auto* assistant_logits = state.at<mtp_target::BFloat16>(layout.assistant_logits);
  auto* feedback = state.at<mtp_target::BFloat16>(layout.feedback);
  void* sampling = state.at<void>(layout.sampling);
  state.draft_begin.record(stream);
  mtp_sampling::clear_status(status, stream);
  check(cudaMemcpyAsync(device_uniforms, uniforms.data(),
                         uniforms.size() * sizeof(float), cudaMemcpyHostToDevice,
                         stream),
         "upload MTP cycle uniforms");
  launch_copy_safe_token(pending, input_ids, status, stream);
  check(cudaGetLastError(), "copy MTP pending token");
  check(cudaMemsetAsync(output_ids, 0,
                         outcome.tokens.size() * sizeof(std::uint32_t), stream),
         "initialize MTP cycle outputs");

  const auto frozen = frozen_cache(
      caches, L,
      static_cast<std::uint32_t>(state.model_layout.last_local_layer()),
      static_cast<std::uint32_t>(state.model_layout.last_global_layer()));
  for (std::uint32_t index = 0; index < depth; ++index) {
    state.assistant.forward(input_ids + index,
                            index == 0 ? target_hidden : feedback, frozen,
                            assistant_logits, feedback, stream);
    build_probability_row(
        assistant_logits, temperature, top_p, top_k, draft_probs, index,
        compact_size, sampling, layout.sampling_bytes, status, stream);
    sample_probability_row(
        draft_probs, index, compact_size, device_uniforms + index, input_ids + index + 1,
        sampling, layout.sampling_bytes, status, stream);
    launch_copy_safe_token(input_ids + index + 1, input_ids + index + 1,
                           status, stream);
    check(cudaGetLastError(), "guard MTP sampled proposal");
  }

  if (constraint_mask) {
    state.constraints.download(input_ids, depth + 1, stream);
    outcome.constraint_draft_downloads = 1;
    outcome.constraint_draft_bytes = std::size_t(depth + 1) * sizeof(std::uint32_t);
  }
  state.verify_begin.record(stream);
  state.target.run(input_ids, L, depth + 1, caches, state.staging,
                    state.staging_size, stream);
  state.select_begin.record(stream);
  if (constraint_mask) {
    try {
      state.constraints.initialize(depth + 1);
      state.constraints.fill(constraint_mask, 0, depth);
      state.constraints.upload(depth + 1, stream);
    } catch (...) {
      cudaStreamSynchronize(stream);
      throw;
    }
    outcome.constraint_mask_uploads = 1;
    outcome.constraint_mask_bytes =
        std::size_t(depth + 1) * kMaskWords * sizeof(std::uint32_t);
  }
  for (std::uint32_t row = 0; row <= depth; ++row) {
    const std::size_t offset = static_cast<std::size_t>(row) * kVocabulary;
    build_probability_row(
        state.target.logits() + offset, temperature, top_p, top_k,
        target_probs, row, compact_size, sampling, layout.sampling_bytes, status, stream,
        constraint_mask ? state.constraints.row(row) : nullptr);
  }
  verify_probability_rows(
      target_probs, depth ? draft_probs : nullptr,
      depth ? input_ids + 1 : nullptr, depth, compact_size,
      depth ? device_uniforms + depth : nullptr, device_uniforms + 2 * depth,
      output_ids, state.at<mtp_sampling::Result>(layout.result), sampling,
      layout.sampling_bytes, status, stream);
  state.select_end.record(stream);

  mtp_sampling::Status host_status{};
  check(cudaMemcpyAsync(&host_status, status, sizeof(host_status),
                         cudaMemcpyDeviceToHost, stream),
         "copy MTP cycle status");
  check(cudaMemcpyAsync(&outcome.verification,
                         state.at<mtp_sampling::Result>(layout.result),
                         sizeof(outcome.verification), cudaMemcpyDeviceToHost,
                         stream),
         "copy MTP verification metadata");
  check(cudaMemcpyAsync(outcome.tokens.data(), output_ids,
                         outcome.tokens.size() * sizeof(std::uint32_t),
                         cudaMemcpyDeviceToHost, stream),
         "copy bounded MTP output IDs");
  check(cudaStreamSynchronize(stream), "synchronize MTP cycle selection");
  if (host_status != mtp_sampling::Status::success) {
    throw std::runtime_error(std::string("MTP cycle sampling: ") +
                             mtp_sampling::status_message(host_status));
  }
  require(outcome.verification.output_count > 0 &&
              outcome.verification.output_count <= depth + 1,
          "verification returned an invalid output count");
  outcome.draft_gpu_milliseconds =
      state.draft_begin.elapsed_until(state.verify_begin);
  outcome.verify_gpu_milliseconds =
      state.verify_begin.elapsed_until(state.select_begin);
  outcome.select_gpu_milliseconds =
      state.select_begin.elapsed_until(state.select_end);
  outcome.tokens.resize(outcome.verification.output_count);
  state.ready_to_commit = true;
  state.last_position = L;
  state.selected_count = outcome.verification.output_count;
  return outcome;
}

void Cycle::commit(const mtp_target::Caches& caches, std::uint32_t L,
                    std::uint32_t count, cudaStream_t stream) {
  auto& state = *impl_;
  require(state.ready_to_commit && L == state.last_position && count > 0 &&
              count <= state.selected_count,
          "commit must consume the selected prefix of the latest cycle once");
  state.target.commit(caches, L, count, stream);
  state.ready_to_commit = false;
}

const mtp_target::BFloat16* Cycle::logits() const {
  return impl_->target.logits();
}

const mtp_target::BFloat16* Cycle::hidden() const {
  return impl_->target.hidden();
}

const std::uint32_t* Cycle::output_ids() const {
  return impl_->at<std::uint32_t>(impl_->layout.output_ids);
}

namespace {
class Target31 final : public BatchTarget {
 public:
  Target31(cublasLtHandle_t handle, const mtp_target::Weights& weights,
      unsigned rows, unsigned context, const nvfp4::Weights* native,
      nvfp4::ActivationPolicy policy, const fp8::Weights* fp8,
      attention::Compute local, attention::Compute global,
      const std::array<const float*, 48>* assistant_scales,
      const model::Layout& layout)
      : layout_(layout),
        assistant_(detail::assistant_weights(weights, layout_)),
        verifier_(handle, weights, rows, context, native, policy, fp8, local, global, layout_) {
    if (assistant_scales) assistant_.assistant_scales = *assistant_scales;
  }
  mtp_assistant::Model model() const override { return mtp_assistant::Model::gemma4_31b; }
  std::uint32_t layer_count() const override {
    return static_cast<std::uint32_t>(layout_.layer_count());
  }
  std::uint32_t assistant_local_layer() const override {
    return static_cast<std::uint32_t>(layout_.last_local_layer());
  }
  std::uint32_t assistant_global_layer() const override {
    return static_cast<std::uint32_t>(layout_.last_global_layer());
  }
  mtp_assistant::Weights assistant_weights() const override { return assistant_; }
  std::size_t staging_bytes(std::uint32_t rows) const override {
    return mtp_target::Verifier::staging_bytes(rows, layout_);
  }
  std::size_t scratch_bytes() const override { return verifier_.scratch_bytes(); }
  void prepare(std::uint32_t rows) override { verifier_.prepare(rows); }
  void set_steering(const std::vector<const bf16_primitives::RowSteering*>& layer_steering) override {
    steering_ = layer_steering;
  }
  void run_batch(const std::uint32_t* tokens, const std::vector<TargetInput>& inputs, cudaStream_t stream) override {
    std::vector<mtp_target::BatchInput> native;
    for (const auto& i : inputs) {
      require(i.caches.size() == layout_.layer_count(),
              "dense target cache layer count does not match layout");
      native.push_back({i.base_position, i.rows, i.caches, i.staging, i.staging_size,
                        i.staging_capacity_rows, i.captures});
    }
    verifier_.run_batch(tokens, native, stream, steering_);
    steering_.clear();
  }
  void commit_batch(const std::vector<TargetCommit>& inputs, cudaStream_t stream) override {
    std::vector<mtp_target::CommitInput> commits;
    commits.reserve(inputs.size());
    for (std::size_t j = 0; j < inputs.size(); ++j) {
      const auto& i = inputs[j];
      require(i.caches && i.caches->size() == layout_.layer_count(),
              "dense commit cache layer count does not match layout");
      commits.push_back({i.caches, i.base_position, i.source_rows, i.capacity_rows,
                         i.staging, i.staging_size, i.commit_rows});
    }
    mtp_target::commit_staged_rows_batch(commits, stream, layout_);
  }
  const mtp_target::BFloat16* logits() const override { return verifier_.logits(); }
  const mtp_target::BFloat16* hidden() const override { return verifier_.hidden(); }
 private:
  model::Layout layout_;
  mtp_assistant::Weights assistant_;
  mtp_target::Verifier verifier_;
  std::vector<const bf16_primitives::RowSteering*> steering_;
};
}  // namespace

std::unique_ptr<BatchTarget> make_31b_batch_target(cublasLtHandle_t handle,
    const mtp_target::Weights& weights, std::uint32_t rows, std::uint32_t context,
    const nvfp4::Weights* native, nvfp4::ActivationPolicy policy, const fp8::Weights* fp8,
    attention::Compute local, attention::Compute global,
    const std::array<const float*, 48>* assistant_scales,
    const model::Layout& layout) {
  return std::make_unique<Target31>(handle, weights, rows, context, native, policy, fp8, local, global,
                                    assistant_scales, layout);
}

}  // namespace gewell::mtp_cycle
