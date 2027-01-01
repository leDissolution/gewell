#include "cycle_detail.cuh"

namespace gewell::mtp_cycle {
using namespace detail;
namespace {

constexpr unsigned kTerminalBatchEntries = 32;
struct TerminalRows {
  const uint4* source[kTerminalBatchEntries];
  uint4* destination[kTerminalBatchEntries];
};

__global__ void copy_terminal_rows(const __grid_constant__ TerminalRows rows,
                                   unsigned vectors) {
  const auto* source = rows.source[blockIdx.x];
  auto* destination = rows.destination[blockIdx.x];
  for (unsigned index = threadIdx.x; index < vectors; index += blockDim.x)
    destination[index] = source[index];
}

__global__ void copy_safe_token_kernel(const std::uint32_t* source,
                                       std::uint32_t* destination,
                                       mtp_sampling::Status* status) {
  const std::uint32_t token = *source;
  if (*status != mtp_sampling::Status::success) {
    *destination = 0;
  } else if (token >= model::kVocabSize) {
    *status = mtp_sampling::Status::invalid_draft_token;
    *destination = 0;
  } else {
    *destination = token;
  }
}

}  // namespace

namespace detail {

void launch_copy_safe_token(const std::uint32_t* source,
                            std::uint32_t* destination,
                            mtp_sampling::Status* status,
                            cudaStream_t stream) {
  copy_safe_token_kernel<<<1, 1, 0, stream>>>(source, destination, status);
}

}  // namespace detail

static std::unique_ptr<BatchTarget> checked_target(std::unique_ptr<BatchTarget> target) {
  require(target && (target->model()==mtp_assistant::Model::gemma4_31b ||
      target->model()==mtp_assistant::Model::gemma4_26b_a4b), "missing or invalid batch target");
  return target;
}

struct Batch::Impl {
  std::unique_ptr<BatchTarget> target;
  unsigned hidden_width, layer_count, local_layer, global_layer;
  std::uint32_t capacity, max_depth, context_capacity;
  void* staging;
  std::size_t stage_stride;
  Layout layout;
  mtp_cuda::Buffer own;
  // Small per-request state shares one buffer so each cycle needs one upload
  // (cleared status/results/outputs, uniforms, pending IDs) and one download.
  struct Control {
    std::size_t status{}, result{}, outputs{}, uniforms{}, ids{}, download_bytes{}, bytes{};
    Control(std::uint32_t cap, std::uint32_t depth) {
      const auto add = [this](std::size_t length) {
        const auto offset = bytes;
        bytes = mtp_cuda::align(bytes + length);
        return offset;
      };
      status = add(cap * sizeof(mtp_sampling::Status));
      result = add(cap * sizeof(mtp_sampling::Result));
      outputs = add(std::size_t(cap) * (depth + 1) * sizeof(std::uint32_t));
      download_bytes = bytes;
      uniforms = add(std::size_t(cap) * (2 * depth + 1) * sizeof(float));
      ids = add(std::size_t(cap) * (depth + 1) * sizeof(std::uint32_t));
    }
  } control;
  mtp_cuda::Buffer device_control;
  PinnedWords host_control;
  // Allocated only when capture is requested; reused across sampled batches.
  std::unique_ptr<mtp_cuda::Buffer> capture, probe_capture;
  ConstraintBuffers constraints;
  mtp_assistant::Executor assistant;
  std::vector<TargetInput> verification;
  std::vector<std::uint32_t> offsets, selected, compact_sizes;
  Event draft_begin, verify_begin, select_begin, select_end;

  Impl(cublasLtHandle_t handle, std::unique_ptr<BatchTarget> backend,
       std::uint32_t context, std::uint32_t cap, std::uint32_t depth,
       void* stage, std::size_t bytes,
       attention::Compute local_compute, attention::Compute global_compute)
      : target(checked_target(std::move(backend))),
        hidden_width(target->model()==mtp_assistant::Model::gemma4_26b_a4b ? gemma4_26b_a4b::kHiddenSize : model::kHiddenSize),
        layer_count(target->layer_count()),
        local_layer(target->assistant_local_layer()),
        global_layer(target->assistant_global_layer()),
        capacity(batch_capacity(cap, depth, stage, bytes, target->staging_bytes(depth+1))),
        max_depth(depth), context_capacity(context), staging(stage),
        stage_stride(target->staging_bytes(depth+1)), layout(depth, hidden_width, false),
        own(std::size_t(cap) * layout.bytes),
        control(cap, depth), device_control(control.bytes),
        host_control(control.bytes / sizeof(std::uint32_t)),
        constraints(cap * (depth + 1)),
        assistant(target->model(),
            handle,target->assistant_weights(),context,cap,local_compute,global_compute) {}

  template <typename T> T* at(std::size_t request, std::size_t offset) const {
    return own.at<T>(request * layout.bytes + offset);
  }
  template <typename T> T* host(std::size_t offset) const {
    return reinterpret_cast<T*>(reinterpret_cast<char*>(host_control.data()) + offset);
  }
  mtp_sampling::Status* status(std::size_t i) const {
    return device_control.at<mtp_sampling::Status>(control.status) + i;
  }
  mtp_sampling::Result* result(std::size_t i) const {
    return device_control.at<mtp_sampling::Result>(control.result) + i;
  }
  std::uint32_t* outputs(std::size_t i) const {
    return device_control.at<std::uint32_t>(control.outputs) + i * (max_depth + 1);
  }
  float* uniforms(std::size_t i) const {
    return device_control.at<float>(control.uniforms) + i * (2 * max_depth + 1);
  }
  std::uint32_t* ids() const { return device_control.at<std::uint32_t>(control.ids); }
};

Batch::Batch(cublasLtHandle_t handle, std::unique_ptr<BatchTarget> target,
             std::uint32_t context_capacity, std::uint32_t capacity,
             std::uint32_t max_depth, void* staging, std::size_t staging_size,
             attention::Compute local_compute, attention::Compute global_compute)
    : impl_(std::make_unique<Impl>(handle, std::move(target), context_capacity, capacity,
                                   max_depth, staging, staging_size, local_compute, global_compute)) {}
Batch::~Batch() = default;

std::size_t Batch::scratch_bytes() const {
  return impl_->own.size() + impl_->device_control.size() + impl_->assistant.scratch_bytes() +
      impl_->target->scratch_bytes() + impl_->constraints.device_masks.size() +
      (impl_->capture ? impl_->capture->size() : 0) +
      (impl_->probe_capture ? impl_->probe_capture->size() : 0);
}

std::size_t Batch::host_scratch_bytes() const {
  return impl_->constraints.host_bytes() + impl_->host_control.size();
}

void Batch::set_steering(const std::vector<const bf16_primitives::RowSteering*>& layer_steering) {
  impl_->target->set_steering(layer_steering);
}

BatchOutcome Batch::run(const std::vector<BatchInput>& inputs, cudaStream_t stream) {
  auto& s = *impl_;
  const auto& l = s.layout;
  require(!inputs.empty() && inputs.size() <= s.capacity, "invalid active batch size");
  s.verification.clear();
  s.offsets.clear();
  s.selected.assign(inputs.size(), 0);
  s.compact_sizes.resize(inputs.size());
  BatchOutcome outcome;
  outcome.requests.resize(inputs.size());
  std::vector<std::size_t> capture_offsets(inputs.size());
  std::size_t capture_rows = 0, probe_elements = 0, probe_outputs = 0;
  std::vector<std::size_t> probe_offsets(inputs.size()), probe_output_offsets(inputs.size());
  std::vector<std::size_t> head_probe_offsets(inputs.size());
  std::uint32_t total_rows = 0;
  bool constrained = false;
  bool greedy = true;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];
    constrained |= bool(input.constraint_mask);
    s.compact_sizes[i] = mtp_sampling::compact_row_size(
        kVocabulary, input.temperature, input.top_p, input.top_k);
    greedy &= input.temperature == 0.0F || input.top_p == 0.0F ||
              input.top_k == 1;
    require(input.caches.size() == s.layer_count, "batch cache layer count does not match target");
    require(input.target_hidden && input.pending_token < kVocabulary &&
                input.depth <= s.max_depth && input.position > 0 &&
                std::uint64_t(input.position) + input.depth + 1 <= s.context_capacity,
            "batch request exceeds token/context capacity");
    require(std::isfinite(input.temperature) && input.temperature >= 0 &&
                std::isfinite(input.top_p) && input.top_p >= 0 && input.top_p <= 1 &&
                input.uniforms.size() == 2 * std::size_t(input.depth) + 1,
            "invalid batch sampling settings");
    for (const auto u : input.uniforms)
      require(std::isfinite(u) && u >= 0 && u < 1, "batch uniform outside [0,1)");
    s.offsets.push_back(total_rows);
    total_rows += input.depth + 1;
    s.verification.push_back({input.position, input.depth + 1, input.caches,
        static_cast<unsigned char*>(s.staging) + i * s.stage_stride,
        s.stage_stride, s.max_depth + 1});
    outcome.requests[i].tokens.resize(input.depth + 1);
    if (input.capture_next) {
      auto& probes = *input.capture_next;
      require(!probes.layers.empty(), "target probe layers are empty");
      probes.width = s.hidden_width;
      probes.hidden.resize(probes.layers.size() * probes.width);
      probe_offsets[i] = probe_elements;
      probe_output_offsets[i] = probe_outputs;
      probe_elements += (input.depth + 1) * probes.hidden.size();
      probe_outputs += probes.hidden.size();
    }
    if (!input.depth_probes.layers.empty()) {
      require(input.depth_probes.output, "missing depth head probe destination");
      head_probe_offsets[i] = probe_elements;
      probe_elements += (input.depth + 1) * input.depth_probes.layers.size() * s.hidden_width;
    }
    if (input.capture) {
      require(input.depth > 0, "capture requires a positive proposal depth");
      capture_offsets[i] = capture_rows;
      capture_rows += input.depth;
      auto& features = *input.capture;
      features.target_width = s.hidden_width;
      features.assistant_width = model::kAssistantHiddenSize;
      features.target_hidden.resize(features.target_width);
      features.assistant_hidden.resize(std::size_t(input.depth) * features.assistant_width);
      features.draft_tokens.resize(input.depth);
      features.scores.resize(input.depth);
    }
  }
  const auto score_offset = mtp_cuda::align(capture_rows * model::kAssistantHiddenSize * sizeof(mtp_target::BFloat16));
  const auto capture_bytes = score_offset + capture_rows * sizeof(MtpCaptureScores);
  if (capture_bytes && (!s.capture || s.capture->size() < capture_bytes))
    s.capture = std::make_unique<mtp_cuda::Buffer>(capture_bytes);
  const auto probe_output_base = mtp_cuda::align(probe_elements * sizeof(std::uint16_t));
  const auto probe_bytes = probe_output_base + probe_outputs * sizeof(std::uint16_t);
  if (probe_bytes && (!s.probe_capture || s.probe_capture->size() < probe_bytes))
    s.probe_capture = std::make_unique<mtp_cuda::Buffer>(probe_bytes);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (const auto* probes = inputs[i].capture_next)
      for (std::size_t j = 0; j < probes->layers.size(); ++j)
        s.verification[i].captures.push_back({probes->layers[j],
            s.probe_capture->at<mtp_target::BFloat16>() + probe_offsets[i] +
                j * (inputs[i].depth + 1) * probes->width});
    for (std::size_t j = 0; j < inputs[i].depth_probes.layers.size(); ++j)
      s.verification[i].captures.push_back({inputs[i].depth_probes.layers[j],
          s.probe_capture->at<mtp_target::BFloat16>() + head_probe_offsets[i] +
              j * (inputs[i].depth + 1) * s.hidden_width});
  }
  s.target->prepare(total_rows);
  s.draft_begin.record(stream);
  const auto& c = s.control;
  std::fill_n(s.host_control.data(), c.bytes / sizeof(std::uint32_t), 0U);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    std::copy(inputs[i].uniforms.begin(), inputs[i].uniforms.end(),
              s.host<float>(c.uniforms) + i * (2 * s.max_depth + 1));
    s.host<std::uint32_t>(c.ids)[s.offsets[i]] = inputs[i].pending_token;
  }
  check(cudaMemcpyAsync(s.device_control.data(), s.host_control.data(), c.bytes,
                        cudaMemcpyHostToDevice, stream), "upload batch MTP control");
  std::vector<mtp_assistant::Input> drafts;
  std::vector<mtp_sampling::GreedyDistributionInput> greedy_distributions;
  std::vector<mtp_sampling::GreedyVerificationInput> greedy_verifications;
  std::vector<mtp_sampling::CompactDistributionInput> compact_distributions;
  std::vector<mtp_sampling::CompactSampleInput> compact_samples;
  std::vector<mtp_sampling::CompactVerificationInput> compact_verifications;
  drafts.reserve(inputs.size());
  greedy_distributions.reserve(total_rows);
  greedy_verifications.reserve(inputs.size());
  compact_distributions.reserve(inputs.size());
  compact_samples.reserve(inputs.size());
  compact_verifications.reserve(inputs.size());
  std::vector<std::uint32_t> draft_rows(inputs.size());
  for (std::uint32_t step = 0; step < s.max_depth; ++step) {
    drafts.clear();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& input = inputs[i];
      if (step >= input.depth) continue;
      drafts.push_back({s.ids() + s.offsets[i] + step,
          step ? s.assistant.feedback(draft_rows[i]) : input.target_hidden,
          frozen_cache(input.caches, input.position, s.local_layer, s.global_layer), nullptr, nullptr,
          input.capture ? s.capture->at<mtp_target::BFloat16>() +
              (capture_offsets[i] + step) * model::kAssistantHiddenSize : nullptr});
      draft_rows[i] = drafts.size() - 1;
    }
    if (drafts.empty()) break;
    s.assistant.forward_batch(drafts, stream);
    if (greedy) {
      greedy_distributions.clear();
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (step >= inputs[i].depth) continue;
        auto* ids = s.ids() + s.offsets[i];
        greedy_distributions.push_back({
            s.assistant.logits(draft_rows[i]),
            nullptr, nullptr, s.status(i),
            s.at<std::uint32_t>(i, l.greedy_ids) + step,
            ids + step + 1});
      }
      mtp_sampling::build_greedy_distributions(
          greedy_distributions, kVocabulary, stream);
    } else {
      compact_distributions.clear();
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        if (step >= input.depth || !s.compact_sizes[i]) continue;
        compact_distributions.push_back({
            s.assistant.logits(draft_rows[i]),
            input.temperature, input.top_p, s.compact_sizes[i],
            s.at<mtp_sampling::TokenProbability>(i, l.draft_probs) +
                std::size_t(step) * s.compact_sizes[i],
            s.at<void>(i, l.sampling), l.sampling_bytes,
            s.status(i), nullptr});
      }
      if (!compact_distributions.empty())
        mtp_sampling::build_compact_distributions(compact_distributions,
                                                  kVocabulary, stream);
      compact_samples.clear();
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        if (step >= input.depth) continue;
        auto* status = s.status(i);
        auto* ids = s.ids() + s.offsets[i];
        auto* uniforms = s.uniforms(i);
        if (s.compact_sizes[i]) {
          compact_samples.push_back({
              s.at<mtp_sampling::TokenProbability>(i, l.draft_probs) +
                  std::size_t(step) * s.compact_sizes[i],
              s.compact_sizes[i], uniforms + step, ids + step + 1, status});
          continue;
        }
        void* sampling = s.at<void>(i, l.sampling);
        auto* probabilities = s.at<float>(i, l.draft_probs);
        build_probability_row(
            s.assistant.logits(draft_rows[i]),
            input.temperature, input.top_p, input.top_k, probabilities, step,
            0, sampling, l.sampling_bytes, status, stream);
        sample_probability_row(
            probabilities, step, 0, uniforms + step, ids + step + 1,
            sampling, l.sampling_bytes, status, stream);
        launch_copy_safe_token(ids + step + 1, ids + step + 1, status, stream);
        check(cudaGetLastError(), "guard batch MTP proposal");
      }
      if (!compact_samples.empty())
        mtp_sampling::sample_compact_distributions(compact_samples, kVocabulary, stream);
    }
  }
  if (constrained) {
    s.constraints.download(s.ids(), total_rows, stream);
    outcome.constraint_draft_downloads = 1;
    outcome.constraint_draft_bytes = std::size_t(total_rows) * sizeof(std::uint32_t);
  }
  s.verify_begin.record(stream);
  s.target->run_batch(s.ids(), s.verification, stream);
  s.select_begin.record(stream);
  if (constrained) {
    try {
      s.constraints.initialize(total_rows);
      for (std::size_t i = 0; i < inputs.size(); ++i)
        if (inputs[i].constraint_mask)
          s.constraints.fill(inputs[i].constraint_mask, s.offsets[i], inputs[i].depth);
      s.constraints.upload(total_rows, stream);
    } catch (...) {
      cudaStreamSynchronize(stream);
      throw;
    }
    outcome.constraint_mask_uploads = 1;
    outcome.constraint_mask_bytes =
        std::size_t(total_rows) * kMaskWords * sizeof(std::uint32_t);
  }
  if (greedy) {
    greedy_distributions.clear();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& input = inputs[i];
      for (std::uint32_t row = 0; row <= input.depth; ++row) {
        greedy_distributions.push_back({
            logits(i) + std::size_t(row) * kVocabulary,
            input.return_probabilities
                ? s.at<float>(i, l.target_probs) +
                      std::size_t(row) * kVocabulary
                : nullptr,
            input.constraint_mask
                ? s.constraints.row(s.offsets[i] + row)
                : nullptr,
            s.status(i),
            s.at<std::uint32_t>(i, l.greedy_ids) + row,
            s.outputs(i) + row});
      }
    }
    mtp_sampling::build_greedy_distributions(
        greedy_distributions, kVocabulary, stream);
    greedy_verifications.clear();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto depth = inputs[i].depth;
      auto* uniforms = s.uniforms(i);
      greedy_verifications.push_back({
          s.at<std::uint32_t>(i, l.greedy_ids),
          depth ? s.ids() + s.offsets[i] + 1 : nullptr,
          depth ? uniforms + depth : nullptr, uniforms + 2 * depth, depth,
          s.outputs(i), s.result(i), s.status(i)});
    }
    mtp_sampling::verify_greedy_sequences(greedy_verifications, kVocabulary,
                                          stream);
  }
  if (!greedy) {
    // Rows of one request share scratch. Batch across requests at each row,
    // then reuse that scratch only after the previous row's kernels finish.
    for (std::uint32_t row = 0; row <= s.max_depth; ++row) {
      compact_distributions.clear();
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        if (row > input.depth || !s.compact_sizes[i]) continue;
        compact_distributions.push_back({
            logits(i) + std::size_t(row) * kVocabulary,
            input.temperature, input.top_p, s.compact_sizes[i],
            s.at<mtp_sampling::TokenProbability>(i, l.target_probs) +
                std::size_t(row) * s.compact_sizes[i],
            s.at<void>(i, l.sampling), l.sampling_bytes,
            s.status(i),
            input.constraint_mask ? s.constraints.row(s.offsets[i] + row) : nullptr});
      }
      if (compact_distributions.empty()) break;
      mtp_sampling::build_compact_distributions(compact_distributions,
                                                kVocabulary, stream);
    }
  }
  if (!greedy) {
    compact_verifications.clear();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& input = inputs[i];
      auto* status = s.status(i);
      auto* target_probs = s.at<float>(i, l.target_probs);
      auto* draft_probs = s.at<float>(i, l.draft_probs);
      auto* draft_ids = s.ids() + s.offsets[i] + 1;
      auto* uniforms = s.uniforms(i);
      if (s.compact_sizes[i]) {
        compact_verifications.push_back({
            reinterpret_cast<const mtp_sampling::TokenProbability*>(target_probs),
            reinterpret_cast<const mtp_sampling::TokenProbability*>(draft_probs),
            draft_ids, input.depth, s.compact_sizes[i], uniforms + input.depth,
            uniforms + 2 * input.depth, s.outputs(i), s.result(i), status});
        continue;
      }
      void* sampling = s.at<void>(i, l.sampling);
      for (std::uint32_t row = 0; row <= input.depth; ++row)
        build_probability_row(
            logits(i) + std::size_t(row) * kVocabulary,
            input.temperature, input.top_p, input.top_k,
            target_probs, row, 0, sampling,
            l.sampling_bytes, status, stream,
            input.constraint_mask
                ? s.constraints.row(s.offsets[i] + row)
                : nullptr);
      verify_probability_rows(target_probs, draft_probs, draft_ids, input.depth,
          0, uniforms + input.depth, uniforms + 2 * input.depth,
          s.outputs(i), s.result(i), sampling,
          l.sampling_bytes, status, stream);
    }
    if (!compact_verifications.empty())
      mtp_sampling::verify_compact_sequences(compact_verifications, kVocabulary, stream);
  }
  s.select_end.record(stream);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (auto* probes = inputs[i].capture_next) {
      auto* selected_probes = s.probe_capture->at<std::uint16_t>(probe_output_base) + probe_output_offsets[i];
      mtp_sampling::gather_capture_rows(s.probe_capture->at<std::uint16_t>() + probe_offsets[i],
          probes->layers.size(), inputs[i].depth + 1, probes->width,
          s.result(i), s.status(i), selected_probes, stream);
      check(cudaMemcpyAsync(probes->hidden.data(), selected_probes, probes->hidden.size() * sizeof(std::uint16_t),
          cudaMemcpyDeviceToHost, stream), "capture selected target layer probes");
    }
    if (!inputs[i].depth_probes.layers.empty())
      mtp_sampling::gather_capture_rows(s.probe_capture->at<std::uint16_t>() + head_probe_offsets[i],
          inputs[i].depth_probes.layers.size(), inputs[i].depth + 1, s.hidden_width,
          s.result(i), s.status(i),
          reinterpret_cast<std::uint16_t*>(inputs[i].depth_probes.output), stream);
    if (auto* features = inputs[i].capture) {
      auto* scores = s.capture->at<MtpCaptureScores>(score_offset) + capture_offsets[i];
      mtp_sampling::capture_scores(s.at<void>(i, l.target_probs), s.at<void>(i, l.draft_probs),
          s.ids() + s.offsets[i] + 1, inputs[i].depth, kVocabulary,
          s.compact_sizes[i], greedy ? s.at<std::uint32_t>(i, l.greedy_ids) : nullptr,
          s.status(i), scores, stream);
      check(cudaMemcpyAsync(features->target_hidden.data(), inputs[i].target_hidden,
          features->target_hidden.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream),
          "capture target hidden");
      check(cudaMemcpyAsync(features->assistant_hidden.data(),
          s.capture->at<mtp_target::BFloat16>() + capture_offsets[i] * model::kAssistantHiddenSize,
          features->assistant_hidden.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream),
          "capture assistant hidden");
      check(cudaMemcpyAsync(features->draft_tokens.data(), s.ids() + s.offsets[i] + 1,
          inputs[i].depth * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, stream), "capture draft IDs");
      check(cudaMemcpyAsync(features->scores.data(), scores, inputs[i].depth * sizeof(MtpCaptureScores),
          cudaMemcpyDeviceToHost, stream), "capture probability scores");
    }
  }
  check(cudaMemcpyAsync(s.host_control.data(), s.device_control.data(), c.download_bytes,
                        cudaMemcpyDeviceToHost, stream), "download batch MTP control");
  check(cudaStreamSynchronize(stream), "complete batch MTP selection");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto& result = outcome.requests[i];
    result.status = s.host<mtp_sampling::Status>(c.status)[i];
    result.verification = s.host<mtp_sampling::Result>(c.result)[i];
    const auto* tokens = s.host<std::uint32_t>(c.outputs) + i * (s.max_depth + 1);
    std::copy_n(tokens, result.tokens.size(), result.tokens.begin());
    if (result.status != mtp_sampling::Status::success) {
      result.verification = {};
      result.tokens.clear();
      continue;
    }
    require(result.verification.output_count > 0 &&
                result.verification.output_count <= result.tokens.size(),
            "invalid batch MTP output count");
    result.tokens.resize(result.verification.output_count);
  }
  for (std::size_t i = 0; i < inputs.size(); ++i)
    s.selected[i] = outcome.requests[i].verification.output_count;
  outcome.draft_gpu_milliseconds = s.draft_begin.elapsed_until(s.verify_begin);
  outcome.verify_gpu_milliseconds = s.verify_begin.elapsed_until(s.select_begin);
  outcome.select_gpu_milliseconds = s.select_begin.elapsed_until(s.select_end);
  return outcome;
}

void Batch::commit_batch(const std::vector<BatchCommitInput>& inputs,
                         cudaStream_t stream) {
  auto& s = *impl_;
  require(!inputs.empty(), "batch commit is empty");
  std::vector<TargetCommit> commits;
  std::vector<bool> seen(s.selected.size());
  commits.reserve(inputs.size());
  for (const auto& input : inputs) {
    require(input.request < s.selected.size() && input.caches &&
                !seen[input.request] &&
                input.count > 0 &&
                input.count <= s.selected[input.request],
            "batch commit must consume each selected prefix once");
    seen[input.request] = true;
    const auto& verified = s.verification[input.request];
    commits.push_back({input.caches, verified.base_position, verified.rows,
        verified.staging_capacity_rows, verified.staging,
        verified.staging_size, input.count});
  }
  s.target->commit_batch(commits, stream);
  for (const auto& input : inputs) s.selected[input.request] = 0;
  const unsigned vectors = s.hidden_width * sizeof(mtp_target::BFloat16) / sizeof(uint4);
  TerminalRows rows{};
  unsigned count = 0;
  const auto flush = [&] {
    if (!count) return;
    copy_terminal_rows<<<count, 256, 0, stream>>>(rows, vectors);
    check(cudaGetLastError(), "save batch MTP terminal hidden");
    count = 0;
  };
  for (const auto& input : inputs) {
    if (!input.terminal_hidden) continue;
    require(reinterpret_cast<std::uintptr_t>(input.terminal_hidden) % sizeof(uint4) == 0,
            "terminal hidden destination must be 16-byte aligned");
    rows.source[count] = reinterpret_cast<const uint4*>(
        hidden(input.request) + std::size_t(input.count - 1) * s.hidden_width);
    rows.destination[count] = reinterpret_cast<uint4*>(input.terminal_hidden);
    if (++count == kTerminalBatchEntries) flush();
  }
  flush();
}

const mtp_target::BFloat16* Batch::logits(std::uint32_t request) const {
  return impl_->target->logits() + std::size_t(impl_->offsets.at(request)) * kVocabulary;
}
void Batch::summarize_logprobs(std::uint32_t request, std::uint32_t row_count,
                              std::uint32_t top_logprobs,
                              TokenLogprobs* output, cudaStream_t stream) const {
  require(request < impl_->verification.size() && row_count > 0 &&
              row_count <= impl_->verification[request].rows,
          "logprob rows exceed latest MTP verification");
  const auto* probabilities = impl_->at<float>(request, impl_->layout.target_probs);
  const auto compact_size = impl_->compact_sizes.at(request);
  if (compact_size)
    mtp_sampling::summarize_compact_logprobs(
        reinterpret_cast<const mtp_sampling::TokenProbability*>(probabilities),
        output_ids(request), row_count, compact_size, top_logprobs, output, stream);
  else
    mtp_sampling::summarize_logprobs(probabilities, output_ids(request), row_count,
        kVocabulary, top_logprobs, output, stream);
}
const mtp_target::BFloat16* Batch::hidden(std::uint32_t request) const {
  return impl_->target->hidden() + std::size_t(impl_->offsets.at(request)) * impl_->hidden_width;
}
const std::uint32_t* Batch::output_ids(std::uint32_t request) const {
  (void)impl_->offsets.at(request);
  return impl_->outputs(request);
}

}  // namespace gewell::mtp_cycle
