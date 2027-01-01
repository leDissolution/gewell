#include "kv_storage.cuh"
#include "gewell/mtp_target.h"

#include "gewell/bf16_primitives.h"
#include "gewell/mtp_attention.h"
#include "gewell/prefill_primitives.h"
#include "gewell/models/gemma4/31b/sm120/projection_fusion.h"
#include "cuda.cuh"
#include "norm.cuh"

#include <algorithm>
#include <cmath>
#include <map>

namespace gewell::mtp_target {
namespace {
namespace m = gemma4_31b;
namespace p = bf16_primitives;
namespace pf = prefill_primitives;
namespace fusion = gemma4_31b::sm120::fusion;
using namespace mtp_cuda;
constexpr std::size_t H = m::kHiddenSize, V = m::kVocabSize;
constexpr std::size_t Q = m::kQueryHeadCount * m::kGlobalHeadSize;
constexpr std::size_t K = m::kLocalKvHeadCount * m::kLocalHeadSize;
constexpr std::size_t F = m::kMlpSize;

std::uint32_t valid_rows(std::uint32_t rows) {
  if (!rows || rows > kMaxVerifierRows)
    throw std::invalid_argument("MTP verification rows exceed the verifier row limit");
  return rows;
}

struct Plans {
  Linear lq, lk, gq, gk, lqkv, gqkv, lo, go, up, gate_up, down, head;

  explicit Plans(std::uint32_t n)
      : lq(n, H, 8192),
        lk(n, H, 4096),
        gq(n, H, 16384),
        gk(n, H, 2048),
        lqkv(n, H, fusion::qkv_width(false)),
        gqkv(n, H, fusion::qkv_width(true)),
        lo(n, 8192, H),
        go(n, 16384, H),
        up(n, H, F),
        gate_up(n, H, 2 * F),
        down(n, F, H),
        head(n, H, V) {}
};

struct Scratch {
  std::size_t h0, h1, h2, qr, qn, qq, kr, kn, vr, context, gate, up,
      product, logits, lc, ls, gc, gs, bytes = 0;
  // NVFP4 GEMM outputs (h0, h2, gate/up) hold the GEMM's padded rows so it
  // can write them directly instead of through a scratch copy.
  std::uint32_t padded_rows;

  explicit Scratch(std::uint32_t rows)
      : padded_rows(std::uint32_t(nvfp4::padded_rows(rows, 2 * F))) {
    auto add = [&](std::size_t count, std::size_t n) {
      auto off = bytes;
      bytes = align(bytes + n * count * sizeof(BFloat16));
      return off;
    };
    h0 = add(H, padded_rows);
    h1 = add(H, rows);
    h2 = add(H, padded_rows);
    qr = add(fusion::kMaxQkvWidth, rows);
    qn = add(Q, rows);
    qq = add(Q, rows);
    kr = add(K, rows);
    kn = add(K, rows);
    vr = add(K, rows);
    context = add(Q, rows);
    gate = add(F, padded_rows);
    up = add(F, padded_rows);
    product = add(F, rows);
    logits = add(V, rows);
    lc = add(256, rows);
    ls = add(256, rows);
    gc = add(512, rows);
    gs = add(512, rows);
  }
};

__global__ void softcap(BFloat16* logits, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    // Match the target's separately rounded BF16 softcap operations.
    auto x = __float2bfloat16(__bfloat162float(logits[i]) / 30.0F);
    x = __float2bfloat16(tanhf(__bfloat162float(x)));
    logits[i] = __float2bfloat16(__bfloat162float(x) * 30.0F);
  }
}

}  // namespace

struct Verifier::Impl {
  m::Layout model_layout;
  cublasLtHandle_t handle;
  Weights weights;
  nvfp4::Weights native_weights;
  std::unique_ptr<nvfp4::ProjectionPlans> nvfp4_projections;
  fp8::Weights fp8_weights;
  std::unique_ptr<fp8::ProjectionPlans> fp8_projections;
  std::uint32_t capacity, context_capacity, rows = 0, base = 0;
  Scratch layout;
  Buffer scratch;
  Buffer attention_scratch;
  std::map<std::uint32_t, std::unique_ptr<Plans>> plans;
  BFloat16* staged{};
  attention::Compute local_compute, global_compute;

  Impl(cublasLtHandle_t h, const Weights& w, std::uint32_t cap,
       std::uint32_t context, const nvfp4::Weights* native,
       nvfp4::ActivationPolicy activation_policy, const fp8::Weights* native_fp8,
       attention::Compute local, attention::Compute global,
       const m::Layout& mdl_layout)
      : model_layout(mdl_layout),
        handle(h),
        weights(w),
        native_weights(model_layout.logical_tensor_count()),
        fp8_weights(model_layout.logical_tensor_count()),
        capacity(valid_rows(cap)),
        context_capacity(context),
        layout(cap),
        scratch(layout.bytes),
        attention_scratch(mtp_attention::scratch_bytes(cap, context)),
        local_compute(local), global_compute(global) {
    if (!handle)
      throw std::invalid_argument("MTP target requires cuBLAS handle");
    if (weights.size() != model_layout.logical_tensor_count())
      throw std::invalid_argument("MTP target weights do not match model layout");
    if (native) {
      if (native->size() != model_layout.logical_tensor_count())
        throw std::invalid_argument("MTP target NVFP4 weights do not match model layout");
      native_weights = *native;
    }
    if (native_fp8) {
      if (native_fp8->size() != model_layout.logical_tensor_count())
        throw std::invalid_argument("MTP target FP8 weights do not match model layout");
      fp8_weights = *native_fp8;
    }
    bool has_native = false, has_fp8 = false;
    for (std::size_t i = 0; i < model_layout.text_tensor_count(); ++i) {
      const auto representations = unsigned(weights[i] != nullptr) +
          unsigned(native_weights[i].data != nullptr) +
          unsigned(fp8_weights[i].data != nullptr);
      if (representations != 1)
        throw std::invalid_argument("MTP target requires exactly one weight representation");
      const auto role = model_layout.specs()[i].role;
      if (native_weights[i].data || fp8_weights[i].data) {
        if (role != m::TensorRole::q_proj && role != m::TensorRole::k_proj &&
            role != m::TensorRole::v_proj && role != m::TensorRole::o_proj &&
            role != m::TensorRole::gate_proj && role != m::TensorRole::up_proj &&
            role != m::TensorRole::down_proj)
          throw std::invalid_argument("invalid native MTP target projection");
      }
      if (native_weights[i].data) {
        has_native = true;
      }
      if (fp8_weights[i].data) {
        const auto& weight = fp8_weights[i];
        if (!(weight.input_scale > 0.0F) || !std::isfinite(weight.input_scale) ||
            !(weight.weight_scale > 0.0F) || !std::isfinite(weight.weight_scale))
          throw std::invalid_argument("FP8 MTP target scales must be finite and positive");
        has_fp8 = true;
      }
    }
    if (has_native) {
      nvfp4_projections = std::make_unique<nvfp4::ProjectionPlans>(
          handle, native_weights, activation_policy, model_layout);
      nvfp4_projections->prepare(capacity);
    }
    if (has_fp8) {
      fp8_projections = std::make_unique<fp8::ProjectionPlans>(
          handle, fp8_weights, model_layout);
      fp8_projections->prepare(capacity);
    }
    plans.emplace(capacity, std::make_unique<Plans>(capacity));
  }

  BFloat16* at(std::size_t off) { return scratch.at<BFloat16>(off); }
};

Verifier::Verifier(cublasLtHandle_t h, const Weights& w, std::uint32_t rows,
                   std::uint32_t context_capacity,
                   const nvfp4::Weights* native_weights,
                   nvfp4::ActivationPolicy activation_policy,
                   const fp8::Weights* fp8_weights,
                   attention::Compute local_compute, attention::Compute global_compute,
                   const m::Layout& layout)
    : impl_(std::make_unique<Impl>(h, w, rows, context_capacity, native_weights,
                                   activation_policy, fp8_weights, local_compute, global_compute,
                                   layout)) {}

Verifier::~Verifier() = default;

std::size_t Verifier::scratch_bytes() const {
  return impl_->scratch.size() + impl_->attention_scratch.size() +
         (impl_->nvfp4_projections ? impl_->nvfp4_projections->scratch_bytes() : 0) +
         (impl_->fp8_projections ? impl_->fp8_projections->scratch_bytes() : 0);
}

const BFloat16* Verifier::logits() const {
  return impl_->scratch.at<BFloat16>(impl_->layout.logits);
}

const BFloat16* Verifier::hidden() const {
  return impl_->scratch.at<BFloat16>(impl_->layout.h1);
}

void Verifier::prepare(std::uint32_t rows) {
  valid_rows(rows);
  if (rows > impl_->capacity)
    throw std::invalid_argument("MTP target rows exceed capacity");
  if (impl_->nvfp4_projections) impl_->nvfp4_projections->prepare(rows);
  if (impl_->fp8_projections) impl_->fp8_projections->prepare(rows);
  if (!impl_->plans.count(rows))
    impl_->plans.emplace(rows, std::make_unique<Plans>(rows));
}

void Verifier::run(const std::uint32_t* tokens, std::uint32_t base,
                   std::uint32_t rows, const Caches& caches, void* staging,
                   std::size_t bytes, cudaStream_t stream) {
  auto& s = *impl_;
  run_batch(tokens, {{base, rows, caches, staging, bytes, s.capacity}}, stream);
  s.rows = rows;
  s.base = base;
  s.staged = static_cast<BFloat16*>(staging);
}

void Verifier::run_batch(const std::uint32_t* tokens,
                         const std::vector<BatchInput>& inputs,
                         cudaStream_t stream,
                         const std::vector<const bf16_primitives::RowSteering*>& layer_steering) {
  auto& s = *impl_;
  const auto& l = s.layout;
  // A failed or batched verification must not leave a previous serial commit
  // target live. Batched callers commit each private staging buffer explicitly.
  s.rows = 0;
  s.base = 0;
  s.staged = nullptr;
  if (!tokens || inputs.empty())
    throw std::invalid_argument("MTP target batch requires tokens and requests");
  std::uint32_t rows = 0;
  bool capture_layers = false;
  for (const auto& input : inputs) {
    valid_rows(input.rows);
    valid_rows(input.staging_capacity_rows);
    if (!input.staging || input.rows > input.staging_capacity_rows ||
        input.rows > s.capacity - rows ||
        input.caches.size() != s.model_layout.layer_count() ||
        input.staging_size < staging_bytes(input.staging_capacity_rows, s.model_layout) ||
        input.base_position == 0 ||
        std::uint64_t(input.base_position) + input.rows > s.context_capacity)
      throw std::invalid_argument("MTP target inputs or staging outside capacity");
    for (const auto& capture : input.captures) {
      if (!capture.output || !capture.completed_layers || capture.completed_layers > s.model_layout.layer_count())
        throw std::invalid_argument("MTP target capture layer outside model");
      capture_layers = true;
    }
    rows += input.rows;
  }
  prepare(rows);
  auto& plan = *s.plans.at(rows);
  auto *h0 = s.at(l.h0), *h1 = s.at(l.h1), *h2 = s.at(l.h2),
       *qr = s.at(l.qr), *qn = s.at(l.qn), *qq = s.at(l.qq),
       *kr = s.at(l.kr), *kn = s.at(l.kn), *vr = s.at(l.vr),
       *context = s.at(l.context), *gate = s.at(l.gate), *up = s.at(l.up),
       *product = s.at(l.product);
  std::size_t first_row = 0;
  for (const auto& input : inputs) {
    pf::generate_rope_factors_chunk(
        s.at(l.lc) + first_row * 256, s.at(l.ls) + first_row * 256,
        s.at(l.gc) + first_row * 512, s.at(l.gs) + first_row * 512,
        input.base_position, input.rows, stream);
    first_row += input.rows;
  }
  p::embedding_lookup_device_tokens(s.weights[m::kEmbeddingPhysicalId], tokens, h0, rows, stream);
  p::rms_norm(h0, s.weights[s.model_layout.weights()[0].input_norm], h1, rows, H, 1e-6F, stream);
  const bool batched = inputs.size() > 1;
  std::vector<mtp_attention::BatchInput> attention_inputs(
      batched || s.local_compute == attention::Compute::fp8 || s.global_compute == attention::Compute::fp8
          ? inputs.size() : 0);
  std::vector<p::QkvRopeInput> rope_inputs(batched ? inputs.size() : 0);
  std::size_t staging_layer_elements = 0;
  for (std::uint32_t i = 0; i < s.model_layout.layer_count(); ++i) {
    const bool global = s.model_layout.is_global(i);
    const auto& ids = s.model_layout.weights()[i];
    const bool fp8_attention = (global ? s.global_compute : s.local_compute) == attention::Compute::fp8;
    const auto kind = global ? m::AttentionKind::global : m::AttentionKind::local;
    const std::uint32_t d = global ? 512 : 256, heads = global ? 4 : 16;
    const auto projection = [&](std::size_t id, std::uint32_t input_width,
                                std::uint32_t output_width, const Linear& bf16,
                                const BFloat16* input, BFloat16* output,
                                std::uint32_t output_rows = 0) {
      const auto& fp8 = s.fp8_weights[id];
      const auto& native = s.native_weights[id];
      if (fp8.data)
        s.fp8_projections->run(rows, input_width, output_width, input, fp8,
                               output, stream);
      else if (native.data && s.nvfp4_projections->fp4_activations(nvfp4::Phase::decode))
        s.nvfp4_projections->run(rows, input_width, output_width, input, native,
                                output, stream, nvfp4::InputTransform::identity,
                                output_rows);
      else {
        const auto* bf16_weight = native.data
            ? s.nvfp4_projections->decode_weight(native, input_width, output_width, stream)
            : s.weights[id];
        bf16.run(s.handle, input, bf16_weight, output, stream);
      }
    };
    const auto* cos = s.at(global ? l.gc : l.lc);
    const auto* sin = s.at(global ? l.gs : l.ls);

    const auto* qkv_weight = fusion::qkv_weight(s.weights, i, s.model_layout);
    const auto fp8_qkv = fp8::qkv_weight(s.fp8_weights, i, s.model_layout);
    const bool joined_qkv = qkv_weight || fp8_qkv.data;
    if (qkv_weight) {
      (global ? plan.gqkv : plan.lqkv).run(s.handle, h1, qkv_weight, qr, stream);
    } else if (fp8_qkv.data) {
      s.fp8_projections->run_joined(rows, fusion::qkv_width(global), h1, fp8_qkv, qr, stream);
    } else {
      projection(ids.q_proj, H, 32 * d, global ? plan.gq : plan.lq, h1, qr);
      projection(ids.k_proj, H, heads * d, global ? plan.gk : plan.lk, h1, kr);
      if (!global) projection(ids.v_proj, H, heads * d, plan.lk, h1, vr);
      p::rms_norm(qr, s.weights[ids.q_norm], qn, rows * 32, d, 1e-6F, stream);
      p::rms_norm(kr, s.weights[ids.k_norm], kn, rows * heads, d, 1e-6F, stream);
    }
    first_row = 0;
    std::size_t request = 0;
    for (const auto& input : inputs) {
      auto* key = static_cast<BFloat16*>(input.staging) +
                  staging_layer_elements * input.staging_capacity_rows;
      auto* value = key + std::size_t(input.staging_capacity_rows) * heads * d;
      const auto query_offset = first_row * 32 * d;
      const auto kv_offset = first_row * heads * d;
      const auto rope_offset = first_row * d;
      auto* query = qq + query_offset;
      if (joined_qkv && batched) {
        rope_inputs[request] = {qr + first_row * fusion::qkv_width(global),
            cos + rope_offset, sin + rope_offset, query, key, value, input.rows};
      } else {
        if (joined_qkv)
          p::qkv_rms_norm(qr + first_row * fusion::qkv_width(global),
                          s.weights[ids.q_norm], s.weights[ids.k_norm], qn + query_offset,
                          kn + kv_offset, value, input.rows, kind, stream);
        else
          p::rms_norm_unscaled((global ? kr : vr) + kv_offset, value,
                               input.rows * heads, d, 1e-6F, stream);
        // Q/K head strides must use this request's row count.
        pf::apply_rope_transpose_chunk(qn + query_offset, cos + rope_offset,
                                       sin + rope_offset, query, 32, input.rows,
                                       kind, stream);
        pf::apply_rope_transpose_chunk(kn + kv_offset, cos + rope_offset,
                                       sin + rope_offset, key, heads, input.rows,
                                       kind, stream);
      }
      if (batched || fp8_attention)
        attention_inputs[request++] = {query, key, value, input.caches[i],
            input.base_position, input.rows, context + query_offset};
      else
        mtp_attention::run(query, key, value, input.caches[i], global ? s.weights[ids.k_norm] : nullptr,
            input.base_position, input.rows, kind, context + query_offset,
            s.attention_scratch.data(), s.attention_scratch.size(), stream);
      first_row += input.rows;
    }
    if (joined_qkv && batched)
      p::qkv_rms_rope_batch(rope_inputs, s.weights[ids.q_norm], s.weights[ids.k_norm], kind, stream);
    if (fp8_attention)
      mtp_attention::run_fp8_batch(32, attention_inputs, global ? s.weights[ids.k_norm] : nullptr, kind,
          s.attention_scratch.data(), s.attention_scratch.size(), stream);
    else if (batched)
      mtp_attention::run_batch(32, attention_inputs, global ? s.weights[ids.k_norm] : nullptr, kind,
          s.attention_scratch.data(), s.attention_scratch.size(), stream);

    projection(ids.o_proj, 32 * d, H, global ? plan.go : plan.lo, context, h2,
               l.padded_rows);
    detail::residual_norm<false><<<rows, detail::kNormThreads, 0, stream>>>(
        h2, s.weights[ids.post_attention_norm], h0, nullptr, s.weights[ids.pre_feedforward_norm], h1);
    check(cudaGetLastError(), "MTP post-attention residual norm");
    const auto joined = nvfp4::gate_up_weight(s.native_weights[ids.gate_proj],
                                             s.native_weights[ids.up_proj]);
    const auto* bf16_joined = fusion::gate_up_weight(s.weights[ids.gate_proj], s.weights[ids.up_proj], rows);
    const auto fp8_joined = fp8::gate_up_weight(s.fp8_weights[ids.gate_proj],
                                               s.fp8_weights[ids.up_proj]);
    bool interleaved = true;
    if (joined.data && s.nvfp4_projections->fp4_activations(nvfp4::Phase::decode)) {
      s.nvfp4_projections->run(rows, H, 2 * F, h1, joined, gate, stream,
                               nvfp4::InputTransform::identity, l.padded_rows);
    } else if (fp8_joined.data) {
      s.fp8_projections->run_joined(rows, 2 * F, h1, fp8_joined, gate, stream);
    } else if (bf16_joined) {
      plan.gate_up.run(s.handle, h1, bf16_joined, gate, stream);
    } else {
      projection(ids.gate_proj, H, F, plan.up, h1, gate);
      projection(ids.up_proj, H, F, plan.up, h1, up);
      interleaved = false;
    }
    const auto down = s.native_weights[ids.down_proj];
    const auto fp8_down = s.fp8_weights[ids.down_proj];
    if (interleaved && fp8_down.data) {
      s.fp8_projections->run(rows, F, H, gate, fp8_down, h0, stream,
                            fp8::InputTransform::gelu_tanh_multiply);
    } else if (interleaved && down.data && s.nvfp4_projections->fp4_activations(nvfp4::Phase::decode)) {
      s.nvfp4_projections->run(rows, F, H, gate, down, h0, stream,
                              nvfp4::InputTransform::gelu_tanh_multiply, l.padded_rows);
    } else {
      if (interleaved) p::gelu_tanh_multiply_interleaved(gate, product, rows, F, stream);
      else p::gelu_tanh_multiply(gate, up, product, rows * F, stream);
      projection(ids.down_proj, F, H, plan.down, product, h0, l.padded_rows);
    }
    const std::size_t next_norm = i + 1 == s.model_layout.layer_count()
        ? s.model_layout.final_norm_id() : s.model_layout.weights()[i + 1].input_norm;
    const auto* row_steering = i < layer_steering.size() ? layer_steering[i] : nullptr;
    if (row_steering) {
      detail::residual_norm<true, true><<<rows, detail::kNormThreads, 0, stream>>>(
          h0, s.weights[ids.post_feedforward_norm], h2, s.weights[ids.layer_scalar], s.weights[next_norm], h1,
          row_steering);
    } else {
      detail::residual_norm<true, false><<<rows, detail::kNormThreads, 0, stream>>>(
          h0, s.weights[ids.post_feedforward_norm], h2, s.weights[ids.layer_scalar], s.weights[next_norm], h1);
    }
    check(cudaGetLastError(), "MTP post-feedforward residual norm");
    if (capture_layers) {
      std::size_t offset = 0;
      for (const auto& input : inputs) {
        for (const auto& capture : input.captures)
          if (capture.completed_layers == i + 1)
            check(cudaMemcpyAsync(capture.output, h0 + offset * H,
                std::size_t(input.rows) * H * sizeof(BFloat16), cudaMemcpyDeviceToDevice, stream),
                "capture target layer residual");
        offset += input.rows;
      }
    }
    staging_layer_elements += 2 * heads * d;
  }
  plan.head.run(s.handle, h1, s.weights[m::kEmbeddingPhysicalId], s.at(l.logits), stream);
  softcap<<<(std::size_t(rows) * V + 255) / 256, 256, 0, stream>>>(
      s.at(l.logits), std::size_t(rows) * V);
  check(cudaGetLastError(), "MTP target softcap");
}

void Verifier::commit(const Caches& caches, std::uint32_t base,
                      std::uint32_t count, cudaStream_t stream) {
  const auto& s = *impl_;
  if (!s.staged || !count || count > s.rows || base != s.base)
    throw std::invalid_argument("MTP target commit differs from verification");
  commit_staged_rows(caches, base, s.rows, s.capacity, s.staged,
                     staging_bytes(s.capacity, s.model_layout), count, stream,
                     s.model_layout);
}

}  // namespace gewell::mtp_target
