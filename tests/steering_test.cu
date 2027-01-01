#include "gewell/bf16_primitives.h"
#include "gewell/models/gemma4/31b/model.h"
#include "gewell/steering.h"
#include "models/gemma4/31b/g32/fused_prep.cuh"
#include "models/gemma4/31b/sm120/mtp/norm.cuh"
#include "models/gemma4/31b/sm120/steering_bank.cuh"
#include "json.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using BFloat16 = __nv_bfloat16;
namespace model = gewell::gemma4_31b;
namespace primitives = gewell::bf16_primitives;
namespace steering = gewell::steering;
namespace sm120 = gewell::gemma4_31b::sm120;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint16_t f32_to_bf16_bits(float v) {
  const BFloat16 b = __float2bfloat16_rn(v);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

float bf16_bits_to_f32(std::uint16_t bits) {
  BFloat16 b{};
  std::memcpy(&b, &bits, sizeof(bits));
  return __bfloat162float(b);
}

void write_safetensors(
    const std::filesystem::path& path,
    const std::map<std::string, std::pair<std::string, std::vector<std::uint8_t>>>& tensors,
    std::uint32_t dim,
    const std::map<std::string, std::string>& metadata = {}) {
  nlohmann::json header = nlohmann::json::object();
  if (!metadata.empty()) {
    header["__metadata__"] = metadata;
  }
  std::vector<std::uint8_t> payload;
  for (const auto& [name, entry] : tensors) {
    const auto begin = payload.size();
    payload.insert(payload.end(), entry.second.begin(), entry.second.end());
    const auto end = payload.size();
    header[name] = {
        {"dtype", entry.first},
        {"shape", {dim}},
        {"data_offsets", {begin, end}},
    };
  }
  const std::string header_str = header.dump();
  const std::uint64_t header_len = header_str.size();
  std::ofstream out(path, std::ios::binary);
  require(bool(out), "cannot write " + path.string());
  out.write(reinterpret_cast<const char*>(&header_len), 8);
  out.write(header_str.data(), static_cast<std::streamsize>(header_len));
  out.write(reinterpret_cast<const char*>(payload.data()),
            static_cast<std::streamsize>(payload.size()));
  require(bool(out), "failed writing " + path.string());
}

void test_library_loader() {
  const auto tmp = std::filesystem::temp_directory_path() / "gewell_steering_test";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);

  constexpr std::uint32_t H = model::kHiddenSize;
  std::vector<std::uint8_t> bf16_bytes(H * 2);
  std::vector<std::uint8_t> f32_bytes(H * 4);
  for (std::uint32_t i = 0; i < H; ++i) {
    const float v1 = 0.01F * float((int(i % 17) - 8));
    const std::uint16_t b1 = f32_to_bf16_bits(v1);
    std::memcpy(bf16_bytes.data() + i * 2, &b1, 2);

    const float v2 = -0.02F * float((int(i % 13) - 6));
    std::memcpy(f32_bytes.data() + i * 4, &v2, 4);
  }

  write_safetensors(tmp / "alpha.safetensors",
                    {{"layer.5", {"BF16", bf16_bytes}},
                     {"layer.30", {"F32", f32_bytes}}},
                    H, {{"description", "test alpha"}});
  write_safetensors(tmp / "beta.safetensors",
                    {{"layer.30", {"BF16", bf16_bytes}}},
                    H);

  const auto lib = steering::Library::load_directory(tmp.string(), H, 60);
  require(lib.size() == 2, "expected 2 vectors");
  const auto* alpha = lib.find("alpha");
  require(alpha != nullptr, "missing alpha");
  require(alpha->layers.size() == 2 && alpha->layers.count(5) && alpha->layers.count(30),
          "alpha layers mismatch");
  require(alpha->metadata.at("description") == "test alpha", "alpha metadata mismatch");
  for (std::uint32_t i = 0; i < H; ++i) {
    const float expected = -0.02F * float((int(i % 13) - 6));
    require(alpha->layers.at(30)[i] == f32_to_bf16_bits(expected),
            "F32->BF16 conversion mismatch");
  }

  // Reject bad layer index.
  write_safetensors(tmp / "bad_layer.safetensors",
                    {{"layer.60", {"BF16", bf16_bytes}}}, H);
  bool threw = false;
  try {
    (void)steering::Library::load_file((tmp / "bad_layer.safetensors").string(), H, 60);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "out-of-range layer should fail");

  std::filesystem::remove_all(tmp);
}

void test_gpu_kernels() {
  constexpr std::uint32_t H = model::kHiddenSize;
  constexpr std::uint32_t kRows = 3;
  constexpr std::uint32_t kLayer = 12;

  const auto tmp = std::filesystem::temp_directory_path() / "gewell_steering_gpu_test";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);

  std::vector<std::uint16_t> vec_a_bits(H), vec_b_bits(H);
  std::vector<std::uint8_t> vec_a_bytes(H * 2), vec_b_bytes(H * 2);
  for (std::uint32_t i = 0; i < H; ++i) {
    vec_a_bits[i] = f32_to_bf16_bits(0.25F * std::sin(0.01F * float(i)));
    vec_b_bits[i] = f32_to_bf16_bits(-0.15F * std::cos(0.02F * float(i)));
  }
  std::memcpy(vec_a_bytes.data(), vec_a_bits.data(), H * 2);
  std::memcpy(vec_b_bytes.data(), vec_b_bits.data(), H * 2);
  write_safetensors(tmp / "a.safetensors", {{"layer.12", {"BF16", vec_a_bytes}}}, H);
  write_safetensors(tmp / "b.safetensors", {{"layer.12", {"BF16", vec_b_bytes}}}, H);

  const auto lib = steering::Library::load_directory(tmp.string(), H, 60);
  sm120::SteeringBank bank(lib, 60, 16);

  // Row 0: unsteered; Row 1: a * 1.5; Row 2: a * 0.5 + b * -2.0
  const std::vector<steering::Term> r1_terms = {{"a", 1.5F}};
  const std::vector<steering::Term> r2_terms = {{"a", 0.5F}, {"b", -2.0F}};
  const std::vector<const std::vector<steering::Term>*> row_terms = {
      nullptr, &r1_terms, &r2_terms};
  const auto layer_ptrs = bank.prepare(row_terms, nullptr);
  require(layer_ptrs.size() == 60, "layer_ptrs size mismatch");
  for (std::uint32_t l = 0; l < 60; ++l) {
    require((layer_ptrs[l] != nullptr) == (l == kLayer), "wrong active steering layer");
  }

  // Host inputs for 3 rows.
  std::vector<std::uint16_t> branch_init(kRows * H), residual(kRows * H);
  std::vector<std::uint16_t> post_w(H), next_w(H);
  const std::uint16_t scalar_bits = f32_to_bf16_bits(0.75F);
  for (std::uint32_t i = 0; i < H; ++i) {
    post_w[i] = f32_to_bf16_bits(1.0F + 0.05F * std::sin(0.03F * float(i)));
    next_w[i] = f32_to_bf16_bits(1.0F - 0.04F * std::cos(0.05F * float(i)));
  }
  for (std::uint32_t r = 0; r < kRows; ++r) {
    for (std::uint32_t i = 0; i < H; ++i) {
      branch_init[r * H + i] = f32_to_bf16_bits(0.3F * std::sin(0.007F * float(r * H + i)));
      residual[r * H + i] = f32_to_bf16_bits(0.5F * std::cos(0.005F * float(r * H + i)));
    }
  }

  auto alloc_copy = [](const auto& vec) {
    BFloat16* p = nullptr;
    require(cudaMalloc(&p, vec.size() * sizeof(BFloat16)) == cudaSuccess, "cudaMalloc");
    require(cudaMemcpy(p, vec.data(), vec.size() * sizeof(BFloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess, "cudaMemcpy H2D");
    return p;
  };
  BFloat16* d_branch_ref = alloc_copy(branch_init);
  BFloat16* d_branch_steered = alloc_copy(branch_init);
  BFloat16* d_branch_mtp = alloc_copy(branch_init);
  BFloat16* d_branch_g32 = alloc_copy(branch_init);
  BFloat16* d_res = alloc_copy(residual);
  BFloat16* d_post_w = alloc_copy(post_w);
  BFloat16* d_next_w = alloc_copy(next_w);
  BFloat16* d_scalar = nullptr;
  BFloat16* d_norm_ref = nullptr;
  BFloat16* d_norm_steered = nullptr;
  BFloat16* d_norm_mtp = nullptr;
  BFloat16* d_norm_g32 = nullptr;
  require(cudaMalloc(&d_scalar, sizeof(BFloat16)) == cudaSuccess, "cudaMalloc scalar");
  require(cudaMemcpy(d_scalar, &scalar_bits, sizeof(BFloat16), cudaMemcpyHostToDevice) == cudaSuccess, "H2D scalar");
  require(cudaMalloc(&d_norm_ref, kRows * H * sizeof(BFloat16)) == cudaSuccess, "cudaMalloc norm");
  require(cudaMalloc(&d_norm_steered, kRows * H * sizeof(BFloat16)) == cudaSuccess, "cudaMalloc norm");
  require(cudaMalloc(&d_norm_mtp, kRows * H * sizeof(BFloat16)) == cudaSuccess, "cudaMalloc norm");
  require(cudaMalloc(&d_norm_g32, kRows * H * sizeof(BFloat16)) == cudaSuccess, "cudaMalloc norm");

  // 1. Unsteered baseline
  primitives::post_feedforward_residual_scalar_next_norm_rows(
      d_branch_ref, d_post_w, d_res, d_scalar, d_next_w, d_norm_ref, kRows, nullptr, nullptr);
  // 2. Steered decode norm (SM120)
  primitives::post_feedforward_residual_scalar_next_norm_rows(
      d_branch_steered, d_post_w, d_res, d_scalar, d_next_w, d_norm_steered, kRows, nullptr,
      layer_ptrs[kLayer]);
  // 3. Steered MTP verifier norm (SM120)
  gewell::mtp_target::detail::residual_norm<true, true>
      <<<kRows, gewell::mtp_target::detail::kNormThreads, 0, nullptr>>>(
          d_branch_mtp, d_post_w, d_res, d_scalar, d_next_w, d_norm_mtp, layer_ptrs[kLayer]);
  // 4. Steered G32 fused prep (SM86 / SM120)
  unsigned max_slot = 0;
  gewell::gemma4_31b::g32::post_ffn_residual_scalar_next_prep_5376(
      d_branch_g32, d_post_w, d_res, d_scalar, d_next_w, d_norm_g32,
      nullptr, nullptr, max_slot, kRows, nullptr, nullptr, kRows, nullptr, layer_ptrs[kLayer]);
  require(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize");

  std::vector<std::uint16_t> h_branch_ref(kRows * H), h_branch_steered(kRows * H),
      h_branch_mtp(kRows * H), h_branch_g32(kRows * H);
  std::vector<std::uint16_t> h_norm_ref(kRows * H), h_norm_steered(kRows * H),
      h_norm_mtp(kRows * H), h_norm_g32(kRows * H);
  require(cudaMemcpy(h_branch_ref.data(), d_branch_ref, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
  require(cudaMemcpy(h_branch_steered.data(), d_branch_steered, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
  require(cudaMemcpy(h_branch_mtp.data(), d_branch_mtp, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
  require(cudaMemcpy(h_branch_g32.data(), d_branch_g32, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
  require(cudaMemcpy(h_norm_ref.data(), d_norm_ref, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
  require(cudaMemcpy(h_norm_steered.data(), d_norm_steered, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
  require(cudaMemcpy(h_norm_mtp.data(), d_norm_mtp, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");
  require(cudaMemcpy(h_norm_g32.data(), d_norm_g32, kRows * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");

  // Row 0 (unsteered in mixed batch) must be bit-for-bit identical to unsteered baseline.
  for (std::uint32_t i = 0; i < H; ++i) {
    require(h_branch_steered[i] == h_branch_ref[i], "unsteered row 0 branch diverged");
    require(h_norm_steered[i] == h_norm_ref[i], "unsteered row 0 norm diverged");
  }

  // Row 1 and Row 2: compare against exact reference computed from h_branch_ref + steering.
  for (std::uint32_t r = 1; r < kRows; ++r) {
    float max_branch_err = 0.0F;
    float max_mtp_branch_err = 0.0F;
    float max_g32_branch_err = 0.0F;
    float max_norm_err = 0.0F;
    float max_mtp_norm_err = 0.0F;
    float max_g32_norm_err = 0.0F;
    std::vector<float> expected_branch(H);
    double sum_sq = 0.0;
    for (std::uint32_t i = 0; i < H; ++i) {
      float v = bf16_bits_to_f32(h_branch_ref[r * H + i]);
      if (r == 1) {
        v += 1.5F * bf16_bits_to_f32(vec_a_bits[i]);
      } else {
        v += 0.5F * bf16_bits_to_f32(vec_a_bits[i]) - 2.0F * bf16_bits_to_f32(vec_b_bits[i]);
      }
      const std::uint16_t expected_bits = f32_to_bf16_bits(v);
      expected_branch[i] = bf16_bits_to_f32(expected_bits);
      sum_sq += double(expected_branch[i]) * double(expected_branch[i]);
      max_branch_err = std::max(max_branch_err,
          std::fabs(bf16_bits_to_f32(h_branch_steered[r * H + i]) - expected_branch[i]));
      max_mtp_branch_err = std::max(max_mtp_branch_err,
          std::fabs(bf16_bits_to_f32(h_branch_mtp[r * H + i]) - expected_branch[i]));
      max_g32_branch_err = std::max(max_g32_branch_err,
          std::fabs(bf16_bits_to_f32(h_branch_g32[r * H + i]) - expected_branch[i]));
    }
    const float inv_rms = 1.0F / std::sqrt(float(sum_sq / double(H)) + 1.0e-6F);
    for (std::uint32_t i = 0; i < H; ++i) {
      const float exp_norm = bf16_bits_to_f32(f32_to_bf16_bits(
          expected_branch[i] * inv_rms * bf16_bits_to_f32(next_w[i])));
      max_norm_err = std::max(max_norm_err,
          std::fabs(bf16_bits_to_f32(h_norm_steered[r * H + i]) - exp_norm));
      max_mtp_norm_err = std::max(max_mtp_norm_err,
          std::fabs(bf16_bits_to_f32(h_norm_mtp[r * H + i]) - exp_norm));
      max_g32_norm_err = std::max(max_g32_norm_err,
          std::fabs(bf16_bits_to_f32(h_norm_g32[r * H + i]) - exp_norm));
    }
    require(max_branch_err == 0.0F, "decode steered branch mismatch on row " + std::to_string(r));
    require(max_mtp_branch_err <= 0.01F, "MTP steered branch mismatch on row " + std::to_string(r));
    require(max_g32_branch_err <= 0.01F, "G32 steered branch mismatch on row " + std::to_string(r));
    require(max_norm_err <= 0.01F, "decode steered norm mismatch on row " + std::to_string(r));
    require(max_mtp_norm_err <= 0.01F, "MTP steered norm mismatch on row " + std::to_string(r));
    require(max_g32_norm_err <= 0.01F, "G32 steered norm mismatch on row " + std::to_string(r));
  }

  cudaFree(d_branch_ref);
  cudaFree(d_branch_steered);
  cudaFree(d_branch_mtp);
  cudaFree(d_branch_g32);
  cudaFree(d_res);
  cudaFree(d_post_w);
  cudaFree(d_next_w);
  cudaFree(d_scalar);
  cudaFree(d_norm_ref);
  cudaFree(d_norm_steered);
  cudaFree(d_norm_mtp);
  cudaFree(d_norm_g32);
  std::filesystem::remove_all(tmp);
}

}  // namespace

int main() {
  test_library_loader();
  test_gpu_kernels();
  std::cout << "steering_test: PASS\n";
  return 0;
}
