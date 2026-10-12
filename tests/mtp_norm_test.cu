#include "../src/models/gemma4/31b/sm120/mtp/norm.cuh"
#include "../src/models/gemma4/31b/sm120/mtp/cuda.cuh"
#include "gewell/bf16_primitives.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
namespace norm = gewell::mtp_target::detail;
namespace p = gewell::bf16_primitives;
using BF16 = __nv_bfloat16;
using gewell::mtp_cuda::Buffer;
using gewell::mtp_cuda::check;
constexpr unsigned kHidden = gewell::gemma4_31b::kHiddenSize;

__global__ void fill(BF16* values, unsigned count, unsigned tag) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  unsigned hash = (i + tag * 797) * 2654435761U;
  hash ^= hash >> 13;
  const float scale = i % 13 == 0 ? 32.0F : i % 17 == 0 ? 0.00001F : 0.125F;
  values[i] = __float2bfloat16_rn((int(hash & 255) - 127) * scale);
}

float bf16_value(unsigned short bits) {
  const unsigned word = unsigned(bits) << 16;
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

// The fused kernel keeps every BF16 rounding boundary of the separate chain
// but reduces in a different FP32 order, so a rare element may round one BF16
// step away. Anything beyond that is a real error.
void require_close(const BF16* actual, const Buffer& expected, const char* name) {
  std::vector<unsigned short> a(expected.size() / 2), b(a.size());
  check(cudaMemcpy(a.data(), actual, expected.size(), cudaMemcpyDeviceToHost),
        "read fused normalization");
  check(cudaMemcpy(b.data(), expected.data(), expected.size(), cudaMemcpyDeviceToHost),
        "read separate normalization");
  std::size_t different = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i]) continue;
    ++different;
    const float x = bf16_value(a[i]), y = bf16_value(b[i]);
    if (!(std::fabs(x - y) <= std::fabs(y) * 0x1p-7F))
      throw std::runtime_error(std::string(name) + " differs by more than one BF16 step");
  }
  if (different * 1000 > a.size())
    throw std::runtime_error(std::string(name) + " differs in more than 0.1% of elements");
}

void require_equal(const BF16* actual, const Buffer& expected) {
  std::vector<unsigned short> a(expected.size() / 2), b(a.size());
  check(cudaMemcpy(a.data(), actual, expected.size(), cudaMemcpyDeviceToHost),
        "read fused normalization");
  check(cudaMemcpy(b.data(), expected.data(), expected.size(), cudaMemcpyDeviceToHost),
        "read separate normalization");
  if (a != b) throw std::runtime_error("fused normalization differs from separate BF16 operations");
}

template <bool Scale>
void test(unsigned rows) {
  const unsigned count = rows * kHidden;
  Buffer original(count * 2), residual(count * 2),
      expected(count * 2), temporary(count * 2),
      expected_output(count * 2), post(kHidden * 2), next(kHidden * 2), scalar(2);
  // Production h0/h1/h2 are disjoint, 256-byte aligned slices of one
  // allocation. Keep the minimum 16-byte alignment with a guard row between.
  const unsigned stride = count + 16;
  Buffer state(3 * stride * 2);
  auto* branch = state.at<BF16>(16);
  auto* residual_view = state.at<BF16>((stride + 8) * 2);
  auto* output = state.at<BF16>((2 * stride + 8) * 2);
  check(cudaMemset(state.data(), 0xa5, state.size()), "initialize normalization guards");
  const auto initialize = [](Buffer& buffer, unsigned tag) {
    const unsigned count = buffer.size() / 2;
    fill<<<(count + 255) / 256, 256>>>(buffer.at<BF16>(0), count, tag);
    check(cudaGetLastError(), "initialize normalization fixture");
  };
  initialize(original, 1);
  initialize(residual, 2);
  initialize(post, 3);
  initialize(next, 4);
  initialize(scalar, 5);

  // The independently executed primitive chain defines every rounding boundary
  // and the reduction order, including rows with large and tiny components.
  p::rms_norm(original.at<BF16>(0), post.at<BF16>(0), temporary.at<BF16>(0),
              rows, kHidden);
  p::residual_add(residual.at<BF16>(0), temporary.at<BF16>(0),
                  expected.at<BF16>(0), count);
  if constexpr (Scale)
    p::trained_scalar(expected.at<BF16>(0), scalar.at<BF16>(0), count);
  p::rms_norm(expected.at<BF16>(0), next.at<BF16>(0), expected_output.at<BF16>(0),
              rows, kHidden);
  check(cudaMemcpy(branch, original.data(), original.size(), cudaMemcpyDeviceToDevice),
        "copy normalization input");
  check(cudaMemcpy(residual_view, residual.data(), residual.size(), cudaMemcpyDeviceToDevice),
        "copy normalization residual");
  norm::residual_norm<Scale><<<rows, norm::kNormThreads>>>(
      branch, post.at<BF16>(0), residual_view, Scale ? scalar.at<BF16>(0) : nullptr,
      next.at<BF16>(0), output);
  check(cudaGetLastError(), "fused normalization launch");
  require_close(branch, expected, "residual");
  require_close(output, expected_output, "normalized output");
  require_equal(residual_view, residual);
  for (unsigned slice = 0; slice < 3; ++slice)
    for (unsigned offset : {slice * stride, slice * stride + 7, (slice + 1) * stride - 1}) {
      unsigned short guard;
      check(cudaMemcpy(&guard, state.at<BF16>(offset * 2), 2, cudaMemcpyDeviceToHost),
            "read normalization guard");
      if (guard != 0xa5a5) throw std::runtime_error("normalization modified a slice guard");
    }
  std::cout << "rows=" << rows << " scale=" << Scale
            << " residual=close normalized=close shared_slices=exact guards=exact\n";
}
}  // namespace

int main() {
  try {
    for (unsigned rows : {1U, 2U, 3U, 4U, 5U, 17U, 32U, 64U, 128U, 129U, 512U, 1280U, 4096U}) {
      test<false>(rows);
      test<true>(rows);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
