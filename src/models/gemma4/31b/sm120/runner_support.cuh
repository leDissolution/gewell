#pragma once

#include "gewell/platform.h"
#include "models/gemma4/31b/sm120/weights.cuh"
#include "models/gemma4/31b/sm120/execution_types.h"

#ifndef GEWELL_CUDA_ARCHITECTURE
#error "GEWELL_CUDA_ARCHITECTURE must name the configured CUDA target"
#endif

namespace gewell::gemma4_31b::sm120 {
inline void write_exclusive(const std::filesystem::path& path, const void* data,
                     std::size_t bytes) {
  const int descriptor = platform::open_create_exclusive(path, 0644);
  if (descriptor < 0) {
    fail("create output file", path.string() + ": " + std::strerror(errno));
  }
  const auto* cursor = static_cast<const std::uint8_t*>(data);
  std::size_t written = 0;
  while (written < bytes) {
    const std::ptrdiff_t result = platform::write_fd(descriptor, cursor + written, bytes - written);
    if (result < 0 && errno == EINTR) {
      continue;
    }
    if (result <= 0) {
      const std::string detail = path.string() + ": " + std::strerror(errno);
      platform::close_fd(descriptor);
      platform::unlink_file(path);
      fail("write output file", detail);
    }
    written += static_cast<std::size_t>(result);
  }
  if (platform::close_fd(descriptor) != 0) {
    const std::string detail = path.string() + ": " + std::strerror(errno);
    platform::unlink_file(path);
    fail("close output file", detail);
  }
}


inline int validate_cuda_device() {
  constexpr std::string_view configured_arch = GEWELL_CUDA_ARCHITECTURE;
  const bool supports_sm80_plus =
      configured_arch.find("80") != std::string_view::npos;
  const bool supports_sm120 =
      configured_arch.find("120a-real") != std::string_view::npos;
  if (!supports_sm80_plus && !supports_sm120) {
    fail("CUDA target", "binary was not configured for SM 8.0+ or 120a-real");
  }
  int count = 0;
  check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  if (count < 1) {
    fail("CUDA target", "no CUDA device is available");
  }
  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, 0),
             "cudaGetDeviceProperties");
  const int device_sm = properties.major * 10 + properties.minor;
  if (!((device_sm >= 80 && supports_sm80_plus) ||
        (device_sm == 120 && supports_sm120))) {
    fail("CUDA target", "device 0 is sm_" + std::to_string(device_sm) +
                            ", unsupported by configured target " + std::string(configured_arch));
  }
  check_cuda(cudaSetDevice(0), "cudaSetDevice");
  console::section("GPU");
  console::field("cuda_device", properties.name);
  console::field("cuda_compute_capability",
                 std::to_string(properties.major) + "." + std::to_string(properties.minor));
  return device_sm;
}

inline void require_sm120(int device_sm, std::string_view feature) {
  if (device_sm != 120) {
    fail("CUDA target", std::string(feature) + " requires SM 12.0; device 0 is sm_" +
                            std::to_string(device_sm));
  }
}

inline artifact::Digest sha256_bytes(const void* data, std::size_t bytes) {
  artifact::Digest digest{};
  unsigned int digest_bytes = 0;
  if (EVP_Digest(data, bytes, digest.data(), &digest_bytes, EVP_sha256(),
                 nullptr) != 1 ||
      digest_bytes != digest.size()) {
    fail("graph-decode output SHA-256", "OpenSSL EVP_Digest failed");
  }
  return digest;
}



}  // namespace gewell::gemma4_31b::sm120
