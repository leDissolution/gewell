#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gewell::component {
enum class DType { bf16, i8, f32 };

inline std::size_t dtype_bytes(DType dtype) {
  switch (dtype) {
    case DType::bf16: return 2;
    case DType::i8: return 1;
    case DType::f32: return 4;
  }
  return 0;
}

// Model-owned names, shapes and IDs; the reader supplies no model defaults.
struct TensorSpec {
  std::size_t physical_id;
  std::string name;
  std::vector<std::uint32_t> shape;
  DType dtype{DType::bf16};
  std::size_t byte_count() const {
    std::size_t bytes = dtype_bytes(dtype);
    for (auto width : shape) bytes *= width;
    return bytes;
  }
};
struct Tensor {
  std::size_t physical_id;
  const std::uint8_t* data;
  std::size_t bytes;
  DType dtype{DType::bf16};
};

// Reads __metadata__.format from a safetensors header, or empty if absent.
std::string safetensors_format(const std::string& path);

// Strict safetensors inventory. Payload is mapped read-only; returned
// pointers remain valid for this File's lifetime. Device sizes align to 4KiB.
class File {
 public:
  File(const std::string& path, const std::vector<TensorSpec>& specs);
  ~File();
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  const std::vector<Tensor>& tensors() const { return tensors_; }
  std::size_t device_bytes() const { return device_bytes_; }
  // Unmaps resident pages from this process; later reads fault back from the page cache.
  void drop_resident_pages() const;
 private:
  const std::uint8_t* mapping_{};
  std::size_t mapping_bytes_{};
  std::size_t device_bytes_{};
  std::vector<Tensor> tensors_;
};
}  // namespace gewell::component
