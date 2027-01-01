#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace gewell::steering {

inline constexpr std::uint32_t kMaxTermsPerRequest = 8;

struct Term {
  std::string name;
  float scale{1.0F};
};

// Sparse per-layer steering vector stored in raw IEEE BF16 bits (little-endian uint16_t).
struct Vector {
  std::string name;
  std::uint32_t hidden_size{};
  std::map<std::uint32_t, std::vector<std::uint16_t>> layers;
  std::map<std::string, std::string> metadata;
};

// Host-side library of named steering vectors loaded from a directory of .safetensors files.
class Library {
 public:
  static Vector load_file(const std::string& path,
                          std::uint32_t expected_hidden_size,
                          std::uint32_t max_layers);
  static Library load_directory(const std::string& directory,
                                std::uint32_t expected_hidden_size,
                                std::uint32_t max_layers);

  bool empty() const { return vectors_.empty(); }
  std::size_t size() const { return vectors_.size(); }
  const std::vector<Vector>& vectors() const { return vectors_; }
  std::set<std::string> names() const;
  const Vector* find(std::string_view name) const;

 private:
  std::vector<Vector> vectors_;
  std::map<std::string, std::size_t, std::less<>> index_;
};

}  // namespace gewell::steering
