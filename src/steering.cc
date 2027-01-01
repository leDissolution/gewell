#include "gewell/steering.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gewell::steering {
namespace {

constexpr std::size_t kMaxHeaderBytes = 4 * 1024 * 1024;
constexpr std::size_t kMaxNameLength = 64;

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("steering: " + message);
}

void require(bool condition, const std::string& message) {
  if (!condition) fail(message);
}

bool valid_name(std::string_view name) {
  if (name.empty() || name.size() > kMaxNameLength) return false;
  for (const char ch : name) {
    const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.';
    if (!ok) return false;
  }
  return true;
}

std::uint32_t parse_layer_key(std::string_view key, std::uint32_t max_layers,
                              const std::string& path) {
  constexpr std::string_view kPrefix = "layer.";
  require(key.size() > kPrefix.size() && key.compare(0, kPrefix.size(), kPrefix) == 0,
          path + ": unsupported tensor key '" + std::string(key) + "' (expected 'layer.<N>')");
  const auto suffix = key.substr(kPrefix.size());
  require(!(suffix.size() > 1 && suffix[0] == '0'),
          path + ": layer index must not have leading zeros: '" + std::string(key) + "'");
  std::uint64_t value = 0;
  for (const char ch : suffix) {
    require(ch >= '0' && ch <= '9',
            path + ": invalid layer index in key '" + std::string(key) + "'");
    value = value * 10 + static_cast<std::uint64_t>(ch - '0');
    require(value < max_layers,
            path + ": layer index out of range in key '" + std::string(key) +
                "' (max layers: " + std::to_string(max_layers) + ")");
  }
  return static_cast<std::uint32_t>(value);
}

std::uint16_t float_to_bf16_rn(float value, const std::string& context) {
  require(std::isfinite(value), context + ": non-finite value");
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t rounding_bias = 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

bool bf16_is_finite(std::uint16_t bits) {
  return (bits & 0x7F80U) != 0x7F80U;
}

}  // namespace

Vector Library::load_file(const std::string& path,
                          std::uint32_t expected_hidden_size,
                          std::uint32_t max_layers) {
  require(expected_hidden_size > 0 && max_layers > 0, "invalid model geometry");
  const std::filesystem::path fs_path(path);
  const std::string stem = fs_path.stem().string();
  require(valid_name(stem),
          path + ": invalid steering vector name '" + stem + "'");

  std::ifstream input(path, std::ios::binary | std::ios::ate);
  require(bool(input), "cannot open " + path);
  const std::streamoff total_size_off = input.tellg();
  require(total_size_off >= 8, path + ": file too small to be safetensors");
  const auto total_size = static_cast<std::size_t>(total_size_off);
  input.seekg(0, std::ios::beg);

  std::uint8_t len_buf[8]{};
  input.read(reinterpret_cast<char*>(len_buf), 8);
  require(bool(input), path + ": cannot read safetensors header length");
  std::uint64_t header_bytes = 0;
  for (unsigned i = 0; i < 8; ++i)
    header_bytes |= static_cast<std::uint64_t>(len_buf[i]) << (8 * i);
  require(header_bytes > 0 && header_bytes <= kMaxHeaderBytes &&
              header_bytes <= total_size - 8,
          path + ": invalid safetensors header length");

  std::string header_str(static_cast<std::size_t>(header_bytes), '\0');
  input.read(header_str.data(), static_cast<std::streamsize>(header_bytes));
  require(bool(input), path + ": truncated safetensors header");

  const std::size_t data_offset = 8 + static_cast<std::size_t>(header_bytes);
  const std::size_t payload_bytes = total_size - data_offset;
  std::vector<std::uint8_t> payload(payload_bytes);
  if (payload_bytes > 0) {
    input.read(reinterpret_cast<char*>(payload.data()),
               static_cast<std::streamsize>(payload_bytes));
    require(bool(input), path + ": truncated safetensors payload");
  }

  nlohmann::json header;
  try {
    header = nlohmann::json::parse(header_str);
  } catch (const nlohmann::json::exception& err) {
    fail(path + ": invalid safetensors JSON header: " + err.what());
  }
  require(header.is_object(), path + ": safetensors header must be a JSON object");

  Vector vec;
  vec.name = stem;
  vec.hidden_size = expected_hidden_size;

  for (auto it = header.begin(); it != header.end(); ++it) {
    if (it.key() == "__metadata__") {
      require(it.value().is_object(), path + ": __metadata__ must be an object");
      for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
        require(mit.value().is_string(),
                path + ": __metadata__ values must be strings");
        vec.metadata.emplace(mit.key(), mit.value().get<std::string>());
      }
      continue;
    }

    const std::uint32_t layer = parse_layer_key(it.key(), max_layers, path);
    const auto& entry = it.value();
    require(entry.is_object() && entry.contains("dtype") &&
                entry.contains("shape") && entry.contains("data_offsets"),
            path + ": invalid tensor entry for " + it.key());
    require(entry["dtype"].is_string(), path + ": invalid dtype for " + it.key());
    const std::string dtype = entry["dtype"].get<std::string>();
    require(dtype == "BF16" || dtype == "F32",
            path + ": unsupported dtype '" + dtype + "' for " + it.key() +
                " (expected BF16 or F32)");

    const auto& shape = entry["shape"];
    require(shape.is_array() && shape.size() == 1 &&
                shape[0].is_number_unsigned() &&
                shape[0].get<std::uint64_t>() == expected_hidden_size,
            path + ": tensor " + it.key() + " must have shape [" +
                std::to_string(expected_hidden_size) + "]");

    const auto& offsets = entry["data_offsets"];
    require(offsets.is_array() && offsets.size() == 2 &&
                offsets[0].is_number_unsigned() && offsets[1].is_number_unsigned(),
            path + ": invalid data_offsets for " + it.key());
    const auto begin = offsets[0].get<std::uint64_t>();
    const auto end = offsets[1].get<std::uint64_t>();
    const std::size_t elem_bytes = dtype == "BF16" ? 2 : 4;
    const std::uint64_t expected_bytes =
        static_cast<std::uint64_t>(expected_hidden_size) * elem_bytes;
    require(end >= begin && end - begin == expected_bytes && end <= payload_bytes,
            path + ": data_offsets out of bounds for " + it.key());

    std::vector<std::uint16_t> values(expected_hidden_size);
    const std::uint8_t* src = payload.data() + begin;
    if (dtype == "BF16") {
      std::memcpy(values.data(), src, expected_hidden_size * sizeof(std::uint16_t));
      for (std::uint32_t i = 0; i < expected_hidden_size; ++i) {
        require(bf16_is_finite(values[i]),
                path + ": non-finite BF16 value in " + it.key());
      }
    } else {
      for (std::uint32_t i = 0; i < expected_hidden_size; ++i) {
        float f = 0.0F;
        std::memcpy(&f, src + std::size_t(i) * sizeof(float), sizeof(float));
        values[i] = float_to_bf16_rn(f, path + ":" + it.key());
      }
    }
    require(vec.layers.emplace(layer, std::move(values)).second,
            path + ": duplicate layer " + std::to_string(layer));
  }

  require(!vec.layers.empty(), path + ": safetensors file contains no layer.<N> tensors");
  return vec;
}

Library Library::load_directory(const std::string& directory,
                                std::uint32_t expected_hidden_size,
                                std::uint32_t max_layers) {
  require(!directory.empty(), "steering directory path is empty");
  std::error_code ec;
  const std::filesystem::path dir(directory);
  require(std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec) && !ec,
          "steering directory does not exist or is not a directory: " + directory);

  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    require(!ec, "failed reading steering directory " + directory + ": " + ec.message());
    if (!entry.is_regular_file(ec) || ec) continue;
    if (entry.path().extension() == ".safetensors") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());

  Library lib;
  for (const auto& file : files) {
    auto vec = load_file(file.string(), expected_hidden_size, max_layers);
    const std::size_t idx = lib.vectors_.size();
    require(lib.index_.emplace(vec.name, idx).second,
            "duplicate steering vector name: " + vec.name);
    lib.vectors_.push_back(std::move(vec));
  }
  return lib;
}

std::set<std::string> Library::names() const {
  std::set<std::string> out;
  for (const auto& vec : vectors_) out.insert(vec.name);
  return out;
}

const Vector* Library::find(std::string_view name) const {
  const auto it = index_.find(name);
  return it == index_.end() ? nullptr : &vectors_[it->second];
}

}  // namespace gewell::steering
