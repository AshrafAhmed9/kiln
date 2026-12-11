#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace kiln {

enum class DType { kF32, kF16, kBF16 };

// data points into the mmap; valid only while the owning SafetensorsFile lives.
struct TensorView {
  const std::byte* data;
  DType dtype;
  std::vector<int64_t> shape;
};

// Layout: 8-byte header length, JSON header (dtype, shape, offsets), raw bytes.
// Memory-mapped.
class SafetensorsFile {
 public:
  // Throws on a truncated header, bad JSON, or a tensor running past the data.
  static SafetensorsFile Load(const std::string& path);

  ~SafetensorsFile();
  SafetensorsFile(SafetensorsFile&&) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&&) noexcept;
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  const TensorView& Tensor(const std::string& name) const;
  bool HasTensor(const std::string& name) const;
  const std::unordered_map<std::string, TensorView>& tensors() const {
    return tensors_;
  }

 private:
  SafetensorsFile() = default;

  void* mapped_ = nullptr;  // where the file is mapped in memory
  size_t mapped_size_ = 0;
  std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace kiln
