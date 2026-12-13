// Read-only safetensors loader backed by mmap.
// Format: https://github.com/huggingface/safetensors#format
//   [u64 little-endian header_len][header_len bytes of JSON][raw tensor bytes]
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/bf16.h"
#include "core/result.h"

namespace pllm {

enum class DType { kF32, kBF16, kI32, kI64 };

struct TensorInfo {
  DType dtype;
  std::vector<int64_t> shape;
  const void* data;  // points into the mmap
  size_t nbytes;
  int64_t numel() const;
};

class SafeTensors {
 public:
  static Result<SafeTensors> open(const std::string& path);
  SafeTensors(SafeTensors&& o) noexcept;
  SafeTensors& operator=(SafeTensors&&) = delete;
  SafeTensors(const SafeTensors&) = delete;
  ~SafeTensors();

  const TensorInfo* find(const std::string& name) const;
  const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

  // Tensor `name` as fp32 (bf16 -> fp32 is exact: bf16 is the top half of fp32).
  Result<std::vector<float>> to_f32(const std::string& name) const;
  // A BF16 tensor's raw bits (no conversion). Fails for any other dtype.
  Result<std::vector<uint16_t>> to_bf16(const std::string& name) const;

 private:
  SafeTensors() = default;
  void* map_ = nullptr;
  size_t map_size_ = 0;
  std::unordered_map<std::string, TensorInfo> tensors_;
};

}  // namespace pllm
