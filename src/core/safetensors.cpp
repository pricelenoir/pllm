#include "core/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

#include "core/json.h"

namespace pllm {

int64_t TensorInfo::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

static bool parse_dtype(const std::string& s, DType& d, size_t& elem) {
  if (s == "F32") { d = DType::kF32; elem = 4; return true; }
  if (s == "BF16") { d = DType::kBF16; elem = 2; return true; }
  if (s == "I32") { d = DType::kI32; elem = 4; return true; }
  if (s == "I64") { d = DType::kI64; elem = 8; return true; }
  return false;
}

Result<SafeTensors> SafeTensors::open(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail("cannot open " + path);
  struct stat st {};
  ::fstat(fd, &st);
  size_t size = size_t(st.st_size);
  void* map = size > 0 ? ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
  ::close(fd);  // the mapping stays valid after close
  if (map == MAP_FAILED) return fail("mmap failed: " + path);

  SafeTensors st_file;
  st_file.map_ = map;
  st_file.map_size_ = size;
  const auto* bytes = static_cast<const unsigned char*>(map);

  uint64_t header_len = 0;
  if (size < 8) return fail("file too small");
  std::memcpy(&header_len, bytes, 8);  // little-endian on every platform we target
  if (header_len > size - 8) return fail("header length past end of file");

  auto header = Json::parse({reinterpret_cast<const char*>(bytes + 8), size_t(header_len)});
  if (!header) return fail("bad header JSON: " + header.error());
  if (!header->is_object()) return fail("header JSON is not an object");

  const unsigned char* buffer = bytes + 8 + header_len;
  size_t buffer_size = size - 8 - size_t(header_len);
  for (const auto& [name, v] : header->object()) {
    if (name == "__metadata__") continue;
    const Json* dt = v.find("dtype");
    const Json* shape = v.find("shape");
    const Json* offs = v.find("data_offsets");
    TensorInfo info{};
    size_t elem = 0;
    if (!dt || !dt->is_string() || !parse_dtype(dt->str(), info.dtype, elem) || !shape ||
        !shape->is_array() || !offs || !offs->is_array() || offs->array().size() != 2) {
      return fail("bad or unsupported entry for tensor " + name);
    }
    for (const Json& d : shape->array()) info.shape.push_back(int64_t(d.number()));
    auto begin = size_t(offs->array()[0].number()), end = size_t(offs->array()[1].number());
    if (begin > end || end > buffer_size || (end - begin) != size_t(info.numel()) * elem) {
      return fail("inconsistent data_offsets for tensor " + name);
    }
    info.data = buffer + begin;
    info.nbytes = end - begin;
    st_file.tensors_.emplace(name, std::move(info));
  }
  return st_file;
}

SafeTensors::SafeTensors(SafeTensors&& o) noexcept
    : map_(o.map_), map_size_(o.map_size_), tensors_(std::move(o.tensors_)) {
  o.map_ = nullptr;
  o.map_size_ = 0;
}

SafeTensors::~SafeTensors() {
  if (map_) ::munmap(map_, map_size_);
}

const TensorInfo* SafeTensors::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

Result<std::vector<float>> SafeTensors::to_f32(const std::string& name) const {
  const TensorInfo* t = find(name);
  if (!t) return fail("missing tensor " + name);
  auto n = size_t(t->numel());
  std::vector<float> out(n);
  if (t->dtype == DType::kF32) {
    std::memcpy(out.data(), t->data, n * 4);
  } else if (t->dtype == DType::kBF16) {
    // The mmap is only guaranteed 1-byte aligned at an arbitrary offset, so read via memcpy.
    const auto* src = static_cast<const unsigned char*>(t->data);
    for (size_t i = 0; i < n; ++i) {
      uint16_t b;
      std::memcpy(&b, src + 2 * i, 2);
      out[i] = bf16_to_f32(b);
    }
  } else {
    return fail("tensor " + name + " is not a float type");
  }
  return out;
}

Result<std::vector<uint16_t>> SafeTensors::to_bf16(const std::string& name) const {
  const TensorInfo* t = find(name);
  if (!t) return fail("missing tensor " + name);
  if (t->dtype != DType::kBF16) return fail("tensor " + name + " is not bf16 (only bf16 checkpoints are supported)");
  std::vector<uint16_t> out(size_t(t->numel()));
  std::memcpy(out.data(), t->data, t->nbytes);  // memcpy: the mmap offset may not be 2-byte aligned
  return out;
}

}  // namespace pllm
