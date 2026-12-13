#include "core/safetensors.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>

namespace pllm {
namespace {

// Writes a safetensors file by hand: [u64 header_len][header JSON][data].
std::string write_file(const std::string& header, const std::string& data) {
  char path[] = "/tmp/pllm_st_XXXXXX";
  int fd = mkstemp(path);
  uint64_t n = header.size();
  EXPECT_EQ(write(fd, &n, 8), 8);
  EXPECT_EQ(write(fd, header.data(), header.size()), ssize_t(header.size()));
  EXPECT_EQ(write(fd, data.data(), data.size()), ssize_t(data.size()));
  close(fd);
  return path;
}

TEST(SafeTensors, ReadsF32Bf16I32) {
  float f[2] = {1.5f, -2.0f};
  uint16_t bf[3] = {0x3F80, 0xC040, 0x4049};  // 1.0, -3.0, 3.140625 (bf16 of pi)
  int32_t i[1] = {151645};
  std::string data(reinterpret_cast<char*>(f), 8);
  data += std::string(reinterpret_cast<char*>(bf), 6);
  data += std::string(reinterpret_cast<char*>(i), 4);
  std::string header = R"({"__metadata__":{"format":"pt"},)"
                       R"("a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                       R"("b":{"dtype":"BF16","shape":[1,3],"data_offsets":[8,14]},)"
                       R"("c":{"dtype":"I32","shape":[1],"data_offsets":[14,18]}})";
  std::string path = write_file(header, data);
  auto st = SafeTensors::open(path);
  ASSERT_TRUE(st) << st.error();
  EXPECT_EQ(st->tensors().size(), 3u);
  ASSERT_TRUE(st->find("b"));
  EXPECT_EQ(st->find("b")->shape, (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(st->to_f32("a"), (std::vector<float>{1.5f, -2.0f}));
  EXPECT_EQ(st->to_f32("b"), (std::vector<float>{1.0f, -3.0f, 3.140625f}));
  int32_t c;
  std::memcpy(&c, st->find("c")->data, 4);
  EXPECT_EQ(c, 151645);
  EXPECT_EQ(st->to_bf16("b"), (std::vector<uint16_t>{0x3F80, 0xC040, 0x4049}));
  EXPECT_FALSE(st->to_bf16("a"));  // F32 is not silently rounded to bf16
  EXPECT_FALSE(st->to_f32("c"));   // not a float tensor
  EXPECT_EQ(st->to_f32("nope").error(), "missing tensor nope");
  std::remove(path.c_str());
}

TEST(SafeTensors, RejectsBadFiles) {
  EXPECT_FALSE(SafeTensors::open("/nonexistent/file"));
  // data_offsets inconsistent with shape*dtype
  std::string p1 = write_file(R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", std::string(8, '\0'));
  EXPECT_FALSE(SafeTensors::open(p1));
  // offsets past the end of the file
  std::string p2 = write_file(R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", std::string(8, '\0'));
  EXPECT_FALSE(SafeTensors::open(p2));
  std::remove(p1.c_str());
  std::remove(p2.c_str());
}

TEST(SafeTensors, Bf16ConversionIsExactTruncation) {
  // bf16 holds the top 16 bits of an fp32: sign, 8-bit exponent, 7-bit mantissa.
  EXPECT_EQ(bf16_to_f32(0x0000), 0.0f);
  EXPECT_EQ(bf16_to_f32(0x3F80), 1.0f);
  EXPECT_EQ(bf16_to_f32(0xBF80), -1.0f);
  EXPECT_EQ(bf16_to_f32(0x4780), 65536.0f);
}

}  // namespace
}  // namespace pllm
