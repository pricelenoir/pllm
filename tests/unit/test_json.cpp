#include "core/json.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <format>

namespace pllm {
namespace {

TEST(Json, Scalars) {
  EXPECT_TRUE(Json::parse("null")->is_null());
  EXPECT_TRUE(Json::parse(" true ")->boolean());
  EXPECT_FALSE(Json::parse("false")->boolean());
  EXPECT_DOUBLE_EQ(Json::parse("-12.5e2")->number(), -1250.0);
  EXPECT_DOUBLE_EQ(Json::parse("1000000")->number(), 1e6);
  EXPECT_EQ(Json::parse(R"("hi")")->str(), "hi");
}

TEST(Json, NestedObjectKeepsOrder) {
  auto j = Json::parse(R"({"b": [1, 2, {"c": null}], "a": {"x": "y"}, "e": []})");
  ASSERT_TRUE(j);
  ASSERT_EQ(j->object().size(), 3u);
  EXPECT_EQ(j->object()[0].first, "b");
  EXPECT_EQ(j->find("b")->array().size(), 3u);
  EXPECT_TRUE(j->find("b")->array()[2].find("c")->is_null());
  EXPECT_EQ(j->find("a")->find("x")->str(), "y");
  EXPECT_TRUE(j->find("e")->array().empty());
  EXPECT_EQ(j->find("missing"), nullptr);
}

TEST(Json, StringEscapes) {
  auto j = Json::parse(R"("a\"b\\c\/d\n\té中😀")");
  ASSERT_TRUE(j);
  EXPECT_EQ(j->str(), "a\"b\\c/d\n\t\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80");  // é 中 😀
  EXPECT_EQ(Json::parse("\"raw UTF-8 \xC4\xA0 ok\"")->str(), "raw UTF-8 \xC4\xA0 ok");
}

TEST(ReadFile, PipeAndDirectory) {
  int fd[2];
  ASSERT_EQ(pipe(fd), 0);
  ASSERT_EQ(write(fd[1], "hello", 5), 5);
  close(fd[1]);
  auto text = read_file(std::format("/dev/fd/{}", fd[0]));
  close(fd[0]);
  ASSERT_TRUE(text) << text.error();
  EXPECT_EQ(*text, "hello");
  EXPECT_FALSE(read_file("/"));
}

TEST(Json, Errors) {
  auto r = Json::parse("{\"a\": }");
  ASSERT_FALSE(r);
  EXPECT_FALSE(r.error().empty());
  EXPECT_FALSE(Json::parse("[1, 2"));
  EXPECT_FALSE(Json::parse("\"unterminated"));
  EXPECT_FALSE(Json::parse("{} extra"));
  EXPECT_FALSE(Json::parse("\"\\ud83d alone\""));
  EXPECT_FALSE(Json::parse(std::string(200, '[')));  // depth limit
}

}  // namespace
}  // namespace pllm
