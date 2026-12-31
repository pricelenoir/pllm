#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <sys/socket.h>
#include <unistd.h>

#include <format>
#include <thread>

#include "server/http.h"
#include "server/openai.h"

namespace pllm {
namespace {

TEST(TakeUtf8, WaitsForWholeCharacters) {
  std::string bytes = "a\xF0\x9F\x98";
  EXPECT_EQ(take_utf8(bytes, false), "a");
  bytes += "\x80z";
  EXPECT_EQ(take_utf8(bytes, false), "\xF0\x9F\x98\x80z");
  EXPECT_EQ(bytes, "");
}

TEST(TakeUtf8, ReplacesWhatCantBeUtf8) {
  const std::string bad = "\xEF\xBF\xBD";
  for (const auto& [in, out] : std::vector<std::pair<std::string, std::string>>{
           {"\x80", bad}, {"\xFFok", bad + "ok"}, {"\xC3(", bad + "("}, {"\xE4\xB8(", bad + "("}, {"\xC0\x80", bad + bad},
           {"\xED\xA0\x80", bad + bad + bad}, {"\xF4\x90\x80\x80", bad + bad + bad + bad}}) {
    std::string bytes = in;
    EXPECT_EQ(take_utf8(bytes, false), out);
  }
  std::string cut = "x\xE4\xB8";
  EXPECT_EQ(take_utf8(cut, true), "x" + bad);
}

// What Hugging Face's apply_chat_template gives for the same messages.
TEST(ChatRequest, FollowsTheChatTemplate) {
  const auto r = parse_chat_request(R"({"messages": [
      {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
      {"role": "assistant", "content": "<think>\nhm\n</think>\n\nHello!"}, {"role": "user", "content": [{"type": "text", "text": "Bye"}]}],
      "stream": true, "seed": 7, "temperature": 0, "max_completion_tokens": 5, "stream_options": {"include_usage": true}})");
  ASSERT_TRUE(r) << r.error();
  EXPECT_EQ(r->text, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n"
                     "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n");
  EXPECT_TRUE(r->stream && r->stream_usage);
  EXPECT_EQ(r->sampling.seed, 7u);
  EXPECT_EQ(r->sampling.temperature, 0);
  EXPECT_EQ(r->max_tokens, 5);
  const auto fast = parse_chat_request(R"({"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"enable_thinking": false}})");
  ASSERT_TRUE(fast) << fast.error();
  EXPECT_TRUE(fast->text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
  EXPECT_EQ(fast->sampling.temperature, 1);
}

TEST(ChatRequest, RefusesWhatItCantHonor) {
  const std::string ask = R"("messages": [{"role": "user", "content": "Hi"}])";
  for (const char* fine : {R"("n": 1)", R"("tools": [])", R"("stop": null)", R"("presence_penalty": 0)", R"("response_format": {"type": "text"})"})
    EXPECT_TRUE(parse_chat_request("{" + ask + ", " + fine + "}")) << fine;
  for (const char* bad : {R"("n": 2)", R"("tools": [{}])", R"("stop": "x")", R"("presence_penalty": 0.5)", R"("logprobs": true)", R"("top_k": 20)",
                          R"("response_format": {"type": "json_object"})", R"("temperature": -1)", R"("temperature": "hot")", R"("top_p": 0)",
                          R"("max_tokens": 0)", R"("max_tokens": 1.5)", R"("seed": -1)", R"("stream": "yes")"})
    EXPECT_FALSE(parse_chat_request("{" + ask + ", " + bad + "}")) << bad;
  for (const char* bad : {"", "[]", "{}", R"({"messages": []})", R"({"messages": [1]})", R"({"messages": [{"role": "user"}]})",
                          R"({"messages": [{"role": "tool", "content": "x"}]})", R"({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})",
                          R"({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]})"})
    EXPECT_FALSE(parse_chat_request(bad)) << bad;
}

// ---- HTTP, over real sockets ----
class Http : public ::testing::Test {
 protected:
  void SetUp() override {
    auto s = HttpServer::listen("127.0.0.1", 0);
    ASSERT_TRUE(s) << s.error();
    port_ = s->port();
    thread_ = std::thread([this, server = std::move(*s)]() mutable {
      server.run([](const HttpRequest& r, HttpConnection& c) {
        if (r.path == "/events") c.start_events() && c.event("one") && c.event("two");
        else c.send(200, "text/plain", std::format("{} {} [{}]", r.method, r.path, r.body.size() < 100 ? r.body : std::to_string(r.body.size())));
      }, stop_);
    });
  }
  void TearDown() override {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
  }
  // Sends `bytes` and returns everything the server says.
  std::string talk(std::string_view bytes) const {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(uint16_t(port_));
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    EXPECT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&to), sizeof to), 0);
    while (!bytes.empty()) {
      const ssize_t n = ::send(fd, bytes.data(), bytes.size(), 0);
      if (n <= 0) break;
      bytes.remove_prefix(size_t(n));
    }
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::recv(fd, buf, sizeof buf, 0)) > 0;) out.append(buf, size_t(n));
    ::close(fd);
    return out;
  }
  int port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

TEST_F(Http, Requests) {
  EXPECT_TRUE(talk("GET /a?b=c HTTP/1.1\r\nHost: x\r\n\r\n").ends_with("\r\n\r\nGET /a []"));
  EXPECT_TRUE(talk("POST / HTTP/1.1\r\ncontent-length:  5 \r\n\r\nhello").ends_with("POST / [hello]"));
  const std::string big(300000, 'x');
  EXPECT_TRUE(talk("POST / HTTP/1.1\r\nContent-Length: 300000\r\n\r\n" + big).ends_with("[300000]"));
  EXPECT_TRUE(talk("GET /events HTTP/1.1\r\n\r\n").ends_with("\r\n\r\ndata: one\n\ndata: two\n\n"));
}

TEST_F(Http, BadRequests) {
  auto status = [&](std::string_view bytes) { return talk(bytes).substr(0, 12); };
  EXPECT_EQ(status("hello\r\n\r\n"), "HTTP/1.1 400");
  EXPECT_EQ(status("\r\n\r\n"), "HTTP/1.1 400");
  EXPECT_EQ(status("POST / HTTP/1.1\r\nContent-Length: -5\r\n\r\n"), "HTTP/1.1 400");
  EXPECT_EQ(status("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n"), "HTTP/1.1 413");
  EXPECT_EQ(status("POST / HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n"), "HTTP/1.1 413");
  EXPECT_EQ(status("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"), "HTTP/1.1 411");
  EXPECT_EQ(status("GET / HTTP/1.1\r\nX: " + std::string(70000, 'x')), "HTTP/1.1 431");
}

}  // namespace
}  // namespace pllm
