#include "server/http.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <format>
#include <optional>
#include <thread>
#include <utility>

namespace pllm {
namespace {

constexpr size_t kMaxHeader = 64 << 10, kMaxBody = 16 << 20;
constexpr int kMaxConnections = 512;
constexpr auto kTimeToSend = std::chrono::seconds(30);  // for a whole request, and for a client to take some of the answer

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;  // a write to a closed connection is an error, not a signal that ends the process
#else
constexpr int kSendFlags = 0;  // macOS: SO_NOSIGPIPE
#endif

bool same_word(std::string_view a, std::string_view b) {
  return std::ranges::equal(a, b, [](char x, char y) { return std::tolower(uint8_t(x)) == std::tolower(uint8_t(y)); });
}

// The value of header `name` in `head` (lines that end with \r\n), without the spaces around it.
std::optional<std::string_view> header(std::string_view head, std::string_view name) {
  for (size_t at = head.find("\r\n"); at != head.npos; at = head.find("\r\n", at)) {
    at += 2;
    const std::string_view line = head.substr(at, head.find("\r\n", at) - at);
    const size_t colon = line.find(':');
    if (colon == line.npos || !same_word(line.substr(0, colon), name)) continue;
    std::string_view value = line.substr(colon + 1);
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.remove_suffix(1);
    return value;
  }
  return std::nullopt;
}

// Reads one request. On failure returns the HTTP status to answer with, or 0 if the client went away.
std::expected<HttpRequest, int> read_request(int fd, const std::atomic<bool>& stop) {
  using clock = std::chrono::steady_clock;
  const auto deadline = clock::now() + kTimeToSend;
  std::string in;
  auto more = [&]() -> int {  // 0: got bytes; -1: the client is gone; else a status
    char buf[16 << 10];
    while (!stop) {
      if (clock::now() > deadline) return 408;
      pollfd p{fd, POLLIN, 0};
      if (::poll(&p, 1, 200) <= 0) continue;
      const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return -1;
      in.append(buf, size_t(n));
      return 0;
    }
    return 503;
  };
  auto failure = [](int status) { return std::unexpected(std::max(status, 0)); };

  size_t end;
  while ((end = in.find("\r\n\r\n")) == in.npos) {
    if (in.size() > kMaxHeader) return failure(431);
    if (const int s = more()) return failure(s);
  }
  const std::string head = in.substr(0, end + 2);
  in.erase(0, end + 4);

  // "POST /v1/chat/completions?x=y HTTP/1.1"
  const std::string_view line = std::string_view(head).substr(0, head.find("\r\n"));
  const size_t a = line.find(' '), b = line.rfind(' ');
  if (a == line.npos || a == b || !line.substr(b + 1).starts_with("HTTP/1.")) return failure(400);
  HttpRequest r{std::string(line.substr(0, a)), std::string(line.substr(a + 1, b - a - 1)), ""};
  r.path.resize(std::min(r.path.size(), r.path.find('?')));

  if (header(head, "Transfer-Encoding")) return failure(411);  // a body of unknown length: ask for Content-Length
  size_t length = 0;
  if (const auto v = header(head, "Content-Length")) {
    const auto [p, error] = std::from_chars(v->data(), v->data() + v->size(), length);
    if (error == std::errc::result_out_of_range) return failure(413);
    if (error != std::errc{} || p != v->data() + v->size()) return failure(400);
  }
  if (length > kMaxBody) return failure(413);
  if (const auto v = header(head, "Expect"); v && same_word(*v, "100-continue") && in.size() < length) {
    constexpr std::string_view go = "HTTP/1.1 100 Continue\r\n\r\n";  // curl waits for this before it sends a large body
    if (::send(fd, go.data(), go.size(), kSendFlags) < 0) return failure(-1);
  }
  while (in.size() < length)
    if (const int s = more()) return failure(s);
  in.resize(length);
  r.body = std::move(in);
  return r;
}

std::string_view reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 431: return "Request Header Fields Too Large";
    case 503: return "Service Unavailable";
  }
  return "Error";
}

}  // namespace

bool HttpConnection::write(std::string_view bytes) {
  while (!bytes.empty()) {
    const ssize_t n = ::send(fd_, bytes.data(), bytes.size(), kSendFlags);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    bytes.remove_prefix(size_t(n));
  }
  return true;
}

bool HttpConnection::send(int status, std::string_view type, std::string_view body) {
  return write(std::format("HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", status,
                           reason(status), type, body.size(), body));
}

bool HttpConnection::start_events() {
  return write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
}

bool HttpConnection::event(std::string_view data) { return write(std::format("data: {}\n\n", data)); }

bool HttpConnection::closed() const {
  char c;
  const ssize_t n = ::recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

Result<HttpServer> HttpServer::listen(const std::string& host, int port) {
  addrinfo hints{}, *found = nullptr;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
  if (const int e = ::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found))
    return fail(std::format("can't listen on {}: {}", host, ::gai_strerror(e)));
  const int fd = ::socket(found->ai_family, SOCK_STREAM, 0);
  const int on = 1;
  if (fd >= 0) ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
  const bool ok = fd >= 0 && ::bind(fd, found->ai_addr, found->ai_addrlen) == 0 && ::listen(fd, 128) == 0;
  const std::string why = ok ? "" : std::strerror(errno);
  ::freeaddrinfo(found);
  if (!ok) {
    if (fd >= 0) ::close(fd);
    return fail(std::format("can't listen on {}:{}: {}", host, port, why));
  }
  sockaddr_storage at{};
  socklen_t size = sizeof at;
  ::getsockname(fd, reinterpret_cast<sockaddr*>(&at), &size);
  port = ntohs(at.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&at)->sin6_port : reinterpret_cast<sockaddr_in*>(&at)->sin_port);
  return HttpServer(fd, port);
}

HttpServer::HttpServer(HttpServer&& o) noexcept : fd_(std::exchange(o.fd_, -1)), port_(o.port_) {}
HttpServer::~HttpServer() { if (fd_ >= 0) ::close(fd_); }

void HttpServer::run(const Handler& handler, const std::atomic<bool>& stop) {
  std::atomic<int> connections{0};
  while (!stop) {
    pollfd p{fd_, POLLIN, 0};
    if (::poll(&p, 1, 200) <= 0) continue;
    const int fd = ::accept(fd_, nullptr, nullptr);
    if (fd < 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));  // out of file descriptors: don't spin
      continue;
    }
    const int on = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);  // send each token at once
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
    const timeval patience{.tv_sec = kTimeToSend.count(), .tv_usec = 0};
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &patience, sizeof patience);
    if (connections >= kMaxConnections) {
      HttpConnection(fd).send(503, "text/plain", "too many connections\n");
      ::close(fd);
      continue;
    }
    ++connections;
    std::thread([&, fd] {
      HttpConnection c(fd);
      if (const auto r = read_request(fd, stop)) handler(*r, c);
      else if (r.error()) c.send(r.error(), "text/plain", std::format("{}\n", reason(r.error())));
      // Closing with unread bytes would reset the connection, and the client could lose the answer: say "done", then read what is left.
      ::shutdown(fd, SHUT_WR);
      char rest[4096];
      for (int i = 0; i < 64; ++i) {
        pollfd q{fd, POLLIN, 0};
        if (::poll(&q, 1, 500) <= 0 || ::recv(fd, rest, sizeof rest, 0) <= 0) break;
      }
      ::close(fd);
      --connections;
    }).detach();
  }
  while (connections > 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

}  // namespace pllm
