// A small HTTP/1.1 server on plain sockets: one thread per connection, one request per connection ("Connection: close"). Enough for
// an API behind a proxy or on the local machine. No TLS, no authentication.
// Clients aren't trusted: a request's size, the time it may take to arrive, and the number of connections are limited.
#pragma once
#include <atomic>
#include <functional>
#include <string>
#include <string_view>

#include "core/result.h"

namespace pllm {

struct HttpRequest {
  std::string method, path, body;  // path: without the query
};

class HttpConnection {
 public:
  explicit HttpConnection(int fd) : fd_(fd) {}
  // A whole answer.
  bool send(int status, std::string_view type, std::string_view body);
  // An answer in pieces, as server-sent events (text/event-stream): start_events, then any number of events.
  // https://html.spec.whatwg.org/multipage/server-sent-events.html
  bool start_events();
  bool event(std::string_view data);
  bool closed() const;  // has the client hung up?

 private:
  bool write(std::string_view bytes);  // false if the client is gone
  int fd_;
};

class HttpServer {
 public:
  using Handler = std::function<void(const HttpRequest&, HttpConnection&)>;  // called on many threads at once

  // Binds to host:port. Port 0: any free one, see port().
  static Result<HttpServer> listen(const std::string& host, int port);
  HttpServer(HttpServer&& o) noexcept;
  HttpServer& operator=(HttpServer&&) = delete;
  ~HttpServer();
  int port() const { return port_; }

  // Serves until `stop` is set and every connection has ended.
  void run(const Handler& handler, const std::atomic<bool>& stop);

 private:
  HttpServer(int fd, int port) : fd_(fd), port_(port) {}
  int fd_, port_;
};

}  // namespace pllm
