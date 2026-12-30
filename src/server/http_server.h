// A deliberately small HTTP/1.1 server on POSIX sockets.
//
// One thread accepts connections; each connection is served by its own
// thread (fine for an educational server: the GPU, not the socket layer, is
// the bottleneck). Every response is sent with "Connection: close", which
// keeps the protocol handling trivial and makes streaming (Server-Sent
// Events) a matter of writing bytes until we are done.
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <string>
#include <thread>

namespace minivllm {

struct HttpRequest {
  std::string method;  // "GET", "POST", ...
  std::string path;    // without query string
  std::string query;
  std::map<std::string, std::string> headers;  // lower-cased names
  std::string body;
};

class HttpResponseWriter {
 public:
  explicit HttpResponseWriter(int fd) : fd_(fd) {}

  // Send a complete response.
  bool send(int status, const std::string& content_type, const std::string& body);

  // Streaming: send headers once, then any number of chunks. Each write
  // returns false once the client has gone away.
  bool start_stream(const std::string& content_type);
  bool write(const std::string& data);

  bool headers_sent() const { return headers_sent_; }

 private:
  bool write_all(const char* data, size_t n);
  int fd_;
  bool headers_sent_ = false;
};

using HttpHandler = std::function<void(const HttpRequest&, HttpResponseWriter&)>;

class HttpServer {
 public:
  HttpServer(std::string host, int port, HttpHandler handler);
  ~HttpServer();

  void run();   // blocks until stop() is called
  void stop();

 private:
  void serve_connection(int fd);

  std::string host_;
  int port_;
  HttpHandler handler_;
  int listen_fd_ = -1;
  std::atomic<bool> running_{false};
};

const char* http_status_text(int status);

}  // namespace minivllm
