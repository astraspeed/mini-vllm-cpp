#include "server/http_server.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "common/logging.h"

namespace minivllm {

const char* http_status_text(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Unknown";
  }
}

bool HttpResponseWriter::write_all(const char* data, size_t n) {
  while (n > 0) {
    ssize_t w = ::send(fd_, data, n, MSG_NOSIGNAL);  // no SIGPIPE on a closed socket
    if (w <= 0) return false;
    data += w;
    n -= (size_t)w;
  }
  return true;
}

bool HttpResponseWriter::send(int status, const std::string& content_type, const std::string& body) {
  std::string head = "HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) +
                     "\r\nContent-Type: " + content_type +
                     "\r\nContent-Length: " + std::to_string(body.size()) +
                     "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
  headers_sent_ = true;
  return write_all(head.data(), head.size()) && write_all(body.data(), body.size());
}

bool HttpResponseWriter::start_stream(const std::string& content_type) {
  std::string head = "HTTP/1.1 200 OK\r\nContent-Type: " + content_type +
                     "\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *"
                     "\r\nConnection: close\r\n\r\n";
  headers_sent_ = true;
  return write_all(head.data(), head.size());
}

bool HttpResponseWriter::write(const std::string& data) { return write_all(data.data(), data.size()); }

HttpServer::HttpServer(std::string host, int port, HttpHandler handler)
    : host_(std::move(host)), port_(port), handler_(std::move(handler)) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::stop() {
  running_ = false;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

void HttpServer::run() {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) throw std::runtime_error("socket() failed");
  int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port_);
  if (inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1)
    throw std::runtime_error("bad listen address " + host_);
  if (::bind(listen_fd_, (sockaddr*)&addr, sizeof(addr)) < 0)
    throw std::runtime_error("bind() failed on port " + std::to_string(port_) + ": " + strerror(errno));
  if (::listen(listen_fd_, 128) < 0) throw std::runtime_error("listen() failed");
  running_ = true;
  log_info("listening on http://%s:%d", host_.c_str(), port_);

  while (running_) {
    int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (!running_) break;
      continue;
    }
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));  // stream tokens promptly
    std::thread([this, fd] { serve_connection(fd); }).detach();
  }
}

static std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

void HttpServer::serve_connection(int fd) {
  constexpr size_t kMaxBody = 64 << 20;
  std::string buf;
  char tmp[16384];
  HttpResponseWriter writer(fd);

  // Read until the end of the headers.
  size_t header_end;
  while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0 || buf.size() > (1 << 20)) { ::close(fd); return; }
    buf.append(tmp, (size_t)n);
  }

  HttpRequest req;
  {
    size_t line_end = buf.find("\r\n");
    std::string request_line = buf.substr(0, line_end);
    size_t sp1 = request_line.find(' '), sp2 = request_line.rfind(' ');
    if (sp1 == std::string::npos || sp2 == sp1) {
      writer.send(400, "text/plain", "bad request line\n");
      ::close(fd);
      return;
    }
    req.method = request_line.substr(0, sp1);
    std::string target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t q = target.find('?');
    req.path = target.substr(0, q);
    if (q != std::string::npos) req.query = target.substr(q + 1);
    size_t pos = line_end + 2;
    while (pos < header_end) {
      size_t eol = buf.find("\r\n", pos);
      std::string line = buf.substr(pos, eol - pos);
      size_t colon = line.find(':');
      if (colon != std::string::npos) {
        std::string value = line.substr(colon + 1);
        value.erase(0, value.find_first_not_of(" \t"));
        req.headers[to_lower(line.substr(0, colon))] = value;
      }
      pos = eol + 2;
    }
  }

  // Body (Content-Length only; chunked uploads are not supported).
  size_t content_length = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end())
    content_length = std::stoull(it->second);
  if (content_length > kMaxBody) {
    writer.send(413, "text/plain", "body too large\n");
    ::close(fd);
    return;
  }
  req.body = buf.substr(header_end + 4);
  while (req.body.size() < content_length) {
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) { ::close(fd); return; }
    req.body.append(tmp, (size_t)n);
  }
  req.body.resize(content_length);

  try {
    handler_(req, writer);
  } catch (const std::exception& e) {
    if (!writer.headers_sent()) writer.send(500, "text/plain", std::string(e.what()) + "\n");
  }
  ::shutdown(fd, SHUT_WR);
  ::close(fd);
}

}  // namespace minivllm
