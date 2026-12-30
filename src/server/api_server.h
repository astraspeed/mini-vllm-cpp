// OpenAI-compatible API server on top of LLMEngine.
//
//   POST /v1/completions        {"prompt": "...", "max_tokens": 64, "stream": true, ...}
//   POST /v1/chat/completions   {"messages": [{"role":"user","content":"hi"}], ...}
//   GET  /v1/models, /health, /metrics
//
// Threading model:
//   * HTTP connection threads parse requests, tokenize, and push them onto a
//     small "pending" queue; then they block on a per-request stream.
//   * A single engine thread owns the LLMEngine. Each iteration it admits
//     pending requests, processes aborts, runs engine.step() and pushes the
//     resulting outputs into the per-request streams.
// The engine itself is therefore never touched by more than one thread.
#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "engine/llm_engine.h"
#include "server/http_server.h"

namespace minivllm {

// Outputs of one request, produced by the engine thread, consumed by the
// HTTP thread that owns the connection.
struct RequestStream {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<RequestOutput> outputs;
  bool done = false;
  std::string error;           // set if the engine rejected the request
  int64_t engine_id = -1;

  // Blocks until an output is available (true) or the stream ended (false).
  bool pop(RequestOutput& out);
};

class ApiServer {
 public:
  ApiServer(LLMEngine& engine, std::string model_name);
  ~ApiServer();

  void run(const std::string& host, int port);  // blocks

 private:
  struct Pending {
    std::vector<int> prompt;
    SamplingParams params;
    std::shared_ptr<RequestStream> stream;
  };

  void engine_loop();
  std::shared_ptr<RequestStream> submit(std::vector<int> prompt, const SamplingParams& params);
  void abort(const std::shared_ptr<RequestStream>& stream);

  void handle(const HttpRequest& req, HttpResponseWriter& w);
  void handle_completion(const HttpRequest& req, HttpResponseWriter& w, bool chat);

  LLMEngine& engine_;
  std::string model_name_;

  std::mutex mu_;  // guards pending_, aborts_, streams_, stop_
  std::condition_variable cv_;
  std::deque<Pending> pending_;
  std::vector<std::shared_ptr<RequestStream>> aborts_;
  std::unordered_map<int64_t, std::shared_ptr<RequestStream>> streams_;  // engine id -> stream
  bool stop_ = false;
  std::thread engine_thread_;

  std::mutex stats_mu_;
  EngineStats stats_;
  int64_t request_counter_ = 0;
};

}  // namespace minivllm
