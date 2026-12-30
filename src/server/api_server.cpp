#include "server/api_server.h"

#include <ctime>
#include <sstream>

#include "common/json.h"
#include "common/logging.h"
#include "tokenizer/chat_template.h"

namespace minivllm {

bool RequestStream::pop(RequestOutput& out) {
  std::unique_lock<std::mutex> lock(mu);
  cv.wait(lock, [&] { return !outputs.empty() || done; });
  if (outputs.empty()) return false;
  out = std::move(outputs.front());
  outputs.pop_front();
  return true;
}

ApiServer::ApiServer(LLMEngine& engine, std::string model_name)
    : engine_(engine), model_name_(std::move(model_name)) {
  engine_thread_ = std::thread([this] { engine_loop(); });
}

ApiServer::~ApiServer() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (engine_thread_.joinable()) engine_thread_.join();
}

// ------------------------------------------------------------- engine thread
void ApiServer::engine_loop() {
  while (true) {
    std::deque<Pending> pending;
    std::vector<std::shared_ptr<RequestStream>> aborts;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] {
        return stop_ || !pending_.empty() || !aborts_.empty() || engine_.has_unfinished();
      });
      if (stop_) return;
      pending.swap(pending_);
      aborts.swap(aborts_);
    }

    for (auto& p : pending) {
      try {
        int64_t id = engine_.add_request(std::move(p.prompt), p.params);
        std::lock_guard<std::mutex> lock(mu_);
        p.stream->engine_id = id;
        streams_[id] = p.stream;
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(p.stream->mu);
        p.stream->error = e.what();
        p.stream->done = true;
        p.stream->cv.notify_all();
      }
    }
    for (auto& s : aborts) {
      if (s->engine_id >= 0) engine_.abort(s->engine_id);
      std::lock_guard<std::mutex> lock(mu_);
      streams_.erase(s->engine_id);
    }

    if (!engine_.has_unfinished()) continue;
    std::vector<RequestOutput> outs = engine_.step();
    for (auto& o : outs) {
      std::shared_ptr<RequestStream> stream;
      {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = streams_.find(o.id);
        if (it == streams_.end()) continue;
        stream = it->second;
        if (o.finished) streams_.erase(it);
      }
      std::lock_guard<std::mutex> lock(stream->mu);
      bool finished = o.finished;
      stream->outputs.push_back(std::move(o));
      if (finished) stream->done = true;
      stream->cv.notify_all();
    }
    std::lock_guard<std::mutex> lock(stats_mu_);
    stats_ = engine_.stats();
  }
}

std::shared_ptr<RequestStream> ApiServer::submit(std::vector<int> prompt,
                                                 const SamplingParams& params) {
  auto stream = std::make_shared<RequestStream>();
  {
    std::lock_guard<std::mutex> lock(mu_);
    pending_.push_back({std::move(prompt), params, stream});
  }
  cv_.notify_one();
  return stream;
}

void ApiServer::abort(const std::shared_ptr<RequestStream>& stream) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    aborts_.push_back(stream);
  }
  cv_.notify_one();
}

// ----------------------------------------------------------------- HTTP side
static std::string error_json(const std::string& msg) {
  Json j = Json::object();
  j["error"]["message"] = msg;
  j["error"]["type"] = "invalid_request_error";
  return j.dump();
}

void ApiServer::run(const std::string& host, int port) {
  HttpServer server(host, port, [this](const HttpRequest& r, HttpResponseWriter& w) { handle(r, w); });
  server.run();
}

void ApiServer::handle(const HttpRequest& req, HttpResponseWriter& w) {
  if (req.method == "OPTIONS") {
    w.send(200, "text/plain", "");
  } else if (req.path == "/health") {
    w.send(200, "application/json", "{\"status\":\"ok\"}");
  } else if (req.path == "/v1/models") {
    Json m = Json::object();
    m["id"] = model_name_;
    m["object"] = "model";
    m["owned_by"] = "minivllm";
    m["max_model_len"] = engine_.config().runner.max_model_len;
    Json list = Json::object();
    list["object"] = "list";
    list["data"] = Json::array();
    list["data"].push_back(m);
    w.send(200, "application/json", list.dump());
  } else if (req.path == "/metrics") {
    EngineStats s;
    {
      std::lock_guard<std::mutex> lock(stats_mu_);
      s = stats_;
    }
    std::ostringstream o;
    o << "minivllm_num_requests_running " << s.num_running << "\n"
      << "minivllm_num_requests_waiting " << s.num_waiting << "\n"
      << "minivllm_kv_cache_usage " << s.kv_cache_usage << "\n"
      << "minivllm_prefix_cache_hit_rate " << s.prefix_hit_rate << "\n"
      << "minivllm_engine_steps_total " << s.steps << "\n"
      << "minivllm_prompt_tokens_total " << s.prompt_tokens << "\n"
      << "minivllm_generation_tokens_total " << s.generated_tokens << "\n"
      << "minivllm_preemptions_total " << s.preemptions << "\n";
    w.send(200, "text/plain; version=0.0.4", o.str());
  } else if (req.path == "/v1/completions" && req.method == "POST") {
    handle_completion(req, w, false);
  } else if (req.path == "/v1/chat/completions" && req.method == "POST") {
    handle_completion(req, w, true);
  } else {
    w.send(404, "application/json", error_json("no route for " + req.method + " " + req.path));
  }
}

static SamplingParams parse_sampling(const Json& j) {
  SamplingParams p;
  p.temperature = (float)j.get_double("temperature", 1.0);
  p.top_p = (float)j.get_double("top_p", 1.0);
  p.top_k = (int)j.get_int("top_k", -1);
  p.max_tokens = (int)j.get_int("max_tokens", j.get_int("max_completion_tokens", 256));
  p.seed = j.get_int("seed", -1);
  p.ignore_eos = j.get_bool("ignore_eos", false);
  if (const Json* s = j.find("stop")) {
    if (s->is_string()) p.stop.push_back(s->as_string());
    else if (s->is_array())
      for (const auto& x : s->as_array()) p.stop.push_back(x.as_string());
  }
  if (const Json* s = j.find("stop_token_ids"); s && s->is_array())
    for (const auto& x : s->as_array()) p.stop_token_ids.push_back((int)x.as_int());
  if (p.temperature < 0 || p.top_p <= 0 || p.top_p > 1)
    throw std::invalid_argument("invalid temperature/top_p");
  return p;
}

void ApiServer::handle_completion(const HttpRequest& req, HttpResponseWriter& w, bool chat) {
  Json body;
  SamplingParams params;
  std::vector<int> prompt;
  try {
    body = Json::parse(req.body);
    params = parse_sampling(body);
    if (chat) {
      std::vector<ChatMessage> msgs;
      for (const auto& m : body["messages"].as_array()) {
        std::string content;
        const Json& c = m["content"];
        if (c.is_string()) {
          content = c.as_string();
        } else if (c.is_array()) {  // [{"type":"text","text":"..."}]
          for (const auto& part : c.as_array()) content += part.get_string("text", "");
        }
        msgs.push_back({m["role"].as_string(), content});
      }
      ChatTemplate tmpl(engine_.tokenizer().chat_template());
      prompt = engine_.tokenizer().encode(tmpl.render(msgs, true));
    } else {
      const Json& p = body["prompt"];
      if (p.is_string()) {
        prompt = engine_.tokenizer().encode(p.as_string());
      } else if (p.is_array() && p.size() > 0 && p[0].is_number()) {
        for (const auto& t : p.as_array()) prompt.push_back((int)t.as_int());
      } else if (p.is_array() && p.size() == 1 && p[0].is_string()) {
        prompt = engine_.tokenizer().encode(p[0].as_string());
      } else {
        throw std::invalid_argument("prompt must be a string or a list of token ids");
      }
    }
  } catch (const std::exception& e) {
    w.send(400, "application/json", error_json(e.what()));
    return;
  }

  const bool stream = body.get_bool("stream", false);
  const int64_t created = (int64_t)std::time(nullptr);
  int64_t counter;
  {
    std::lock_guard<std::mutex> lock(stats_mu_);
    counter = request_counter_++;
  }
  const std::string id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(created) + "-" + std::to_string(counter);
  const char* object = chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion";

  auto make_chunk = [&](const std::string& text, const char* finish, bool first) {
    Json c = Json::object();
    c["id"] = id;
    c["object"] = object;
    c["created"] = created;
    c["model"] = model_name_;
    Json choice = Json::object();
    choice["index"] = 0;
    if (chat) {
      Json delta = Json::object();
      if (first) delta["role"] = "assistant";
      if (!text.empty() || !first) delta["content"] = text;
      choice["delta"] = delta;
    } else {
      choice["text"] = text;
      choice["logprobs"] = nullptr;
    }
    choice["finish_reason"] = finish ? Json(finish) : Json(nullptr);
    c["choices"] = Json::array();
    c["choices"].push_back(choice);
    return c;
  };

  auto rs = submit(std::move(prompt), params);
  RequestOutput o;
  std::string text;
  const char* finish = nullptr;
  int prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;

  if (stream) {
    if (!w.start_stream("text/event-stream")) { abort(rs); return; }
    bool first = true;
    if (chat) {  // OpenAI sends the role in a first, content-less chunk
      if (!w.write("data: " + make_chunk("", nullptr, true).dump() + "\n\n")) { abort(rs); return; }
      first = false;
    }
    while (rs->pop(o)) {
      finish = o.finished ? finish_reason_str(o.finish_reason) : nullptr;
      prompt_tokens = o.num_prompt_tokens;
      completion_tokens = o.num_output_tokens;
      if (o.new_text.empty() && !finish) continue;
      if (!w.write("data: " + make_chunk(o.new_text, finish, first).dump() + "\n\n")) {
        abort(rs);  // client went away: free the sequence's GPU resources
        return;
      }
      first = false;
    }
    if (!rs->error.empty()) {
      w.write("data: " + error_json(rs->error) + "\n\n");
    } else if (body.contains("stream_options")) {
      Json u = Json::object();
      u["id"] = id;
      u["object"] = object;
      u["created"] = created;
      u["model"] = model_name_;
      u["choices"] = Json::array();
      u["usage"]["prompt_tokens"] = prompt_tokens;
      u["usage"]["completion_tokens"] = completion_tokens;
      u["usage"]["total_tokens"] = prompt_tokens + completion_tokens;
      w.write("data: " + u.dump() + "\n\n");
    }
    w.write("data: [DONE]\n\n");
    return;
  }

  while (rs->pop(o)) {
    text += o.new_text;
    prompt_tokens = o.num_prompt_tokens;
    completion_tokens = o.num_output_tokens;
    cached_tokens = o.num_cached_tokens;
    if (o.finished) finish = finish_reason_str(o.finish_reason);
  }
  if (!rs->error.empty()) {
    w.send(400, "application/json", error_json(rs->error));
    return;
  }
  Json r = Json::object();
  r["id"] = id;
  r["object"] = object;
  r["created"] = created;
  r["model"] = model_name_;
  Json choice = Json::object();
  choice["index"] = 0;
  if (chat) {
    choice["message"]["role"] = "assistant";
    choice["message"]["content"] = text;
  } else {
    choice["text"] = text;
    choice["logprobs"] = nullptr;
  }
  choice["finish_reason"] = finish ? Json(finish) : Json(nullptr);
  r["choices"] = Json::array();
  r["choices"].push_back(choice);
  r["usage"]["prompt_tokens"] = prompt_tokens;
  r["usage"]["completion_tokens"] = completion_tokens;
  r["usage"]["total_tokens"] = prompt_tokens + completion_tokens;
  r["usage"]["prompt_tokens_details"]["cached_tokens"] = cached_tokens;
  w.send(200, "application/json", r.dump());
}

}  // namespace minivllm
