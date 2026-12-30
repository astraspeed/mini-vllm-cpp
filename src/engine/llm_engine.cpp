#include "engine/llm_engine.h"

#include <algorithm>
#include <stdexcept>

#include "common/logging.h"
#include "model/safetensors.h"

namespace minivllm {

LLMEngine::LLMEngine(const EngineConfig& cfg) : cfg_(cfg) {
  model_cfg_ = ModelConfig::from_file(cfg.model_dir + "/config.json");
  tokenizer_ = std::make_unique<Tokenizer>(cfg.model_dir);
  // Stop on the tokenizer's EOS and on every EOS id of config.json /
  // generation_config.json (e.g. Moonlight ends a chat turn with <|im_end|>).
  eos_ids_ = model_cfg_.eos_token_ids;
  if (int e = tokenizer_->eos_token_id(); e >= 0 && std::find(eos_ids_.begin(), eos_ids_.end(), e) == eos_ids_.end())
    eos_ids_.push_back(e);
  {
    WeightLoader weights(cfg.model_dir);  // mmapped only while we upload
    runner_ = std::make_unique<ModelRunner>(model_cfg_, weights, cfg.runner);
  }
  blocks_ = std::make_unique<BlockManager>(runner_->num_kv_blocks(), cfg.runner.block_size,
                                           cfg.enable_prefix_caching);
  SchedulerConfig sc;
  sc.max_num_seqs = cfg.runner.max_num_seqs;
  sc.max_num_batched_tokens = cfg.runner.max_num_batched_tokens;
  sc.max_model_len = cfg.runner.max_model_len;
  scheduler_ = std::make_unique<Scheduler>(sc, blocks_.get());
  log_info("engine ready: max_num_seqs=%d max_num_batched_tokens=%d max_model_len=%d prefix_caching=%s",
           sc.max_num_seqs, sc.max_num_batched_tokens, sc.max_model_len,
           cfg.enable_prefix_caching ? "on" : "off");
}

LLMEngine::~LLMEngine() = default;

int64_t LLMEngine::add_request(const std::string& prompt, const SamplingParams& params) {
  return add_request(tokenizer_->encode(prompt), params);
}

int64_t LLMEngine::add_request(std::vector<int> prompt_ids, const SamplingParams& params) {
  const int max_len = cfg_.runner.max_model_len;
  if (prompt_ids.empty()) throw std::invalid_argument("empty prompt");
  if ((int)prompt_ids.size() >= max_len)
    throw std::invalid_argument("prompt has " + std::to_string(prompt_ids.size()) +
                                " tokens; max_model_len is " + std::to_string(max_len));
  for (int t : prompt_ids)
    if (t < 0 || t >= model_cfg_.vocab_size) throw std::invalid_argument("token id out of range");

  auto seq = std::make_shared<Sequence>();
  seq->id = next_id_++;
  seq->tokens = std::move(prompt_ids);
  seq->num_prompt_tokens = (int)seq->tokens.size();
  seq->params = params;
  seq->params.max_tokens = std::max(1, std::min(params.max_tokens, max_len - seq->num_prompt_tokens));
  seq->rng.seed(params.seed >= 0 ? (uint64_t)params.seed : std::random_device{}() ^ ((uint64_t)seq->id << 32));
  seq->decoder = IncrementalDecoder(tokenizer_.get());
  seq->arrival_time = now_seconds();
  seqs_[seq->id] = seq;
  scheduler_->add(seq);
  stats_.prompt_tokens += seq->num_prompt_tokens;
  return seq->id;
}

bool LLMEngine::abort(int64_t id) {
  bool ok = scheduler_->abort(id);
  seqs_.erase(id);
  return ok;
}

// Returns true if the sequence must stop after `token` was appended.
bool LLMEngine::check_stop(Sequence& seq, int token) {
  const SamplingParams& p = seq.params;
  if (!p.ignore_eos && std::find(eos_ids_.begin(), eos_ids_.end(), token) != eos_ids_.end()) {
    seq.finish_reason = FinishReason::Stop;
    return true;
  }
  if (std::find(p.stop_token_ids.begin(), p.stop_token_ids.end(), token) != p.stop_token_ids.end()) {
    seq.finish_reason = FinishReason::Stop;
    return true;
  }
  // Stop strings: only the tail of the text can contain a new match.
  for (const std::string& s : p.stop) {
    if (s.empty()) continue;
    size_t from = seq.text_sent > s.size() ? seq.text_sent - s.size() : 0;
    size_t at = seq.output_text.find(s, from);
    if (at != std::string::npos) {
      seq.output_text.resize(at);  // the stop string itself is not returned
      seq.finish_reason = FinishReason::Stop;
      return true;
    }
  }
  if (seq.num_output_tokens() >= p.max_tokens || seq.num_tokens() >= cfg_.runner.max_model_len) {
    seq.finish_reason = FinishReason::Length;
    return true;
  }
  return false;
}

std::vector<RequestOutput> LLMEngine::step() {
  std::vector<RequestOutput> outputs;
  SchedulerOutput sched = scheduler_->schedule();
  stats_.preemptions += sched.num_preempted;
  if (sched.empty()) return outputs;

  StepResult res = runner_->execute(sched);
  scheduler_->update_after_step(sched);
  stats_.steps++;

  const double now = now_seconds();
  for (size_t i = 0; i < sched.scheduled.size(); ++i) {
    Sequence& seq = *sched.scheduled[i].seq;
    int token = res.tokens[i];
    if (token < 0) continue;  // mid-prompt chunk: nothing sampled yet

    seq.tokens.push_back(token);
    stats_.generated_tokens++;
    if (seq.num_output_tokens() == 1) seq.first_token_time = now;
    seq.output_text += seq.decoder.push(token);
    bool done = check_stop(seq, token);

    // Hold back a few bytes that could be the start of a stop string, so we
    // never stream text that later turns out to be part of a stop sequence.
    size_t hold = 0;
    if (!done)
      for (const auto& s : seq.params.stop) hold = std::max(hold, s.empty() ? 0 : s.size() - 1);
    size_t emit_to = seq.output_text.size() > hold ? seq.output_text.size() - hold : 0;
    emit_to = std::max(emit_to, seq.text_sent);

    RequestOutput out;
    out.id = seq.id;
    out.new_token_ids.push_back(token);
    out.new_logprobs.push_back(res.logprobs[i]);
    out.new_text = seq.output_text.substr(seq.text_sent, emit_to - seq.text_sent);
    seq.text_sent = emit_to;
    out.finished = done;
    out.finish_reason = seq.finish_reason;
    out.num_prompt_tokens = seq.num_prompt_tokens;
    out.num_output_tokens = seq.num_output_tokens();
    out.num_cached_tokens = seq.num_cached_tokens;
    out.ttft = seq.first_token_time - seq.arrival_time;
    outputs.push_back(std::move(out));

    if (done) {
      scheduler_->finish(seq, seq.finish_reason);
    }
  }
  for (const auto& o : outputs)
    if (o.finished) seqs_.erase(o.id);
  return outputs;
}

std::vector<GenerationResult> LLMEngine::generate(const std::vector<std::string>& prompts,
                                                  const SamplingParams& params) {
  std::vector<GenerationResult> results(prompts.size());
  std::unordered_map<int64_t, size_t> index;
  for (size_t i = 0; i < prompts.size(); ++i) {
    int64_t id = add_request(prompts[i], params);
    index[id] = i;
    results[i].num_prompt_tokens = seqs_[id]->num_prompt_tokens;
  }
  size_t remaining = prompts.size();
  while (remaining > 0 && has_unfinished()) {
    for (auto& o : step()) {
      auto it = index.find(o.id);
      if (it == index.end()) continue;
      GenerationResult& r = results[it->second];
      r.text += o.new_text;
      r.token_ids.insert(r.token_ids.end(), o.new_token_ids.begin(), o.new_token_ids.end());
      r.logprobs.insert(r.logprobs.end(), o.new_logprobs.begin(), o.new_logprobs.end());
      if (o.finished) {
        r.finish_reason = o.finish_reason;
        --remaining;
      }
    }
  }
  return results;
}

EngineStats LLMEngine::stats() const {
  EngineStats s = stats_;
  s.num_running = scheduler_->num_running();
  s.num_waiting = scheduler_->num_waiting();
  s.kv_cache_usage = 1.0 - (double)blocks_->num_free_blocks() / blocks_->num_blocks();
  s.prefix_hit_rate = blocks_->prefix_queries() ? (double)blocks_->prefix_hits() / blocks_->prefix_queries() : 0;
  return s;
}

}  // namespace minivllm
