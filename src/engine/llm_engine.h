// LLMEngine: the top-level, single-threaded inference engine.
//
//   engine.add_request(prompt, params)   -> queue a sequence
//   engine.step()                        -> schedule, run the model once, sample,
//                                           detokenize, check stop conditions
//   engine.generate(prompts, params)     -> convenience loop for offline use
//
// The online server (src/server) drives the same step() loop from a
// dedicated thread.
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/block_manager.h"
#include "engine/model_runner.h"
#include "engine/scheduler.h"
#include "engine/sequence.h"
#include "model/config.h"
#include "tokenizer/tokenizer.h"

namespace minivllm {

struct EngineConfig {
  std::string model_dir;
  RunnerConfig runner;
  bool enable_prefix_caching = true;
};

// Incremental output for one request after one step.
struct RequestOutput {
  int64_t id = 0;
  std::vector<int> new_token_ids;
  std::vector<float> new_logprobs;
  std::string new_text;
  bool finished = false;
  FinishReason finish_reason = FinishReason::None;
  int num_prompt_tokens = 0;
  int num_output_tokens = 0;
  int num_cached_tokens = 0;
  double ttft = 0;  // time to first token (seconds)
};

struct GenerationResult {
  std::string text;
  std::vector<int> token_ids;
  std::vector<float> logprobs;  // logprob of each generated token
  FinishReason finish_reason = FinishReason::None;
  int num_prompt_tokens = 0;
};

struct EngineStats {
  size_t num_running = 0, num_waiting = 0;
  double kv_cache_usage = 0;   // fraction of KV blocks in use
  double prefix_hit_rate = 0;  // cached prompt tokens / prompt tokens
  int64_t steps = 0, prompt_tokens = 0, generated_tokens = 0, preemptions = 0;
};

class LLMEngine {
 public:
  explicit LLMEngine(const EngineConfig& cfg);
  ~LLMEngine();

  int64_t add_request(std::vector<int> prompt_ids, const SamplingParams& params);
  int64_t add_request(const std::string& prompt, const SamplingParams& params);
  bool abort(int64_t id);

  std::vector<RequestOutput> step();
  bool has_unfinished() const { return scheduler_->has_unfinished(); }

  std::vector<GenerationResult> generate(const std::vector<std::string>& prompts,
                                         const SamplingParams& params);

  const Tokenizer& tokenizer() const { return *tokenizer_; }
  const ModelConfig& model_config() const { return model_cfg_; }
  const EngineConfig& config() const { return cfg_; }
  // Token ids that end a generation (unless ignore_eos).
  const std::vector<int>& eos_token_ids() const { return eos_ids_; }
  EngineStats stats() const;

 private:
  bool check_stop(Sequence& seq, int token);

  EngineConfig cfg_;
  ModelConfig model_cfg_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::vector<int> eos_ids_;
  std::unique_ptr<ModelRunner> runner_;
  std::unique_ptr<BlockManager> blocks_;
  std::unique_ptr<Scheduler> scheduler_;
  std::unordered_map<int64_t, std::shared_ptr<Sequence>> seqs_;
  int64_t next_id_ = 0;
  EngineStats stats_;
};

}  // namespace minivllm
