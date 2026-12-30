// A request ("sequence") as it moves through the engine.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace minivllm {

struct SamplingParams {
  float temperature = 1.0f;  // 0 => greedy
  float top_p = 1.0f;        // nucleus sampling; 1 => disabled
  int top_k = -1;            // -1 => disabled
  int max_tokens = 256;      // generation budget
  bool ignore_eos = false;
  int64_t seed = -1;         // -1 => non-deterministic
  std::vector<std::string> stop;      // stop strings (not included in output)
  std::vector<int> stop_token_ids;    // extra stop tokens besides EOS
};

enum class SeqStatus { Waiting, Running, Finished };
enum class FinishReason { None, Stop, Length, Abort };

inline const char* finish_reason_str(FinishReason r) {
  switch (r) {
    case FinishReason::Stop: return "stop";
    case FinishReason::Length: return "length";
    case FinishReason::Abort: return "abort";
    default: return nullptr;
  }
}

struct Sequence {
  int64_t id = 0;
  std::vector<int> tokens;      // prompt followed by generated tokens
  int num_prompt_tokens = 0;
  // How many leading tokens already have their K/V in the cache. The
  // scheduler's job each step is to advance this towards tokens.size().
  int num_computed_tokens = 0;
  int num_cached_tokens = 0;    // prefix-cache hits at admission (stats)
  std::vector<int> block_table; // logical block -> physical KV block
  int num_hashed_blocks = 0;    // leading full blocks registered in the prefix cache

  SamplingParams params;
  SeqStatus status = SeqStatus::Waiting;
  FinishReason finish_reason = FinishReason::None;
  std::mt19937_64 rng;

  // Detokenized output, built incrementally so stop strings can be detected.
  std::string output_text;
  size_t text_sent = 0;         // bytes of output_text already returned to the client
  IncrementalDecoder decoder{nullptr};

  // Metrics
  double arrival_time = 0;
  double first_token_time = 0;
  int num_preemptions = 0;

  int num_tokens() const { return (int)tokens.size(); }
  int num_output_tokens() const { return (int)tokens.size() - num_prompt_tokens; }
  bool is_finished() const { return status == SeqStatus::Finished; }
  std::vector<int> output_tokens() const {
    return std::vector<int>(tokens.begin() + num_prompt_tokens, tokens.end());
  }
};

}  // namespace minivllm
