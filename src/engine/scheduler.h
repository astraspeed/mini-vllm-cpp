// Continuous-batching scheduler (in the style of vLLM V1).
//
// Every engine step the scheduler decides *which sequences advance and by how
// many tokens*, subject to a token budget (max_num_batched_tokens) and the free
// KV-cache blocks. There is no separate "prefill phase" and "decode phase":
//
//   * A running sequence that is generating needs 1 token (decode).
//   * A sequence whose prompt is not fully processed gets as many prompt
//     tokens as the budget allows (chunked prefill), so a very long prompt
//     cannot stall everybody else's decoding.
//   * Requests join and leave the batch at every step (continuous batching).
//
// When the KV cache is full, the most recently admitted running sequence is
// *preempted*: its blocks are freed and it goes back to the front of the
// waiting queue. Later it is recomputed (prefix caching usually makes that
// cheap).
#pragma once

#include <deque>
#include <memory>
#include <vector>

#include "engine/block_manager.h"
#include "engine/sequence.h"

namespace minivllm {

struct SchedulerConfig {
  int max_num_seqs = 64;              // max sequences in one batch
  int max_num_batched_tokens = 2048;  // token budget per step
  int max_model_len = 4096;           // prompt + output limit per sequence
};

struct ScheduledSeq {
  Sequence* seq;
  int num_new_tokens;  // tokens of this sequence processed this step
};

struct SchedulerOutput {
  std::vector<ScheduledSeq> scheduled;
  int num_batched_tokens = 0;
  int num_preempted = 0;
  bool empty() const { return scheduled.empty(); }
};

class Scheduler {
 public:
  Scheduler(const SchedulerConfig& cfg, BlockManager* blocks) : cfg_(cfg), blocks_(blocks) {}

  void add(std::shared_ptr<Sequence> seq);
  bool abort(int64_t seq_id);
  SchedulerOutput schedule();

  // After the model ran: advance num_computed_tokens, and drop finished seqs.
  void update_after_step(const SchedulerOutput& out);
  void finish(Sequence& seq, FinishReason reason);

  bool has_unfinished() const { return !waiting_.empty() || !running_.empty(); }
  size_t num_waiting() const { return waiting_.size(); }
  size_t num_running() const { return running_.size(); }
  const SchedulerConfig& config() const { return cfg_; }

 private:
  void preempt(std::shared_ptr<Sequence> seq);

  SchedulerConfig cfg_;
  BlockManager* blocks_;
  std::deque<std::shared_ptr<Sequence>> waiting_;
  std::vector<std::shared_ptr<Sequence>> running_;  // in admission order
};

}  // namespace minivllm
