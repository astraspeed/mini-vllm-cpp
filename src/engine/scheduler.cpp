#include "engine/scheduler.h"

#include <algorithm>
#include <stdexcept>

namespace minivllm {

void Scheduler::add(std::shared_ptr<Sequence> seq) {
  seq->status = SeqStatus::Waiting;
  waiting_.push_back(std::move(seq));
}

void Scheduler::preempt(std::shared_ptr<Sequence> seq) {
  blocks_->free(*seq);
  seq->num_computed_tokens = 0;
  seq->status = SeqStatus::Waiting;
  seq->num_preemptions++;
  running_.erase(std::find(running_.begin(), running_.end(), seq));
  waiting_.push_front(std::move(seq));  // resume it before newer requests
}

SchedulerOutput Scheduler::schedule() {
  SchedulerOutput out;
  int budget = cfg_.max_num_batched_tokens;
  bool preempted = false;

  // 1) Running sequences first, oldest first: decodes (1 token each) and
  //    continuing chunked prefills.
  for (size_t i = 0; i < running_.size() && budget > 0;) {
    std::shared_ptr<Sequence> seq = running_[i];
    int n = std::min(seq->num_tokens() - seq->num_computed_tokens, budget);
    if (n <= 0) { ++i; continue; }
    bool self_preempted = false;
    while (!blocks_->can_append(*seq, n)) {
      // Out of KV blocks: evict the newest running sequence (could be us).
      std::shared_ptr<Sequence> victim = running_.back();
      preempt(victim);
      preempted = true;
      out.num_preempted++;
      if (victim == seq) { self_preempted = true; break; }
    }
    if (self_preempted) break;  // seq was the last one; nothing left after it
    blocks_->append(*seq, n);
    out.scheduled.push_back({seq.get(), n});
    budget -= n;
    ++i;
  }

  // 2) Admit waiting sequences while there is budget and memory. Skipped if we
  //    just had to preempt: memory is tight, admitting more would thrash.
  while (!preempted && !waiting_.empty() && budget > 0 &&
         (int)running_.size() < cfg_.max_num_seqs) {
    std::shared_ptr<Sequence> seq = waiting_.front();
    if (seq->block_table.empty()) blocks_->allocate_prefix(*seq);
    int n = std::min(seq->num_tokens() - seq->num_computed_tokens, budget);
    if (!blocks_->can_append(*seq, n)) {
      blocks_->free(*seq);  // give back any prefix blocks we grabbed
      seq->num_computed_tokens = 0;
      break;
    }
    blocks_->append(*seq, n);
    waiting_.pop_front();
    seq->status = SeqStatus::Running;
    running_.push_back(seq);
    out.scheduled.push_back({seq.get(), n});
    budget -= n;
  }

  out.num_batched_tokens = cfg_.max_num_batched_tokens - budget;
  return out;
}

void Scheduler::update_after_step(const SchedulerOutput& out) {
  for (const auto& s : out.scheduled) {
    s.seq->num_computed_tokens += s.num_new_tokens;
    blocks_->commit_full_blocks(*s.seq);
  }
}

void Scheduler::finish(Sequence& seq, FinishReason reason) {
  seq.status = SeqStatus::Finished;
  seq.finish_reason = reason;
  blocks_->free(seq);
  auto same = [&](const std::shared_ptr<Sequence>& p) { return p.get() == &seq; };
  running_.erase(std::remove_if(running_.begin(), running_.end(), same), running_.end());
  waiting_.erase(std::remove_if(waiting_.begin(), waiting_.end(), same), waiting_.end());
}

bool Scheduler::abort(int64_t seq_id) {
  std::shared_ptr<Sequence> found;  // hold a reference while we erase it
  for (auto& s : running_) if (s->id == seq_id) found = s;
  for (auto& s : waiting_) if (s->id == seq_id) found = s;
  if (!found) return false;
  finish(*found, FinishReason::Abort);
  return true;
}

}  // namespace minivllm
