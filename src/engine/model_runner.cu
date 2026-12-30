#include "engine/model_runner.h"

#include <algorithm>
#include <stdexcept>

#include "common/logging.h"
#include "kernels/kernels.h"
#include "model/safetensors.h"

namespace minivllm {

static const int kGraphSizes[] = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256};

ModelRunner::ModelRunner(const ModelConfig& cfg, const WeightLoader& weights, const RunnerConfig& rc)
    : cfg_(cfg), rc_(rc) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  model_ = create_model(cfg, weights);
  model_->allocate_workspace(rc.max_num_batched_tokens, rc.max_num_seqs, rc.max_model_len);
  max_blocks_per_seq_ = (rc.max_model_len + rc.block_size - 1) / rc.block_size;

  // ---- KV cache: whatever memory is left (times a safety fraction).
  cache_.block_size = rc.block_size;
  cache_.spec = model_->kv_cache_spec();
  const size_t per_block = KVCache::bytes_per_block(cache_.spec, cfg.num_layers, rc.block_size);
  int blocks = rc.num_kv_blocks;
  if (blocks <= 0) {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    blocks = (int)(free_b * rc.kv_cache_memory_fraction / per_block);
    // There is no point holding more than every sequence could ever use.
    int useful = rc.max_num_seqs * max_blocks_per_seq_;
    blocks = std::min(blocks, useful);
  }
  if (blocks < max_blocks_per_seq_)
    throw std::runtime_error("not enough memory for one max_model_len sequence of KV cache");
  cache_.num_blocks = blocks;
  const size_t slots = (size_t)blocks * rc.block_size;
  for (int l = 0; l < cfg.num_layers; ++l) {
    // Zero so padding tokens in CUDA graphs never read NaN/Inf garbage.
    cache_.k.emplace_back(slots * cache_.spec.k_elems_per_token);
    CUDA_CHECK(cudaMemset(cache_.k.back().data(), 0, cache_.k.back().bytes()));
    if (cache_.spec.v_elems_per_token > 0) {
      cache_.v.emplace_back(slots * cache_.spec.v_elems_per_token);
      CUDA_CHECK(cudaMemset(cache_.v.back().data(), 0, cache_.v.back().bytes()));
    }
  }
  log_info("KV cache: %d blocks x %d tokens = %d tokens (%.2f GB, %.1f KB/token)", blocks,
           rc.block_size, blocks * rc.block_size, blocks * per_block / 1e9,
           per_block / (double)rc.block_size / 1024.0);

  // ---- packed per-step input buffers
  const size_t T = rc.max_num_batched_tokens, S = rc.max_num_seqs;
  size_t off = 0;
  o_tokens_ = off; off += T;
  o_pos_ = off; off += T;
  o_slots_ = off; off += T;
  o_tseq_ = off; off += T;
  o_lrows_ = off; off += S;
  o_topk_ = off; off += S;
  o_btab_ = off; off += S * max_blocks_per_seq_;
  ints_size_ = off;
  o_temp_ = 0;
  o_topp_ = S;
  floats_size_ = 2 * S;
  h_ints_.allocate(ints_size_);
  d_ints_.allocate(ints_size_);
  h_floats_.allocate(floats_size_);
  d_floats_.allocate(floats_size_);
  h_random_.allocate(S);
  d_random_.allocate(S);
  h_out_tokens_.allocate(S);
  d_out_tokens_.allocate(S);
  h_out_logprobs_.allocate(S);
  d_out_logprobs_.allocate(S);
  d_logits_.allocate(S * (size_t)cfg.vocab_size);

  if (rc_.use_cuda_graphs) capture_graphs();
}

ModelRunner::~ModelRunner() {
  for (auto& [_, g] : graphs_) cudaGraphExecDestroy(g);
  if (stream_) cudaStreamDestroy(stream_);
}

int ModelRunner::prepare(const SchedulerOutput& sched, int padded_seqs) {
  int* ints = h_ints_.data();
  const int bs = rc_.block_size;
  int T = 0, nl = 0, s = 0;
  max_context_ = 0;
  for (const auto& item : sched.scheduled) {
    Sequence& seq = *item.seq;
    for (int i = 0; i < item.num_new_tokens; ++i, ++T) {
      int pos = seq.num_computed_tokens + i;
      ints[o_tokens_ + T] = seq.tokens[pos];
      ints[o_pos_ + T] = pos;
      ints[o_slots_ + T] = seq.block_table[pos / bs] * bs + pos % bs;
      ints[o_tseq_ + T] = s;
      max_context_ = std::max(max_context_, pos + 1);
    }
    int* bt = ints + o_btab_ + (size_t)s * max_blocks_per_seq_;
    std::copy(seq.block_table.begin(), seq.block_table.end(), bt);
    std::fill(bt + seq.block_table.size(), bt + max_blocks_per_seq_, 0);
    // Only sequences that processed their final known token get a new one;
    // a partially-prefilled prompt chunk has nothing to sample yet.
    if (seq.num_computed_tokens + item.num_new_tokens == seq.num_tokens()) {
      ints[o_lrows_ + nl] = T - 1;
      ints[o_topk_ + nl] = seq.params.top_k;
      h_floats_[o_temp_ + nl] = seq.params.temperature;
      h_floats_[o_topp_ + nl] = seq.params.top_p;
      h_random_[nl] = seq.rng();
      ++nl;
    }
    ++s;
  }
  // Padding rows for CUDA-graph batches: they write no KV (slot -1), read
  // position 0 of block 0, and are sampled greedily; results are discarded.
  for (; s < padded_seqs; ++s, ++T, ++nl) {
    ints[o_tokens_ + T] = 0;
    ints[o_pos_ + T] = 0;
    ints[o_slots_ + T] = -1;
    ints[o_tseq_ + T] = s;
    int* bt = ints + o_btab_ + (size_t)s * max_blocks_per_seq_;
    std::fill(bt, bt + max_blocks_per_seq_, 0);
    ints[o_lrows_ + nl] = T;
    ints[o_topk_ + nl] = -1;
    h_floats_[o_temp_ + nl] = 0.f;
    h_floats_[o_topp_ + nl] = 1.f;
    h_random_[nl] = 0;
  }
  num_logits_ = nl;
  return T;
}

void ModelRunner::upload(int T, int num_seqs) {
  // Copy only the used prefix of each packed region.
  auto copy_ints = [&](size_t off, size_t n) {
    if (n == 0) return;
    CUDA_CHECK(cudaMemcpyAsync(d_ints_.data() + off, h_ints_.data() + off, n * sizeof(int),
                               cudaMemcpyHostToDevice, stream_));
  };
  copy_ints(o_tokens_, T);
  copy_ints(o_pos_, T);
  copy_ints(o_slots_, T);
  copy_ints(o_tseq_, T);
  copy_ints(o_lrows_, num_logits_);
  copy_ints(o_topk_, num_logits_);
  copy_ints(o_btab_, (size_t)num_seqs * max_blocks_per_seq_);
  d_floats_.copy_from_host(h_floats_.data(), floats_size_, stream_);
  d_random_.copy_from_host(h_random_.data(), std::max(num_logits_, 1), stream_);
}

void ModelRunner::run_forward_and_sample(int T, int num_seqs, int num_logits, int max_context) {
  (void)num_seqs;
  int* d = d_ints_.data();
  ForwardBatch b;
  b.T = T;
  b.token_ids = d + o_tokens_;
  b.positions = d + o_pos_;
  b.slot_mapping = d + o_slots_;
  b.token_seq = d + o_tseq_;
  b.block_tables = d + o_btab_;
  b.max_blocks_per_seq = max_blocks_per_seq_;
  b.max_context = max_context;
  b.num_logits = num_logits;
  b.logits_rows = d + o_lrows_;
  model_->forward(b, cache_, d_logits_.data(), stream_);
  kernels::sample(d_logits_.data(), num_logits, cfg_.vocab_size, d_floats_.data() + o_temp_,
                  d_floats_.data() + o_topp_, d + o_topk_, d_random_.data(),
                  d_out_tokens_.data(), d_out_logprobs_.data(), stream_);
}

void ModelRunner::capture_graphs() {
  // A decode step launches ~15 kernels per layer; for small batches the CPU
  // launch overhead dominates. A CUDA graph records the whole step once and
  // replays it with a single launch. Inputs are read from fixed device
  // buffers, so replaying only requires refreshing those buffers.
  double t0 = now_seconds();
  SchedulerOutput empty;
  for (int g : kGraphSizes) {
    if (g > rc_.max_num_seqs || g > rc_.max_num_batched_tokens) break;
    int T = prepare(empty, g);
    upload(T, g);
    run_forward_and_sample(T, g, g, rc_.max_model_len);  // warm-up (also loads kernels)
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    run_forward_and_sample(T, g, g, rc_.max_model_len);
    CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    graphs_[g] = exec;
  }
  log_info("captured %zu CUDA graphs for decode in %.2fs", graphs_.size(), now_seconds() - t0);
}

StepResult ModelRunner::execute(const SchedulerOutput& sched) {
  const int num_seqs = (int)sched.scheduled.size();
  bool pure_decode = true;
  for (const auto& s : sched.scheduled) {
    if (s.num_new_tokens != 1 || s.seq->num_computed_tokens + 1 != s.seq->num_tokens()) {
      pure_decode = false;
      break;
    }
  }

  // Pure decode batch with a captured graph of sufficient size: replay it.
  auto it = pure_decode ? graphs_.lower_bound(num_seqs) : graphs_.end();
  int real_logits;
  if (it != graphs_.end()) {
    const int g = it->first;
    int T = prepare(sched, g);
    real_logits = num_seqs;
    upload(T, g);
    CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
  } else {
    int T = prepare(sched, 0);
    real_logits = num_logits_;
    upload(T, num_seqs);
    run_forward_and_sample(T, num_seqs, num_logits_, max_context_);
  }

  StepResult r;
  if (real_logits > 0) {
    d_out_tokens_.copy_to_host(h_out_tokens_.data(), real_logits, stream_);
    d_out_logprobs_.copy_to_host(h_out_logprobs_.data(), real_logits, stream_);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  // Map sampled rows back to scheduled sequences (same order as prepare()).
  r.tokens.assign(num_seqs, -1);
  r.logprobs.assign(num_seqs, 0.f);
  int nl = 0;
  for (int i = 0; i < num_seqs; ++i) {
    const auto& s = sched.scheduled[i];
    if (s.seq->num_computed_tokens + s.num_new_tokens == s.seq->num_tokens()) {
      r.tokens[i] = h_out_tokens_[nl];
      r.logprobs[i] = h_out_logprobs_[nl];
      ++nl;
    }
  }
  return r;
}

}  // namespace minivllm
