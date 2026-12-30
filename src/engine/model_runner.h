// ModelRunner: owns the model, the KV cache and all device-side input buffers.
// Each step it flattens the scheduler's decision into GPU tensors
// (token ids, positions, cache slots, block tables, ...), runs the forward
// pass and samples one token for every sequence that reached its last token.
#pragma once

#include <map>
#include <memory>
#include <vector>

#include "common/cuda_utils.h"
#include "engine/scheduler.h"
#include "model/config.h"
#include "model/model.h"

namespace minivllm {

class WeightLoader;

struct RunnerConfig {
  int max_num_seqs = 64;
  int max_num_batched_tokens = 2048;
  int max_model_len = 4096;
  int block_size = 16;
  int num_kv_blocks = 0;               // 0 => size from free memory
  float kv_cache_memory_fraction = 0.5f;  // of currently free device memory
  bool use_cuda_graphs = true;         // capture decode steps as CUDA graphs
};

struct StepResult {
  std::vector<int> tokens;      // per scheduled seq; -1 if it did not sample
  std::vector<float> logprobs;  // logprob of the sampled token
};

class ModelRunner {
 public:
  ModelRunner(const ModelConfig& cfg, const WeightLoader& weights, const RunnerConfig& rc);
  ~ModelRunner();

  int num_kv_blocks() const { return cache_.num_blocks; }
  StepResult execute(const SchedulerOutput& sched);

 private:
  // Fill pinned host staging buffers from the scheduler output. Returns T.
  int prepare(const SchedulerOutput& sched, int padded_seqs);
  void upload(int T, int num_seqs);
  void run_forward_and_sample(int T, int num_seqs, int num_logits, int max_context);
  void capture_graphs();

  ModelConfig cfg_;
  RunnerConfig rc_;
  std::unique_ptr<Model> model_;
  KVCache cache_;
  cudaStream_t stream_ = nullptr;
  int max_blocks_per_seq_ = 0;

  // Host staging (pinned) + device copies of the per-step inputs.
  PinnedBuffer<int> h_ints_;
  PinnedBuffer<float> h_floats_;
  PinnedBuffer<uint64_t> h_random_;
  PinnedBuffer<int> h_out_tokens_;
  PinnedBuffer<float> h_out_logprobs_;
  DeviceBuffer<int> d_ints_;
  DeviceBuffer<float> d_floats_;
  DeviceBuffer<uint64_t> d_random_;
  DeviceBuffer<int> d_out_tokens_;
  DeviceBuffer<float> d_out_logprobs_;
  DeviceBuffer<float> d_logits_;

  // Offsets of each logical array inside the packed int/float buffers.
  size_t o_tokens_, o_pos_, o_slots_, o_tseq_, o_lrows_, o_topk_, o_btab_, ints_size_;
  size_t o_temp_, o_topp_, floats_size_;
  int num_logits_ = 0;
  int max_context_ = 0;

  // CUDA graphs for pure-decode batches, keyed by padded batch size.
  std::map<int, cudaGraphExec_t> graphs_;
};

}  // namespace minivllm
