// The interface between the engine and a model architecture.
//
// The engine (scheduler, block manager, model runner) never looks inside a
// model: it hands over a flattened batch of tokens plus the paged-KV metadata
// and gets logits back. Each architecture only has to say how many cache
// elements one token needs per layer and implement forward().
//
//   GraniteMoeModel  - Llama-style GQA attention (separate K and V rows)
//   DeepseekV3Model  - Multi-head Latent Attention (one latent row, no V)
#pragma once

#include <memory>
#include <vector>

#include "common/cuda_utils.h"
#include "model/config.h"

namespace minivllm {

class WeightLoader;

// How much KV cache one token occupies in one layer, in bf16 elements.
// Standard attention: k = v = n_kv_heads * head_dim.
// MLA: k = kv_lora_rank + qk_rope_head_dim (the compressed latent), v = 0.
struct KVCacheSpec {
  int k_elems_per_token = 0;
  int v_elems_per_token = 0;
};

// The paged KV cache: per layer, a K pool and (optionally) a V pool, each laid
// out as [num_blocks, block_size, elems_per_token] bf16. A token's "slot" is
// block * block_size + offset, so its row starts at slot * elems_per_token.
struct KVCache {
  int num_blocks = 0;
  int block_size = 0;
  KVCacheSpec spec;
  std::vector<DeviceBuffer<bf16>> k, v;  // v is empty when spec.v_elems_per_token == 0

  static size_t bytes_per_block(const KVCacheSpec& spec, int num_layers, int block_size) {
    return (size_t)num_layers * block_size * (spec.k_elems_per_token + spec.v_elems_per_token) *
           sizeof(bf16);
  }
};

// Everything the model needs to run one step, already on the device.
struct ForwardBatch {
  int T = 0;                       // tokens in this step (all sequences concatenated)
  const int* token_ids = nullptr;  // [T]
  const int* positions = nullptr;  // [T]
  const int* slot_mapping = nullptr;  // [T] cache slot for each token's K/V (-1: don't store)
  const int* token_seq = nullptr;  // [T] index of the token's sequence in block_tables
  const int* block_tables = nullptr;  // [num_seqs, max_blocks_per_seq]
  int max_blocks_per_seq = 0;
  int max_context = 0;             // max over tokens of positions+1
  int num_logits = 0;              // how many rows need logits
  const int* logits_rows = nullptr;  // [num_logits] which token rows
};

class Model {
 public:
  virtual ~Model() = default;

  // Size all activation buffers for the largest batch the engine will build.
  virtual void allocate_workspace(int max_tokens, int max_logit_rows, int max_model_len) = 0;

  // Runs the transformer and writes fp32 logits [num_logits, vocab] to `logits`.
  virtual void forward(const ForwardBatch& batch, KVCache& cache, float* logits,
                       cudaStream_t stream) = 0;

  virtual KVCacheSpec kv_cache_spec() const = 0;
  virtual const ModelConfig& config() const = 0;
  virtual size_t weight_bytes() const = 0;
};

// Picks the implementation from config.model_type.
std::unique_ptr<Model> create_model(const ModelConfig& config, const WeightLoader& weights);

}  // namespace minivllm
