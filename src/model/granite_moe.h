// Granite-MoE (GraniteMoeForCausalLM) forward pass.
//
// Architecture (per layer):
//     h = RMSNorm(x)
//     q,k,v = h @ Wqkv^T ; RoPE(q,k) ; write k,v to paged cache
//     a = PagedAttention(q, cache) ; x = x + residual_multiplier * (a @ Wo^T)
//     h = RMSNorm(x)
//     x = x + residual_multiplier * MoE(h)      (top-k of E SwiGLU experts)
// then logits = (RMSNorm(x) @ E^T) / logits_scaling with tied embeddings E.
//
// Standard Llama/Mixtral-style models are the same with all multipliers = 1.
#pragma once

#include <memory>
#include <vector>

#include "common/cuda_utils.h"
#include "model/config.h"
#include "model/model.h"

namespace minivllm {

class GraniteMoeModel : public Model {
 public:
  GraniteMoeModel(const ModelConfig& config, const WeightLoader& weights);
  ~GraniteMoeModel() override;

  void allocate_workspace(int max_tokens, int max_logit_rows, int max_model_len) override;
  void forward(const ForwardBatch& batch, KVCache& cache, float* logits, cudaStream_t stream) override;
  KVCacheSpec kv_cache_spec() const override {
    int n = cfg_.num_kv_heads * cfg_.head_dim;
    return {n, n};
  }
  const ModelConfig& config() const override { return cfg_; }
  size_t weight_bytes() const override { return weight_bytes_; }

 private:
  struct Layer {
    bf16* ln1 = nullptr;      // [H]
    bf16* ln2 = nullptr;      // [H]
    bf16* wqkv = nullptr;     // [(nh + 2*nkv) * hd, H]   q, k, v fused into one GEMM
    bf16* wo = nullptr;       // [H, nh * hd]
    bf16* router = nullptr;   // [E, H]
    bf16* w_in = nullptr;     // [E, 2*I, H]  gate and up projections, stacked
    bf16* w_out = nullptr;    // [E, H, I]
  };

  void moe(const Layer& layer, const bf16* in, bf16* out, int T, cudaStream_t s);

  ModelConfig cfg_;
  bf16* embed_ = nullptr;     // [V, H]
  bf16* final_norm_ = nullptr;
  bf16* lm_head_ = nullptr;   // == embed_ when tied
  std::vector<Layer> layers_;
  std::vector<void*> owned_;  // every device allocation we must free
  size_t weight_bytes_ = 0;

  // Workspace (activations), sized by allocate_workspace.
  int max_tokens_ = 0;
  DeviceBuffer<bf16> x_, h_, qkv_, attn_, tmp_, last_;
  DeviceBuffer<float> router_logits_, topk_w_;
  DeviceBuffer<int> topk_ids_, sorted_ids_, pos_of_, tile_expert_;
  DeviceBuffer<bf16> moe_in_, moe_mid_, moe_act_, moe_out_;
  DeviceBuffer<float> split_out_, split_ml_;
  int max_splits_ = 0;
  int max_split_tokens_ = 64;
};

}  // namespace minivllm
