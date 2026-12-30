// DeepSeek-V3 architecture (DeepseekV3ForCausalLM), as used by
// moonshotai/Moonlight-16B-A3B. Two ideas differ from the Granite model:
//
// 1) Multi-head Latent Attention (MLA). Each token is compressed to a
//    576-element latent row [c_kv (512) | k_pe (64)] and only that row is
//    cached: 27 layers x 576 x 2 bytes = 30 KB per token, versus 270 KB if
//    the same 16 heads cached a 192-wide K and a 128-wide V. Attention runs in
//    the "absorbed" form directly on the latent rows (see kernels/mla.cu):
//
//      h = RMSNorm(x)
//      [q | kv] = h @ [Wq ; Wkv_a]^T             one fused GEMM
//      q_nope, q_pe = split(q per head, 128/64)    kv -> c_kv (512), k_pe (64)
//      RoPE(q_pe), RoPE(k_pe)                      interleaved pairs
//      cache <- [RMSNorm(c_kv) | k_pe]
//      q_lat[h] = W_UK[h]^T q_nope[h]              batched GEMM over heads
//      o_lat[h] = softmax([q_lat|q_pe] . cache / sqrt(192)) @ cache[:, :512]
//      o[h]     = W_UV[h] o_lat[h]                 batched GEMM over heads
//      x += o @ Wo^T
//
// 2) DeepSeekMoE. Layers [0, first_k_dense_replace) use a plain SwiGLU MLP.
//    Later layers use 64 small routed experts (top-6, sigmoid router with a
//    selection bias, weights renormalised and scaled by 2.446) plus 2 shared
//    experts that every token goes through (fused into one wider MLP).
#pragma once

#include <vector>

#include "common/cuda_utils.h"
#include "model/config.h"
#include "model/model.h"

namespace minivllm {

class DeepseekV3Model : public Model {
 public:
  DeepseekV3Model(const ModelConfig& config, const WeightLoader& weights);
  ~DeepseekV3Model() override;

  void allocate_workspace(int max_tokens, int max_logit_rows, int max_model_len) override;
  void forward(const ForwardBatch& batch, KVCache& cache, float* logits, cudaStream_t stream) override;
  KVCacheSpec kv_cache_spec() const override {
    return {cfg_.kv_lora_rank + cfg_.qk_rope_head_dim, 0};
  }
  const ModelConfig& config() const override { return cfg_; }
  size_t weight_bytes() const override { return weight_bytes_; }

 private:
  struct Layer {
    bf16* ln1 = nullptr;        // [H]
    bf16* ln2 = nullptr;        // [H]
    bf16* w_qkv_a = nullptr;    // [nh*(nope+rope) + lora + rope, H]  q_proj ; kv_a_proj_with_mqa
    bf16* kv_a_norm = nullptr;  // [lora]
    bf16* w_uk_t = nullptr;     // [nh, lora, nope]   W_UK transposed per head (from kv_b_proj)
    bf16* w_kv_b = nullptr;     // [nh*(nope+v), lora] kv_b_proj; W_UV[h] = rows h*(nope+v)+nope ..
    bf16* wo = nullptr;         // [H, nh*v]
    // Feed-forward: either dense (router == nullptr) or MoE with shared experts.
    bf16* w_gate_up = nullptr;  // dense or shared experts: [2*I, H]  gate rows, then up rows
    bf16* w_down = nullptr;     //                          [H, I]
    int ffn_dim = 0;            // I of the dense/shared MLP above
    bf16* router = nullptr;     // [E, H]
    bf16* router_bias = nullptr;  // [E]  e_score_correction_bias
    bf16* w_in = nullptr;       // [E, 2*I_moe, H]  routed experts, gate and up stacked
    bf16* w_out = nullptr;      // [E, H, I_moe]
  };

  bf16* alloc(size_t elems);
  void mlp(const bf16* w_gate_up, const bf16* w_down, int I, const bf16* in, bf16* out, int T,
           cudaStream_t s);
  void moe(const Layer& layer, const bf16* in, bf16* out, int T, cudaStream_t s);
  void attention(const Layer& layer, int l, const ForwardBatch& b, KVCache& cache, bf16* out,
                 cudaStream_t s);

  ModelConfig cfg_;
  bf16* embed_ = nullptr;     // [V, H]
  bf16* final_norm_ = nullptr;
  bf16* lm_head_ = nullptr;   // [V, H]
  std::vector<Layer> layers_;
  std::vector<void*> owned_;
  size_t weight_bytes_ = 0;

  // Workspace
  int max_tokens_ = 0;
  DeviceBuffer<bf16> x_, h_, tmp_, shared_, last_;
  DeviceBuffer<bf16> qkv_a_, q_mla_, o_lat_, attn_;
  DeviceBuffer<bf16> mlp_mid_, mlp_act_;
  DeviceBuffer<float> router_logits_, topk_w_;
  DeviceBuffer<int> topk_ids_, sorted_ids_, pos_of_, tile_expert_;
  DeviceBuffer<bf16> moe_in_, moe_mid_, moe_act_, moe_out_;
  DeviceBuffer<float> split_out_, split_ml_;
  int max_splits_ = 0;
  int max_split_tokens_ = 0;
};

}  // namespace minivllm
