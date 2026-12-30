// Model hyper-parameters, read from a HuggingFace-style config.json.
#pragma once

#include <string>
#include <vector>

namespace minivllm {

struct ModelConfig {
  std::string model_type;      // "granitemoe" or "deepseek_v3"
  int vocab_size = 0;
  int hidden_size = 0;         // d_model
  int intermediate_size = 0;   // FFN width (Granite: per expert; DeepSeek: dense layers)
  int num_layers = 0;
  int num_heads = 0;           // query heads
  int num_kv_heads = 0;        // key/value heads (GQA when < num_heads)
  int head_dim = 0;            // hidden_size / num_heads unless overridden
  int num_experts = 0;         // experts per MoE layer
  int num_experts_per_tok = 0; // top-k routing
  int max_position_embeddings = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  bool tie_word_embeddings = false;
  int bos_token_id = -1;
  int eos_token_id = -1;

  // Granite's "muP-style" scalars. For standard Llama/Mixtral-like models
  // these take the neutral values below.
  float embedding_multiplier = 1.0f;  // scales token embeddings
  float attention_multiplier = 0.0f;  // softmax scale; 0 => 1/sqrt(head_dim)
  float residual_multiplier = 1.0f;   // scales each block's output before the residual add
  float logits_scaling = 1.0f;        // logits are divided by this

  // DeepSeek-V3 family (Moonlight). Multi-head Latent Attention (MLA) caches
  // one compressed latent vector per token instead of per-head K and V:
  //   q  = x Wq                      -> per head [q_nope (128) | q_pe (64)]
  //   kv = x Wkv_a                   -> [c_kv (kv_lora_rank=512) | k_pe (64)]
  //   k_nope, v = RMSNorm(c_kv) Wkv_b (per head 128 + 128)
  int q_lora_rank = 0;          // 0 => plain q_proj (no low-rank query)
  int kv_lora_rank = 0;
  int qk_nope_head_dim = 0;
  int qk_rope_head_dim = 0;
  int v_head_dim = 0;
  // DeepSeek MoE: a few dense layers first, then routed + shared experts.
  int first_k_dense_replace = 0;  // layers [0, k) use a dense MLP
  int moe_intermediate_size = 0;  // per routed expert
  int n_shared_experts = 0;       // shared experts (always active), fused into one MLP
  std::string scoring_func = "softmax";  // "softmax" or "sigmoid"
  std::string topk_method = "greedy";    // "noaux_tc" adds a per-expert selection bias
  int n_group = 1, topk_group = 1;
  bool norm_topk_prob = true;
  float routed_scaling_factor = 1.0f;
  // Every token id that ends generation (tokenizer EOS plus generation_config's list).
  std::vector<int> eos_token_ids;

  bool is_mla() const { return kv_lora_rank > 0; }

  float attn_scale() const {
    if (is_mla()) return 1.0f / __builtin_sqrtf((float)(qk_nope_head_dim + qk_rope_head_dim));
    return attention_multiplier > 0.0f ? attention_multiplier : 1.0f / __builtin_sqrtf(head_dim);
  }

  static ModelConfig from_file(const std::string& path);
  std::string summary() const;
};

}  // namespace minivllm
