#include "model/deepseek_v3.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "common/logging.h"
#include "kernels/kernels.h"
#include "model/moe_util.h"
#include "model/safetensors.h"

namespace minivllm {

namespace k = kernels;

bf16* DeepseekV3Model::alloc(size_t elems) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, elems * sizeof(bf16)));
  owned_.push_back(p);
  weight_bytes_ += elems * sizeof(bf16);
  return static_cast<bf16*>(p);
}

DeepseekV3Model::DeepseekV3Model(const ModelConfig& c, const WeightLoader& w) : cfg_(c) {
  if (c.q_lora_rank != 0)
    throw std::runtime_error("deepseek_v3: low-rank queries (q_lora_rank) are not implemented");
  if (c.scoring_func != "sigmoid" || c.n_group != 1 || c.topk_group != 1)
    throw std::runtime_error("deepseek_v3: only sigmoid routing with n_group = 1 is implemented");
  if (c.qk_nope_head_dim != c.v_head_dim)
    throw std::runtime_error("deepseek_v3: expects qk_nope_head_dim == v_head_dim");

  const int64_t H = c.hidden_size, V = c.vocab_size, nh = c.num_heads;
  const int64_t nope = c.qk_nope_head_dim, rope = c.qk_rope_head_dim, vd = c.v_head_dim;
  const int64_t lora = c.kv_lora_rank, E = c.num_experts, Im = c.moe_intermediate_size;
  const int64_t q_dim = nh * (nope + rope);

  // Upload a tensor into a fresh buffer, or into `dst` at an offset.
  auto up = [&](const std::string& name, std::vector<int64_t> shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    bf16* p = alloc(n);
    w.upload_to(name, "BF16", shape, p);
    return p;
  };
  auto up_into = [&](const std::string& name, std::vector<int64_t> shape, bf16* dst) {
    w.upload_to(name, "BF16", shape, dst);
  };

  embed_ = up("model.embed_tokens.weight", {V, H});
  final_norm_ = up("model.norm.weight", {H});
  lm_head_ = c.tie_word_embeddings ? embed_ : up("lm_head.weight", {V, H});

  layers_.resize(c.num_layers);
  std::vector<bf16> host_t(nh * lora * nope);
  for (int l = 0; l < c.num_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    Layer& L = layers_[l];
    L.ln1 = up(p + "input_layernorm.weight", {H});
    L.ln2 = up(p + "post_attention_layernorm.weight", {H});

    // ---- attention
    L.w_qkv_a = alloc((q_dim + lora + rope) * H);
    up_into(p + "self_attn.q_proj.weight", {q_dim, H}, L.w_qkv_a);
    up_into(p + "self_attn.kv_a_proj_with_mqa.weight", {lora + rope, H}, L.w_qkv_a + q_dim * H);
    L.kv_a_norm = up(p + "self_attn.kv_a_layernorm.weight", {lora});
    L.w_kv_b = up(p + "self_attn.kv_b_proj.weight", {nh * (nope + vd), lora});
    L.wo = up(p + "self_attn.o_proj.weight", {H, nh * vd});
    // W_UK[h] = kv_b rows [h*(nope+vd), h*(nope+vd)+nope): [nope, lora]. The
    // absorbed query needs W_UK[h]^T q_nope, i.e. a GEMM whose B operand is
    // W_UK[h]^T stored as [lora, nope]. Transpose once at load, on the host.
    {
      const TensorInfo& kvb = w.get(p + "self_attn.kv_b_proj.weight");
      const bf16* src = reinterpret_cast<const bf16*>(kvb.data);
      for (int64_t h = 0; h < nh; ++h)
        for (int64_t d = 0; d < nope; ++d)
          for (int64_t r = 0; r < lora; ++r)
            host_t[(h * lora + r) * nope + d] = src[(h * (nope + vd) + d) * lora + r];
      L.w_uk_t = alloc(nh * lora * nope);
      CUDA_CHECK(cudaMemcpy(L.w_uk_t, host_t.data(), host_t.size() * sizeof(bf16),
                            cudaMemcpyHostToDevice));
    }

    // ---- feed-forward
    const bool dense = l < c.first_k_dense_replace;
    const std::string f = p + "mlp.";
    const std::string mlp_prefix = dense ? f : f + "shared_experts.";
    L.ffn_dim = dense ? c.intermediate_size : c.moe_intermediate_size * c.n_shared_experts;
    if (L.ffn_dim > 0) {
      const int64_t I = L.ffn_dim;
      L.w_gate_up = alloc(2 * I * H);
      up_into(mlp_prefix + "gate_proj.weight", {I, H}, L.w_gate_up);
      up_into(mlp_prefix + "up_proj.weight", {I, H}, L.w_gate_up + I * H);
      L.w_down = up(mlp_prefix + "down_proj.weight", {H, I});
    }
    if (!dense) {
      L.router = up(f + "gate.weight", {E, H});
      if (w.has(f + "gate.e_score_correction_bias"))
        L.router_bias = up(f + "gate.e_score_correction_bias", {E});
      // Stack the experts so the grouped GEMM sees [E, 2*Im, H] and [E, H, Im].
      L.w_in = alloc(E * 2 * Im * H);
      L.w_out = alloc(E * H * Im);
      for (int64_t e = 0; e < E; ++e) {
        const std::string ep = f + "experts." + std::to_string(e) + ".";
        up_into(ep + "gate_proj.weight", {Im, H}, L.w_in + e * 2 * Im * H);
        up_into(ep + "up_proj.weight", {Im, H}, L.w_in + e * 2 * Im * H + Im * H);
        up_into(ep + "down_proj.weight", {H, Im}, L.w_out + e * H * Im);
      }
    }
  }
  log_info("loaded %.2f GB of weights (%s)", weight_bytes_ / 1e9, c.summary().c_str());
}

DeepseekV3Model::~DeepseekV3Model() {
  for (void* p : owned_) cudaFree(p);
}

void DeepseekV3Model::allocate_workspace(int max_tokens, int max_logit_rows, int max_model_len) {
  const ModelConfig& c = cfg_;
  max_tokens_ = max_tokens;
  const size_t T = max_tokens, H = c.hidden_size, nh = c.num_heads;
  const size_t lat = c.kv_lora_rank, row = lat + c.qk_rope_head_dim;
  const size_t q_dim = nh * (c.qk_nope_head_dim + c.qk_rope_head_dim);
  x_.allocate(T * H);
  h_.allocate(T * H);
  tmp_.allocate(T * H);
  shared_.allocate(T * H);
  last_.allocate((size_t)max_logit_rows * H);
  qkv_a_.allocate(T * (q_dim + row));
  q_mla_.allocate(T * nh * row);
  o_lat_.allocate(T * nh * lat);
  attn_.allocate(T * nh * c.v_head_dim);

  size_t ffn = 0;
  for (const Layer& L : layers_) ffn = std::max(ffn, (size_t)L.ffn_dim);
  mlp_mid_.allocate(T * 2 * ffn);
  mlp_act_.allocate(T * ffn);

  const int E = c.num_experts, K = c.num_experts_per_tok, Im = c.moe_intermediate_size;
  router_logits_.allocate(T * E);
  topk_ids_.allocate(T * K);
  topk_w_.allocate(T * K);
  pos_of_.allocate(T * K);
  size_t cap = 0;
  for (int bm : {16, 64, 128}) cap = std::max(cap, (size_t)moe_capacity(max_tokens, K, E, bm));
  sorted_ids_.allocate(cap);
  tile_expert_.allocate(cap / 16);
  moe_in_.allocate(cap * H);
  moe_mid_.allocate(cap * 2 * Im);
  moe_act_.allocate(cap * Im);
  moe_out_.allocate(cap * H);

  // Split-KV workspace for decode-sized batches (see kernels::mla_attention).
  max_splits_ = std::max(1, std::min(64, (max_model_len + 31) / 32));
  max_split_tokens_ = std::min(16, max_tokens);
  split_out_.allocate((size_t)max_split_tokens_ * nh * max_splits_ * lat);
  split_ml_.allocate((size_t)max_split_tokens_ * nh * max_splits_ * 2);
}

// out = down( silu(gate(in)) * up(in) )
void DeepseekV3Model::mlp(const bf16* w_gate_up, const bf16* w_down, int I, const bf16* in,
                          bf16* out, int T, cudaStream_t s) {
  const int H = cfg_.hidden_size;
  k::gemm(in, w_gate_up, mlp_mid_.data(), T, 2 * I, H, 1.f, s);
  k::silu_and_mul(mlp_mid_.data(), mlp_act_.data(), T, I, s);
  k::gemm(mlp_act_.data(), w_down, out, T, H, I, 1.f, s);
}

void DeepseekV3Model::moe(const Layer& L, const bf16* in, bf16* out, int T, cudaStream_t s) {
  const ModelConfig& c = cfg_;
  const int E = c.num_experts, K = c.num_experts_per_tok, H = c.hidden_size,
            I = c.moe_intermediate_size;
  // Shared experts: a plain MLP every token goes through.
  const bf16* shared = nullptr;
  if (L.w_gate_up) {
    mlp(L.w_gate_up, L.w_down, L.ffn_dim, in, shared_.data(), T, s);
    shared = shared_.data();
  }
  // Routed experts: route, group by expert, two grouped GEMMs, combine.
  k::gemm(in, L.router, router_logits_.data(), T, E, H, 1.f, s);
  k::moe_topk_sigmoid(router_logits_.data(), L.router_bias, T, E, K, c.norm_topk_prob,
                      c.routed_scaling_factor, topk_ids_.data(), topk_w_.data(), s);
  const int bm = moe_block_m(T, K, E);
  const int cap = moe_capacity(T, K, E, bm);
  k::moe_align(topk_ids_.data(), T, K, E, bm, sorted_ids_.data(), pos_of_.data(),
               tile_expert_.data(), cap, s);
  k::moe_permute(in, sorted_ids_.data(), moe_in_.data(), cap, K, H, s);
  k::grouped_gemm(moe_in_.data(), L.w_in, moe_mid_.data(), cap, 2 * I, H, tile_expert_.data(), sorted_ids_.data(), bm, T, s);
  k::silu_and_mul(moe_mid_.data(), moe_act_.data(), cap, I, s);
  k::grouped_gemm(moe_act_.data(), L.w_out, moe_out_.data(), cap, H, I, tile_expert_.data(), sorted_ids_.data(), bm, T, s);
  k::moe_unpermute(moe_out_.data(), pos_of_.data(), topk_w_.data(), out, T, K, H, s, shared);
}

void DeepseekV3Model::attention(const Layer& L, int l, const ForwardBatch& b, KVCache& cache,
                                bf16* out, cudaStream_t s) {
  const ModelConfig& c = cfg_;
  const int T = b.T, H = c.hidden_size, nh = c.num_heads;
  const int nope = c.qk_nope_head_dim, rope = c.qk_rope_head_dim, vd = c.v_head_dim;
  const int lat = c.kv_lora_rank, row = lat + rope;
  const int qh = nope + rope;          // per-head query width (192)
  const int q_dim = nh * qh;
  const int qkv_dim = q_dim + row;
  bf16* qkv = qkv_a_.data();           // [T, q_dim + row]
  bf16* kv = qkv + q_dim;              // [c_kv | k_pe] of each token, row stride qkv_dim

  // 1) projections: q for all heads and the latent kv, in one GEMM
  k::gemm(h_.data(), L.w_qkv_a, qkv, T, qkv_dim, H, 1.f, s);
  // 2) rotary embedding on k_pe (shared by all heads), in place
  k::rope_interleaved(kv + lat, qkv_dim, 0, kv + lat, qkv_dim, 0, 1, rope, b.positions, T,
                      c.rope_theta, s);
  // 3) cache the normalised latent + k_pe
  k::mla_cache_latent(kv, qkv_dim, L.kv_a_norm, c.rms_norm_eps, cache.k[l].data(),
                      b.slot_mapping, T, lat, rope, s);
  // 4) absorbed query: q_mla[t,h] = [ W_UK[h]^T q_nope[t,h] | RoPE(q_pe[t,h]) ]
  bf16* q_mla = q_mla_.data();
  k::gemm_strided_batched(qkv, qkv_dim, qh, L.w_uk_t, (long long)lat * nope, q_mla, nh * row, row,
                          T, lat, nope, nh, 1.f, s);
  k::rope_interleaved(qkv + nope, qkv_dim, qh, q_mla + lat, nh * row, row, nh, rope, b.positions,
                      T, c.rope_theta, s);
  // 5) attention over the cached latent rows
  k::MlaAttentionParams ap{};
  ap.out = o_lat_.data();
  ap.q = q_mla;
  ap.q_stride = nh * row;
  ap.cache = cache.k[l].data();
  ap.block_tables = b.block_tables;
  ap.max_blocks_per_seq = b.max_blocks_per_seq;
  ap.token_seq = b.token_seq;
  ap.positions = b.positions;
  ap.T = T;
  ap.n_heads = nh;
  ap.kv_lora_rank = lat;
  ap.rope_dim = rope;
  ap.block_size = cache.block_size;
  ap.scale = c.attn_scale();
  ap.max_context = b.max_context;
  if (T <= max_split_tokens_) {
    ap.split_out = split_out_.data();
    ap.split_ml = split_ml_.data();
    ap.max_splits = max_splits_;
    ap.max_split_tokens = max_split_tokens_;
  }
  k::mla_attention(ap, s);
  // 6) back to per-head values: attn[t,h] = W_UV[h] o_lat[t,h]
  k::gemm_strided_batched(o_lat_.data(), nh * lat, lat, L.w_kv_b + (size_t)nope * lat,
                          (long long)(nope + vd) * lat, attn_.data(), nh * vd, vd, T, vd, lat, nh,
                          1.f, s);
  // 7) output projection
  k::gemm(attn_.data(), L.wo, out, T, H, nh * vd, 1.f, s);
}

void DeepseekV3Model::forward(const ForwardBatch& b, KVCache& cache, float* logits,
                              cudaStream_t s) {
  const ModelConfig& c = cfg_;
  const int T = b.T, H = c.hidden_size;
  if (T > max_tokens_) throw std::runtime_error("batch larger than workspace");
  bf16* x = x_.data();
  bf16* h = h_.data();

  k::embedding(b.token_ids, embed_, x, T, H, 1.f, s);
  k::rmsnorm(x, layers_[0].ln1, h, T, H, c.rms_norm_eps, s);
  for (int l = 0; l < c.num_layers; ++l) {
    const Layer& L = layers_[l];
    attention(L, l, b, cache, tmp_.data(), s);
    k::add_rmsnorm(x, tmp_.data(), 1.f, L.ln2, h, T, H, c.rms_norm_eps, s);
    if (L.router) moe(L, h, tmp_.data(), T, s);
    else mlp(L.w_gate_up, L.w_down, L.ffn_dim, h, tmp_.data(), T, s);
    if (l + 1 < c.num_layers) {
      k::add_rmsnorm(x, tmp_.data(), 1.f, layers_[l + 1].ln1, h, T, H, c.rms_norm_eps, s);
    } else {
      k::add_scaled(x, tmp_.data(), 1.f, (int64_t)T * H, s);
    }
  }
  if (b.num_logits == 0) return;
  k::gather_rows(x, b.logits_rows, last_.data(), b.num_logits, H, s);
  k::rmsnorm(last_.data(), final_norm_, h, b.num_logits, H, c.rms_norm_eps, s);
  k::gemm(h, lm_head_, logits, b.num_logits, c.vocab_size, H, 1.f, s);
}

}  // namespace minivllm
