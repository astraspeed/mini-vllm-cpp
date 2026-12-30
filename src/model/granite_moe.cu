#include "model/granite_moe.h"

#include <algorithm>
#include <stdexcept>

#include "common/logging.h"
#include "kernels/kernels.h"
#include "model/moe_util.h"
#include "model/safetensors.h"

namespace minivllm {

namespace k = kernels;

GraniteMoeModel::GraniteMoeModel(const ModelConfig& c, const WeightLoader& w) : cfg_(c) {
  const int64_t H = c.hidden_size, V = c.vocab_size, E = c.num_experts, I = c.intermediate_size;
  const int64_t q_dim = (int64_t)c.num_heads * c.head_dim;
  const int64_t kv_dim = (int64_t)c.num_kv_heads * c.head_dim;

  auto up = [&](const std::string& name, std::vector<int64_t> shape) {
    bf16* p = static_cast<bf16*>(w.upload(name, "BF16", shape));
    owned_.push_back(p);
    weight_bytes_ += w.get(name).nbytes;
    return p;
  };

  embed_ = up("model.embed_tokens.weight", {V, H});
  final_norm_ = up("model.norm.weight", {H});
  if (c.tie_word_embeddings || !w.has("lm_head.weight")) lm_head_ = embed_;
  else lm_head_ = up("lm_head.weight", {V, H});

  layers_.resize(c.num_layers);
  for (int l = 0; l < c.num_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    Layer& L = layers_[l];
    L.ln1 = up(p + "input_layernorm.weight", {H});
    L.ln2 = up(p + "post_attention_layernorm.weight", {H});
    L.wo = up(p + "self_attn.o_proj.weight", {H, q_dim});

    // Fuse Wq, Wk, Wv into one [q+k+v, H] matrix so one GEMM produces all
    // three. Row-major [out, in] matrices concatenate along `out` by simply
    // placing them one after another in memory.
    bf16* q = up(p + "self_attn.q_proj.weight", {q_dim, H});
    bf16* kk = up(p + "self_attn.k_proj.weight", {kv_dim, H});
    bf16* v = up(p + "self_attn.v_proj.weight", {kv_dim, H});
    CUDA_CHECK(cudaMalloc(&L.wqkv, (q_dim + 2 * kv_dim) * H * sizeof(bf16)));
    CUDA_CHECK(cudaMemcpy(L.wqkv, q, q_dim * H * sizeof(bf16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(L.wqkv + q_dim * H, kk, kv_dim * H * sizeof(bf16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(L.wqkv + (q_dim + kv_dim) * H, v, kv_dim * H * sizeof(bf16), cudaMemcpyDeviceToDevice));
    for (bf16* ptr : {q, kk, v}) {  // the separate copies are no longer needed
      cudaFree(ptr);
      owned_.erase(std::find(owned_.begin(), owned_.end(), (void*)ptr));
    }
    owned_.push_back(L.wqkv);

    L.router = up(p + "block_sparse_moe.router.layer.weight", {E, H});
    L.w_in = up(p + "block_sparse_moe.input_linear.weight", {E, 2 * I, H});
    L.w_out = up(p + "block_sparse_moe.output_linear.weight", {E, H, I});
  }
  log_info("loaded %.2f GB of weights (%s)", weight_bytes_ / 1e9, c.summary().c_str());
}

GraniteMoeModel::~GraniteMoeModel() {
  for (void* p : owned_) cudaFree(p);
}

void GraniteMoeModel::allocate_workspace(int max_tokens, int max_logit_rows, int max_model_len) {
  const ModelConfig& c = cfg_;
  max_tokens_ = max_tokens;
  const size_t T = max_tokens, H = c.hidden_size;
  const size_t qkv_dim = (size_t)(c.num_heads + 2 * c.num_kv_heads) * c.head_dim;
  x_.allocate(T * H);
  h_.allocate(T * H);
  tmp_.allocate(T * H);
  qkv_.allocate(T * qkv_dim);
  attn_.allocate(T * c.num_heads * c.head_dim);
  last_.allocate((size_t)max_logit_rows * H);
  router_logits_.allocate(T * c.num_experts);
  topk_ids_.allocate(T * c.num_experts_per_tok);
  topk_w_.allocate(T * c.num_experts_per_tok);
  pos_of_.allocate(T * c.num_experts_per_tok);

  // Capacity is largest for the largest tile height.
  size_t cap = 0;
  for (int bm : {16, 64, 128}) cap = std::max(cap, (size_t)moe_capacity(max_tokens, c.num_experts_per_tok, c.num_experts, bm));
  sorted_ids_.allocate(cap);
  tile_expert_.allocate(cap / 16);
  moe_in_.allocate(cap * H);
  moe_mid_.allocate(cap * 2 * c.intermediate_size);
  moe_act_.allocate(cap * c.intermediate_size);
  moe_out_.allocate(cap * H);

  max_splits_ = (max_model_len + 255) / 256;
  max_split_tokens_ = std::min(64, max_tokens);
  split_out_.allocate((size_t)max_split_tokens_ * c.num_heads * max_splits_ * c.head_dim);
  split_ml_.allocate((size_t)max_split_tokens_ * c.num_heads * max_splits_ * 2);
}

void GraniteMoeModel::moe(const Layer& L, const bf16* in, bf16* out, int T, cudaStream_t s) {
  const ModelConfig& c = cfg_;
  const int E = c.num_experts, K = c.num_experts_per_tok, H = c.hidden_size,
            I = c.intermediate_size;
  // 1) route
  k::gemm(in, L.router, router_logits_.data(), T, E, H, 1.f, s);
  k::moe_topk(router_logits_.data(), T, E, K, /*renormalize=*/true, topk_ids_.data(),
              topk_w_.data(), s);
  // 2) group (token, slot) pairs by expert
  const int bm = moe_block_m(T, K, E);
  const int cap = moe_capacity(T, K, E, bm);
  k::moe_align(topk_ids_.data(), T, K, E, bm, sorted_ids_.data(), pos_of_.data(),
               tile_expert_.data(), cap, s);
  k::moe_permute(in, sorted_ids_.data(), moe_in_.data(), cap, K, H, s);
  // 3) expert MLPs as two grouped GEMMs with SwiGLU in between
  k::grouped_gemm(moe_in_.data(), L.w_in, moe_mid_.data(), cap, 2 * I, H, tile_expert_.data(), sorted_ids_.data(), bm, T, s);
  k::silu_and_mul(moe_mid_.data(), moe_act_.data(), cap, I, s);
  k::grouped_gemm(moe_act_.data(), L.w_out, moe_out_.data(), cap, H, I, tile_expert_.data(), sorted_ids_.data(), bm, T, s);
  // 4) weighted sum of each token's k expert outputs
  k::moe_unpermute(moe_out_.data(), pos_of_.data(), topk_w_.data(), out, T, K, H, s);
}

void GraniteMoeModel::forward(const ForwardBatch& b, KVCache& cache, float* logits,
                              cudaStream_t s) {
  const ModelConfig& c = cfg_;
  const int T = b.T, H = c.hidden_size;
  if (T > max_tokens_) throw std::runtime_error("batch larger than workspace");
  const int q_dim = c.num_heads * c.head_dim;
  const int kv_dim = c.num_kv_heads * c.head_dim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  bf16* x = x_.data();  // residual stream
  bf16* h = h_.data();  // normalised input of the current sub-block
  bf16* qkv = qkv_.data();

  k::embedding(b.token_ids, embed_, x, T, H, c.embedding_multiplier, s);
  k::rmsnorm(x, layers_[0].ln1, h, T, H, c.rms_norm_eps, s);

  k::AttentionParams ap{};
  ap.out = attn_.data();
  ap.q = qkv;
  ap.q_stride = qkv_dim;
  ap.block_tables = b.block_tables;
  ap.max_blocks_per_seq = b.max_blocks_per_seq;
  ap.token_seq = b.token_seq;
  ap.positions = b.positions;
  ap.T = T;
  ap.n_heads = c.num_heads;
  ap.n_kv_heads = c.num_kv_heads;
  ap.head_dim = c.head_dim;
  ap.block_size = cache.block_size;
  ap.scale = c.attn_scale();
  ap.max_context = b.max_context;
  if (T <= max_split_tokens_) {
    ap.split_out = split_out_.data();
    ap.split_ml = split_ml_.data();
    ap.max_splits = max_splits_;
  }

  for (int l = 0; l < c.num_layers; ++l) {
    const Layer& L = layers_[l];
    // ---- attention block
    k::gemm(h, L.wqkv, qkv, T, qkv_dim, H, 1.f, s);
    k::rope(qkv, qkv + q_dim, qkv_dim, qkv_dim, b.positions, T, c.num_heads, c.num_kv_heads,
            c.head_dim, c.rope_theta, s);
    k::reshape_and_cache(qkv + q_dim, qkv + q_dim + kv_dim, qkv_dim, cache.k[l].data(),
                         cache.v[l].data(), b.slot_mapping, T, c.num_kv_heads, c.head_dim, s);
    ap.k_cache = cache.k[l].data();
    ap.v_cache = cache.v[l].data();
    k::paged_attention(ap, s);
    k::gemm(attn_.data(), L.wo, tmp_.data(), T, H, q_dim, 1.f, s);
    // x += r * attn_out ; h = norm(x)
    k::add_rmsnorm(x, tmp_.data(), c.residual_multiplier, L.ln2, h, T, H, c.rms_norm_eps, s);

    // ---- MoE block
    moe(L, h, tmp_.data(), T, s);
    if (l + 1 < c.num_layers) {
      k::add_rmsnorm(x, tmp_.data(), c.residual_multiplier, layers_[l + 1].ln1, h, T, H,
                     c.rms_norm_eps, s);
    } else {
      k::add_scaled(x, tmp_.data(), c.residual_multiplier, (int64_t)T * H, s);
    }
  }

  // ---- LM head, only for the rows that need a next-token distribution
  if (b.num_logits == 0) return;
  k::gather_rows(x, b.logits_rows, last_.data(), b.num_logits, H, s);
  k::rmsnorm(last_.data(), final_norm_, h, b.num_logits, H, c.rms_norm_eps, s);
  k::gemm(h, lm_head_, logits, b.num_logits, c.vocab_size, H, 1.f / c.logits_scaling, s);
}

}  // namespace minivllm
