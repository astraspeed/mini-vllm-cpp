// Host-side launchers for every CUDA kernel used by the engine.
//
// Conventions
//   * Activations and weights are bf16, accumulation is fp32.
//   * "T" is the number of tokens in the current (flattened) batch: the engine
//     concatenates prefill chunks and decode tokens of many sequences into one
//     long token dimension, exactly like vLLM does.
//   * Linear layers follow the PyTorch layout: W is [out_features, in_features]
//     so y = x @ W^T. Our GEMM therefore computes C[M,N] = A[M,K] * B[N,K]^T.
//   * Every launcher takes a cudaStream_t; nothing synchronizes implicitly.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/cuda_utils.h"

namespace minivllm::kernels {

// ---------------------------------------------------------------- elementwise
// out[t, :] = table[ids[t], :] * scale
void embedding(const int* ids, const bf16* table, bf16* out, int T, int H, float scale,
               cudaStream_t s);

// out = rmsnorm(x) * w            (x, out: [T, H])
void rmsnorm(const bf16* x, const bf16* w, bf16* out, int T, int H, float eps, cudaStream_t s);

// Fused residual update + norm, the hot path between transformer sub-blocks:
//   residual = residual + scale * delta
//   out      = rmsnorm(residual) * w
void add_rmsnorm(bf16* residual, const bf16* delta, float scale, const bf16* w, bf16* out, int T,
                 int H, float eps, cudaStream_t s);

// residual = residual + scale * delta
void add_scaled(bf16* residual, const bf16* delta, float scale, int64_t n, cudaStream_t s);

// Rotary position embedding (NeoX / Llama "rotate_half" style), in place.
// q: [T, q_stride] with heads of size head_dim at offset 0; k likewise.
void rope(bf16* q, bf16* k, int q_stride, int k_stride, const int* positions, int T, int n_q_heads,
          int n_kv_heads, int head_dim, float theta, cudaStream_t s);

// out[r, :] = in[rows[r], :]   (used to pick the last token of each sequence)
void gather_rows(const bf16* in, const int* rows, bf16* out, int n_rows, int H, cudaStream_t s);

// out = silu(in[:, :I]) * in[:, I:]     in: [R, 2I], out: [R, I]
void silu_and_mul(const bf16* in, bf16* out, int R, int I, cudaStream_t s);

// ---------------------------------------------------------------------- GEMM
// C[M,N] = alpha * A[M,K] * B[N,K]^T  using tensor cores (WMMA bf16).
// C is written as bf16 or fp32 depending on the overload.
void gemm(const bf16* A, const bf16* B, bf16* C, int M, int N, int K, float alpha, cudaStream_t s);
void gemm(const bf16* A, const bf16* B, float* C, int M, int N, int K, float alpha, cudaStream_t s);

// Batched, strided variant: for b in [0, batch):
//   C_b[M,N] = alpha * A_b[M,K] * B_b[N,K]^T
// with A_b = A + b*stride_a (rows lda apart), B_b = B + b*stride_b (rows K
// apart, contiguous) and C_b = C + b*stride_c (rows ldc apart). Strides are in
// elements; lda must be a multiple of 8 and A_b 16-byte aligned.
void gemm_strided_batched(const bf16* A, int lda, long long stride_a, const bf16* B,
                          long long stride_b, bf16* C, int ldc, long long stride_c, int M, int N,
                          int K, int batch, float alpha, cudaStream_t s);

// Grouped GEMM for Mixture-of-Experts. A's rows are grouped by expert and each
// group is padded to a multiple of `block_m` (see moe_align). tile_expert[i]
// gives the expert that owns rows [i*block_m, (i+1)*block_m), or -1 for unused
// tiles. B holds all experts back to back: [E, N, K]. sorted_ids (from
// moe_align) marks padding rows with -1 so they can be skipped.
void grouped_gemm(const bf16* A, const bf16* B, bf16* C, int max_rows, int N, int K,
                  const int* tile_expert, const int* sorted_ids, int block_m, int num_tokens,
                  cudaStream_t s);

// Dense GEMMs with M <= this use the bandwidth-oriented skinny kernel instead
// of tensor-core tiles (default 8). Exposed for benchmarking.
void set_skinny_max_rows(int m);

// ---------------------------------------------------------------- attention
// Paged KV cache layout (per layer): [num_blocks, block_size, n_kv_heads, head_dim].
// Write this step's K/V rows into their cache slots. slot = block*block_size + offset.
void reshape_and_cache(const bf16* k, const bf16* v, int kv_stride, bf16* k_cache, bf16* v_cache,
                       const int* slot_mapping, int T, int n_kv_heads, int head_dim,
                       cudaStream_t s);

struct AttentionParams {
  bf16* out;                 // [T, n_heads*head_dim]
  const bf16* q;             // [T, q_stride]
  int q_stride;
  const bf16* k_cache;
  const bf16* v_cache;
  const int* block_tables;   // [num_seqs, max_blocks_per_seq]
  int max_blocks_per_seq;
  const int* token_seq;      // [T] which sequence each token belongs to
  const int* positions;      // [T] absolute position; token attends to keys [0, pos]
  int T;
  int n_heads;
  int n_kv_heads;
  int head_dim;
  int block_size;
  float scale;
  // Split-KV ("flash decoding") workspace. Long contexts are cut into
  // partitions processed by different thread blocks, then merged.
  int max_context;           // upper bound on positions[t]+1 across the batch
  float* split_out;          // [T, n_heads, max_splits, head_dim]
  float* split_ml;           // [T, n_heads, max_splits, 2]  (running max, sum)
  int max_splits;
};
void paged_attention(const AttentionParams& p, cudaStream_t s);

// ---------------------------------------------- Multi-head Latent Attention
// (DeepSeek-V2/V3, Moonlight; see mla.cu for the math.)

// Interleaved (GPT-J style) RoPE on pairs (x[2i], x[2i+1]) of rot_dim
// elements per head. Head h of token t is read from
// in + t*in_row_stride + h*in_head_stride and written to the same place in
// `out` with out's strides (out may equal in for an in-place rotation).
void rope_interleaved(const bf16* in, int in_row_stride, int in_head_stride, bf16* out,
                      int out_row_stride, int out_head_stride, int n_heads, int rot_dim,
                      const int* positions, int T, float theta, cudaStream_t s);

// cache[slot] = [ RMSNorm(kv[t, :lora]) * norm_w | kv[t, lora:lora+rope] ]
// for every token with slot_mapping[t] >= 0. Cache layout per layer:
// [num_blocks, block_size, lora + rope].
void mla_cache_latent(const bf16* kv, int kv_stride, const bf16* norm_w, float eps, bf16* cache,
                      const int* slot_mapping, int T, int kv_lora_rank, int rope_dim,
                      cudaStream_t s);

struct MlaAttentionParams {
  bf16* out;                 // [T, n_heads, kv_lora_rank]  latent output o_lat
  const bf16* q;             // [T, q_stride]; head h at h*(lora+rope): [q_lat | q_pe]
  int q_stride;
  const bf16* cache;         // this layer's latent cache
  const int* block_tables;
  int max_blocks_per_seq;
  const int* token_seq;
  const int* positions;
  int T;
  int n_heads;
  int kv_lora_rank;          // 512
  int rope_dim;              // 64
  int block_size;
  float scale;
  int max_context;
  float* split_out;          // [max_split_tokens, n_heads, max_splits, kv_lora_rank]
  float* split_ml;           // [max_split_tokens, n_heads, max_splits, 2]
  int max_splits;
  int max_split_tokens;
};
void mla_attention(const MlaAttentionParams& p, cudaStream_t s);

// ---------------------------------------------------------------------- MoE
// Router: probs = softmax(logits) over experts, keep the top-k, optionally
// renormalize the kept weights to sum to one.
void moe_topk(const float* router_logits, int T, int E, int k, bool renormalize, int* topk_ids,
              float* topk_weights, cudaStream_t s);

// DeepSeek-V3 router ("noaux_tc"): scores = sigmoid(logits); experts are
// *selected* by top-k of scores + bias (a per-expert load-balancing
// correction), but *weighted* by the plain scores, optionally renormalized
// to sum to one, then multiplied by `scale` (routed_scaling_factor).
// bias may be null. Only n_group == 1 routing is implemented.
void moe_topk_sigmoid(const float* router_logits, const bf16* bias, int T, int E, int k,
                      bool renormalize, float scale, int* topk_ids, float* topk_weights,
                      cudaStream_t s);

// Build the expert-sorted layout used by grouped_gemm (cf. vLLM's
// moe_align_block_size):
//   sorted_ids[p] = flat (token*k + j) index placed at row p, or -1 for padding
//   pos_of[i]     = row p where flat index i was placed
//   tile_expert[t]= expert owning tile t, -1 past the end
// capacity = T*k + E*(block_m-1) rows (upper bound after padding).
void moe_align(const int* topk_ids, int T, int k, int E, int block_m, int* sorted_ids, int* pos_of,
               int* tile_expert, int capacity, cudaStream_t s);

// out_sorted[p, :] = x[sorted_ids[p] / k, :]   (zeros for padding rows)
void moe_permute(const bf16* x, const int* sorted_ids, bf16* out_sorted, int capacity, int k, int H,
                 cudaStream_t s);

// out[t, :] = sum_j topk_weights[t, j] * y_sorted[pos_of[t*k + j], :]  (+ add[t, :])
// `add` (optional) is summed after rounding the expert mix to bf16, which is
// how DeepSeek adds its shared experts' output.
void moe_unpermute(const bf16* y_sorted, const int* pos_of, const float* topk_weights, bf16* out,
                   int T, int k, int H, cudaStream_t s, const bf16* add = nullptr);

// ----------------------------------------------------------------- sampling
// One row of logits per sequence. temperature <= 0 means greedy.
// top_k <= 0 disables top-k; top_p >= 1 disables nucleus sampling.
// random[r] is a fresh 64-bit random number for row r (host RNG, so requests
// with a fixed seed are reproducible).
void sample(const float* logits, int n_rows, int V, const float* temperature, const float* top_p,
            const int* top_k, const uint64_t* random, int* out_tokens, float* out_logprobs,
            cudaStream_t s);

}  // namespace minivllm::kernels
