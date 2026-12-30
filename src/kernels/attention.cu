// Paged attention over a block-structured KV cache.
//
// The KV cache is a big pool of fixed-size blocks (block_size tokens each).
// A sequence's keys/values are scattered over arbitrary blocks; its block
// table maps logical block i -> physical block id. This is the central idea of
// vLLM's PagedAttention: no contiguous per-sequence buffers, so no
// fragmentation and cheap sharing.
//
// One kernel handles every case (prefill, decode, chunked prefill, mixed
// batches): each *query token* knows its sequence and absolute position p and
// attends to keys [0, p] of that sequence. New K/V for this step have already
// been written into the cache by reshape_and_cache, so causal masking falls out
// of the position bound.
//
// Work decomposition:   grid = (token, kv_head, split)
//   * A block serves all G query heads that share one KV head (GQA), so each
//     K/V row is loaded once and reused G times.
//   * 4 warps stride over the keys 32 at a time. For scores, lane j owns key
//     j (it reads that key's whole row). For the value sum, lane d owns output
//     dimensions [d*HD/32, (d+1)*HD/32) and keys are broadcast with shuffles.
//   * Softmax is computed "online" (running max m and running sum l), the
//     trick behind FlashAttention: no need to materialise all scores.
//   * Warps are merged in shared memory at the end. For long contexts with few
//     query tokens (decode) the keys are also split across blocks ("flash
//     decoding"); a second tiny kernel merges the partial results.
#include <cfloat>

#include "kernels/kernels.h"
#include "kernels/reduce.cuh"

namespace minivllm::kernels {

namespace {

constexpr int kWarps = 4;

template <int HD, int G>
__global__ void __launch_bounds__(kWarps * 32)
    paged_attention_kernel(AttentionParams p, int partition_size, int num_splits) {
  constexpr int DPL = HD / 32;  // output dims owned by each lane
  const int t = blockIdx.x, kvh = blockIdx.y, split = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;

  const int L = p.positions[t] + 1;  // number of keys this query may attend to
  const int start = split * partition_size;
  if (start >= L) return;
  const int end = min(L, start + partition_size);
  const int* bt = p.block_tables + (size_t)p.token_seq[t] * p.max_blocks_per_seq;
  const size_t slot_stride = (size_t)p.n_kv_heads * HD;  // elements per cache slot

  __shared__ float q_s[G][HD];
  __shared__ float red_m[kWarps][G], red_l[kWarps][G];
  __shared__ float red_acc[kWarps][G][HD];

  // Load the G query vectors, pre-multiplied by the softmax scale.
  for (int i = tid; i < G * HD; i += blockDim.x) {
    int g = i / HD, d = i % HD;
    q_s[g][d] = __bfloat162float(p.q[(size_t)t * p.q_stride + (kvh * G + g) * HD + d]) * p.scale;
  }
  __syncthreads();

  float m[G], l[G], acc[G][DPL];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int d = 0; d < DPL; ++d) acc[g][d] = 0.f;
  }

  for (int base = start + warp * 32; base < end; base += kWarps * 32) {
    // ---- scores: lane j computes q . k_j for key j = base + lane
    const int j = base + lane;
    const bool valid = j < end;
    size_t off = 0;
    float sc[G];
    if (valid) {
      int blk = bt[j / p.block_size];
      off = ((size_t)blk * p.block_size + j % p.block_size) * slot_stride + (size_t)kvh * HD;
      const uint4* kp = reinterpret_cast<const uint4*>(p.k_cache + off);
#pragma unroll
      for (int g = 0; g < G; ++g) sc[g] = 0.f;
#pragma unroll
      for (int c = 0; c < HD / 8; ++c) {
        uint4 raw = kp[c];
        const bf16* kv = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float kf = __bfloat162float(kv[e]);
#pragma unroll
          for (int g = 0; g < G; ++g) sc[g] += q_s[g][c * 8 + e] * kf;
        }
      }
    } else {
#pragma unroll
      for (int g = 0; g < G; ++g) sc[g] = -INFINITY;
    }

    // ---- online softmax update for these 32 keys
    float pr[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float m_new = fmaxf(m[g], warp_reduce_max(sc[g]));
      float alpha = __expf(m[g] - m_new);  // rescales the old partial sums
      pr[g] = valid ? __expf(sc[g] - m_new) : 0.f;
      l[g] = l[g] * alpha + warp_reduce_sum(pr[g]);
#pragma unroll
      for (int d = 0; d < DPL; ++d) acc[g][d] *= alpha;
      m[g] = m_new;
    }

    // ---- values: acc += p_j * v_j, lanes own output dims, keys broadcast
    const int n_valid = min(32, end - base);
    for (int jj = 0; jj < n_valid; ++jj) {
      size_t voff = __shfl_sync(0xffffffffu, (unsigned long long)off, jj);
      const bf16* vp = p.v_cache + voff + lane * DPL;
      float v[DPL];
      if constexpr (DPL == 2) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
        v[0] = f.x;
        v[1] = f.y;
      } else {
#pragma unroll
        for (int d = 0; d < DPL; ++d) v[d] = __bfloat162float(vp[d]);
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float pj = __shfl_sync(0xffffffffu, pr[g], jj);
#pragma unroll
        for (int d = 0; d < DPL; ++d) acc[g][d] += pj * v[d];
      }
    }
  }

  // ---- merge the 4 warps' partial (m, l, acc)
#pragma unroll
  for (int g = 0; g < G; ++g) {
    if (lane == 0) {
      red_m[warp][g] = m[g];
      red_l[warp][g] = l[g];
    }
#pragma unroll
    for (int d = 0; d < DPL; ++d) red_acc[warp][g][lane * DPL + d] = acc[g][d];
  }
  __syncthreads();

  for (int i = tid; i < G * HD; i += blockDim.x) {
    int g = i / HD, d = i % HD;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) M = fmaxf(M, red_m[w][g]);
    float sum_l = 0.f, o = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (red_m[w][g] == -INFINITY) continue;  // warp saw no keys
      float f = __expf(red_m[w][g] - M);
      sum_l += red_l[w][g] * f;
      o += red_acc[w][g][d] * f;
    }
    const int h = kvh * G + g;
    if (num_splits == 1) {
      p.out[((size_t)t * p.n_heads + h) * HD + d] = __float2bfloat16(o / sum_l);
    } else {
      size_t idx = ((size_t)t * p.n_heads + h) * p.max_splits + split;
      p.split_out[idx * HD + d] = o / sum_l;
      if (d == 0) {
        p.split_ml[idx * 2] = M;
        p.split_ml[idx * 2 + 1] = sum_l;
      }
    }
  }
}

// Merge the per-split results:  out = sum_i w_i o_i / sum_i w_i,
// with w_i = l_i * exp(m_i - max_j m_j).
__global__ void merge_splits_kernel(AttentionParams p, int partition_size) {
  const int t = blockIdx.x, h = blockIdx.y;
  const int L = p.positions[t] + 1;
  const int nsplit = (L + partition_size - 1) / partition_size;
  const size_t base = ((size_t)t * p.n_heads + h) * p.max_splits;
  float M = -INFINITY;
  for (int s = 0; s < nsplit; ++s) M = fmaxf(M, p.split_ml[(base + s) * 2]);
  for (int d = threadIdx.x; d < p.head_dim; d += blockDim.x) {
    float num = 0.f, den = 0.f;
    for (int s = 0; s < nsplit; ++s) {
      float w = p.split_ml[(base + s) * 2 + 1] * __expf(p.split_ml[(base + s) * 2] - M);
      num += w * p.split_out[(base + s) * p.head_dim + d];
      den += w;
    }
    p.out[((size_t)t * p.n_heads + h) * p.head_dim + d] = __float2bfloat16(num / den);
  }
}

template <int HD>
void launch_hd(const AttentionParams& p, dim3 grid, int partition, int splits, cudaStream_t s) {
  int G = p.n_heads / p.n_kv_heads;
  switch (G) {
    case 1: paged_attention_kernel<HD, 1><<<grid, kWarps * 32, 0, s>>>(p, partition, splits); break;
    case 2: paged_attention_kernel<HD, 2><<<grid, kWarps * 32, 0, s>>>(p, partition, splits); break;
    case 4: paged_attention_kernel<HD, 4><<<grid, kWarps * 32, 0, s>>>(p, partition, splits); break;
    case 8: paged_attention_kernel<HD, 8><<<grid, kWarps * 32, 0, s>>>(p, partition, splits); break;
    default: throw std::runtime_error("paged_attention: unsupported GQA group size");
  }
}

}  // namespace

void paged_attention(const AttentionParams& p, cudaStream_t s) {
  if (p.T == 0) return;
  // Use split-KV when there is too little parallelism otherwise: few query
  // tokens (decode-heavy batch) but long contexts.
  int splits = 1;
  int partition = p.max_context;
  const int blocks = p.T * p.n_kv_heads;
  if (p.split_out && p.T <= 64 && blocks < 256 && p.max_context > 256) {
    splits = std::min(p.max_splits, (p.max_context + 255) / 256);
    partition = (p.max_context + splits - 1) / splits;
    partition = (partition + 31) / 32 * 32;
    splits = (p.max_context + partition - 1) / partition;
  }
  dim3 grid(p.T, p.n_kv_heads, splits);
  switch (p.head_dim) {
    case 64: launch_hd<64>(p, grid, partition, splits, s); break;
    case 128: launch_hd<128>(p, grid, partition, splits, s); break;
    default: throw std::runtime_error("paged_attention: unsupported head_dim");
  }
  CUDA_CHECK_LAUNCH();
  if (splits > 1) {
    merge_splits_kernel<<<dim3(p.T, p.n_heads), 64, 0, s>>>(p, partition);
    CUDA_CHECK_LAUNCH();
  }
}

}  // namespace minivllm::kernels
