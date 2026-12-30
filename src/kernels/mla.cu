// Multi-head Latent Attention (MLA) kernels, used by DeepSeek-V2/V3 and Moonlight.
//
// Standard attention caches, for every token, a K and a V vector per KV head.
// MLA instead caches one small *latent* row per token, shared by all heads:
//
//     cache row = [ c_kv (kv_lora_rank = 512) | k_pe (qk_rope_head_dim = 64) ]
//
// Per head h the model would normally expand the latent with Wkv_b:
//     k_nope_h = W_UK[h] c_kv    (128)        v_h = W_UV[h] c_kv    (128)
// and attend with q_h = [q_nope_h | q_pe_h]. Expanding every cached token for
// every head at every step would undo the memory saving, so we use the
// "absorbed" form (as in the DeepSeek-V2 paper and vLLM/FlashMLA):
//
//     q_nope_h . k_nope_h = (W_UK[h]^T q_nope_h) . c_kv = q_lat_h . c_kv
//     sum_j p_j v_h,j     = W_UV[h] (sum_j p_j c_kv,j)  = W_UV[h] o_lat_h
//
// so attention runs directly on the cached latent rows: the query is the
// 576-wide [q_lat_h | q_pe_h] and the "value" is the first 512 elements of the
// same cached row. It is multi-query attention in latent space: every head
// reads the same cache rows. The two small per-head matrix products
// (W_UK^T q and W_UV o) are batched GEMMs done by the model, not here.
#include <algorithm>
#include <cfloat>
#include <stdexcept>

#include "kernels/kernels.h"
#include "kernels/reduce.cuh"

namespace minivllm::kernels {

namespace {

// ---------------------------------------------------------------------------
// Interleaved ("GPT-J style") RoPE. DeepSeek checkpoints rotate adjacent
// pairs (x[2i], x[2i+1]) by angle pos * theta^(-2i/d). The HF code permutes
// the vector to [evens | odds] and applies rotate_half; since queries and keys
// get the same permutation, dot products are identical if we instead rotate
// the pairs in place and keep the original order.
__global__ void rope_interleaved_kernel(const bf16* in, int in_row, int in_head, bf16* out,
                                        int out_row, int out_head, int n_heads, int rot_dim,
                                        const int* __restrict__ positions, float theta) {
  const int t = blockIdx.x;
  const int half = rot_dim / 2;
  const float pos = (float)positions[t];
  for (int idx = threadIdx.x; idx < n_heads * half; idx += blockDim.x) {
    const int h = idx / half, i = idx % half;
    const bf16* p = in + (size_t)t * in_row + (size_t)h * in_head + 2 * i;
    bf16* o = out + (size_t)t * out_row + (size_t)h * out_head + 2 * i;
    float inv_freq = 1.0f / powf(theta, (float)(2 * i) / (float)rot_dim);
    float sn, cs;
    sincosf(pos * inv_freq, &sn, &cs);
    cs = __bfloat162float(__float2bfloat16(cs));  // the reference casts cos/sin to bf16
    sn = __bfloat162float(__float2bfloat16(sn));
    float x0 = __bfloat162float(p[0]), x1 = __bfloat162float(p[1]);
    o[0] = __float2bfloat16(x0 * cs - x1 * sn);
    o[1] = __float2bfloat16(x1 * cs + x0 * sn);
  }
}

// ---------------------------------------------------------------------------
// Write each token's latent row to its cache slot: RMSNorm(c_kv) followed by
// the (already rotated) k_pe. One block per token.
__global__ void mla_cache_latent_kernel(const bf16* __restrict__ kv, int kv_stride,
                                        const bf16* __restrict__ norm_w, float eps,
                                        bf16* __restrict__ cache, const int* __restrict__ slots,
                                        int lora, int rope) {
  const int t = blockIdx.x;
  const int slot = slots[t];
  if (slot < 0) return;  // padding token: nothing to store
  const bf16* src = kv + (size_t)t * kv_stride;
  bf16* dst = cache + (size_t)slot * (lora + rope);
  float ss = 0.f;
  for (int i = threadIdx.x; i < lora; i += blockDim.x) {
    float v = __bfloat162float(src[i]);
    ss += v * v;
  }
  ss = block_reduce_sum(ss);
  const float inv = rsqrtf(ss / lora + eps);
  for (int i = threadIdx.x; i < lora; i += blockDim.x) {
    // Same rounding as the reference RMSNorm: normalise in fp32, cast to
    // bf16, then multiply by the bf16 weight.
    float n = __bfloat162float(__float2bfloat16(__bfloat162float(src[i]) * inv));
    dst[i] = __float2bfloat16(n * __bfloat162float(norm_w[i]));
  }
  for (int i = threadIdx.x; i < rope; i += blockDim.x) dst[lora + i] = src[lora + i];
}

// ---------------------------------------------------------------------------
// Latent attention. grid = (token, head group, split), 4 warps per block.
//
//   * A block serves G = 4 query heads of one token. Keys are processed in
//     tiles of 32: the tile's cache rows (32 x 576 bf16 = 36 KB) are staged in
//     shared memory once and reused by all G heads.
//   * Scores: warp g computes head g; lane j computes the 576-long dot product
//     of the query with key j of the tile. Rows are padded to 584 elements so
//     the 32 lanes' 16-byte reads hit different shared-memory banks.
//   * Online softmax per head (running max m, running sum l), as in the
//     standard paged attention kernel.
//   * Values: thread i owns output dims [4i, 4i+4) of all G heads and walks
//     the tile's 32 rows (the first 512 elements of each cached row).
//   * Long contexts with few query tokens are split across blocks ("flash
//     decoding") and merged by mla_merge_kernel.
constexpr int kMlaWarps = 4;
constexpr int kMlaG = 4;       // heads per block (one per warp in the score phase)
constexpr int kMlaTile = 32;   // keys per tile (one per lane)
constexpr int kLat = 512;      // kv_lora_rank
constexpr int kRope = 64;      // qk_rope_head_dim
constexpr int kRow = kLat + kRope;  // 576
constexpr int kRowPad = kRow + 8;   // 584: 73 x 16 bytes, an odd count => no bank conflicts
constexpr int kDimsPerThread = kLat / (kMlaWarps * 32);  // 4
static_assert(kMlaG == kMlaWarps, "score phase maps one head to one warp");

__device__ __forceinline__ float dot8_f(const uint4& k, const float* q) {
  const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k);
  float4 qa = *reinterpret_cast<const float4*>(q);
  float4 qb = *reinterpret_cast<const float4*>(q + 4);
  float2 a = __bfloat1622float2(k2[0]), b = __bfloat1622float2(k2[1]);
  float2 c = __bfloat1622float2(k2[2]), d = __bfloat1622float2(k2[3]);
  return a.x * qa.x + a.y * qa.y + b.x * qa.z + b.y * qa.w + c.x * qb.x + c.y * qb.y + d.x * qb.z +
         d.y * qb.w;
}

__global__ void __launch_bounds__(kMlaWarps * 32)
    mla_attention_kernel(MlaAttentionParams p, int partition_size, int num_splits) {
  const int t = blockIdx.x, h0 = blockIdx.y * kMlaG, split = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;

  const int L = p.positions[t] + 1;  // keys [0, L) are visible to this token
  const int start = split * partition_size;
  if (start >= L) return;
  const int end = min(L, start + partition_size);
  const int* bt = p.block_tables + (size_t)p.token_seq[t] * p.max_blocks_per_seq;

  __shared__ __align__(16) bf16 k_s[kMlaTile][kRowPad];
  __shared__ __align__(16) float q_s[kMlaG][kRow];
  __shared__ float p_s[kMlaG][kMlaTile];
  __shared__ float alpha_s[kMlaG];
  __shared__ float l_s[kMlaG], m_s[kMlaG];

  // Queries for this block's heads, pre-multiplied by the softmax scale.
  for (int i = tid; i < kMlaG * kRow; i += blockDim.x) {
    int g = i / kRow, d = i % kRow;
    q_s[g][d] = __bfloat162float(p.q[(size_t)t * p.q_stride + (size_t)(h0 + g) * kRow + d]) * p.scale;
  }

  float m = -INFINITY, l = 0.f;  // softmax state of head `warp` (same in all lanes)
  float acc[kMlaG][kDimsPerThread];
#pragma unroll
  for (int g = 0; g < kMlaG; ++g)
#pragma unroll
    for (int i = 0; i < kDimsPerThread; ++i) acc[g][i] = 0.f;

  constexpr int kChunks = kRow / 8;  // 16-byte chunks per cache row
  for (int j0 = start; j0 < end; j0 += kMlaTile) {
    const int n = min(kMlaTile, end - j0);
    __syncthreads();  // previous tile fully consumed (and q_s written, first time)
    for (int c = tid; c < kMlaTile * kChunks; c += blockDim.x) {
      int r = c / kChunks, col = (c % kChunks) * 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r < n) {
        int pos = j0 + r;
        size_t slot = (size_t)bt[pos / p.block_size] * p.block_size + pos % p.block_size;
        v = *reinterpret_cast<const uint4*>(p.cache + slot * kRow + col);
      }
      *reinterpret_cast<uint4*>(&k_s[r][col]) = v;
    }
    __syncthreads();

    // ---- scores and online softmax: warp = head, lane = key
    float s = -INFINITY;
    if (lane < n) {
      s = 0.f;
#pragma unroll 8
      for (int c = 0; c < kChunks; ++c)
        s += dot8_f(*reinterpret_cast<const uint4*>(&k_s[lane][c * 8]), &q_s[warp][c * 8]);
    }
    const float m_new = fmaxf(m, warp_reduce_max(s));
    const float alpha = __expf(m - m_new);  // exp(-inf) = 0 on the first tile
    const float pj = lane < n ? __expf(s - m_new) : 0.f;
    l = l * alpha + warp_reduce_sum(pj);
    m = m_new;
    p_s[warp][lane] = pj;
    if (lane == 0) alpha_s[warp] = alpha;
    __syncthreads();

    // ---- values: o += p_j * c_kv_j for this thread's 4 dims of every head
#pragma unroll
    for (int g = 0; g < kMlaG; ++g) {
      const float a = alpha_s[g];
#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) acc[g][i] *= a;
    }
    for (int j = 0; j < n; ++j) {
      uint2 raw = *reinterpret_cast<const uint2*>(&k_s[j][tid * kDimsPerThread]);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      float2 v01 = __bfloat1622float2(v2[0]), v23 = __bfloat1622float2(v2[1]);
#pragma unroll
      for (int g = 0; g < kMlaG; ++g) {
        const float w = p_s[g][j];
        acc[g][0] += w * v01.x;
        acc[g][1] += w * v01.y;
        acc[g][2] += w * v23.x;
        acc[g][3] += w * v23.y;
      }
    }
  }

  if (lane == 0) {
    l_s[warp] = l;
    m_s[warp] = m;
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < kMlaG; ++g) {
    const int h = h0 + g;
    const float inv_l = 1.f / l_s[g];
    const int d0 = tid * kDimsPerThread;
    if (num_splits == 1) {
      bf16* o = p.out + ((size_t)t * p.n_heads + h) * kLat + d0;
#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) o[i] = __float2bfloat16(acc[g][i] * inv_l);
    } else {
      size_t base = ((size_t)t * p.n_heads + h) * p.max_splits + split;
      float* o = p.split_out + base * kLat + d0;
#pragma unroll
      for (int i = 0; i < kDimsPerThread; ++i) o[i] = acc[g][i] * inv_l;
      if (tid == 0) {
        p.split_ml[base * 2] = m_s[g];
        p.split_ml[base * 2 + 1] = l_s[g];
      }
    }
  }
}

// Combine the per-split partial results: each split's normalised output is
// weighted by its softmax mass l_s * exp(m_s - M).
__global__ void mla_merge_kernel(MlaAttentionParams p, int partition_size) {
  const int t = blockIdx.x, h = blockIdx.y;
  const int L = p.positions[t] + 1;
  const int nsplit = (L + partition_size - 1) / partition_size;
  const size_t base = ((size_t)t * p.n_heads + h) * p.max_splits;
  float M = -INFINITY;
  for (int s = 0; s < nsplit; ++s) M = fmaxf(M, p.split_ml[(base + s) * 2]);
  for (int d = threadIdx.x; d < kLat; d += blockDim.x) {
    float num = 0.f, den = 0.f;
    for (int s = 0; s < nsplit; ++s) {
      float w = p.split_ml[(base + s) * 2 + 1] * __expf(p.split_ml[(base + s) * 2] - M);
      num += w * p.split_out[(base + s) * kLat + d];
      den += w;
    }
    p.out[((size_t)t * p.n_heads + h) * kLat + d] = __float2bfloat16(num / den);
  }
}

}  // namespace

void rope_interleaved(const bf16* in, int in_row_stride, int in_head_stride, bf16* out,
                      int out_row_stride, int out_head_stride, int n_heads, int rot_dim,
                      const int* positions, int T, float theta, cudaStream_t s) {
  if (T == 0) return;
  rope_interleaved_kernel<<<T, 256, 0, s>>>(in, in_row_stride, in_head_stride, out, out_row_stride,
                                            out_head_stride, n_heads, rot_dim, positions, theta);
  CUDA_CHECK_LAUNCH();
}

void mla_cache_latent(const bf16* kv, int kv_stride, const bf16* norm_w, float eps, bf16* cache,
                      const int* slot_mapping, int T, int kv_lora_rank, int rope_dim,
                      cudaStream_t s) {
  if (T == 0) return;
  mla_cache_latent_kernel<<<T, 256, 0, s>>>(kv, kv_stride, norm_w, eps, cache, slot_mapping,
                                            kv_lora_rank, rope_dim);
  CUDA_CHECK_LAUNCH();
}

void mla_attention(const MlaAttentionParams& p, cudaStream_t s) {
  if (p.T == 0) return;
  if (p.kv_lora_rank != kLat || p.rope_dim != kRope)
    throw std::runtime_error("mla_attention: only kv_lora_rank=512, rope_dim=64 are compiled");
  if (p.n_heads % kMlaG != 0) throw std::runtime_error("mla_attention: n_heads must be a multiple of 4");
  // Split the keys across blocks when there are too few (token, head group)
  // pairs to fill the GPU. Aim for ~2 waves of blocks on 48 SMs, with at
  // least one 32-key tile per split.
  int splits = 1;
  const int groups = p.T * (p.n_heads / kMlaG);
  if (p.split_out && p.T <= p.max_split_tokens && groups < 96) {
    splits = std::min(p.max_splits, (96 + groups - 1) / groups);
    splits = std::min(splits, (p.max_context + kMlaTile - 1) / kMlaTile);
    splits = std::max(splits, 1);
  }
  int partition = (p.max_context + splits - 1) / splits;
  partition = (partition + kMlaTile - 1) / kMlaTile * kMlaTile;
  if (splits == 1) partition = std::max(partition, p.max_context);
  dim3 grid(p.T, p.n_heads / kMlaG, splits);
  mla_attention_kernel<<<grid, kMlaWarps * 32, 0, s>>>(p, partition, splits);
  CUDA_CHECK_LAUNCH();
  if (splits > 1) {
    mla_merge_kernel<<<dim3(p.T, p.n_heads), 128, 0, s>>>(p, partition);
    CUDA_CHECK_LAUNCH();
  }
}

}  // namespace minivllm::kernels
