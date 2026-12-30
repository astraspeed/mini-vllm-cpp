// Mixture-of-Experts routing kernels.
//
// A MoE layer replaces the single feed-forward network with E "experts"
// (each a small gated MLP) and a router that sends every token to its top-k
// experts. Running it efficiently on a GPU is a data-layout problem:
//
//   1. moe_topk     router logits -> (expert id, weight) for each token's k slots
//   2. moe_align    group the T*k (token, slot) pairs by expert, padding each
//                   expert's group to a multiple of the GEMM tile height so that
//                   every row tile belongs to exactly one expert
//   3. moe_permute  gather token activations into that expert-sorted order
//   4. grouped_gemm x W_up[e]   -> silu_and_mul -> grouped_gemm x W_down[e]
//   5. moe_unpermute  scatter back, summing each token's k expert outputs
//                     weighted by the router weights
//
// This mirrors vLLM's fused_moe path (moe_align_block_size + grouped GEMM).
#include <cfloat>

#include "kernels/kernels.h"
#include "kernels/reduce.cuh"

namespace minivllm::kernels {

// --------------------------------------------------------------------- top-k
// One warp per token; supports up to 128 experts (4 per lane).
constexpr int kMaxExpertsPerLane = 4;

__global__ void moe_topk_kernel(const float* __restrict__ logits, int T, int E, int k,
                                bool renormalize, int* __restrict__ topk_ids,
                                float* __restrict__ topk_weights) {
  int warps_per_block = blockDim.x / 32;
  int t = blockIdx.x * warps_per_block + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  if (t >= T) return;

  float v[kMaxExpertsPerLane];
  float mx = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < kMaxExpertsPerLane; ++i) {
    int e = lane + 32 * i;
    // Router logits are produced in bf16 by the reference implementation;
    // round to bf16 so expert selection matches it exactly.
    v[i] = e < E ? __bfloat162float(__float2bfloat16(logits[(size_t)t * E + e])) : -FLT_MAX;
    mx = fmaxf(mx, v[i]);
  }
  mx = warp_reduce_max(mx);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kMaxExpertsPerLane; ++i) {
    int e = lane + 32 * i;
    v[i] = e < E ? __expf(v[i] - mx) : -1.f;  // probabilities; -1 marks "not selectable"
    sum += e < E ? v[i] : 0.f;
  }
  sum = warp_reduce_sum(sum);

  // k rounds of warp-wide argmax; ties go to the lower expert id.
  float chosen_sum = 0.f;
  for (int kk = 0; kk < k; ++kk) {
    float best = -1.f;
    int best_e = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < kMaxExpertsPerLane; ++i) {
      int e = lane + 32 * i;
      if (v[i] > best || (v[i] == best && e < best_e)) { best = v[i]; best_e = e; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ob = __shfl_xor_sync(0xffffffffu, best, o);
      int oe = __shfl_xor_sync(0xffffffffu, best_e, o);
      if (ob > best || (ob == best && oe < best_e)) { best = ob; best_e = oe; }
    }
    if (best_e >= E) { best_e = kk; best = 0.f; }  // only if logits were NaN: stay in range
    if (lane == 0) {
      topk_ids[(size_t)t * k + kk] = best_e;
      topk_weights[(size_t)t * k + kk] = best / sum;
    }
    chosen_sum += best / sum;
    if (best_e % 32 == lane) v[best_e / 32] = -1.f;  // remove from further rounds
  }
  if (renormalize && lane == 0) {
    for (int kk = 0; kk < k; ++kk) topk_weights[(size_t)t * k + kk] /= chosen_sum;
  }
}

void moe_topk(const float* router_logits, int T, int E, int k, bool renormalize, int* topk_ids,
              float* topk_weights, cudaStream_t s) {
  if (T == 0) return;
  if (E > 32 * kMaxExpertsPerLane) throw std::runtime_error("moe_topk: too many experts");
  int warps = 4;
  moe_topk_kernel<<<(unsigned)ceil_div(T, warps), warps * 32, 0, s>>>(router_logits, T, E, k,
                                                                      renormalize, topk_ids,
                                                                      topk_weights);
  CUDA_CHECK_LAUNCH();
}

// ------------------------------------------------------------ sigmoid top-k
// DeepSeek-V3 routing, one warp per token (same warp-argmax scheme as above).
__global__ void moe_topk_sigmoid_kernel(const float* __restrict__ logits,
                                        const bf16* __restrict__ bias, int T, int E, int k,
                                        bool renormalize, float scale, int* __restrict__ topk_ids,
                                        float* __restrict__ topk_weights) {
  int warps_per_block = blockDim.x / 32;
  int t = blockIdx.x * warps_per_block + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  if (t >= T) return;

  float score[kMaxExpertsPerLane], choice[kMaxExpertsPerLane];
#pragma unroll
  for (int i = 0; i < kMaxExpertsPerLane; ++i) {
    int e = lane + 32 * i;
    if (e < E) {
      score[i] = 1.f / (1.f + expf(-logits[(size_t)t * E + e]));
      choice[i] = score[i] + (bias ? __bfloat162float(bias[e]) : 0.f);
    } else {
      score[i] = 0.f;
      choice[i] = -FLT_MAX;
    }
  }
  float chosen_sum = 0.f;
  for (int kk = 0; kk < k; ++kk) {
    float best = -FLT_MAX, best_s = 0.f;
    int best_e = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < kMaxExpertsPerLane; ++i) {
      int e = lane + 32 * i;
      if (choice[i] > best || (choice[i] == best && e < best_e)) { best = choice[i]; best_e = e; best_s = score[i]; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ob = __shfl_xor_sync(0xffffffffu, best, o);
      int oe = __shfl_xor_sync(0xffffffffu, best_e, o);
      float os = __shfl_xor_sync(0xffffffffu, best_s, o);
      if (ob > best || (ob == best && oe < best_e)) { best = ob; best_e = oe; best_s = os; }
    }
    if (best_e >= E) { best_e = kk; best_s = 0.f; }  // only with NaN logits: stay in range
    if (lane == 0) {
      topk_ids[(size_t)t * k + kk] = best_e;
      topk_weights[(size_t)t * k + kk] = best_s;
    }
    chosen_sum += best_s;
    if (best_e % 32 == lane) choice[best_e / 32] = -FLT_MAX;
  }
  if (lane == 0) {
    float norm = renormalize ? 1.f / (chosen_sum + 1e-20f) : 1.f;
    for (int kk = 0; kk < k; ++kk) topk_weights[(size_t)t * k + kk] *= norm * scale;
  }
}

void moe_topk_sigmoid(const float* router_logits, const bf16* bias, int T, int E, int k,
                      bool renormalize, float scale, int* topk_ids, float* topk_weights,
                      cudaStream_t s) {
  if (T == 0) return;
  if (E > 32 * kMaxExpertsPerLane) throw std::runtime_error("moe_topk_sigmoid: too many experts");
  const int warps = 4;
  moe_topk_sigmoid_kernel<<<(unsigned)ceil_div(T, warps), warps * 32, 0, s>>>(
      router_logits, bias, T, E, k, renormalize, scale, topk_ids, topk_weights);
  CUDA_CHECK_LAUNCH();
}

// ----------------------------------------------------------------- moe_align
// A single thread block does the whole job; T*k is at most a few tens of
// thousands, so this is cheap compared with the GEMMs it enables.
__global__ void moe_align_kernel(const int* __restrict__ topk_ids, int n, int E, int block_m,
                                 int* __restrict__ sorted_ids, int* __restrict__ pos_of,
                                 int* __restrict__ tile_expert, int capacity) {
  extern __shared__ int sm[];
  int* counts = sm;        // [E] tokens routed to each expert
  int* cursor = sm + E;    // [E] next free row inside each expert's group
  const int max_tiles = capacity / block_m;

  for (int e = threadIdx.x; e < E; e += blockDim.x) counts[e] = 0;
  for (int i = threadIdx.x; i < capacity; i += blockDim.x) sorted_ids[i] = -1;
  for (int i = threadIdx.x; i < max_tiles; i += blockDim.x) tile_expert[i] = -1;
  __syncthreads();

  for (int i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[topk_ids[i]], 1);
  __syncthreads();

  // Exclusive scan of padded group sizes (E is small: do it serially).
  if (threadIdx.x == 0) {
    int offset = 0;
    for (int e = 0; e < E; ++e) {
      cursor[e] = offset;
      int padded = (counts[e] + block_m - 1) / block_m * block_m;
      for (int tile = offset / block_m; tile < (offset + padded) / block_m; ++tile)
        tile_expert[tile] = e;
      offset += padded;
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    int p = atomicAdd(&cursor[topk_ids[i]], 1);
    sorted_ids[p] = i;
    pos_of[i] = p;
  }
}

void moe_align(const int* topk_ids, int T, int k, int E, int block_m, int* sorted_ids, int* pos_of,
               int* tile_expert, int capacity, cudaStream_t s) {
  if (T == 0) return;
  moe_align_kernel<<<1, 1024, 2 * E * sizeof(int), s>>>(topk_ids, T * k, E, block_m, sorted_ids,
                                                        pos_of, tile_expert, capacity);
  CUDA_CHECK_LAUNCH();
}

// ------------------------------------------------------------ permute/unpermute
__global__ void moe_permute_kernel(const bf16* __restrict__ x, const int* __restrict__ sorted_ids,
                                   bf16* __restrict__ out, int k, int H) {
  int p = blockIdx.x;
  int id = sorted_ids[p];
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)p * H);
  if (id < 0) {
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = make_uint4(0, 0, 0, 0);
    return;
  }
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(id / k) * H);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
}

void moe_permute(const bf16* x, const int* sorted_ids, bf16* out_sorted, int capacity, int k, int H,
                 cudaStream_t s) {
  if (capacity == 0) return;
  moe_permute_kernel<<<capacity, 128, 0, s>>>(x, sorted_ids, out_sorted, k, H);
  CUDA_CHECK_LAUNCH();
}

__global__ void moe_unpermute_kernel(const bf16* __restrict__ y, const int* __restrict__ pos_of,
                                     const float* __restrict__ w, bf16* __restrict__ out, int k,
                                     int H, const bf16* __restrict__ add) {
  int t = blockIdx.x;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < k; ++j) {
      int p = pos_of[t * k + j];
      acc += w[t * k + j] * __bfloat162float(y[(size_t)p * H + i]);
    }
    if (add) acc = __bfloat162float(__float2bfloat16(acc)) + __bfloat162float(add[(size_t)t * H + i]);
    out[(size_t)t * H + i] = __float2bfloat16(acc);
  }
}

void moe_unpermute(const bf16* y_sorted, const int* pos_of, const float* topk_weights, bf16* out,
                   int T, int k, int H, cudaStream_t s, const bf16* add) {
  if (T == 0) return;
  moe_unpermute_kernel<<<T, 256, 0, s>>>(y_sorted, pos_of, topk_weights, out, k, H, add);
  CUDA_CHECK_LAUNCH();
}

}  // namespace minivllm::kernels
