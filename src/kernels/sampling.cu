// Token sampling on the GPU, one thread block per sequence.
//
// Greedy decoding is an argmax. For stochastic sampling we need top-k / top-p
// (nucleus) filtering, which is usually implemented with a sort over the
// vocabulary. Sorting 50k-150k floats per row is overkill, so we use a simple
// alternative that is easy to read:
//
//   * Work with unnormalised probabilities p_i = exp((x_i - max) / T) in (0, 1].
//   * top-k: binary-search the largest threshold t such that at least k
//     entries satisfy p_i >= t.
//   * top-p: binary-search the largest threshold t (>= the top-k threshold)
//     such that the mass of entries with p_i >= t is at least top_p of the
//     surviving mass.
//   * Draw u ~ U(0, kept_mass) and find the token where the running sum of
//     kept probabilities crosses u (a block-wide prefix scan).
//
// Each binary-search step is one block reduction over the vocab; 32 steps are
// far cheaper than a sort and need no extra memory.
#include <cfloat>

#include "kernels/kernels.h"
#include "kernels/reduce.cuh"

namespace minivllm::kernels {

namespace {

constexpr int kThreads = 1024;

__device__ __forceinline__ float uniform_from_u64(uint64_t x) {
  // splitmix64 finaliser -> top 24 bits -> [0, 1)
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  x ^= x >> 31;
  return (float)(x >> 40) * (1.0f / 16777216.0f);
}

// Block-wide argmax (value, index); lowest index wins ties.
__device__ void block_argmax(float& v, int& idx) {
  __shared__ float sv[32];
  __shared__ int si[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, v, o);
    int oi = __shfl_xor_sync(0xffffffffu, idx, o);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  __syncthreads();
  if (lane == 0) { sv[warp] = v; si[warp] = idx; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x / 32;
    v = lane < nw ? sv[lane] : -FLT_MAX;
    idx = lane < nw ? si[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, o);
      int oi = __shfl_xor_sync(0xffffffffu, idx, o);
      if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) { sv[0] = v; si[0] = idx; }
  }
  __syncthreads();
  v = sv[0];
  idx = si[0];
}

__global__ void __launch_bounds__(kThreads)
    sample_kernel(const float* __restrict__ logits, int V, const float* __restrict__ temperature,
                  const float* __restrict__ top_p, const int* __restrict__ top_k,
                  const uint64_t* __restrict__ random, int* __restrict__ out_tokens,
                  float* __restrict__ out_logprobs) {
  const int r = blockIdx.x;
  const float* x = logits + (size_t)r * V;

  // ---- max / argmax and log-sum-exp of the raw logits (for logprobs)
  float best = -FLT_MAX;
  int best_i = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float v = x[i];
    if (v > best || (v == best && i < best_i)) { best = v; best_i = i; }
  }
  block_argmax(best, best_i);
  const float mx = best;
  float se = 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) se += __expf(x[i] - mx);
  const float log_z = mx + __logf(block_reduce_sum(se));

  const float temp = temperature[r];
  int chosen = best_i;
  if (temp > 0.f) {
    const float inv_t = 1.f / temp;
    auto prob = [&](int i) { return __expf((x[i] - mx) * inv_t); };  // in (0, 1]

    // ---- top-k threshold
    float lo = 0.f;  // invariant: count(p >= lo) >= k
    const int k = top_k[r];
    if (k > 0 && k < V) {
      float hi = 1.f + 1e-6f;  // count(p >= hi) == 0 < k
      for (int it = 0; it < 32; ++it) {
        float mid = 0.5f * (lo + hi);
        float c = 0.f;
        for (int i = threadIdx.x; i < V; i += blockDim.x) c += prob(i) >= mid ? 1.f : 0.f;
        c = block_reduce_sum(c);
        if (c >= (float)k) lo = mid; else hi = mid;
      }
    }
    // ---- top-p threshold (searched above the top-k threshold)
    float kept = 0.f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) { float p = prob(i); kept += p >= lo ? p : 0.f; }
    kept = block_reduce_sum(kept);
    const float tp = top_p[r];
    if (tp < 1.f) {
      float target = tp * kept;
      float plo = lo, phi = 1.f + 1e-6f;  // invariant: mass(p >= plo) >= target
      for (int it = 0; it < 32; ++it) {
        float mid = 0.5f * (plo + phi);
        float m = 0.f;
        for (int i = threadIdx.x; i < V; i += blockDim.x) { float p = prob(i); m += p >= mid ? p : 0.f; }
        m = block_reduce_sum(m);
        if (m >= target) plo = mid; else phi = mid;
      }
      lo = plo;
      kept = 0.f;
      for (int i = threadIdx.x; i < V; i += blockDim.x) { float p = prob(i); kept += p >= lo ? p : 0.f; }
      kept = block_reduce_sum(kept);
    }

    // ---- inverse-CDF sampling over the kept set. Each thread owns a
    // contiguous chunk of the vocab so a prefix scan over chunk sums tells
    // every thread whether the target lies inside its chunk.
    const float u = uniform_from_u64(random[r]) * kept;
    const int chunk = (V + blockDim.x - 1) / blockDim.x;
    const int b = threadIdx.x * chunk, e = min(V, b + chunk);
    float local = 0.f;
    for (int i = b; i < e; ++i) { float p = prob(i); local += p >= lo ? p : 0.f; }

    __shared__ float scan[kThreads];
    __shared__ int pick;
    scan[threadIdx.x] = local;
    if (threadIdx.x == 0) pick = -1;
    __syncthreads();
    for (int off = 1; off < blockDim.x; off <<= 1) {  // Hillis-Steele inclusive scan
      float add = threadIdx.x >= off ? scan[threadIdx.x - off] : 0.f;
      __syncthreads();
      scan[threadIdx.x] += add;
      __syncthreads();
    }
    float run = scan[threadIdx.x] - local;  // exclusive prefix
    if (u >= run && u < run + local) {
      int last = -1;
      for (int i = b; i < e; ++i) {
        float p = prob(i);
        if (p < lo) continue;
        last = i;
        run += p;
        if (u < run) break;
      }
      pick = last;
    }
    __syncthreads();
    if (pick >= 0) chosen = pick;  // fp rounding at the very end falls back to argmax
  }

  if (threadIdx.x == 0) {
    out_tokens[r] = chosen;
    if (out_logprobs) out_logprobs[r] = x[chosen] - log_z;
  }
}

}  // namespace

void sample(const float* logits, int n_rows, int V, const float* temperature, const float* top_p,
            const int* top_k, const uint64_t* random, int* out_tokens, float* out_logprobs,
            cudaStream_t s) {
  if (n_rows == 0) return;
  sample_kernel<<<n_rows, kThreads, 0, s>>>(logits, V, temperature, top_p, top_k, random,
                                            out_tokens, out_logprobs);
  CUDA_CHECK_LAUNCH();
}

}  // namespace minivllm::kernels
