// Warp- and block-level reductions shared by several kernels.
#pragma once

#include <cuda_runtime.h>

#include <cfloat>

namespace minivllm::kernels {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Sum across the whole thread block; every thread receives the result.
// Works for any blockDim.x that is a multiple of 32 (up to 1024).
__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float shared[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  __syncthreads();  // protect `shared` from a previous call
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  v = (lane < nwarps) ? shared[lane] : 0.f;
  return warp_reduce_sum(v);
}

__device__ __forceinline__ float block_reduce_max(float v) {
  __shared__ float shared[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_reduce_max(v);
  __syncthreads();
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  v = (lane < nwarps) ? shared[lane] : -FLT_MAX;
  return warp_reduce_max(v);
}

}  // namespace minivllm::kernels
