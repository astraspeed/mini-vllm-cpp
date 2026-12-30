// Memory-bound "glue" kernels: embedding lookup, RMSNorm, RoPE, SiLU, ...
//
// These are simple on purpose. Each is one pass over its data, vectorised
// where it is trivial to do so; their cost is dominated by memory traffic.
#include "kernels/kernels.h"
#include "kernels/reduce.cuh"

namespace minivllm::kernels {

// ----------------------------------------------------------------- embedding
__global__ void embedding_kernel(const int* __restrict__ ids, const bf16* __restrict__ table,
                                 bf16* __restrict__ out, int H, float scale) {
  // @lab-begin lab03 One block per token t: copy row ids[t] of the table into row t of out, multiplied by scale. Threads stride over the H columns.
  int t = blockIdx.x;
  const bf16* row = table + (size_t)ids[t] * H;
  bf16* dst = out + (size_t)t * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x)
    dst[i] = __float2bfloat16(__bfloat162float(row[i]) * scale);
  // @lab-stub
  // @lab-end
}

void embedding(const int* ids, const bf16* table, bf16* out, int T, int H, float scale,
               cudaStream_t s) {
  if (T == 0) return;
  embedding_kernel<<<T, 256, 0, s>>>(ids, table, out, H, scale);
  CUDA_CHECK_LAUNCH();
}

// ------------------------------------------------------------------- rmsnorm
// One block per token row. x is read once into registers/shared memory to
// compute sum(x^2), then normalised and scaled by the learned weight.
template <bool kAdd>
__global__ void rmsnorm_kernel(bf16* __restrict__ residual, const bf16* __restrict__ delta,
                               float scale, const bf16* __restrict__ w, bf16* __restrict__ out,
                               int H, float eps) {
  extern __shared__ float row[];  // H floats
  int t = blockIdx.x;
  bf16* x = residual + (size_t)t * H;
  float ss = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float v = __bfloat162float(x[i]);
    if constexpr (kAdd) {
      v += scale * __bfloat162float(delta[(size_t)t * H + i]);
      bf16 r = __float2bfloat16(v);
      x[i] = r;               // write back the updated residual stream
      v = __bfloat162float(r);  // keep exactly what was stored
    }
    row[i] = v;
    ss += v * v;
  }
  ss = block_reduce_sum(ss);
  float inv = rsqrtf(ss / H + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    // Match HF: normalise in fp32, round to bf16, then multiply by the weight.
    float n = __bfloat162float(__float2bfloat16(row[i] * inv));
    out[(size_t)t * H + i] = __float2bfloat16(n * __bfloat162float(w[i]));
  }
}

void rmsnorm(const bf16* x, const bf16* w, bf16* out, int T, int H, float eps, cudaStream_t s) {
  if (T == 0) return;
  rmsnorm_kernel<false><<<T, 256, H * sizeof(float), s>>>(const_cast<bf16*>(x), nullptr, 0.f, w,
                                                          out, H, eps);
  CUDA_CHECK_LAUNCH();
}

void add_rmsnorm(bf16* residual, const bf16* delta, float scale, const bf16* w, bf16* out, int T,
                 int H, float eps, cudaStream_t s) {
  if (T == 0) return;
  rmsnorm_kernel<true><<<T, 256, H * sizeof(float), s>>>(residual, delta, scale, w, out, H, eps);
  CUDA_CHECK_LAUNCH();
}

__global__ void add_scaled_kernel(bf16* __restrict__ r, const bf16* __restrict__ d, float scale,
                                  int64_t n) {
  // @lab-begin lab03 One thread per element: r[i] = r[i] + scale * d[i] in fp32, stored as bf16. Guard i < n.
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) r[i] = __float2bfloat16(__bfloat162float(r[i]) + scale * __bfloat162float(d[i]));
  // @lab-stub
  // @lab-end
}

void add_scaled(bf16* residual, const bf16* delta, float scale, int64_t n, cudaStream_t s) {
  if (n == 0) return;
  add_scaled_kernel<<<(unsigned)ceil_div(n, 256), 256, 0, s>>>(residual, delta, scale, n);
  CUDA_CHECK_LAUNCH();
}

// ---------------------------------------------------------------------- rope
// Each thread rotates one (x_i, x_{i+d/2}) pair of one head:
//   x_i'       = x_i * cos(p*f_i) - x_{i+d/2} * sin(p*f_i)
//   x_{i+d/2}' = x_{i+d/2} * cos(p*f_i) + x_i * sin(p*f_i)
// with f_i = theta^(-2i/d).
__global__ void rope_kernel(bf16* __restrict__ q, bf16* __restrict__ k, int q_stride, int k_stride,
                            const int* __restrict__ positions, int n_q_heads, int n_kv_heads,
                            int head_dim, float theta) {
  int t = blockIdx.x;
  int half = head_dim / 2;
  float pos = (float)positions[t];
  int total = (n_q_heads + n_kv_heads) * half;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    int head = idx / half;
    int i = idx % half;
    bf16* base = head < n_q_heads ? q + (size_t)t * q_stride + head * head_dim
                                  : k + (size_t)t * k_stride + (head - n_q_heads) * head_dim;
    // Same arithmetic as HF: inv_freq in fp32, angle = pos * inv_freq in fp32.
    float inv_freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
    float angle = pos * inv_freq;
    float sn, cs;
    sincosf(angle, &sn, &cs);
    cs = __bfloat162float(__float2bfloat16(cs));  // HF casts cos/sin to the model dtype
    sn = __bfloat162float(__float2bfloat16(sn));
    float x0 = __bfloat162float(base[i]);
    float x1 = __bfloat162float(base[i + half]);
    base[i] = __float2bfloat16(x0 * cs - x1 * sn);
    base[i + half] = __float2bfloat16(x1 * cs + x0 * sn);
  }
}

void rope(bf16* q, bf16* k, int q_stride, int k_stride, const int* positions, int T, int n_q_heads,
          int n_kv_heads, int head_dim, float theta, cudaStream_t s) {
  if (T == 0) return;
  rope_kernel<<<T, 256, 0, s>>>(q, k, q_stride, k_stride, positions, n_q_heads, n_kv_heads,
                                head_dim, theta);
  CUDA_CHECK_LAUNCH();
}

// --------------------------------------------------------------- gather rows
__global__ void gather_rows_kernel(const bf16* __restrict__ in, const int* __restrict__ rows,
                                   bf16* __restrict__ out, int H) {
  // @lab-begin lab03 One block per output row r: copy row rows[r] of in to row r of out. Rows are H bf16 (H % 8 == 0): copy 16 bytes (uint4) per thread per step.
  int r = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(in + (size_t)rows[r] * H);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * H);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
  // @lab-stub
  // @lab-end
}

void gather_rows(const bf16* in, const int* rows, bf16* out, int n_rows, int H, cudaStream_t s) {
  if (n_rows == 0) return;
  gather_rows_kernel<<<n_rows, 128, 0, s>>>(in, rows, out, H);
  CUDA_CHECK_LAUNCH();
}

// -------------------------------------------------------------- silu_and_mul
__global__ void silu_and_mul_kernel(const bf16* __restrict__ in, bf16* __restrict__ out, int I) {
  // @lab-begin lab03 One block per row r: out[r, i] = silu(gate) * up with gate = in[r, i], up = in[r, I + i], silu(g) = g / (1 + e^-g). Round silu(g) to bf16 before multiplying (as PyTorch does).
  int r = blockIdx.x;
  const bf16* gate = in + (size_t)r * 2 * I;
  const bf16* up = gate + I;
  for (int i = threadIdx.x; i < I; i += blockDim.x) {
    float g = __bfloat162float(gate[i]);
    float silu = __bfloat162float(__float2bfloat16(g / (1.f + __expf(-g))));
    out[(size_t)r * I + i] = __float2bfloat16(silu * __bfloat162float(up[i]));
  }
  // @lab-stub
  // @lab-end
}

void silu_and_mul(const bf16* in, bf16* out, int R, int I, cudaStream_t s) {
  if (R == 0) return;
  silu_and_mul_kernel<<<R, 256, 0, s>>>(in, out, I);
  CUDA_CHECK_LAUNCH();
}

// --------------------------------------------------------- reshape_and_cache
// One block per token; copies its K and V vectors into the paged cache.
__global__ void reshape_and_cache_kernel(const bf16* __restrict__ k, const bf16* __restrict__ v,
                                         int kv_stride, bf16* __restrict__ k_cache,
                                         bf16* __restrict__ v_cache,
                                         const int* __restrict__ slot_mapping, int row_elems) {
  int t = blockIdx.x;
  int slot = slot_mapping[t];
  if (slot < 0) return;  // padding token
  const uint4* ks = reinterpret_cast<const uint4*>(k + (size_t)t * kv_stride);
  const uint4* vs = reinterpret_cast<const uint4*>(v + (size_t)t * kv_stride);
  uint4* kd = reinterpret_cast<uint4*>(k_cache + (size_t)slot * row_elems);
  uint4* vd = reinterpret_cast<uint4*>(v_cache + (size_t)slot * row_elems);
  for (int i = threadIdx.x; i < row_elems / 8; i += blockDim.x) {
    kd[i] = ks[i];
    vd[i] = vs[i];
  }
}

void reshape_and_cache(const bf16* k, const bf16* v, int kv_stride, bf16* k_cache, bf16* v_cache,
                       const int* slot_mapping, int T, int n_kv_heads, int head_dim,
                       cudaStream_t s) {
  if (T == 0) return;
  reshape_and_cache_kernel<<<T, 64, 0, s>>>(k, v, kv_stride, k_cache, v_cache, slot_mapping,
                                            n_kv_heads * head_dim);
  CUDA_CHECK_LAUNCH();
}

}  // namespace minivllm::kernels
