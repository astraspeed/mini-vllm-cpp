// Tensor-core GEMM:  C[M,N] = alpha * A[M,K] * B[N,K]^T   (bf16 in, fp32 accumulate)
//
// This is a classic "tiled GEMM" written for clarity:
//
//   * The output is split into BM x BN tiles; one thread block computes one tile.
//   * The block walks along K in steps of BK. For every step it copies a BMxBK
//     slice of A and a BNxBK slice of B into shared memory, then every warp
//     multiplies its sub-tile using WMMA (warp-level 16x16x16 tensor-core MMA).
//   * Copies use cp.async (Ampere+) into a 2-stage ring buffer so that the
//     load of step k+1 overlaps the math of step k ("double buffering").
//   * Out-of-range rows/columns are zero-filled by cp.async's src-size operand,
//     so M and N need not be multiples of the tile size. K must be a multiple of 8
//     (16-byte rows), which holds for every model dimension we care about.
//
// Rows of A and C may be strided (lda/ldc >= K/N), and blockIdx.z can walk a
// batch of independent problems at fixed pointer strides; MLA attention uses
// this to apply a different small matrix per attention head.
//
// The same kernel doubles as the Mixture-of-Experts *grouped* GEMM: when
// `tile_expert` is non-null, row tile i multiplies against expert
// tile_expert[i]'s weight matrix (B + e*N*K). The MoE layer arranges tokens so
// that each BM-row tile contains tokens routed to a single expert.
#include <cuda_bf16.h>  // must precede mma.h so bf16 WMMA fragments are defined
#include <mma.h>

#include <algorithm>
#include <type_traits>

#include "kernels/kernels.h"

namespace minivllm::kernels {

using namespace nvcuda;

namespace {

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  int src_size = valid ? 16 : 0;  // 0 => fill the 16 bytes with zeros
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(gmem),
               "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Leading dimensions and batch strides (in elements). Dense defaults:
// lda = K, ldc = N, batch of 1.
struct Strides {
  int lda, ldc;
  long long sA, sB, sC;
};

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ bf16 from_float<bf16>(float v) { return __float2bfloat16(v); }

// BM x BN output tile per block, WARPS_M x WARPS_N warps, each warp owning a
// (BM/WARPS_M) x (BN/WARPS_N) sub-tile made of 16x16 WMMA fragments.
// STAGES-deep cp.async ring buffer in dynamic shared memory.
template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES>
struct TileConfig {
  static constexpr int kThreads = WARPS_M * WARPS_N * 32;
  static constexpr int LDS = BK + 8;  // +8 bf16 padding avoids shared-memory bank conflicts
  static constexpr size_t kSmemBytes = (size_t)STAGES * (BM + BN) * LDS * sizeof(bf16);
};

template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES, typename OutT>
__global__ void __launch_bounds__(WARPS_M* WARPS_N * 32)
    gemm_kernel(const bf16* __restrict__ A, const bf16* __restrict__ B, OutT* __restrict__ C,
                int M, int N, int K, float alpha, const int* __restrict__ tile_expert,
                const int* __restrict__ sorted_ids, Strides st) {
  using Cfg = TileConfig<BM, BN, BK, WARPS_M, WARPS_N, STAGES>;
  constexpr int NUM_THREADS = Cfg::kThreads;
  constexpr int WTM = BM / WARPS_M;  // warp tile rows
  constexpr int WTN = BN / WARPS_N;  // warp tile cols
  constexpr int FM = WTM / 16;       // fragments per warp (rows)
  constexpr int FN = WTN / 16;       // fragments per warp (cols)
  constexpr int LDS = Cfg::LDS;
  constexpr int CHUNKS_PER_ROW = BK / 8;  // 16-byte chunks per tile row
  static_assert(BM % (16 * WARPS_M) == 0 && BN % (16 * WARPS_N) == 0, "bad warp layout");
  static_assert((BM * CHUNKS_PER_ROW) % NUM_THREADS == 0, "A tile not evenly divisible");
  static_assert((BN * CHUNKS_PER_ROW) % NUM_THREADS == 0, "B tile not evenly divisible");
  static_assert(STAGES >= 2, "need at least double buffering");

  extern __shared__ __align__(128) unsigned char smem_raw[];
  bf16* As = reinterpret_cast<bf16*>(smem_raw);       // [STAGES][BM][LDS]
  bf16* Bs = As + (size_t)STAGES * BM * LDS;          // [STAGES][BN][LDS]

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  A += blockIdx.z * st.sA;
  B += blockIdx.z * st.sB;
  C += blockIdx.z * st.sC;
  const int lda = st.lda, ldc = st.ldc;
  if (tile_expert) {
    int e = tile_expert[blockIdx.y];
    if (e < 0) return;  // tile beyond the last expert group
    B += (size_t)e * N * K;
    // Valid rows of an expert tile form a prefix; treat the rest as M's end
    // so padding rows are neither loaded nor stored.
    int cnt = 0;
    for (int r = 0; r < BM; r += NUM_THREADS) {
      int rr = r + threadIdx.x;
      cnt += __syncthreads_count(rr < BM && sorted_ids[m0 + rr] >= 0);
    }
    M = m0 + cnt;
  }
  if (m0 >= M) return;

  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;

  // Issue the asynchronous copies for K-step `kt` into ring slot `stage`.
  auto load_stage = [&](int stage, int kt) {
    const int k0 = kt * BK;
    bf16* as = As + (size_t)stage * BM * LDS;
    bf16* bs = Bs + (size_t)stage * BN * LDS;
#pragma unroll
    for (int c = tid; c < BM * CHUNKS_PER_ROW; c += NUM_THREADS) {
      int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * 8;
      int gm = m0 + r, gk = k0 + col;
      bool valid = gm < M && gk < K;
      cp_async_16(as + r * LDS + col, valid ? A + (size_t)gm * lda + gk : A, valid);
    }
#pragma unroll
    for (int c = tid; c < BN * CHUNKS_PER_ROW; c += NUM_THREADS) {
      int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * 8;
      int gn = n0 + r, gk = k0 + col;
      bool valid = gn < N && gk < K;
      cp_async_16(bs + r * LDS + col, valid ? B + (size_t)gn * K + gk : B, valid);
    }
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.f);

  // Software pipeline: keep STAGES-1 K-steps in flight ahead of the math.
  // Every iteration commits exactly one (possibly empty) group, so
  // "wait until at most STAGES-2 groups are pending" means "step kt landed".
  const int KT = (K + BK - 1) / BK;
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < KT) load_stage(st, st);
    cp_async_commit();
  }
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();  // data for kt visible to all; slot (kt-1)%STAGES free again
    const int next = kt + STAGES - 1;
    if (next < KT) load_stage(next % STAGES, next);
    cp_async_commit();

    const bf16* as = As + (size_t)(kt % STAGES) * BM * LDS;
    const bf16* bs = Bs + (size_t)(kt % STAGES) * BN * LDS;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a_frag[FM];
      // B is stored [n][k]; viewed as a KxN matrix that is column-major.
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b_frag[FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(a_frag[i], as + (warp_m * WTM + i * 16) * LDS + kk, LDS);
#pragma unroll
      for (int j = 0; j < FN; ++j)
        wmma::load_matrix_sync(b_frag[j], bs + (warp_n * WTN + j * 16) * LDS + kk, LDS);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();  // all warps done with the ring buffer before reusing it

  // Epilogue: fragments have an opaque register layout, so stage each one
  // through shared memory (1 KB per warp, reusing the ring buffer), then
  // write it out with bounds checks and scaling.
  static_assert(Cfg::kSmemBytes >= WARPS_M * WARPS_N * 256 * sizeof(float), "staging too small");
  float* stage = reinterpret_cast<float*>(smem_raw) + warp * 256;
#pragma unroll
  for (int i = 0; i < FM; ++i) {
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      wmma::store_matrix_sync(stage, acc[i][j], 16, wmma::mem_row_major);
      __syncwarp();
      const int row0 = m0 + warp_m * WTM + i * 16;
      const int col0 = n0 + warp_n * WTN + j * 16;
#pragma unroll
      for (int e = lane; e < 256; e += 32) {
        int r = e / 16, c = e % 16;
        int gm = row0 + r, gn = col0 + c;
        if (gm < M && gn < N) C[(size_t)gm * ldc + gn] = from_float<OutT>(alpha * stage[e]);
      }
      __syncwarp();
    }
  }
}

// ---------------------------------------------------------------------------
// Skinny GEMM for decode (M <= 16 rows).
//
// With only a handful of tokens, a linear layer is a matrix-*vector* product:
// every weight is used once per token, so the kernel is limited purely by how
// fast it can stream B from DRAM. Tensor-core tiles buy nothing here; what
// matters is keeping many wide, coalesced loads in flight. So:
//   * the few rows of A are staged in shared memory (in K chunks),
//   * each warp owns SK_NPW output columns (= rows of B) and streams those B
//     rows with 16-byte loads, lane l covering k = 8l, 8l+256, ...,
//   * every lane keeps SK_NPW x rows partial dot products in registers, then
//     a warp shuffle reduction produces the outputs.
// In grouped (MoE) mode a block works on one expert's row tile; the tile's
// valid rows are always a prefix (moe_align fills groups front to back), so
// padding rows cost nothing.
constexpr int SK_WARPS = 4;   // warps per block
constexpr int SK_NPW = 4;     // output columns per warp
constexpr int SK_KC = 1024;   // K chunk staged in shared memory

__device__ __forceinline__ float dot8(const uint4& a, const uint4& b) {
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 x = __bfloat1622float2(a2[i]), y = __bfloat1622float2(b2[i]);
    s = fmaf(x.x, y.x, s);
    s = fmaf(x.y, y.y, s);
  }
  return s;
}

// MR: compile-time upper bound on the rows in a tile (1, 2, 4, 8 or 16).
// U:  how many 256-element K steps each lane loads before doing any math, so
//     that U * SK_NPW independent 16-byte loads are in flight per thread.
template <int MR, int U, typename OutT>
__global__ void __launch_bounds__(SK_WARPS * 32)
    skinny_gemm_kernel(const bf16* __restrict__ A, const bf16* __restrict__ B,
                       OutT* __restrict__ C, int M, int N, int K, float alpha,
                       const int* __restrict__ tile_expert, const int* __restrict__ sorted_ids,
                       int block_m, Strides st) {
  __shared__ __align__(16) bf16 As[MR * SK_KC];
  A += blockIdx.z * st.sA;
  B += blockIdx.z * st.sB;
  C += blockIdx.z * st.sC;
  int row0 = 0, rows = M;
  if (tile_expert) {
    int e = tile_expert[blockIdx.y];
    if (e < 0) return;
    B += (size_t)e * N * K;
    row0 = blockIdx.y * block_m;
    int valid = threadIdx.x < block_m && sorted_ids[row0 + threadIdx.x] >= 0;
    rows = __syncthreads_count(valid);
  }
  rows = min(rows, MR);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n_base = (blockIdx.x * SK_WARPS + warp) * SK_NPW;

  float acc[SK_NPW][MR];
#pragma unroll
  for (int j = 0; j < SK_NPW; ++j)
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[j][r] = 0.f;

  for (int k0 = 0; k0 < K; k0 += SK_KC) {
    const int kc = min(SK_KC, K - k0);
    const int chunks = kc / 8;
    __syncthreads();
    for (int i = threadIdx.x; i < rows * chunks; i += blockDim.x) {
      int r = i / chunks, c = (i % chunks) * 8;
      *reinterpret_cast<uint4*>(&As[r * SK_KC + c]) =
          *reinterpret_cast<const uint4*>(&A[(size_t)(row0 + r) * st.lda + k0 + c]);
    }
    __syncthreads();
    for (int kb = lane * 8; kb < kc; kb += 256 * U) {
      uint4 b[U][SK_NPW];
#pragma unroll
      for (int u = 0; u < U; ++u)
#pragma unroll
        for (int j = 0; j < SK_NPW; ++j) {
          int n = n_base + j, k = kb + u * 256;
          b[u][j] = (n < N && k < kc)
                        ? __ldg(reinterpret_cast<const uint4*>(B + (size_t)n * K + k0 + k))
                        : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
      for (int u = 0; u < U; ++u) {
        int k = kb + u * 256;
        if (k >= kc) break;
#pragma unroll
        for (int r = 0; r < MR; ++r) {
          if (r < rows) {
            uint4 a = *reinterpret_cast<const uint4*>(&As[r * SK_KC + k]);
#pragma unroll
            for (int j = 0; j < SK_NPW; ++j) acc[j][r] += dot8(a, b[u][j]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int j = 0; j < SK_NPW; ++j) {
    const int n = n_base + j;
#pragma unroll
    for (int r = 0; r < MR; ++r) {
      if (r < rows) {
        float v = acc[j][r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && n < N) C[(size_t)(row0 + r) * st.ldc + n] = from_float<OutT>(alpha * v);
      }
    }
  }
}

// max_rows: upper bound on rows per tile (dense: M; grouped: tokens per expert).
template <typename OutT>
void launch_skinny(const bf16* A, const bf16* B, OutT* C, int M, int N, int K, float alpha,
                   const int* tile_expert, const int* sorted_ids, int block_m, int num_tiles,
                   int max_rows, cudaStream_t s, Strides st, int batch = 1) {
  dim3 grid((unsigned)ceil_div(N, SK_WARPS * SK_NPW), (unsigned)num_tiles, (unsigned)batch);
  dim3 block(SK_WARPS * 32);
#define SK_LAUNCH(MR, U) \
  skinny_gemm_kernel<MR, U, OutT><<<grid, block, 0, s>>>(A, B, C, M, N, K, alpha, tile_expert, sorted_ids, block_m, st)
  if (max_rows <= 1) SK_LAUNCH(1, 4);
  else if (max_rows <= 2) SK_LAUNCH(2, 4);
  else if (max_rows <= 4) SK_LAUNCH(4, 2);
  else if (max_rows <= 8) SK_LAUNCH(8, 2);
  else SK_LAUNCH(16, 1);
#undef SK_LAUNCH
  CUDA_CHECK_LAUNCH();
}

template <int BM, int BN, int BK, int WM, int WN, int ST, typename OutT>
void launch(const bf16* A, const bf16* B, OutT* C, int M, int N, int K, float alpha,
            const int* tile_expert, const int* sorted_ids, cudaStream_t s, Strides st, int batch = 1) {
  using Cfg = TileConfig<BM, BN, BK, WM, WN, ST>;
  auto kernel = gemm_kernel<BM, BN, BK, WM, WN, ST, OutT>;
  static bool configured = false;  // opt in to >48 KB of dynamic shared memory once
  if (!configured) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)Cfg::kSmemBytes));
    configured = true;
  }
  dim3 grid((unsigned)ceil_div(N, BN), (unsigned)ceil_div(M, BM), (unsigned)batch);
  kernel<<<grid, Cfg::kThreads, Cfg::kSmemBytes, s>>>(A, B, C, M, N, K, alpha, tile_expert,
                                                      sorted_ids, st);
  CUDA_CHECK_LAUNCH();
}

// Pick a tile shape for the problem. Small M (decode) is memory bound: we
// want many blocks streaming B, so use short, narrow tiles. Large M is compute
// bound: use big tiles for data reuse.
int kSkinnyMaxRows = 8;  // dense GEMMs with at most this many rows use the skinny kernel

template <typename OutT>
void gemm_dispatch(const bf16* A, const bf16* B, OutT* C, int M, int N, int K, float alpha,
                   cudaStream_t s, Strides st, int batch) {
  if (M == 0 || N == 0 || batch == 0) return;
  if (K % 8 != 0 || st.lda % 8 != 0) throw std::runtime_error("gemm: K and lda must be multiples of 8");
  if (M <= kSkinnyMaxRows) launch_skinny<OutT>(A, B, C, M, N, K, alpha, nullptr, nullptr, 0, 1, M, s, st, batch);
  else if (M <= 16) launch<16, 64, 64, 1, 4, 4, OutT>(A, B, C, M, N, K, alpha, nullptr, nullptr, s, st, batch);
  else if (M <= 64) launch<64, 64, 64, 2, 2, 4, OutT>(A, B, C, M, N, K, alpha, nullptr, nullptr, s, st, batch);
  else launch<128, 128, 32, 2, 4, 4, OutT>(A, B, C, M, N, K, alpha, nullptr, nullptr, s, st, batch);
}

Strides dense(int N, int K) { return Strides{K, N, 0, 0, 0}; }

}  // namespace

void gemm(const bf16* A, const bf16* B, bf16* C, int M, int N, int K, float alpha, cudaStream_t s) {
  gemm_dispatch<bf16>(A, B, C, M, N, K, alpha, s, dense(N, K), 1);
}

void gemm(const bf16* A, const bf16* B, float* C, int M, int N, int K, float alpha,
          cudaStream_t s) {
  gemm_dispatch<float>(A, B, C, M, N, K, alpha, s, dense(N, K), 1);
}

void gemm_strided_batched(const bf16* A, int lda, long long stride_a, const bf16* B,
                          long long stride_b, bf16* C, int ldc, long long stride_c, int M, int N,
                          int K, int batch, float alpha, cudaStream_t s) {
  gemm_dispatch<bf16>(A, B, C, M, N, K, alpha, s, Strides{lda, ldc, stride_a, stride_b, stride_c},
                      batch);
}

void set_skinny_max_rows(int m) { kSkinnyMaxRows = m; }

void grouped_gemm(const bf16* A, const bf16* B, bf16* C, int max_rows, int N, int K,
                  const int* tile_expert, const int* sorted_ids, int block_m, int num_tokens,
                  cudaStream_t s) {
  if (max_rows == 0) return;
  if (K % 8 != 0) throw std::runtime_error("grouped_gemm: K must be a multiple of 8");
  switch (block_m) {
    case 16:  // few tokens per expert: memory bound, use the skinny kernel
      // An expert receives each token at most once, so a tile holds at most
      // min(num_tokens, 16) valid rows.
      launch_skinny<bf16>(A, B, C, max_rows, N, K, 1.f, tile_expert, sorted_ids, 16,
                          max_rows / 16, std::min(num_tokens, 16), s, dense(N, K));
      break;
    case 64: launch<64, 64, 64, 2, 2, 4, bf16>(A, B, C, max_rows, N, K, 1.f, tile_expert, sorted_ids, s, dense(N, K)); break;
    case 128: launch<128, 128, 32, 2, 4, 4, bf16>(A, B, C, max_rows, N, K, 1.f, tile_expert, sorted_ids, s, dense(N, K)); break;
    default: throw std::runtime_error("grouped_gemm: unsupported block_m");
  }
}

}  // namespace minivllm::kernels
