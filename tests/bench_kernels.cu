// Kernel microbenchmarks: time individual kernels at model-relevant shapes
// and report effective memory bandwidth. Useful for seeing *why* decode is
// memory bound and how much each kernel variant achieves.
#include <cstdio>
#include <vector>

#include "common/cuda_utils.h"
#include "kernels/kernels.h"

using namespace minivllm;
namespace k = minivllm::kernels;

template <typename F>
static float time_us(F&& f, int iters = 200) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int i = 0; i < 10; ++i) f();
  cudaEventRecord(a);
  for (int i = 0; i < iters; ++i) f();
  cudaEventRecord(b);
  cudaEventSynchronize(b);
  float ms;
  cudaEventElapsedTime(&ms, a, b);
  return ms * 1000.f / iters;
}

int main() {
  const int H = 1024, I = 512, E = 32, TOPK = 8;
  // Weights large enough to defeat the L2 cache between iterations: allocate
  // several copies and rotate.
  const size_t pool = (size_t)512 << 20;  // 512M bf16 = 1 GB, far larger than L2
  DeviceBuffer<bf16> W(pool);
  DeviceBuffer<bf16> X((size_t)4096 * H), Y((size_t)4096 * 49155);
  cudaMemset(W.data(), 0, W.bytes());
  cudaMemset(X.data(), 0, X.bytes());

  std::printf("Dense GEMM  C[M,N] = A[M,K] B[N,K]^T   (GB/s counts weight bytes only)\n");
  std::printf("%6s %6s %6s | %10s %8s | %10s %8s\n", "M", "N", "K", "skinny us", "GB/s", "wmma us", "GB/s");
  for (auto [N, K] : {std::pair{2048, 1024}, std::pair{1024, 1024}}) {
    for (int M : {1, 2, 4, 8, 16, 32, 64, 128, 512, 2048}) {
      size_t wbytes = (size_t)N * K * 2;
      int rot = 0;
      int ncopies = (int)(pool / ((size_t)N * K));
      auto run = [&] {
        const bf16* w = W.data() + (size_t)(rot++ % ncopies) * N * K;
        k::gemm(X.data(), w, Y.data(), M, N, K, 1.f, 0);
      };
      k::set_skinny_max_rows(16);
      float ts = time_us(run);
      k::set_skinny_max_rows(0);
      float tw = time_us(run);
      std::printf("%6d %6d %6d | %10.1f %8.1f | %10.1f %8.1f  %6.1f TFLOP/s\n", M, N, K, ts,
                  wbytes / ts / 1e3, tw, wbytes / tw / 1e3, 2.0 * M * N * K / tw / 1e6);
    }
  }
  k::set_skinny_max_rows(8);

  std::printf("\nMoE layer (E=%d, top-%d, H=%d, I=%d): routing + 2 grouped GEMMs\n", E, TOPK, H, I);
  for (int T : {1, 4, 16, 32, 64, 128, 256, 1024, 2048})
  for (int bm : {16, 64, 128}) {
    int cap = ((T * TOPK + E * (bm - 1)) + bm - 1) / bm * bm;
    DeviceBuffer<float> logits((size_t)T * E), tw((size_t)T * TOPK);
    DeviceBuffer<int> tid((size_t)T * TOPK), sorted(cap), pos((size_t)T * TOPK), tile(cap / 16);
    DeviceBuffer<bf16> router((size_t)E * H), xin((size_t)cap * H), mid((size_t)cap * 2 * I),
        act((size_t)cap * I), yo((size_t)cap * H), out((size_t)T * H);
    cudaMemset(router.data(), 0, router.bytes());
    // Random routing so the expert distribution is realistic.
    std::vector<float> lg((size_t)T * E);
    for (auto& v : lg) v = (float)(rand() % 1000) / 100.f;
    logits.copy_from_host(lg.data(), lg.size());
    int rot = 0;
    auto run = [&] {
      const bf16* w_in = W.data() + (size_t)(rot % 8) * E * 2 * I * H * 2;
      const bf16* w_out = w_in + (size_t)E * 2 * I * H;
      ++rot;
      k::moe_topk(logits.data(), T, E, TOPK, true, tid.data(), tw.data(), 0);
      k::moe_align(tid.data(), T, TOPK, E, bm, sorted.data(), pos.data(), tile.data(), cap, 0);
      k::moe_permute(X.data(), sorted.data(), xin.data(), cap, TOPK, H, 0);
      k::grouped_gemm(xin.data(), w_in, mid.data(), cap, 2 * I, H, tile.data(), sorted.data(), bm, T, 0);
      k::silu_and_mul(mid.data(), act.data(), cap, I, 0);
      k::grouped_gemm(act.data(), w_out, yo.data(), cap, H, I, tile.data(), sorted.data(), bm, T, 0);
      k::moe_unpermute(yo.data(), pos.data(), tw.data(), out.data(), T, TOPK, H, 0);
    };
    float t = time_us(run, 50);
    // Distinct experts touched (expected): E * (1 - (1 - k/E)^T)
    double touched = E * (1.0 - std::pow(1.0 - (double)TOPK / E, T));
    double bytes = touched * 3.0 * I * H * 2;
    double flops = 2.0 * T * TOPK * 3.0 * I * H;
    std::printf("  T=%5d bm=%3d  %8.1f us   %6.1f GB/s (weights)   %6.2f TFLOP/s\n", T, bm, t,
                bytes / t / 1e3, flops / t / 1e6);
  }
  return 0;
}
