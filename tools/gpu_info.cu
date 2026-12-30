// gpu_info: what is this GPU, and how fast can it actually read memory?
//
// Week 1 of the course uses these numbers for roofline estimates: a decode
// step must read every active weight once, so
//     time per token >= bytes of active weights / measured read bandwidth.
//
// The bandwidth test streams a large buffer with 16-byte loads and sums it,
// which is the access pattern of a memory-bound decode GEMM.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#define CHECK(x)                                                                            \
  do {                                                                                      \
    cudaError_t e = (x);                                                                    \
    if (e != cudaSuccess) {                                                                 \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ sink) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = __ldg(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) *sink = acc;  // practically never true; keeps the loads alive
}

int main() {
  int dev = 0;
  CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  CHECK(cudaGetDeviceProperties(&p, dev));
  size_t free_b = 0, total_b = 0;
  CHECK(cudaMemGetInfo(&free_b, &total_b));
  int mem_clock_khz = 0, bus_width = 0;
  cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
  cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev);

  std::printf("GPU               %s\n", p.name);
  std::printf("compute cap.      %d.%d  (sm_%d%d)%s\n", p.major, p.minor, p.major, p.minor,
              p.major >= 8 ? "" : "  -- the course needs 8.0 or newer (bf16 tensor cores, cp.async)");
  std::printf("SMs               %d\n", p.multiProcessorCount);
  std::printf("warp size         %d\n", p.warpSize);
  std::printf("max threads/block %d\n", p.maxThreadsPerBlock);
  std::printf("shared mem/SM     %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
  std::printf("L2 cache          %d MB\n", p.l2CacheSize >> 20);
  std::printf("memory            %.1f GB total, %.1f GB free\n", total_b / 1e9, free_b / 1e9);
  // The clock attribute means different things for different memory types
  // (some report the effective data rate, some half of it), so we print the
  // raw values and rely on the measurement below.
  std::printf("memory bus        %d-bit, clock attribute %d MHz\n", bus_width, mem_clock_khz / 1000);

  // Measured read bandwidth on a buffer much larger than L2.
  const size_t bytes = std::min<size_t>((size_t)1 << 30, free_b / 4);
  const size_t n = bytes / sizeof(uint4);
  uint4* buf = nullptr;
  unsigned* sink = nullptr;
  CHECK(cudaMalloc(&buf, n * sizeof(uint4)));
  CHECK(cudaMalloc(&sink, sizeof(unsigned)));
  CHECK(cudaMemset(buf, 1, n * sizeof(uint4)));
  const int blocks = p.multiProcessorCount * 8, threads = 256;
  read_kernel<<<blocks, threads>>>(buf, n, sink);  // warm-up
  CHECK(cudaDeviceSynchronize());
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  std::vector<float> ms;
  for (int r = 0; r < 10; ++r) {
    cudaEventRecord(a);
    read_kernel<<<blocks, threads>>>(buf, n, sink);
    cudaEventRecord(b);
    CHECK(cudaEventSynchronize(b));
    float t = 0;
    cudaEventElapsedTime(&t, a, b);
    ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  const double gbps = n * sizeof(uint4) / (ms[ms.size() / 2] * 1e-3) / 1e9;
  std::printf("measured read BW  %.0f GB/s (median of 10 reads of %.2f GB)\n", gbps, bytes / 1e9);
  std::printf("\nRoofline for decode: ms/token >= GB of active weights / %.0f GB/s * 1000\n", gbps);
  cudaFree(buf);
  cudaFree(sink);
  return 0;
}
