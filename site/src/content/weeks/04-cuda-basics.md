---
week: 4
slug: 04-cuda-basics
title: "CUDA I: threads, blocks and memory"
lab: Lab 3
labTitle: "Your first kernels"
status: lesson
summary: "The GPU execution model from scratch: kernels, threads, blocks, warps, device memory and coalescing. You write the engine's first four kernels."
---

## The question

Granite's embedding layer copies 2,048 bytes for each token in a batch. With 2,048 tokens, that is 4 MB to read and 4 MB to write. How do you split that work across thousands of GPU threads, and how do you know when your kernel is as fast as the hardware allows?

## Why a GPU

A CPU has a few powerful cores, built to make one thread fast. A GPU has many simpler cores, built to make *many* threads fast together. The GB10 has 48 **streaming multiprocessors** (SMs); each runs up to 1,536 threads at once, so over 70,000 threads can be resident on the chip. Every operation of a transformer (a GEMM, a normalization, an activation) is the same small computation repeated over millions of numbers. That is the workload GPUs are built for.

## The execution model

You write a **kernel**: a function that runs once *per thread*. Each thread learns which piece of the work is its own from its coordinates.

```cpp
// y[i] = a * x[i] + y[i]   for i in [0, n)
__global__ void axpy_kernel(float a, const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's global index
  if (i < n) y[i] = a * x[i] + y[i];               // guard: the grid may overshoot n
}

// host side: launch enough threads to cover n
int threads = 256;
int blocks = (n + threads - 1) / threads;          // ceil(n / 256)
axpy_kernel<<<blocks, threads>>>(2.0f, d_x, d_y, n);
```

- Threads are grouped into **blocks** of up to 1,024 threads (`blockDim.x`). The blocks form a **grid** (`gridDim.x`). Inside a kernel, `threadIdx.x` and `blockIdx.x` locate the thread.
- Each block runs on one SM, start to finish. Blocks may run in any order, at the same time or one after another, so **blocks must not depend on each other**.
- The hardware runs threads in groups of 32 called **warps**. The 32 threads of a warp execute the same instruction at the same time (SIMT: single instruction, multiple threads). If threads of a warp take different branches of an `if`, the warp runs both branches one after the other, with threads masked off. This is called *divergence*, and it wastes time but is never incorrect.

`__global__` marks a kernel (called from the host, runs on the device). `__device__` marks a helper function callable from kernels.

### Two common shapes

**One thread per element**, as in `axpy_kernel` above: simple, and right when every element is independent.

**One block per row**: when each row of a matrix is processed together (later, rows need a sum or a maximum), give each row a block and let its threads stride across the columns:

```cpp
// out[r, i] = in[r, i] + bias[i]    for a [R, H] matrix
__global__ void add_bias_kernel(const float* in, const float* bias, float* out, int H) {
  int r = blockIdx.x;                                  // one block per row
  for (int i = threadIdx.x; i < H; i += blockDim.x)    // threads stride over columns
    out[(size_t)r * H + i] = in[(size_t)r * H + i] + bias[i];
}
// launch: add_bias_kernel<<<R, 256>>>(in, bias, out, H);
```

The loop lets 256 threads cover a row of any width. Note the `(size_t)` cast: `r * H` overflows `int` for large tensors. Granite's embedding table has 50 million elements, and Moonlight's has 335 million.

## Memory

The GPU has its own memory (on the GB10 it is physically shared with the CPU, but the programming model is the same). A pointer from `cudaMalloc` is only valid on the device. Data moves with `cudaMemcpy`:

```cpp
float* d_x;
cudaMalloc(&d_x, n * sizeof(float));
cudaMemcpy(d_x, h_x, n * sizeof(float), cudaMemcpyHostToDevice);
// ... kernels ...
cudaMemcpy(h_y, d_y, n * sizeof(float), cudaMemcpyDeviceToHost);
cudaFree(d_x);
```

The engine wraps this in RAII classes in `src/common/cuda_utils.h`: `DeviceBuffer<T>` frees its allocation in its destructor, like a `std::vector` that lives on the GPU.

### Kernels are asynchronous

A kernel launch returns immediately; the GPU runs it later, in order with other work on the same **stream**. Two consequences:

- Errors also arrive later. Every launcher in the engine ends with `CUDA_CHECK_LAUNCH()`, which catches launch errors (such as too many threads per block). A crash *inside* a kernel shows up at the next synchronizing call. Run with `CUDA_LAUNCH_BLOCKING=1` to make every launch synchronous while debugging.
- The host can prepare the next step while the GPU computes. The engine relies on this from week 13.

## Coalescing: how to read memory fast

Memory is read in 32-byte sectors. When the 32 threads of a warp access 32 consecutive 4-byte values, the hardware **coalesces** them into four sectors: 128 useful bytes for 128 bytes moved. When each thread reads from a different row, every access lands in a different sector and up to 8 times more bytes move than are used.

```
coalesced (good):   thread t reads in[r * H + t]          one row, consecutive addresses
strided   (bad):    thread t reads in[t * H + i]          32 rows, addresses H apart
```

This is why the one-block-per-row pattern has threads striding across *columns*: at each loop iteration a warp touches 32 neighbouring elements.

### Wider loads

A thread can load 16 bytes in one instruction by treating memory as `uint4` (four 32-bit integers). For bf16 data that is 8 values per load:

```cpp
const uint4* src = reinterpret_cast<const uint4*>(in + (size_t)r * H);   // row must be 16-byte aligned
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * H);
for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];    // H % 8 == 0
```

Fewer, wider loads mean fewer instructions per byte, which helps simple copy-like kernels approach full bandwidth.

## bf16 in CUDA

The engine stores activations and weights as `bf16` (`__nv_bfloat16`, from `<cuda_bf16.h>`). Do the arithmetic in fp32 and round once when storing:

```cpp
float v = __bfloat162float(x[i]);      // bf16 -> fp32 (exact)
y[i] = __float2bfloat16(v * scale);     // fp32 -> bf16 (rounds to nearest even)
```

When a lab says "round to bf16 before multiplying", it means `__bfloat162float(__float2bfloat16(t))`. That reproduces PyTorch, which stores intermediate tensors in bf16.

## How fast is fast?

A copy-like kernel is memory-bound, so judge it by **effective bandwidth**:

```
bandwidth = (bytes read + bytes written) / kernel time
```

and compare with what `build/gpu_info` measured in Lab 0. A well-written elementwise kernel on a large tensor reaches 70–90% of it. Time a kernel with `cudaEventRecord` before and after it, or with Nsight Systems (`nsys`).

## Read the code

- `src/common/cuda_utils.h`: `CUDA_CHECK`, `DeviceBuffer`, `ceil_div`.
- `src/kernels/kernels.h`: the API of every kernel; read the conventions at the top.
- `src/kernels/elementwise.cu`: the kernels you write are marked `TODO(lab03)`. The `rmsnorm_kernel` in the same file is a finished example of the one-block-per-row shape.
- `tests/test_kernels.cu`: `test_embedding`, `test_add_scaled`, `test_gather_rows`, `test_silu_and_mul` show how each kernel is called and what it must compute.

## Lab 3: Your first kernels

Write the bodies of four kernels in `src/kernels/elementwise.cu`. The launchers (grid and block sizes) are already written; read them to see which shape each kernel uses.

| Kernel | Shape | Computes | Used for |
|---|---|---|---|
| `embedding_kernel` | one block per token | `out[t, :] = table[ids[t], :] * scale` | turning token ids into vectors |
| `add_scaled_kernel` | one thread per element | `r[i] = r[i] + scale * d[i]` | the residual connection |
| `gather_rows_kernel` | one block per output row | `out[r, :] = in[rows[r], :]`, 16 bytes per load | picking the last token of each sequence |
| `silu_and_mul_kernel` | one block per row | `out[r, i] = silu(in[r, i]) * in[r, I + i]` | the SwiGLU activation in every MLP |

`silu(g) = g / (1 + e^(-g))`. Round `silu(g)` to bf16 before the multiply, as the TODO says.

```bash
cmake --build build -j && ctest --test-dir build -L lab03 --output-on-failure
# or, faster while iterating:
build/test_kernels elementwise
```

Then run the memory checker, which must report no errors:

```bash
compute-sanitizer build/test_kernels elementwise
```

**Hints**

- The tests use sizes that are not multiples of the block size (100,003 elements for `add_scaled`). Your guards matter.
- `__expf` is a fast, slightly less accurate exponential. The tolerance allows it.
- In `gather_rows_kernel`, `H` is a number of bf16 values; the row holds `H / 8` `uint4`s.

**Stretch**

- Measure the effective bandwidth of your `add_scaled_kernel` on 64 M elements with CUDA events, and compare it with `gpu_info`. Then try 128 and 1,024 threads per block. What changes, and why?
- Rewrite `add_scaled_kernel` to process 8 elements per thread with `uint4` loads. Is it faster?

## Check your understanding

1. A kernel is launched with 1,000 blocks of 256 threads on a GPU with 48 SMs. Does it matter in which order the blocks run? What must be true of the kernel for that to be safe?
2. Why does `axpy_kernel` need the `if (i < n)` guard?
3. In a `[R, H]` row-major matrix, which of these is coalesced across a warp: `thread t reads row t, column i`, or `thread t reads row r, column t`?
4. Your kernel moves 400 MB in 2.5 ms. `gpu_info` measured 213 GB/s. How close to the limit is it?
