---
week: 7
slug: 07-gemm-pipelines
title: "GEMM II: pipelines and decode GEMM"
lab: Lab 6
labTitle: "Pipelined and memory-bound GEMMs"
status: outline
summary: "Overlap memory with math using cp.async pipelines, then write a completely different kernel for decode, where the GEMM is really a matrix-vector product limited by bandwidth."
---

## Learning goals

- Hide memory latency with asynchronous copies (`cp.async`) and a multi-stage shared-memory ring buffer.
- Use dynamic shared memory beyond 48 KB.
- Recognize when tensor cores do not help (decode, M ≤ 8) and write a bandwidth-optimized "skinny" GEMM instead.
- Profile kernels with Nsight Systems and compare with the roofline.

## Topics

1. **Latency and occupancy.** Why a single in-flight load per thread cannot saturate DRAM.
2. **cp.async and pipelining.** Issue loads for step k+2 while computing step k; `commit_group` / `wait_group` accounting.
3. **Dynamic shared memory.** `extern __shared__`, `cudaFuncSetAttribute`.
4. **Decode GEMM.** M = 1 to 8: every weight is used once. Stage the few A rows in shared memory, stream B with 16-byte loads, keep many loads in flight per thread (unrolling), reduce with warp shuffles.
5. **Choosing a kernel.** The dispatch heuristic by M; measuring the crossover with `bench_kernels`.
6. **Profiling.** `nsys profile`, reading the kernel summary, finding the top kernels of a decode step.

## Lab 6 (planned)

Add the multi-stage `cp.async` pipeline to your week 6 kernel, and write `skinny_gemm_kernel`.

Tests: `ctest -L lab06` (GEMM correctness, including grouped and strided-batched modes). Speed targets: tensor-core GEMM within 80% of the reference at M = 2048; skinny GEMM at M = 1 reaching at least 75% of the bandwidth `gpu_info` measured.

*This outline will be expanded into a full lesson before the week begins.*
