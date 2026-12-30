---
week: 6
slug: 06-gemm-tensor-cores
title: "GEMM I: tiling and tensor cores"
lab: Lab 5
labTitle: "A tensor-core GEMM"
status: outline
summary: "Matrix multiplication is where nearly all of an LLM's arithmetic happens. Build up from a naive kernel to shared-memory tiles and tensor-core WMMA instructions."
---

## Learning goals

- Compute the arithmetic intensity of a GEMM and predict whether it is compute- or memory-bound.
- Explain why a naive GEMM is slow (every operand is re-read from DRAM) and how tiling fixes it.
- Stage tiles in shared memory, avoid bank conflicts with padding, and use registers for the inner loop.
- Program tensor cores through WMMA: 16×16×16 bf16 fragments with fp32 accumulators.

## Topics

1. **The GEMM in an LLM.** `C[M,N] = A[M,K]·B[N,K]ᵀ`: M = tokens, N = output features, K = input features. FLOPs = 2MNK; bytes ≈ 2(MK + NK + MN).
2. **Naive kernel.** One thread per output element. Measure it: a few percent of peak.
3. **Shared-memory tiling.** Each block computes a BM×BN tile, loading BM×BK and BN×BK slices once per K step. Data reuse factor and the right tile size.
4. **Bank conflicts.** 32 banks of 4 bytes; why the engine pads tile rows to BK+8 elements.
5. **Tensor cores.** `wmma::fragment`, `load_matrix_sync`, `mma_sync`, `store_matrix_sync`. Warp tiles and the layout of B (`col_major` view of a `[N, K]` row-major matrix).
6. **The epilogue.** Staging fragments through shared memory to apply scaling, bounds checks and bf16 conversion.

## Lab 5 (planned)

In `src/kernels/gemm.cu`, fill in the main loop of `gemm_kernel`: loading A and B tiles into shared memory and the WMMA multiply-accumulate. A simplified single-stage version is the target this week; week 7 adds the pipeline.

Tests: `ctest -L lab05` runs the GEMM tests (M from 1 to 257, N up to 49,155, fp32 and bf16 outputs). Speed target: at least 50% of the reference kernel's TFLOP/s at M = N = K = 2048 on your GPU, measured with `build/bench_kernels`.

*This outline will be expanded into a full lesson before the week begins.*
