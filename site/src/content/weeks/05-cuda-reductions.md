---
week: 5
slug: 05-cuda-reductions
title: "CUDA II: reductions, warps and shared memory"
lab: Lab 4
labTitle: "RMSNorm and rotary embeddings"
status: outline
summary: "Threads that cooperate. Warp shuffles, shared memory and block-wide reductions, applied to the normalization and position-encoding kernels every transformer layer runs."
---

## Learning goals

- Explain why summing a row in parallel needs a *reduction tree*, and why a naive shared counter is wrong (race conditions) or slow (atomics).
- Use warp shuffles (`__shfl_xor_sync`) to reduce 32 values without memory.
- Use `__shared__` memory and `__syncthreads()` to combine warps into a block-wide result.
- Implement RMSNorm with exactly HuggingFace's rounding order, and fuse it with the residual add.
- Implement rotary position embeddings (RoPE) and explain what they encode.

## Topics

1. **Reductions.** Sum of a 1,024-element row: sequential, tree, warp-level. Cost model: log₂(32) = 5 shuffle steps.
2. **Shared memory.** On-chip, per block, ~100 KB per SM. Lifetime, `__syncthreads()`, and the classic bug of a missing barrier.
3. **Block reduce.** Each warp reduces, lane 0 writes to shared memory, the first warp reduces the partials (`src/kernels/reduce.cuh`).
4. **RMSNorm.** `y = x / sqrt(mean(x²) + ε) · w`. Why LLMs use it instead of LayerNorm. The precision story: normalize in fp32, round to bf16, then multiply by the weight.
5. **Kernel fusion.** `add_rmsnorm`: the residual update and the next layer's norm in one pass, saving a full read and write of the activations.
6. **RoPE.** Rotating pairs of dimensions by an angle proportional to the position; why relative positions fall out of the dot product. The "rotate half" (NeoX) layout used by Granite, and the interleaved layout used by Moonlight (week 14).

## Lab 4 (planned)

Fill in `warp_reduce_sum`, `block_reduce_sum` (`reduce.cuh`), `rmsnorm_kernel` (both the plain and the fused residual variant) and `rope_kernel` (`elementwise.cu`).

Tests: `ctest -L lab04` runs `test_kernels norm rope`: RMSNorm and add-RMSNorm against a CPU reference (including the residual written back), RoPE at positions up to 4,000.

## Read the code

`src/kernels/reduce.cuh`, `src/kernels/elementwise.cu` (rmsnorm, rope), HF reference: `GraniteMoeRMSNorm` and `apply_rotary_pos_emb` in the transformers library.

*This outline will be expanded into a full lesson before the week begins.*
