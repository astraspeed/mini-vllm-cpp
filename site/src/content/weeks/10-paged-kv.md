---
week: 10
slug: 10-paged-kv
title: PagedAttention and the block manager
lab: Lab 9
labTitle: "A paged KV-cache allocator"
status: outline
summary: "vLLM's central idea. Manage KV-cache memory like an operating system manages pages, so many sequences of unknown length share one GPU without fragmentation."
---

## Learning goals

- Explain internal and external fragmentation of per-sequence KV buffers, and how fixed-size blocks remove both.
- Implement block tables and slot mapping, and the kernel that writes new K/V rows into their slots.
- Size the cache from free memory and reason about capacity.

## Topics

1. **The problem.** Sequences grow one token at a time to unknown lengths. Contiguous reservations waste memory; reallocation is expensive.
2. **Blocks.** A pool of fixed-size blocks (16 tokens); a per-sequence block table maps logical block i to a physical block. The analogy to virtual memory.
3. **Slot mapping.** `slot = block_table[pos / bs] · bs + pos % bs`; `reshape_and_cache` writes each new token's K and V to its slot. Padding tokens use slot −1.
4. **Allocation API.** Allocate on demand, append as sequences grow, free on finish; what happens when the pool runs out (week 11).
5. **Sizing.** Free memory after weights and activations × a safety fraction ÷ bytes per block.

## Lab 9 (planned)

Fill in `BlockManager` allocation, append and free (`src/engine/block_manager.cpp`) and `reshape_and_cache_kernel` (`src/kernels/elementwise.cu`).

Tests: `ctest -L lab09`: block manager unit tests (allocation, growth across block boundaries, freeing, exhaustion) and the cache-write kernel.

*This outline will be expanded into a full lesson before the week begins.*
