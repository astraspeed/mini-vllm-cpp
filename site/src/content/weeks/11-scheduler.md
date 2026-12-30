---
week: 11
slug: 11-scheduler
title: Continuous batching
lab: Lab 10
labTitle: "The scheduler"
status: outline
summary: "Decide, every step, which sequences run and how many tokens each processes. Continuous batching, chunked prefill and preemption, and how to test a scheduler by invariance."
---

## Learning goals

- Contrast static batching with continuous (iteration-level) batching and quantify the difference.
- Implement a token-budget scheduler that mixes prefill chunks and decode tokens in one step.
- Handle memory pressure with preemption by recomputation.
- Test a scheduler with invariants: the generated text must not depend on batch composition.

## Topics

1. **Static vs continuous batching.** Why waiting for the longest request wastes the GPU.
2. **The V1-style unified scheduler.** One token budget per step; running sequences first (decode = 1 token, unfinished prompts get a chunk), then admit waiting ones.
3. **Chunked prefill.** Long prompts processed in pieces so decodes keep flowing.
4. **Preemption.** Out of blocks: free the newest running sequence and recompute it later. Why newest, and why recompute rather than swap.
5. **num_computed_tokens.** The single counter that makes prefill, decode, chunking and recomputation the same code path.
6. **Invariance testing.** Same greedy output under different budgets, batch sizes and preemption.

## Lab 10 (planned)

Fill in `Scheduler::schedule` and `Scheduler::update_after_step` (`src/engine/scheduler.cpp`).

Tests: `ctest -L lab10`: scheduler unit tests (chunking, admission limits, preemption order) and end-to-end invariance: identical greedy outputs with a 16-token budget, one sequence at a time, and a tiny KV cache that forces preemption.

*This outline will be expanded into a full lesson before the week begins.*
