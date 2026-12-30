---
week: 12
slug: 12-prefix-sampling
title: Prefix caching and GPU sampling
lab: Lab 11
labTitle: "Prefix cache and sampler"
status: outline
summary: "Reuse the KV cache of shared prompt prefixes across requests with hashed, reference-counted blocks, and sample tokens on the GPU with temperature, top-k and top-p without sorting."
---

## Learning goals

- Design a content-addressed block cache: hash chains, reference counts and LRU eviction.
- Explain why a hash *chain* (parent hash + block tokens) is what makes reuse safe.
- Implement temperature, top-k and top-p sampling on the GPU, reproducibly from a seed, and report log-probabilities.

## Topics

1. **Shared prefixes.** System prompts and multi-turn chats repeat thousands of tokens.
2. **Block hashing.** Hash full blocks only; chain each hash to its parent; verify tokens to rule out collisions.
3. **Lifetime.** Reference counts for sharing; freed blocks keep their content in an LRU list until reused; never reuse the block holding the last prompt token.
4. **Sampling.** Greedy, temperature, top-k, top-p. Sorting 49,155 logits per row is slow; instead binary-search a probability threshold with block reductions, then find the sampled token with a prefix scan.
5. **Reproducibility.** Per-request random numbers from a seeded host RNG.

## Lab 11 (planned)

Fill in the prefix-cache paths of `BlockManager` (lookup, commit of full blocks, eviction) and `sample_kernel` (`src/kernels/sampling.cu`).

Tests: `ctest -L lab11`: prefix-cache unit tests (hits, sharing, eviction order, collision safety), a hit-rate check on shared-prefix prompts, and sampling distribution tests (frequencies within tolerance of the expected top-k / top-p distribution).

*This outline will be expanded into a full lesson before the week begins.*
