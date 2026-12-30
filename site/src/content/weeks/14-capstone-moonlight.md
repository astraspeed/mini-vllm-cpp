---
week: 14
slug: 14-capstone-moonlight
title: "Capstone I: Moonlight and latent attention"
lab: Lab 13
labTitle: "Capstone, part 1: tokenizer and MLA design"
status: outline
summary: "Add a second, very different model behind the same engine. Moonlight-16B uses DeepSeek-V3's design, Multi-head Latent Attention and fine-grained experts, and a tiktoken tokenizer."
---

## Learning goals

- Read an unfamiliar architecture from its config and reference code, and map it onto the engine's `Model` interface.
- Explain Multi-head Latent Attention and derive its "absorbed" form, which runs attention directly on a compressed cache.
- Implement a tiktoken-format BPE tokenizer and a regex pre-tokenizer with case and script rules.

## Topics

1. **Moonlight-16B-A3B.** 27 layers, 64 routed experts (top-6) plus 2 shared, a sigmoid router with a selection bias, 3 B active parameters, 32 GB of weights.
2. **The Model interface.** `forward`, `allocate_workspace`, `kv_cache_spec`. Why the scheduler and block manager need no change.
3. **MLA.** Cache one 576-element latent row per token instead of per-head K and V: 30 KB per token instead of 270 KB. The absorption identity `q·(W_UK c) = (W_UKᵀ q)·c`.
4. **Interleaved RoPE**, and why permuting both q and k leaves attention unchanged.
5. **tiktoken.** Ranks instead of merge lists; the Kimi pre-tokenizer: Han runs, case transitions, three-digit groups, case-insensitive contractions; exact Unicode classes.

## Lab 13, part 1 (planned)

Implement the tiktoken loader and the Kimi pre-tokenizer (`src/tokenizer/tokenizer.cpp`), the latent cache write and interleaved RoPE kernels (`src/kernels/mla.cu`).

Tests: tokenizer against recorded tiktoken ids (including mixed-script random strings); kernel tests for the cache write and RoPE. Moonlight needs about 40 GB of GPU memory: use the course machines if needed (`scripts/download_model.sh moonlight`).

*This outline will be expanded into a full lesson before the week begins.*
