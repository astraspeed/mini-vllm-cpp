---
week: 15
slug: 15-capstone-mla
title: "Capstone II: MLA kernels, validation and presentations"
lab: Lab 13
labTitle: "Capstone, part 2: Moonlight end to end"
status: outline
summary: "Write the latent-attention kernel and the DeepSeek MoE router, assemble the model, validate it against HuggingFace, and present what you built."
---

## Learning goals

- Write an attention kernel for multi-query attention in latent space, reusing shared-memory tiles across heads.
- Use strided batched GEMMs for per-head projections.
- Validate a large model end to end and debug numerical disagreements systematically.

## Topics

1. **The MLA kernel.** 4 heads per block, 32-key tiles staged once and reused, padded rows for conflict-free loads, online softmax, split-KV.
2. **Batched strided GEMM.** `blockIdx.z` over heads; `W_UK` transposed at load, `W_UV` read in place.
3. **DeepSeek MoE.** Sigmoid scores, bias for selection only, renormalization and the 2.446 scaling; shared experts added during the combine step.
4. **Validation.** Recorded HuggingFace outputs, log-probability margins, and when a divergence is a bug.
5. **Case study.** A real bug from building this engine: a strided copy that was correct for one token and silently wrong for prompts, producing fluent text that ignored the question.

## Lab 13, part 2 (planned)

Implement `mla_attention_kernel`, `moe_topk_sigmoid_kernel` and `DeepseekV3Model::attention` / `forward`.

Tests: MLA kernel tests (with and without split-KV), router tests, and Moonlight greedy generation compared with recorded HuggingFace outputs.

**Presentation (5%):** 10 minutes: your engine's design, one bug you found and how, and your performance against the roofline.

*This outline will be expanded into a full lesson before the week begins.*
