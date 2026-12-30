---
week: 9
slug: 09-moe-forward
title: Mixture of Experts and the first forward pass
lab: Lab 8
labTitle: "MoE routing and the Granite model"
status: outline
summary: "Wire every kernel into a real transformer. Implement Mixture-of-Experts routing as a data-layout problem, then generate your first text and match HuggingFace token for token."
---

## Learning goals

- Describe a transformer layer as a residual stream with attention and MLP sub-blocks, and trace one token through Granite.
- Implement top-k expert routing and the "align" step that turns per-token expert choices into tiles a grouped GEMM can process.
- Debug a full model numerically against a reference: compare layer by layer, find the first divergence.

## Topics

1. **The Granite forward pass.** Embedding, 24 × (RMSNorm → attention → residual, RMSNorm → MoE → residual), final norm, LM head. Granite's scaling multipliers.
2. **Routing.** Softmax over 32 router logits, top-8 by warp-wide argmax, renormalization.
3. **moe_align.** Count tokens per expert, pad each group to the GEMM tile height, record where each (token, slot) pair went. Why this beats a loop over experts.
4. **Grouped GEMM.** The same tiled kernel, with each row tile pointing at its expert's weights.
5. **Logits only where needed.** Gathering last tokens before the 49,155-wide LM head.
6. **Verification.** Greedy outputs vs. recorded HuggingFace outputs; why near-ties in log-probability can legitimately differ.

## Lab 8 (planned)

Fill in `moe_topk_kernel` and `moe_align_kernel` (`src/kernels/moe.cu`) and the layer loop of `GraniteMoeModel::forward` (`src/model/granite_moe.cu`).

Tests: `ctest -L lab08`: MoE layer against a CPU reference; end-to-end greedy generation on 6 prompts compared with recorded HuggingFace token ids (at least 5 of 6 identical, the rest diverging only at near-ties). Then, for the first time: `build/generate --model models/granite-moe --chat "..."`.

*This outline will be expanded into a full lesson before the week begins.*
