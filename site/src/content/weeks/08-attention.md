---
week: 8
slug: 08-attention
title: Attention and online softmax
lab: Lab 7
labTitle: "Paged attention"
status: outline
summary: "The operation that lets tokens look at each other. Derive online softmax, the trick behind FlashAttention, and write one kernel that handles prefill, decode and mixed batches over a paged KV cache."
---

## Learning goals

- Write scaled dot-product attention with causal masking, and grouped-query attention (GQA).
- Derive online softmax: computing softmax and the weighted sum in one pass with a running maximum and sum.
- Explain the paged KV cache layout (block tables, slots) well enough to read keys from it.
- Split long contexts across blocks (flash decoding) and merge the partial results exactly.

## Topics

1. **Attention.** `softmax(q·Kᵀ/√d)·V`; what queries, keys and values are; causal masking by position.
2. **GQA.** Several query heads share one KV head; why this shrinks the KV cache (Granite: 16 query heads, 8 KV heads).
3. **Numerically safe softmax**, then **online softmax**: rescaling previous partial sums when a new maximum appears.
4. **The kernel.** Grid = (query token, KV head, split). Score phase: lane j owns key j. Value phase: lane d owns output dimensions; probabilities broadcast with shuffles. Merging four warps in shared memory.
5. **Paged cache (preview of week 10).** Key j of a sequence lives in block `block_table[j / block_size]`. The kernel only needs the table; it never knows how blocks were allocated.
6. **Split-KV.** Few query tokens and long contexts leave the GPU idle; partition the keys and merge with weights `l_i·e^(m_i − M)`.

## Lab 7 (planned)

Fill in `paged_attention_kernel` and `merge_splits_kernel` in `src/kernels/attention.cu`.

Tests: `ctest -L lab07` (attention for prefill and decode tokens, contexts up to 900, GQA groups 2 and 4, head dims 64 and 128, with and without split-KV).

*This outline will be expanded into a full lesson before the week begins.*
