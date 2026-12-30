# minivllm architecture: a guided tour

This document walks through the engine bottom-up, from bytes on disk to
tokens on the wire. Each section names the files to read alongside it.

---

## 1. Loading a model (`src/model/config.*`, `src/model/safetensors.*`)

A HuggingFace model directory contains:

* `config.json`: hyper-parameters. `ModelConfig::from_file` reads the ones
  we need: layer count, widths, head counts, expert counts and RoPE θ. It also
  reads Granite's four "muP" scalars (`embedding_multiplier`,
  `attention_multiplier`, `residual_multiplier`, `logits_scaling`), which are 1
  (or 1/√d for attention) for Llama/Mixtral-style models.
* `*.safetensors`: an 8-byte header length, a JSON header (name → dtype,
  shape, byte offsets) and then raw tensor bytes. `SafeTensorsFile` `mmap`s the
  file, so `cudaMemcpy` reads straight from the page cache with no extra host
  copy.
* `tokenizer.json` (HF format) or `tiktoken.model` (tiktoken format), plus
  `tokenizer_config.json`: the BPE vocabulary, merges or ranks, special tokens
  and chat template.
* `generation_config.json`: extra end-of-turn token ids (Moonlight ends a
  chat turn with `<|im_end|>`, not with its tokenizer's `[EOS]`). The engine
  stops on all of them.

The engine talks to a model only through the small interface in
`src/model/model.h`:

```cpp
class Model {
  virtual void allocate_workspace(int max_tokens, int max_logit_rows, int max_model_len) = 0;
  virtual void forward(const ForwardBatch&, KVCache&, float* logits, cudaStream_t) = 0;
  virtual KVCacheSpec kv_cache_spec() const = 0;   // cache elements per token per layer
  ...
};
std::unique_ptr<Model> create_model(const ModelConfig&, const WeightLoader&);  // by model_type
```

`KVCacheSpec` is the only thing the cache allocator needs to know. Standard
attention stores `n_kv_heads·head_dim` elements of K and the same of V. MLA
stores one 576-element latent row and no V.

Models rearrange weights at load time so that the forward pass needs fewer,
larger GEMMs. `GraniteMoeModel` **fuses Wq, Wk and Wv into one matrix**.
Weights are `[out, in]` row-major, so stacking along `out` just means placing
them back to back in memory, and one GEMM then produces q, k and v together.
`DeepseekV3Model` fuses `q_proj` with `kv_a_proj_with_mqa`, and gate with up.
It stacks its 64 per-expert tensors into one `[E, 2I, H]` and one `[E, H, I]`
buffer, and transposes `W_UK` (see section 3b). `WeightLoader::upload_to`
copies a checked tensor straight into its place inside such a buffer.

## 2. Tokenizer (`src/tokenizer/`)

The tokenizer is byte-level BPE. Two file formats describe the same
algorithm:

* **`tokenizer.json`** (Granite; the GPT-2 / StarCoder family) stores the
  vocabulary as text through the famous GPT-2 byte → symbol table (space
  becomes `Ġ`), plus an explicit list of merges ordered by priority.
* **`tiktoken.model`** (Moonlight / Kimi; OpenAI-style) is one line per token:
  base64 bytes and a rank. There is no merge list. Two adjacent parts may
  merge if their concatenation is itself a token, and lower rank merges first.

Internally both are decoded to raw byte strings, so only "what is the
priority of merging these two parts?" differs. Encoding then works the same
way:

1. **Added/special tokens** such as `<|end_of_text|>` or `<|im_end|>` are
   split out first and map directly to ids.
2. **Pre-tokenization** splits text into words with the model's regex,
   implemented as hand-written scanners over Unicode code points (no regex
   library):
   * GPT-2:
     `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
     The trickiest rule, `\s+(?!\S)`, is "a run of spaces minus the last one
     if a word follows".
   * Kimi: eight alternatives, which keep runs of Chinese characters
     together, start a new word when an upper-case letter follows a
     lower-case one (`McDonald` → `Mc`, `Donald`, while `HELLOworld` stays
     one piece), group digits in threes (`1234567` → `123`, `456`, `7`),
     and attach case-insensitive English contractions. The scanner tries the
     alternatives in order and reproduces the regex engine's backtracking on
     the greedy `[upper]*[lower]+` rule.
   Both need exact Unicode categories (`\p{Lu}`, `\p{Han}`, marks, …).
   `unicode_tables.h` is a generated table of about 2,400 code point ranges
   with a category bit mask, searched by binary search.
3. **BPE:** start from single bytes and repeatedly merge the adjacent pair
   with the lowest rank. Results are memoised per pre-token.

`IncrementalDecoder` handles streaming. A token can end in the middle of a
UTF-8 character, so bytes are held back until the character is complete.
`ChatTemplate` renders the Granite, ChatML and Kimi formats in C++ instead of
running Jinja. It picks the style by looking for marker tokens in the
template text.

## 3. The forward pass (`src/model/granite_moe.cu`)

```
x = embed(ids) * embedding_multiplier
for each layer:
    h = RMSNorm(x)                       # fused with the previous residual add
    qkv = h @ Wqkv^T                     # one GEMM
    RoPE(q, k)                           # in place
    write k, v into the paged KV cache   # reshape_and_cache
    a = PagedAttention(q, cache)
    x = x + residual_multiplier * (a @ Wo^T);  h = RMSNorm(x)   # add_rmsnorm
    x = x + residual_multiplier * MoE(h)
logits = RMSNorm(x[last tokens]) @ Embed^T / logits_scaling
```

Two details matter for serving:

* **The batch is a flat list of tokens.** Prefill chunks and decode tokens
  from many sequences are concatenated into one `[T, hidden]` tensor. Every
  per-token operation (GEMMs, norms, MoE) is oblivious to sequence
  boundaries. Only attention needs to know which sequence a token belongs to,
  and it reads that from `token_seq`, `positions` and `block_tables`.
* **Logits only where needed.** Only the last token of each sequence that
  finished its prompt needs a next-token distribution, so those rows are
  gathered (`gather_rows`) before the 49k-wide LM head.

## 3b. DeepSeek-V3 / Moonlight (`src/model/deepseek_v3.cu`, `src/kernels/mla.cu`)

The residual structure is the same as Granite's, without the multipliers.
The two sub-blocks are different.

### Multi-head Latent Attention

Standard attention caches K and V per KV head. MLA projects each token down to
a small **latent** vector and caches only that:

```
[q | kv] = h @ [Wq ; Wkv_a]^T            one GEMM; q is 16 heads x (128 nope + 64 rope)
c_kv, k_pe = split(kv, 512, 64)          k_pe is shared by all heads
RoPE(q_pe), RoPE(k_pe)                   interleaved pairs (x[2i], x[2i+1])
cache[slot] = [RMSNorm(c_kv) | k_pe]     576 bf16 per token per layer
```

Conceptually each head expands the latent with `Wkv_b`:
`k_nope_h = W_UK[h]·c_kv` and `v_h = W_UV[h]·c_kv`. Doing that for every cached
token at every step would cost far more than the attention itself.
Associativity removes the expansion (the "absorbed" form):

```
q_nope_h · (W_UK[h] c_kv)  =  (W_UK[h]^T q_nope_h) · c_kv   =  q_lat_h · c_kv
Σ_j p_j (W_UV[h] c_kv_j)   =  W_UV[h] (Σ_j p_j c_kv_j)       =  W_UV[h] o_lat_h
```

So the model:
1. computes `q_lat_h = W_UK[h]^T q_nope_h` for all heads with one
   `gemm_strided_batched` call (blockIdx.z = head; `W_UK` is transposed once at
   load time);
2. runs `mla_attention`: query `[q_lat_h | q_pe_h]` (576 wide) against the
   cached rows, with the "value" being the first 512 elements of the same
   rows;
3. maps back with a second batched GEMM, `v_h = W_UV[h] o_lat_h`, which reads
   `W_UV` directly out of `kv_b_proj`'s rows. Then `o_proj` follows.

Every head reads the same cache rows, so this is multi-query attention in
latent space. The kernel exploits that:
* one block handles 4 heads of one query token;
* it stages 32 cached rows (36 KB) in shared memory per tile and reuses them
  for all 4 heads;
* rows are padded to 584 elements, so the 32 lanes' 16-byte reads land in
  different banks.

The KV cache per token is 27 × 576 × 2 B ≈ 30 KB. Caching the expanded K
(192) and V (128) of 16 heads would take about 270 KB.

A subtle point is RoPE. DeepSeek's checkpoints rotate *adjacent* pairs. The
HF code permutes each vector to `[evens | odds]` and applies the usual
`rotate_half`. Queries and keys get the same permutation, so dot products are
unchanged if the pairs are rotated in place instead, which is what
`rope_interleaved` does.

### DeepSeekMoE

* Layer 0 is a dense SwiGLU MLP (`first_k_dense_replace = 1`).
* Every other layer has 64 small routed experts (top-6) **plus 2 shared
  experts** that every token passes through. The shared experts are fused into
  one MLP of width 2 × 1408.
* The router (`moe_topk_sigmoid`) uses `sigmoid(logits)` rather than softmax.
  Experts are *selected* by `score + e_score_correction_bias` (a learned
  load-balancing offset), but *weighted* by the plain scores, renormalised to
  sum to 1 and multiplied by `routed_scaling_factor = 2.446`.
* `moe_unpermute` adds the shared-expert output while combining the routed
  results, so the MoE block writes its output once.

Everything else (`moe_align`, `moe_permute`, grouped GEMMs) is shared with
Granite.

## 4. Kernels (`src/kernels/`)

### GEMM (`gemm.cu`)

All linear layers compute `C[M,N] = A[M,K]·B[N,K]ᵀ`. There are two regimes:

* **Large M (prefill, big batches): compute-bound.** A classic tiled
  tensor-core kernel. Each block owns a BM×BN output tile and walks K in BK
  steps. `cp.async` copies tiles into a multi-stage shared-memory ring buffer,
  so loads run ahead of the math. Each warp multiplies its sub-tile with WMMA
  16×16×16 bf16 instructions. Tiles are 128×128 (8 warps) for large M and
  64×64 for medium M.
* **Small M (decode): memory-bound.** Each weight is used once per token, so
  tensor cores buy nothing and **bandwidth is everything**. The *skinny GEMM*
  stages the few A rows in shared memory. Each warp streams four B rows with
  16-byte loads, keeps `U × 4` loads in flight per thread, and finishes with a
  warp shuffle reduction. It is templated on the row count, so the common
  batch-1 case uses a tiny shared-memory footprint and high occupancy.

Both kernels accept strided rows for A and C and a batch dimension
(`gemm_strided_batched`), which MLA uses for its per-head products.

`bench_kernels` shows the crossover. On the GB10 the skinny kernel reaches
≈220 GB/s (the practical DRAM ceiling) for M=1, and the tensor-core kernel
reaches ≈40 TFLOP/s at M=2048.

### Mixture of Experts (`moe.cu`, plus grouped mode of `gemm.cu`)

Each token picks its top-k of E experts. Executing that well is a data-layout
problem:

1. `moe_topk`: one warp per token takes the softmax over expert logits, then
   k rounds of warp-wide argmax, then renormalization.
2. `moe_align` (vLLM's `moe_align_block_size`): counts tokens per expert, then
   lays out the `T·k` (token, slot) pairs **grouped by expert**. Each group is
   padded to a multiple of the GEMM tile height `block_m`, so **every row tile
   belongs to exactly one expert**. Outputs:
   * `sorted_ids`: which pair sits in each row, or -1 for padding.
   * `pos_of`: the inverse map.
   * `tile_expert`: the expert that owns each tile.
3. `moe_permute` gathers activations into that order.
4. `grouped_gemm` is the same GEMM kernels, except that tile *i* uses
   `B + tile_expert[i]·N·K`. Padding rows are skipped: valid rows are always a
   prefix of a tile.
5. `silu_and_mul` applies SwiGLU between the up and down projections.
6. `moe_unpermute` computes the weighted sum of each token's k expert outputs.

`block_m` adapts to tokens per expert: 16-row skinny tiles for decode, then
64-row and 128-row tensor-core tiles as batches grow. The thresholds were
measured with `bench_kernels`.

### Paged attention (`attention.cu`)

The KV cache is a pool of blocks of `block_size` tokens. Token *j* of a
sequence lives at `block_table[j / block_size]`, offset `j % block_size`.
There is one kernel for every case (prefill, decode, chunked prefill, mixed
batches):

* `grid = (query token, kv head, split)`. Each query token attends to keys
  `[0, position]` of its own sequence. New K/V were written to the cache just
  before the kernel runs, so causality follows from the position bound.
* One block serves the G query heads that share a KV head (GQA), so each K/V
  row is loaded once and used G times.
* **Scores:** lane *j* owns key *j* and reads its whole row. **Values:** lane
  *d* owns output dimensions, and probabilities are broadcast with
  `__shfl_sync`.
* **Online softmax** (running max *m* and sum *l*, as in FlashAttention)
  means scores are never materialised. The four warps are merged at the end.
* **Split-KV (flash decoding):** with few query tokens and long contexts there
  are too few blocks to fill the GPU. The context is then cut into partitions
  handled by separate blocks, and `merge_splits_kernel` combines the partial
  results with weights `l_i · exp(m_i − max m)`.

### Sampling (`sampling.cu`)

There is one block per sequence. Greedy decoding is an argmax. Top-k and
top-p normally require a sort over the vocabulary. Instead the kernel
**binary-searches a probability threshold**, where each step is one block
reduction:

* the largest `t` with `count(p ≥ t) ≥ k`, and
* the largest `t` with `mass(p ≥ t) ≥ top_p · mass`.

It then draws `u` and finds the crossing point with a block-wide prefix scan.
The host supplies per-row random numbers from a per-request `mt19937_64`, so
`seed` makes requests reproducible. The logprob of the chosen token under the
raw distribution comes for free.

## 5. Memory management: the block manager (`src/engine/block_manager.*`)

* `num_blocks` comes from free GPU memory after weights and activations,
  times `--kv-cache-fraction`. Each block holds `block_size` tokens of cache
  for every layer: K and V rows for Granite, latent rows for MLA. The block
  manager never needs to know which.
* A sequence's `block_table` grows on demand (`append`): there are no
  per-sequence reservations and no fragmentation.
* **Prefix caching:** when a block becomes full, its identity is
  `hash(parent block hash, its tokens)`. A hash *chain* means a block matches
  only if its entire prefix matches, which is what makes reuse safe.
  * New requests look up their leading full blocks and share hits by bumping
    reference counts. They never reuse the block containing their *last*
    prompt token, because that token must be recomputed to get logits.
  * Freed blocks keep their hash and go to the back of the free list. Fresh
    allocations take from the front (LRU eviction).
  * Tokens are stored per cached block to rule out hash collisions.

## 6. Scheduling (`src/engine/scheduler.*`)

The scheduler is V1 style, with no separate prefill and decode phases. Every
sequence has `tokens` (prompt plus outputs so far) and `num_computed_tokens`
(how many already have K/V in the cache). Each step does the following:

1. **Running sequences**, oldest first, get
   `min(remaining, budget)` tokens. For a decoding sequence that is 1; for a
   long prompt it is a **chunk**. If the KV cache cannot hold them, the
   **newest** running sequence is **preempted**: its blocks are freed,
   `num_computed_tokens = 0`, and it goes to the front of the waiting queue.
2. **Waiting sequences** are admitted while budget, KV blocks and
   `max_num_seqs` allow, after a prefix-cache lookup. No admissions happen in a
   step that had to preempt.

Recompute after preemption is just a longer prefill, which prefix caching
often makes cheap. `update_after_step` advances `num_computed_tokens`. A
sequence samples only when its computed tokens reach the end of its known
tokens.

## 7. Model runner (`src/engine/model_runner.cu`)

* Flattens the scheduler output into packed, pinned host arrays: token ids,
  positions, `slot_mapping` (`block·block_size + offset` for each new token),
  `token_seq`, padded block tables, logit rows and sampling parameters. It
  then copies them with a few `cudaMemcpyAsync` calls.
* **CUDA graphs:** a decode step launches about 15 kernels × 24 layers. For
  pure-decode batches, the runner pre-captures the whole step (forward plus
  sampling) for batch sizes 1, 2, 4, …, 256 and replays the smallest graph
  that fits, padding unused rows. Padding rows write no KV (`slot = -1`). This
  works because every kernel reads its inputs from fixed device buffers, so
  replaying only requires refreshing those buffers.
* There is one host synchronisation per step: copying back sampled tokens.

## 8. Engine and server (`src/engine/llm_engine.*`, `src/server/`)

`LLMEngine::step()` runs schedule → execute → update, then for every sampled
token:
* append it and detokenize incrementally;
* check EOS, stop tokens, stop strings (searched only in the new tail) and
  length;
* hold back bytes that could be the beginning of a stop string, so streamed
  text never has to be retracted.

`ApiServer` runs `step()` on a dedicated engine thread. HTTP connection
threads parse requests, apply the chat template and tokenize, push the result
to a pending queue, and block on a per-request stream. Admission, aborts (a
client disconnecting mid-stream frees its KV blocks) and stepping all happen
on the engine thread, so the engine is single-threaded by construction.

---

## Extending the engine: exercises

* **Dense model (for example a small Llama):** load
  `gate_proj`/`up_proj`/`down_proj`, stack gate and up into one `[2I, H]`
  matrix, and call `gemm` + `silu_and_mul` + `gemm` where `moe()` is called
  (`DeepseekV3Model::mlp` already does exactly this for its dense layer).
  Then add the model to `create_model`.
* **DeepSeek-V2-Lite:** same MLA and MoE, but with a softmax router and YaRN
  RoPE scaling. Implement YaRN's frequency interpolation in `rope_interleaved`
  and its `mscale` in the softmax scale.
* **Tensor-core MLA:** the latent attention does 576 + 512 multiply-adds per
  (query head, key) on CUDA cores. Use WMMA with 16 query heads as the M
  dimension, which MLA's shared cache rows make natural (this is what
  FlashMLA does).
* **Mixtral / OLMoE / Qwen-MoE:** per-expert weights are stored as separate
  tensors (`experts.{e}.w1/w2/w3`). Stack them into `[E, 2I, H]` and
  `[E, H, I]` at load time and reuse `moe()`. OLMoE additionally needs
  QK-norm, which is an RMSNorm over each head.
* **Fused MoE GEMM:** read A rows through `sorted_ids` inside `grouped_gemm`
  (removing `moe_permute`), and apply SiLU·mul in the epilogue by interleaving
  gate and up rows of `w_in` at load time.
* **Tensor-core prefill attention:** tile queries (for example 64 per block)
  and keys, and use WMMA for QKᵀ and PV.
* **Repetition penalties, `n > 1`, beam search, speculative decoding.**
