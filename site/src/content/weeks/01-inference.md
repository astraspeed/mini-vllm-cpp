---
week: 1
slug: 01-inference
title: How LLM inference works
lab: Lab 0
labTitle: "Measure your GPU; write a roofline estimate"
status: lesson
summary: "What an inference engine does, why generating text is limited by memory bandwidth, and how to predict an engine's speed before writing a line of it."
---

## The question

You have a model file of 2.7 GB and a GPU. How many tokens per second can one user expect? And how many can a hundred users get at once?

By the end of this week you can answer both with arithmetic, and the rest of the course is about building an engine that gets close to your answer.

## What a language model computes

A language model is a function. Its input is a sequence of **tokens** (integer ids, roughly word pieces). Its output is a vector of **logits**, one score per vocabulary entry, for what the next token should be.

```
tokens  [ 1318, 18926, 432, 45600, 438 ]     "The capital of France is"   (Granite's tokenizer)
          │
          ▼  the model (24 transformer layers)
logits  49,155 numbers; the largest belongs to token 2716, " Par"
```

The model then continues with `"is"` (297) and `"."` (32): this vocabulary spells " Paris" as two tokens. Tokens are pieces of text, not words; week 3 shows how a tokenizer chooses them.

To **generate** text, an engine repeats three steps:

1. run the model on the tokens so far,
2. turn the logits into a probability distribution and **sample** one token (or take the most likely one: *greedy* decoding),
3. append that token and go back to step 1, until an end-of-text token or a length limit.

This loop is *autoregressive*: each new token depends on all previous ones, so tokens of one sequence are produced strictly one after another.

## The KV cache: don't recompute the past

Inside each layer, every token produces two vectors called its **key** (K) and **value** (V). A later token *attends* to all earlier tokens by comparing its query with their keys and taking a weighted average of their values (week 8 explains this precisely).

A token's K and V never change once computed. So an engine stores them in a **KV cache** and, at every step, only computes the new token's K and V. The cost is memory: for Granite, each token stores

```
2 (K and V) × 24 layers × 8 KV heads × 64 dims × 2 bytes = 49,152 bytes ≈ 48 KB
```

A 4,000-token conversation needs about 200 MB of cache. A hundred such conversations need 20 GB. Managing this memory well is the job of weeks 10–12 (PagedAttention).

## Two phases: prefill and decode

A request goes through two very different phases:

- **Prefill.** The prompt's tokens are all known, so the model processes all of them in one pass. A 500-token prompt becomes matrix–matrix multiplications with 500 rows. The GPU's arithmetic units are busy.
- **Decode.** Afterwards, the model processes one new token per step. Every weight matrix is now multiplied by a single vector.

Why does that matter? Look at what one decode step must do: read **every weight that the token uses**, once, from GPU memory. For each 2-byte weight it does one multiply and one add. That is 1 floating-point operation per byte read.

## The roofline: compute versus bandwidth

A GPU has two speed limits:

| | GB10 (the course development machine) | A100 80GB |
|---|---|---|
| Memory bandwidth (measured / spec) | ≈ 213 GB/s measured | 2,039 GB/s spec |
| bf16 tensor-core throughput | ≈ 40 TFLOP/s achieved by our GEMM | 312 TFLOP/s spec |

The ratio, about **190 FLOP per byte** on the GB10, is the *ridge point*. A computation that does fewer operations per byte than that is **memory-bound**: the arithmetic units wait for data. Decode, at 1 FLOP per byte, is deeply memory-bound. So:

> **time per decode step ≥ (bytes of weights the step reads) / (memory bandwidth)**

This one inequality predicts a lot.

### Worked example: Granite on the GB10

Granite has 24 layers with hidden size 1024. Each layer has attention projections and 32 experts, of which each token uses 8. From `config.json`:

| Part | Parameters used per token |
|---|---|
| Attention: Wq, Wk, Wv (1024 + 512 + 512 outputs), Wo | (2048 × 1024) + (1024 × 1024) = 3.15 M per layer |
| 8 experts × (gate + up: 2 × 512 × 1024, down: 1024 × 512) | 8 × 1.57 M = 12.6 M per layer |
| Router (32 × 1024) | 0.03 M per layer |
| × 24 layers | 378 M |
| LM head (49,155 × 1024; shared with the embedding) | 50 M |
| **Total** | **429 M parameters = 0.857 GB in bf16** |

At 213 GB/s, reading 0.857 GB takes **4.0 ms**. No engine can decode one Granite sequence faster than about 250 tokens per second on this GPU. The finished course engine measures 5.0 ms per token: 80% of the limit.

### Batching changes the picture

Now decode 64 sequences in the same step. Each weight is read once and used 64 times, so the arithmetic intensity rises to 64 FLOP per byte. The step reads roughly the same bytes (more experts get touched, since different tokens pick different experts) but produces 64 tokens. Throughput grows almost linearly with batch size until the computation reaches the ridge point.

That is the reason inference engines exist as a separate kind of software: **serving is a batching problem**. The engine must keep as many sequences in flight as memory allows, add new requests the moment old ones finish (*continuous batching*), and fit their KV caches into memory without waste. The finished engine reaches about 3,700 generated tokens per second on Granite with 256 concurrent requests, compared with 200 for a single request.

## What you will build

```
 HTTP request ─► tokenizer ─► scheduler ──► model runner ──► sampler ─► detokenizer ─► HTTP stream
                 (week 3)     (weeks 10–12)  (weeks 4–9, 13)  (week 12)   (week 3)       (week 13)
                                 │               │
                          KV block manager   CUDA kernels
                            (weeks 10, 12)   (weeks 4–8)
```

Read the README and the first section of `docs/ARCHITECTURE.md` in the course repository for a tour of the finished design.

## Lab 0: Measure your GPU

This lab has no code. You will measure your GPU and use the roofline to make predictions that you check against your own engine in week 13.

1. Complete the [setup](../../setup/) and build the repository.
2. Run `build/gpu_info`. It prints your GPU's properties and **measures** its memory read bandwidth by streaming a 1 GB buffer.
3. Using the bandwidth you measured, write a short report (`reports/lab00.md`, about one page) that answers:
   1. What is the lower bound on Granite decode latency (ms per token) for one sequence on your GPU? Show the calculation; you may reuse the table above.
   2. Your GPU has some amount of free memory after loading Granite's 2.7 GB of weights. If the engine gives half of it to the KV cache, how many tokens of context fit? How many 2,000-token conversations?
   3. Look up your GPU's peak bf16 tensor-core throughput. Where is its ridge point (FLOP per byte)? Roughly how large must a decode batch be before decode stops being memory-bound?
   4. A prompt of 1,000 tokens is prefilled in one step. Is that step compute-bound or memory-bound? Estimate its time from the GPU's peak throughput. (Each parameter used costs 2 FLOP per token.)
4. Commit the report. You will revisit your numbers in week 13.

## Check your understanding

1. Why can't an engine generate the tokens of one sequence in parallel?
2. Doubling a GPU's tensor-core throughput but not its bandwidth: how much faster does single-sequence decode get?
3. Why does a Mixture-of-Experts model with 1.3 B parameters decode almost as fast as a dense 400 M model?
4. The KV cache for one Granite token is 48 KB. What would it be if Granite used 16 KV heads (one per query head) instead of 8?
