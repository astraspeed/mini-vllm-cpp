# minivllm — a vLLM-style inference engine in pure C++ / CUDA C++

`minivllm` is an **educational** LLM serving engine that reproduces the core
ideas of [vLLM](https://github.com/vllm-project/vllm) in about 6,300 lines of
readable code (plus a generated Unicode table):

* **Host side: C++20.** Tokenizer, weight loader, paged KV-cache block manager,
  continuous-batching scheduler, model runner, engine loop, and an
  OpenAI-compatible HTTP server.
* **Device side: CUDA C++.** Every kernel is hand written in `src/kernels`:
  tensor-core GEMM, skinny GEMV-style GEMM, paged attention with split-KV,
  Multi-head Latent Attention, fused MoE routing, RMSNorm, RoPE and GPU
  sampling.
* **No Python, Rust or Triton**, and no cuBLAS, CUTLASS, FlashAttention or
  third-party libraries at all. It needs only the CUDA toolkit, a C++ compiler
  and CMake.

Two **Mixture-of-Experts** models are supported, chosen by `model_type` in
their `config.json`:

| Model | Architecture | Size | What it teaches |
|---|---|---|---|
| [IBM Granite-3.1-1B-A400M-Instruct](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct) (Apache-2.0) | `granitemoe`: 24 layers, 32 experts top-8, GQA attention (16 query / 8 KV heads) | 1.3B params, 400M active, 2.7 GB | the classic Mixtral-style layout |
| [Moonlight-16B-A3B-Instruct](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct) (MIT) | `deepseek_v3`: 27 layers, Multi-head Latent Attention, 64 routed experts top-6 + 2 shared, sigmoid router with bias, tiktoken tokenizer | 16B params, 3B active, 32 GB | the DeepSeek-V3 design: a compressed latent KV cache and fine-grained experts |

```
$ ./build/generate --model models/granite-moe --chat "What is the capital of Japan? Answer in one sentence."
=== [0] What is the capital of Japan? Answer in one sentence.
The capital of Japan is Tokyo.
--- (10 tokens, finish=stop)

$ ./build/generate --model models/moonlight --chat "What is the capital of Japan? Answer in one sentence."
=== [0] What is the capital of Japan? Answer in one sentence.
The capital of Japan is Tokyo.
--- (8 tokens, finish=stop)
```

(Small models produce fluent text and some confident mistakes. The engine
reproduces HuggingFace's outputs; it does not make a model smarter.)

## Features

| vLLM concept | Where it lives here |
|---|---|
| PagedAttention: block-structured KV cache and block tables | `engine/block_manager.*`, `kernels/attention.cu` |
| Continuous batching | `engine/scheduler.*` |
| Chunked prefill (unified prefill and decode token budget, V1 style) | `engine/scheduler.cpp` |
| Preemption by recompute when the KV cache is full | `engine/scheduler.cpp` |
| Automatic prefix caching (hashed, ref-counted, LRU-evicted blocks) | `engine/block_manager.cpp` |
| Fused MoE: `moe_align_block_size` plus grouped GEMM | `kernels/moe.cu`, `kernels/gemm.cu` |
| Multi-head Latent Attention (absorbed form) on a latent KV cache (DeepSeek-V3) | `kernels/mla.cu`, `model/deepseek_v3.cu` |
| One engine, several architectures behind a small `Model` interface | `model/model.h` |
| Flash-decoding (split-KV) for long contexts | `kernels/attention.cu` |
| CUDA graphs for decode steps | `engine/model_runner.cu` |
| Sampling: greedy, temperature, top-k, top-p, seeds, logprobs | `kernels/sampling.cu` |
| Stop strings, stop tokens, EOS, `max_tokens`, streaming detokenization | `engine/llm_engine.cpp`, `tokenizer/` |
| OpenAI-compatible API (`/v1/completions`, `/v1/chat/completions`, SSE streaming) | `server/` |

## Quick start

Requirements: an NVIDIA GPU with compute capability 8.0 or newer (Ampere,
Ada, Hopper or Blackwell), the CUDA toolkit (12.x or 13.x), CMake 3.24 or
newer, and a C++20 compiler.

```bash
# 1. get a model (plain curl)
scripts/download_model.sh granite      # about 2.7 GB  -> models/granite-moe
scripts/download_model.sh moonlight    # about 32 GB   -> models/moonlight (needs ~40 GB of GPU memory)

# 2. build (compiles for the GPU in this machine; add -DCMAKE_CUDA_ARCHITECTURES=89 etc. to override)
cmake -B build
cmake --build build -j

# 3. run the tests
./build/test_engine && ./build/test_kernels

# 4. generate
./build/generate --model models/granite-moe --prompt "The capital of France is"
./build/generate --model models/granite-moe --chat "Write a haiku about GPUs" --stream \
                 --temperature 0.7 --top-p 0.9

# 5. serve
./build/serve --model models/granite-moe --port 8000
curl localhost:8000/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Name three prime numbers."}],
  "max_tokens": 64, "stream": true}'
```

Any OpenAI client works against the server, including the `openai` Python
package if you happen to have it; the engine itself has no Python.

### Programs

| Binary | Purpose |
|---|---|
| `generate` | Offline generation: single prompt, chat, streaming, or a file of prompts batched together |
| `serve` | OpenAI-compatible HTTP server (`/v1/completions`, `/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`) |
| `bench` | Throughput benchmark (random prompts) and single-request latency benchmark (`--latency`) |
| `tokenize` | Encode or decode text with the C++ tokenizer |
| `test_kernels` | Every CUDA kernel checked against a CPU reference |
| `test_engine` | Block manager, prefix cache, scheduler, preemption and JSON unit tests |
| `bench_kernels` | Kernel microbenchmarks (GB/s, TFLOP/s) |

Common engine flags: `--max-num-seqs`, `--max-num-batched-tokens`,
`--max-model-len`, `--block-size`, `--num-kv-blocks`, `--kv-cache-fraction`,
`--no-cuda-graphs`, `--no-prefix-caching`. Run any binary with `--help`.

## How a request flows through the engine

```
 HTTP thread                     engine thread (owns everything below)
 ───────────                     ──────────────────────────────────────
 parse JSON, chat template,
 tokenize ──► pending queue ──►  LLMEngine::step()
                                   │
                                   ├─ Scheduler::schedule()          which seqs advance, by how many tokens
                                   │    running first (decode = 1 token, unfinished prompt = a chunk)
                                   │    then admit waiting seqs (prefix-cache lookup first)
                                   │    out of KV blocks? preempt the newest running seq
                                   │
                                   ├─ ModelRunner::execute()         flatten into GPU tensors:
                                   │    token_ids / positions / slot_mapping / block_tables
                                   │    decode-only batch → replay a CUDA graph
                                   │    Model::forward() → logits for last tokens only
                                   │    sample kernel → token ids (+ logprobs)
                                   │
                                   ├─ Scheduler::update_after_step() num_computed_tokens += n,
                                   │    register full blocks in the prefix cache
                                   │
                                   └─ append token, detokenize, check stop → RequestOutput
 stream SSE chunks ◄── per-request stream ◄──┘
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a guided tour of every
component, with the reasoning behind each design choice.

## Source map

```
src/
  common/      json (parser/serializer), CUDA RAII buffers, logging
  tokenizer/   byte-level BPE from tokenizer.json or tiktoken.model, GPT-2 and
               Kimi pre-tokenizers written by hand, Unicode class table, chat templates
  model/       config.json, safetensors (mmap) loader, the Model interface,
               Granite-MoE and DeepSeek-V3 (MLA) forward passes
  kernels/     all CUDA kernels + kernels.h (the one header the model uses)
    gemm.cu        WMMA tensor-core GEMM (multi-stage cp.async) + skinny decode GEMM
    attention.cu   paged attention, online softmax, GQA, split-KV merge
    mla.cu         Multi-head Latent Attention, latent cache writes, interleaved RoPE
    moe.cu         router top-k (softmax and sigmoid+bias), moe_align, permute/unpermute
    sampling.cu    greedy / temperature / top-k / top-p without sorting
    elementwise.cu embedding, RMSNorm (+fused residual), RoPE, SiLU, cache writes
  engine/      sequence, block manager, scheduler, model runner, LLM engine
  server/      HTTP/1.1 server on POSIX sockets, OpenAI-compatible API
apps/          generate, serve, bench, tokenize
tests/         kernel tests, engine tests, kernel microbenchmarks
```

## Correctness

* **Kernels:** `test_kernels` compares GEMM (many shapes, including grouped
  and strided-batched), RMSNorm, both RoPE styles, paged attention (prefill,
  decode, split-KV, GQA groups 2 and 4, head_dim 64 and 128), MLA attention
  (with and without split-KV), the latent cache write, the full MoE layer,
  both routers, and the sampling distributions (top-k and top-p) against CPU
  references.
* **Tokenizers:** Granite's is token-for-token identical to HuggingFace
  `tokenizers` on English, code, CJK, emoji, accented text, special tokens,
  and a 7,000-token document. Moonlight's is identical to `tiktoken` with
  Moonlight's pattern on the same kinds of text, this repository's own
  sources, and 40 random strings that mix scripts, marks, case and
  whitespace.
* **End to end, Granite:** greedy outputs were compared with HuggingFace
  transformers (bf16) on 6 prompts. 5 of 6 produce identical 32-token
  continuations. The sixth diverges at a near-tie, where two candidates have
  log-probabilities of -1.00 and -1.02. Per-token log-probabilities agree to
  within about 0.09.
* **End to end, Moonlight:** on 6 chat prompts (English, Chinese, code),
  greedy decoding for up to 64 tokens. 4 of 6 are identical to HuggingFace
  transformers (bf16, eager attention). The other two diverge where HF's own
  top-2 log-probability margin is 0.000 and 0.125. Up to that point,
  log-probabilities agree to within about 0.26. The latent attention sums in
  a different order from HF's expanded form, so small bf16 differences are
  expected.
* **Engine invariance:** outputs are identical with or without CUDA graphs, with
  or without prefix caching, and with a 16-token chunked-prefill budget. Under
  heavy preemption they are identical except at near-ties, because a
  recomputed prefill uses different (prefill-shaped) kernels than the original
  decode steps did.

## Performance

Measured on an NVIDIA GB10 (DGX Spark: 48 SMs, LPDDR5x at about 210 GB/s
measured read bandwidth), bf16, with the GPU shared with other processes.
Treat these as indicative.

| Benchmark | Granite (400M active) | Moonlight (3B active) |
|---|---|---|
| Single request decode (`bench --latency --input-len 128 --output-len 256`) | 5.0 ms/token (≈200 tok/s), TTFT 17 ms | 27.1 ms/token (≈37 tok/s), TTFT 154 ms |
| Throughput, 256 requests × (256 in / 128 out), `--max-num-seqs 256` | ≈3,700 output tok/s, ≈11,200 total tok/s | ≈665 output tok/s, ≈2,000 total tok/s |
| KV cache per token | 48 KB | 30 KB (one 576-element latent row per layer) |

Decode at small batch is memory-bound. The skinny GEMM streams weights at
about 220 GB/s, the practical ceiling of this memory system. A Moonlight
decode step reads about 5.2 GB of weights (attention, shared and 6 routed
experts per layer, plus the LM head). At about 210 GB/s that takes about
25 ms, so 27 ms/token is close to that limit. Its TTFT is bounded the same
way: a 128-token prompt touches nearly all 64 experts of every layer.
Large-batch prefill runs the tensor-core GEMM at about 40 TFLOP/s.
`bench_kernels` prints the per-kernel numbers.

## Limitations (deliberate, to keep things small)

* Two model families: Granite-MoE (Mixtral-style layout with GQA) and
  DeepSeek-V3 (MLA, plain `q_proj`, sigmoid routing with `n_group = 1`, as in
  Moonlight). No rope scaling (so no YaRN DeepSeek checkpoints), no
  multi-token prediction, and no dense models (adding one is a small exercise;
  see the architecture doc).
* The MLA attention kernel uses CUDA cores (fp32 FMAs) rather than tensor
  cores, so long Moonlight prefills spend noticeable time in attention.
* bf16 only: no quantization, no tensor or pipeline parallelism, and only
  one GPU.
* Chat templates: Granite, ChatML and Moonlight's (Kimi) are rendered in C++
  rather than by a Jinja interpreter.
* The HTTP server uses one thread per connection with `Connection: close`.
* The sampler implements no repetition or presence penalties and supports
  `n = 1` only.

## Course

This engine is the subject of a 15-week course, **Build vLLM from scratch**:
<https://astraspeed.github.io/mini-vllm-cpp/>. It is an open course: this
branch (`main`) is the complete reference engine, solutions included, and the
`starter` branch is the same code with each lab's solution replaced by a
`TODO(labNN)` stub, which learners grow back into the full engine. No CUDA
background is assumed.

* `site/`: the course website (Astro; `npm ci && npm run build` in `site/`).
  It is website tooling only: nothing in the engine depends on it.
* `tools/gpu_info`: prints the GPU's properties and measures its memory
  bandwidth (week 1, Lab 0).
* `tools/make_starter`: generates the student repository. Lab solutions in
  `src/` are fenced with `// @lab-begin labNN ...`, `// @lab-stub` and
  `// @lab-end`; `make_starter . OUT` keeps the stubs, and
  `--solved-through N` releases solutions for labs 1 to N.
* `ctest --test-dir build -L labNN` runs one lab's tests; `-L labs` runs them
  all. `tests/golden/` holds reference outputs recorded from HuggingFace, so
  students need no Python.

## License

The engine code and the course material are released under the
[MIT License](LICENSE). The model weights are not part of this repository and
belong to their authors: Granite is licensed by IBM under Apache-2.0, and
Moonlight by Moonshot AI under MIT.
