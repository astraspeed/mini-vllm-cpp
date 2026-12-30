---
week: 13
slug: 13-runner-serving
title: The model runner, CUDA graphs and serving
lab: Lab 12
labTitle: "Runner, engine loop and server"
status: outline
summary: "Turn the pieces into a server. Flatten each step into GPU tensors, remove launch overhead with CUDA graphs, stream text with stop conditions, and expose an OpenAI-compatible API. Then measure everything."
---

## Learning goals

- Build the per-step input tensors (token ids, positions, slot mapping, block tables) from scheduler output with one host→device copy.
- Capture and replay CUDA graphs for decode steps, with padding for variable batch sizes.
- Implement stop conditions (EOS, stop tokens, stop strings, length) with streaming-safe detokenization.
- Profile the complete engine and compare it with your Lab 0 roofline predictions.

## Topics

1. **The runner.** Packed pinned buffers and asynchronous copies; one synchronization per step.
2. **Launch overhead.** A decode step launches hundreds of kernels; at small batch the CPU becomes the bottleneck.
3. **CUDA graphs.** Capture once per batch size, replay with fresh inputs in fixed buffers; padding rows that write nothing.
4. **The engine loop.** Schedule → execute → update; incremental detokenization; holding back text that could start a stop string.
5. **Serving.** An engine thread, HTTP connection threads, request queues, Server-Sent Events, aborting on client disconnect.
6. **Measurement.** `bench --latency`, `bench` throughput, `nsys` profiles; where the remaining time goes.

## Lab 12 (planned)

Fill in `ModelRunner::prepare` and `ModelRunner::capture_graphs` (`src/engine/model_runner.cu`) and `LLMEngine::check_stop` (`src/engine/llm_engine.cpp`).

Tests: `ctest -L lab12`: identical outputs with and without CUDA graphs, stop-condition tests, and a server smoke test. Speed target: single-sequence Granite decode within 1.5× of your Lab 0 lower bound.

**Performance report (10%)** due this week: profile your engine, explain the gap to your roofline estimate, and propose one optimization with expected gain.

*This outline will be expanded into a full lesson before the week begins.*
