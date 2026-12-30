---
layout: ../layouts/Doc.astro
title: Syllabus
eyebrow: Course information
active: syllabus
description: Goals, prerequisites, hardware, grading and policies for the mini-vllm-cpp course.
---

## What this course is

Large language models are served by **inference engines** such as vLLM, SGLang and TensorRT-LLM. An engine turns a model checkpoint and a stream of requests into tokens, and it has to do that fast, for many users at once, on hardware that is mostly limited by memory bandwidth.

In this course you build such an engine from scratch: **mini-vllm-cpp**. The host side (tokenizer, weight loader, KV-cache manager, scheduler, server) is written in C++20. Every GPU kernel is written in CUDA C++ by you. No Python, PyTorch, cuBLAS, CUTLASS or other GPU library is used anywhere, so nothing is hidden.

By week 9 your engine runs IBM's Granite-3.1-1B-A400M Mixture-of-Experts model and reproduces HuggingFace's output. By week 13 it serves many concurrent users through an OpenAI-compatible API, with PagedAttention, continuous batching, prefix caching and CUDA graphs. In the capstone you add a second, very different architecture: Moonlight-16B, which uses DeepSeek-V3's Multi-head Latent Attention.

## Learning outcomes

After the course you will be able to:

1. Explain where time goes when an LLM generates text, and estimate the speed of a model on a given GPU from its size and the GPU's memory bandwidth.
2. Write correct and fast CUDA kernels: indexing, memory coalescing, shared memory, warp-level primitives, reductions, tensor cores and asynchronous copies.
3. Implement the core algorithms of a transformer: tokenization, RMSNorm, rotary embeddings, attention with online softmax, and Mixture-of-Experts routing.
4. Design the systems parts of a serving engine: a paged KV-cache allocator, a continuous-batching scheduler with chunked prefill and preemption, and a prefix cache.
5. Verify a numerical system against a reference implementation, and debug it when it disagrees.
6. Profile a GPU program and decide what to optimize from measurements, not guesses.

## Prerequisites

- **C++:** you can read and write modern C++ comfortably: classes, templates, lambdas, RAII, `std::vector`, `std::unordered_map`, smart pointers. You can use CMake and a debugger.
- **Data structures and algorithms:** hash maps, linked lists, queues, sorting, complexity analysis.
- **Linear algebra:** matrix multiplication, dot products, vectors. Basic probability (softmax, sampling) helps.
- **Not required:** CUDA, GPU programming, deep learning or PyTorch. Weeks 4–7 teach CUDA from the ground up, and every model concept is introduced when it is needed.

## Hardware and software

| | Requirement |
|---|---|
| GPU | NVIDIA, compute capability 8.0 or newer (Ampere, Ada, Hopper, Blackwell). Weeks 1–13 need about 8 GB of GPU memory. |
| Capstone | Moonlight-16B needs about 40 GB of GPU memory. Use the course's shared GPU machines if your own GPU is smaller. |
| OS | Linux (x86-64 or ARM64). Windows users can use WSL2 with CUDA. |
| Toolchain | CUDA toolkit 12.x or 13.x, CMake 3.24+, GCC 11+ or Clang 15+ (C++20). |
| Disk | About 4 GB for Granite; another 32 GB for Moonlight. |

The [setup page](../setup/) walks through installation and Lab 0.

## How the course works

Each week has a **lesson** (read it before the lecture) and a **lab**. Labs are self-paced: you can work on a lab at any time during its week, at your own speed. Each lab asks you to implement specific functions in the starter code, marked with `TODO(labNN)` comments. The rest of the engine is already there, so you always work inside a complete, real system.

Every lab is graded by automated tests that you can run yourself:

```bash
ctest --test-dir build -L lab03 --output-on-failure
```

Tests compare your code against CPU reference implementations, against token ids and outputs recorded from HuggingFace, or against invariants (for example, "the scheduler must produce the same text whatever the batch size"). Performance labs also have speed targets. See [Labs](../labs/) for the workflow.

Labs build on each other: the attention kernel of week 8 is used by the forward pass of week 9, which is used by the scheduler of week 11. The complete reference engine is public, so you never get stuck behind an unfinished lab: compare your code with the reference after an honest attempt, or start a later lab from a copy in which all earlier labs are already solved (see [Labs](../labs/#solutions-and-skipping-ahead)).

### Self-study or for credit

The course is open: anyone can follow it at their own pace, start at any lab, and stop when they have learned what they came for. The grading and deadline policies below are for instructors who run it as a for-credit university course.

## Grading

| Component | Weight | How it is graded |
|---|---|---|
| Lab 0: setup and roofline report | 3% | Short written report (week 1) |
| Labs 1–12 | 60% (5% each) | Automated tests; partial credit by passing tests, speed targets where stated |
| Weekly concept checks | 5% | Short quizzes based on the "Check your understanding" questions |
| Performance report | 10% | Week 13: profile your engine, explain the gap to the roofline, propose one optimization |
| Capstone (Lab 13) | 22% | Moonlight correctness tests (12%), code quality and design write-up (5%), presentation (5%) |

## Policies

- **Deadlines.** Each lab is due at the end of its week. You have **five slip days** for the semester, usable in whole days on any lab. After slip days, late labs lose 10% per day.
- **Collaboration.** Discuss ideas, debugging strategies and CUDA concepts freely. Write your own code. Reading other inference engines (vLLM, llama.cpp, etc.) to understand ideas is encouraged; cite what you read in your lab notes.
- **AI assistants.** You may use AI assistants to explain concepts, error messages and documentation. Code you submit must be code you wrote and can explain line by line; in office hours or the capstone presentation you may be asked to explain any part of your engine.
- **Reference solutions are public** on the repository's `main` branch. Reading them after you have made a real attempt is a good way to learn; submitting them, or code translated from them, as your own work is not. In a for-credit offering that counts as copying.

## Schedule

The weekly schedule is on the [home page](../#schedule). It has 15 weeks; a 12- or 13-week term can merge weeks 6–7 (GEMM) and run the capstone as a single week.
