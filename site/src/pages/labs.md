---
layout: ../layouts/Doc.astro
title: How labs work
eyebrow: Labs
active: labs
description: The lab workflow, testing, debugging and submission for mini-vllm-cpp.
---

Every lab asks you to fill in specific places in the real engine. Find them with:

```bash
grep -rn "TODO(lab03)" src
```

Each `TODO` comment says what the code must do. The function signature, its callers and its tests already exist; you write the body. Read the week's lesson first, then the surrounding code: the files the lab touches are listed under "Read the code" on each week page.

## The loop

```bash
# edit src/..., then
cmake --build build -j && ctest --test-dir build -L lab03 --output-on-failure
```

You can also run a lab's test program directly, which is faster for kernels:

```bash
build/test_kernels elementwise       # only the elementwise kernel tests
build/test_tokenizer                 # lab 2
```

A test prints `[ OK ]` or `[FAIL]` per check. Kernel checks print a relative error; failures also show the worst element:

```
[FAIL] embedding (scaled row lookup)                rel_err=1.00e+00
       worst index 17: got 0.000000 ref 5.250000
```

## Labs

| Lab | Week | Topic | Test label |
|---|---|---|---|
| 0 | 1 | Measure your GPU; roofline report | (report) |
| 1 | 2 | safetensors loader | `lab01` |
| 2 | 3 | BPE tokenizer | `lab02` |
| 3 | 4 | First CUDA kernels | `lab03` |
| 4 | 5 | Reductions: RMSNorm, RoPE | `lab04` |
| 5 | 6 | Tensor-core GEMM | `lab05` |
| 6 | 7 | Pipelined and decode GEMM | `lab06` |
| 7 | 8 | Paged attention with online softmax | `lab07` |
| 8 | 9 | Mixture of Experts and the Granite forward pass | `lab08` |
| 9 | 10 | Block manager | `lab09` |
| 10 | 11 | Continuous-batching scheduler | `lab10` |
| 11 | 12 | Prefix caching and GPU sampling | `lab11` |
| 12 | 13 | Model runner, CUDA graphs, engine loop | `lab12` |
| 13 | 14–15 | Capstone: Moonlight and MLA | `lab13` |

Labs 1–3 are marked in the `starter` branch now; later labs are added as their lessons are written. The `main` branch already contains the finished engine for all of them.

## Debugging kernels

- **Make it small.** Every kernel test builds random inputs of a fixed size. Copy the test into a scratch file, shrink the sizes, and print both results.
- **Check launches.** Every launcher ends with `CUDA_CHECK_LAUNCH()`. If a kernel faults, the error appears at the next CUDA call, which may be far away. Run with `CUDA_LAUNCH_BLOCKING=1` to make it appear immediately.
- **Use compute-sanitizer.** `compute-sanitizer build/test_kernels norm` reports the exact thread and address of an out-of-bounds access.
- **Suspect your indexing first.** Most kernel bugs are an index that is right for thread 0 and wrong for thread 37.

## Submitting

Studying on your own: the tests are the grade. When `ctest -L labNN` passes, the lab is done.

In a for-credit offering, commit your work to the repository your instructor gives you (for example a GitHub Classroom repository). The autograder builds it on a course GPU and runs `ctest -L labNN`. What passes on your machine should pass there; if it doesn't, the most common cause is a race condition that happens to work on one GPU, which compute-sanitizer's `racecheck` tool can find.

## Solutions and skipping ahead

The complete engine is on the `main` branch, so every solution is available. Try the lab first: the struggle with an index that is wrong for thread 37 is where the learning happens. Then compare:

```bash
git fetch origin main
git diff HEAD origin/main -- src/kernels/elementwise.cu      # your lab 3 vs the reference
```

To **start at a later lab**, or to replace an unfinished earlier lab with the reference, generate a fresh working copy in which labs 1 to N are solved and the rest are still `TODO`s:

```bash
git clone https://github.com/astraspeed/mini-vllm-cpp.git reference
cmake -S reference -B reference/build && cmake --build reference/build -j --target make_starter
reference/build/make_starter reference my-engine-from-lab07 --solved-through 6
```

`make_starter` reads the `// @lab-begin labNN` markers around each solution in `main`: up to lab N it keeps the solution, and after that it substitutes the stub. The output directory must not exist yet.
