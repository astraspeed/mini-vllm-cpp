---
layout: ../layouts/Doc.astro
title: Setup
eyebrow: Before week 1
active: setup
description: Install the toolchain, get the starter code and the model, and build the course repository.
---

This page gets you from a fresh machine to a building engine. It takes about 30 minutes, most of it downloads. Do it before the first lecture; [Lab 0](../weeks/01-inference/#lab-0-measure-your-gpu) uses the result.

## 1. Check your GPU and toolchain

```bash
nvidia-smi                 # driver works, GPU visible
nvcc --version             # CUDA 12.x or 13.x
cmake --version            # 3.24 or newer
g++ --version              # 11 or newer
```

You need an NVIDIA GPU with compute capability 8.0 or newer (an RTX 30-series or later, A100, H100, L4, GB10, ...). If `nvcc` is missing, install the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) for your distribution and put `/usr/local/cuda/bin` on your `PATH`.

## 2. Get the starter code

```bash
git clone -b starter https://github.com/astraspeed/mini-vllm-cpp.git my-engine
cd my-engine
```

The repository has two branches:

- **`starter`** (what you just cloned) contains the complete engine **except the code you write in the labs**. Those places are marked `TODO(labNN)` and currently throw a "not implemented yet" error, or leave a kernel empty. Everything still compiles.
- **`main`** is the complete reference engine, with every lab solved. Keep it for checking your work and for skipping ahead; see [Labs](../labs/#solutions-and-skipping-ahead).

Push your work to a repository of your own (for example, create an empty repository on GitHub and `git remote set-url origin` to it), so the course's `starter` branch stays a clean starting point.

```
src/
  common/      JSON parser, CUDA helpers, logging
  model/       config, safetensors loader, model forward passes
  tokenizer/   BPE tokenizer and chat templates
  kernels/     every CUDA kernel, plus kernels.h
  engine/      block manager, scheduler, model runner, engine loop
  server/      HTTP server and OpenAI-compatible API
apps/          generate, serve, bench, tokenize
tests/         lab tests and golden reference data
tools/         gpu_info (week 1)
docs/          ARCHITECTURE.md: a tour of the finished design
```

## 3. Download the model

```bash
scripts/download_model.sh granite     # about 2.7 GB into models/granite-moe
```

This is [IBM Granite-3.1-1B-A400M-Instruct](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct) (Apache-2.0): a 1.3-billion-parameter Mixture-of-Experts model, of which 400 million parameters are used per token. It is small enough for any course GPU and has the same structure as much larger models. The capstone model (Moonlight, 32 GB) is downloaded in week 14.

## 4. Build

```bash
cmake -B build                # compiles for the GPU in this machine
cmake --build build -j
```

The first build takes a few minutes. To build for a different GPU than the one installed, add `-DCMAKE_CUDA_ARCHITECTURES=86` (or 80, 89, 90, 120, 121, ...).

## 5. Run the tests

```bash
ctest --test-dir build -L labs
```

**Most tests fail, and that is expected.** Each lab's tests fail until you implement that lab. You should see output like this:

```
1/3 Test #3: lab01_loader .....................***Failed
2/3 Test #4: lab02_tokenizer ..................***Failed
3/3 Test #5: lab03_elementwise ................***Failed
```

and, for one lab in detail:

```bash
ctest --test-dir build -L lab01 --output-on-failure
# [FAIL] parse one file: names, dtypes, shapes, sizes  -- not implemented yet: lab01: SafeTensorsFile header parsing
```

If the build fails, or a test crashes instead of failing cleanly, ask on the course forum with the full error message and the output of `build/gpu_info`.

## 6. Recommended tools

- An editor with C++ and CUDA support that reads `build/compile_commands.json` (VS Code with clangd, CLion).
- **compute-sanitizer**, shipped with CUDA: `compute-sanitizer build/test_kernels elementwise` finds out-of-bounds memory accesses in kernels. You will use it from week 4.
- **Nsight Systems** (`nsys`), shipped with CUDA, for profiling from week 7.
