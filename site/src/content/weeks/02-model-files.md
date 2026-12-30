---
week: 2
slug: 02-model-files
title: Model files and weights
lab: Lab 1
labTitle: "A safetensors loader"
status: lesson
summary: "What is inside a model checkpoint, how bf16 numbers are stored, and how to get 2.7 GB of weights onto the GPU without copying them twice."
---

## The question

`models/granite-moe/model.safetensors` is a 2.67 GB file. Which bytes are the query projection of layer 0, and in what order are its numbers stored? Your engine must answer that for 218 tensors before it can compute anything.

## What a checkpoint contains

A HuggingFace model directory holds a few small JSON files and one or more weight files:

| File | Contents | Used by |
|---|---|---|
| `config.json` | Hyper-parameters: layer count, hidden size, head counts, experts, RoPE θ, ... | `src/model/config.cpp` |
| `model.safetensors` (or `model-00001-of-0000N.safetensors` + an index) | Every weight tensor | `src/model/safetensors.cpp` (this lab) |
| `tokenizer.json`, `tokenizer_config.json` | Vocabulary, merges, special tokens, chat template | week 3 |
| `generation_config.json` | Default sampling settings and stop tokens | `config.cpp` |

`config.json` is plain JSON. The engine has its own small parser in `src/common/json.*`; read its header to see the API (`Json::parse`, `as_object()`, `operator[]`, `as_int()`, `as_string()`, `as_array()`).

## The safetensors format

A safetensors file is deliberately simple:

```
┌──────────────┬─────────────────────────────┬──────────────────────────────────┐
│ 8 bytes      │ N bytes                     │ tensor data, back to back         │
│ N (uint64,   │ JSON header                 │                                  │
│ little-end.) │                             │                                  │
└──────────────┴─────────────────────────────┴──────────────────────────────────┘
                                              ▲ offset 0 for data_offsets
```

The header maps each tensor name to its dtype, shape and byte range:

```json
{
  "__metadata__": {"format": "pt"},
  "model.embed_tokens.weight": {"dtype": "BF16", "shape": [49155, 1024], "data_offsets": [0, 100669440]},
  "model.layers.0.block_sparse_moe.input_linear.weight":
      {"dtype": "BF16", "shape": [32, 1024, 1024], "data_offsets": [100669440, 167778304]},
  ...
}
```

`data_offsets` are relative to the **first byte after the header**, not to the start of the file. Granite's header is 26,384 bytes, so the embedding table starts at file offset 8 + 26,384. The special key `__metadata__` is not a tensor.

Checks you can make: `end - begin` must equal the number of elements times the dtype size (100,669,440 = 49,155 × 1,024 × 2), and `8 + N` must not exceed the file size.

## How numbers are stored: bf16

Weights are **bfloat16**: 16-bit floats with 1 sign bit, 8 exponent bits and 7 mantissa bits. That is exactly the top half of an IEEE fp32 number:

```
fp32  s eeeeeeee mmmmmmmmmmmmmmmmmmmmmmm
bf16  s eeeeeeee mmmmmmm                  (drop the low 16 bits, with rounding)
```

bf16 keeps fp32's range (about 10⁻³⁸ to 10³⁸) but only about 3 significant decimal digits. Converting bf16 to fp32 is just a 16-bit shift; converting back requires rounding. Kernels load bf16, compute in fp32, and round when they store. Where the engine rounds matters: to reproduce HuggingFace's output exactly, it rounds at the same places PyTorch does. You will see comments about this in the kernels.

## How matrices are laid out

Tensors are stored **row-major**: the last index varies fastest. A linear layer `nn.Linear(in, out)` stores its weight as `[out, in]`, and computes `y = x Wᵀ`. That is why every GEMM in the engine computes

```
C[M, N] = A[M, K] · B[N, K]ᵀ        (A = activations, B = weight [out, in])
```

Each output feature is one contiguous row of B, which turns out to be convenient for memory access (week 6).

Two consequences you will use later:

- **Stacking along `out` is free.** Granite's q, k and v projections are three `[out_i, 1024]` matrices. Placed one after another in memory they form one `[2048, 1024]` matrix, and one GEMM computes all three. The model does this at load time (`granite_moe.cu`).
- **Experts are already stacked.** Granite stores its 32 experts as one `[32, 1024, 1024]` tensor (gate and up projections, 512 rows each, per expert). Expert `e` starts at element `e × 1024 × 1024`.

## Getting weights to the GPU: mmap

The naive approach reads the file into a `std::vector` and then calls `cudaMemcpy`. That holds two host copies at once: the page cache and the vector.

Instead, `SafeTensorsFile` **memory-maps** the file (`mmap`). The operating system makes the file appear as a byte array in the address space and loads pages on demand. The loader parses the header in place, records a pointer for each tensor, and `cudaMemcpy` reads straight from the mapped pages. The file is never copied in user space, and loading a sharded 32 GB checkpoint works the same way.

## Read the code

- `src/model/safetensors.h`: `TensorInfo`, `SafeTensorsFile`, `WeightLoader`.
- `src/model/safetensors.cpp`: the parts you will write are marked `TODO(lab01)`.
- `src/common/json.h`: the JSON API.
- `src/model/granite_moe.cu`, constructor: how the model asks for weights with `upload(name, dtype, shape)`.

## Lab 1: A safetensors loader

Implement two pieces in `src/model/safetensors.cpp`:

1. **Header parsing** in the `SafeTensorsFile` constructor. The file is already mapped at `map_` with size `map_size_`. Read the 8-byte header length, check it fits in the file, parse the JSON header, and add a `TensorInfo` (dtype, shape, data pointer, byte count) to `tensors_` for every entry except `__metadata__`.
2. **`WeightLoader::checked`**: look a tensor up by name and throw `std::runtime_error` with a helpful message if its dtype or shape differs from what the caller expects. Every weight the model uploads passes through this check, so a wrong config or a wrong checkpoint fails loudly instead of producing garbage.

Test it:

```bash
cmake --build build -j && ctest --test-dir build -L lab01 --output-on-failure
```

The tests build small safetensors files by hand (so they need no download), check names, shapes, byte counts and data pointers, check that shards are merged, and that bad dtypes, bad shapes, missing tensors and truncated files are rejected. If Granite is downloaded, one more test checks the real embedding table.

**Hints**

- `std::memcpy(&len, base, 8)` reads the length safely. The format is little-endian, and so is every GPU host you will use.
- `Json::parse` accepts a `std::string_view`, so you can parse the header in place without copying it.
- `std::vector<int64_t>` compares with `==`, which makes the shape check one line.

**Stretch**

- Validate that each tensor's `data_offsets` lie inside the file and that `end - begin` matches its dtype and shape.
- Write a small tool, `apps/inspect.cpp`, that prints every tensor in a checkpoint with its shape and size, sorted by size. What fraction of Granite's bytes are expert weights?

## Check your understanding

1. Why are `data_offsets` relative to the end of the header rather than to the start of the file? (Think about how a writer produces the file.)
2. What is the largest integer that bf16 can represent exactly? What happens to 257?
3. A linear layer with weight `[out, in]` is applied to 8 tokens. Which operand of `C = A·Bᵀ` has 8 rows?
4. Why does memory-mapping avoid a copy that `fread` into a vector would make?
