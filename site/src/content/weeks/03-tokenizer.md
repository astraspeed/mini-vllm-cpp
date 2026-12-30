---
week: 3
slug: 03-tokenizer
title: Tokenization
lab: Lab 2
labTitle: "A byte-level BPE tokenizer"
status: lesson
summary: "How text becomes token ids and back. You write a tokenizer that matches HuggingFace's token for token, including emoji, Chinese and code."
---

## The question

The model only understands integers. How does `"It's  2026."` become `[1011, 1182, 225, 225, 36, 34, 36, 40, 32]`? (That is Granite's answer: try `build/tokenize models/granite-moe "It's  2026."` once your tokenizer works.) And why does the space before `2026` become its own token?

## Why subword tokens

Tokenizing by whole words needs an enormous vocabulary and still fails on new words, typos and code. Tokenizing by characters makes sequences long, and attention cost grows with sequence length. Modern models use **subwords**: common words are one token, rare words are spelled from pieces. Granite has 49,155 tokens; Moonlight (the capstone model) has 163,840.

## Text is bytes: UTF-8

Text arrives as UTF-8. ASCII characters take 1 byte; other characters take 2 to 4:

| Character | Code point | UTF-8 bytes |
|---|---|---|
| `a` | U+0061 | `61` |
| `é` | U+00E9 | `C3 A9` |
| `中` | U+4E2D | `E4 B8 AD` |
| `🎉` | U+1F389 | `F0 9F 8E 89` |

The first byte tells the length: `0xxxxxxx` is 1 byte, `110xxxxx` starts 2, `1110xxxx` starts 3, `11110xxx` starts 4, and continuation bytes look like `10xxxxxx`.

**Byte-level BPE** works on these bytes, not on characters. Its base vocabulary is the 256 possible byte values, so *any* string can be encoded, even one in a script the tokenizer never saw. A token may therefore be part of a character, which matters when we stream text back to users.

## Step 1: special tokens

Some strings are control tokens: `<|start_of_role|>`, `<|end_of_text|>`. They map directly to an id and must never be split. The encoder first scans for them (longest match first) and only tokenizes the text between them.

## Step 2: pre-tokenization

Before merging bytes, the text is split into **pre-tokens**, and merges never cross a pre-token boundary. This stops tokens like `"dog."` or `" the cat"` from forming. Granite uses the GPT-2 rule, a regular expression whose alternatives are tried in order at each position:

```
's|'t|'re|'ve|'m|'ll|'d          English contractions
| ?\p{L}+                        an optional space, then letters
| ?\p{N}+                        an optional space, then digits
| ?[^\s\p{L}\p{N}]+              an optional space, then other symbols
|\s+(?!\S)                       whitespace, but not the last space before a word
|\s+                             any remaining whitespace
```

`\p{L}` means "any Unicode letter" and `\p{N}` "any Unicode number". On `"Hello world! It's  2026."` this gives:

```
"Hello"  " world"  "!"  " It"  "'s"  " "  " 2026"  "."
```

Note the two spaces before `2026`. The rule `\s+(?!\S)` takes a run of whitespace *minus its last character* when a non-space follows, so the last space can attach to the next word as `" 2026"`. The leftover first space becomes its own pre-token.

The engine implements this without a regex library: `pretokenize_gpt2` walks the text's code points once and applies the alternatives by hand. Code points come from `decode_utf8`, which also attaches a **class mask** to each: letter (`kL`), number (`kN`), whitespace (`kWS`). The masks come from a generated table of Unicode ranges (`unicode_tables.h`), so `é`, `中` and Arabic digits are classified correctly.

## Step 3: byte-pair merges

Each pre-token is split into single bytes, then pieces are merged repeatedly. The vocabulary file lists **merges** in priority order. At each step, find the adjacent pair with the best (lowest) rank and merge it; stop when no adjacent pair is in the list.

A toy example with four merges, ranked 0 to 3: `l+o`, `lo+w`, `e+r`, `low+er`.

```
"lower"   l  o  w  e  r       pairs with ranks: (l,o)=0  (e,r)=2   → merge l+o
          lo w  e  r          (lo,w)=1  (e,r)=2                    → merge lo+w
          low e  r            (e,r)=2                              → merge e+r
          low er              (low,er)=3                           → merge
          lower               done: one token

"lowest"  l o w e s t → lo w e s t → low e s t      no more ranked pairs: 4 tokens
```

The real merge list has about 49,000 entries. A pre-token's result never changes, so the engine **memoises** it: the second time `" the"` appears, BPE is a hash-map lookup.

### Why `2026` is four tokens

Granite's vocabulary contains no multi-digit tokens, so no merge can join digits: `" 2026"` ends as `" "` + `"2"` + `"0"` + `"2"` + `"6"`. Other vocabularies differ: Moonlight's pre-tokenizer splits numbers into groups of up to three digits and has tokens for them: it encodes `2026` as `202` + `6`. This is a design choice of each model, and your tokenizer must reproduce it exactly, or the model sees inputs it was never trained on.

## The GPT-2 byte table

`tokenizer.json` stores tokens as *text*, but tokens are bytes and many bytes are unprintable. GPT-2 therefore maps each byte to a visible Unicode character: printable bytes map to themselves, and the others are shifted to code points from U+0100 upward. A space (0x20) becomes `Ġ` (U+0120). So `" world"` appears in the file as `"Ġworld"`. The loader (already written) translates the vocabulary back to raw bytes once, so the rest of the tokenizer works on plain byte strings.

## Decoding and streaming

Decoding is a lookup: concatenate each token's bytes. Streaming is subtler. If a token ends in the middle of a UTF-8 character (the first two bytes of `🎉`, say), printing it now would show a broken character. `IncrementalDecoder` holds back an incomplete tail until the next token completes it. The helper you write, `complete_utf8_prefix`, finds the longest prefix of a byte string that does not end inside a character.

## Read the code

- `src/tokenizer/tokenizer.h`: the public API and an overview comment.
- `src/tokenizer/tokenizer.cpp`: `decode_utf8`, `pretokenize_gpt2` (lab), `Tokenizer::bpe` (lab), `pair_rank`, `Tokenizer::encode`, `IncrementalDecoder` (lab).
- `tests/golden/tokenizer_granite.json`: the reference token ids from HuggingFace `tokenizers`.

## Lab 2: A byte-level BPE tokenizer

Implement three pieces in `src/tokenizer/tokenizer.cpp`:

1. **`pretokenize_gpt2`**: return the byte ranges `[begin, end)` of each pre-token, following the GPT-2 rule exactly. Check the alternatives in the order listed above.
2. **The BPE merge loop** in `Tokenizer::bpe`: repeatedly merge the adjacent pair with the lowest `pair_rank(left, right)` (`INT_MAX` means "no such merge"; on ties take the leftmost pair).
3. **`complete_utf8_prefix`**: used by the streaming decoder.

```bash
cmake --build build -j && ctest --test-dir build -L lab02 --output-on-failure
```

The test encodes English, code, whitespace runs, accented text, Chinese and Japanese, emoji, contractions and special tokens, and compares every id with HuggingFace's. It also checks that `decode(encode(text)) == text`, and streams an emoji-heavy string one token at a time to check that no chunk ends inside a character.

**Hints**

- In `pretokenize_gpt2`, handle a single space carefully: `" world"` is one pre-token, but in `"a  b"` the first space stands alone. A space starts a word only if the next code point is not whitespace.
- Contractions are case-sensitive in GPT-2's rule: `"'s"` matches, `"'S"` does not. (Moonlight's rule in week 14 is case-insensitive.)
- Byte ranges must come from `CodePoint::begin`, not code point indices: `"é"` is one code point but two bytes.
- The merge loop is O(n²) per pre-token. That is fine with memoisation: pre-tokens are short.

**Stretch**

- Implement the merge loop in O(n log n) with a priority queue of candidate pairs and a linked list of parts. Measure the difference on a large file with `build/tokenize --file`.
- Encode this course's `README.md` and count tokens per word. Why is the ratio higher for code than for prose?

## Check your understanding

1. Why does byte-level BPE never need an "unknown token"?
2. Without pre-tokenization, what token might form from `"dog. The"` that would hurt the model?
3. In the toy example, why does `"lowest"` end with 4 tokens even though `low` and `est` look like natural pieces?
4. A token's bytes are `E4 B8`. What should a streaming decoder print, and when?
