// Byte-level BPE tokenizer. Two on-disk formats are supported:
//
//   * HuggingFace tokenizer.json (GPT-2 / StarCoder / Granite family): a
//     vocabulary of byte strings plus an explicit list of merges.
//   * tiktoken (OpenAI-style, used by Moonlight/Kimi): "tiktoken.model" lists
//     base64 byte strings with their rank; merging two parts is allowed if
//     their concatenation is itself in the vocabulary, and lower rank merges
//     first.
//
// Both are the same algorithm on raw bytes, so internally the vocabulary is
// stored as raw byte strings and the only difference is how a pair's merge
// priority is looked up.
//
// Encoding pipeline:
//   1. Split the input on special/added tokens (e.g. <|im_end|>), which map
//      directly to an id and never go through BPE.
//   2. Pre-tokenize each remaining span with the model's regex (GPT-2 or
//      Kimi pattern), implemented by hand over Unicode code points with
//      exact Unicode character classes (unicode_tables.h).
//   3. BPE each pre-token: start from single bytes and repeatedly merge the
//      adjacent pair with the best (lowest) rank.
// Decoding is a lookup: id -> raw bytes.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace minivllm {

class Tokenizer {
 public:
  enum class Pretokenizer { GPT2, Kimi };

  // Loads <dir>/tokenizer.json, or <dir>/tiktoken.model, plus
  // tokenizer_config.json for special tokens, EOS and the chat template.
  explicit Tokenizer(const std::string& model_dir);

  std::vector<int> encode(const std::string& text, bool parse_special = true) const;
  std::string decode(const std::vector<int>& ids, bool skip_special = true) const;

  // Raw bytes a single token stands for (may be a partial UTF-8 sequence).
  const std::string& token_bytes(int id) const { return id_to_bytes_.at(id); }
  bool is_special(int id) const { return id >= 0 && id < (int)is_special_.size() && is_special_[id]; }

  int token_to_id(const std::string& token) const;  // -1 if unknown
  int vocab_size() const { return (int)id_to_bytes_.size(); }
  int eos_token_id() const { return eos_id_; }
  const std::string& chat_template() const { return chat_template_; }
  Pretokenizer pretokenizer() const { return pretok_; }

 private:
  void load_hf(const std::string& path);
  void load_tiktoken(const std::string& path, const std::string& config_path);
  void bpe(const std::string& word, std::vector<int>& out) const;
  void encode_ordinary(const std::string& text, std::vector<int>& out) const;
  int pair_rank(const std::string& left, const std::string& right) const;  // INT_MAX if none

  enum class MergeMode { MergeList, TiktokenRanks };
  MergeMode mode_ = MergeMode::MergeList;
  Pretokenizer pretok_ = Pretokenizer::GPT2;

  std::unordered_map<std::string, int> bytes_to_id_;   // raw bytes -> id (BPE vocab only)
  std::unordered_map<std::string, int> merge_ranks_;   // MergeList mode: pair key -> rank
  std::vector<std::string> id_to_bytes_;               // id -> raw bytes / special text
  std::vector<bool> is_special_;
  std::vector<std::pair<std::string, int>> added_tokens_;  // sorted longest-first
  std::unordered_map<std::string, int> added_lookup_;
  int eos_id_ = -1;
  std::string chat_template_;

  // Memoize BPE results per pre-token: text has lots of repeated words.
  mutable std::mutex cache_mu_;
  mutable std::unordered_map<std::string, std::vector<int>> cache_;
};

// Streaming detokenizer: feed token ids one at a time, get back text that is
// safe to show (never splits a multi-byte UTF-8 character).
class IncrementalDecoder {
 public:
  explicit IncrementalDecoder(const Tokenizer* tok, bool skip_special = true)
      : tok_(tok), skip_special_(skip_special) {}
  std::string push(int id);
  std::string flush();  // emit whatever is pending (an incomplete tail becomes U+FFFD)

 private:
  const Tokenizer* tok_;
  bool skip_special_;
  std::string pending_;
};

}  // namespace minivllm
