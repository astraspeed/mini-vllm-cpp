#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <climits>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "common/json.h"
#include "common/lab.h"
#include "tokenizer/unicode_tables.h"

namespace minivllm {

namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Length of the UTF-8 sequence that starts with byte c (1 for invalid bytes,
// so malformed input degrades gracefully instead of crashing).
int utf8_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c >> 5) == 0x6) return 2;
  if ((c >> 4) == 0xE) return 3;
  if ((c >> 3) == 0x1E) return 4;
  return 1;
}

// A decoded code point, its Unicode class mask and its byte span.
struct CodePoint {
  uint32_t cp;
  uint16_t cls;
  uint32_t begin, len;
};

uint16_t unicode_class(uint32_t c) {
  using namespace unicode;
  int lo = 0, hi = kNumRanges - 1;
  while (lo <= hi) {
    int mid = (lo + hi) / 2;
    if (c < kRanges[mid].first) hi = mid - 1;
    else if (c > kRanges[mid].last) lo = mid + 1;
    else return kRanges[mid].mask;
  }
  return 0;
}

std::vector<CodePoint> decode_utf8(const std::string& s) {
  std::vector<CodePoint> out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = s[i];
    int n = utf8_len(c);
    if (i + n > s.size()) n = 1;
    uint32_t cp;
    if (n == 1) cp = c;
    else if (n == 2) cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
    else if (n == 3) cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
    else cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
    out.push_back({cp, unicode_class(cp), (uint32_t)i, (uint32_t)n});
    i += n;
  }
  return out;
}

using unicode::kHan;
using unicode::kLl;
using unicode::kLm;
using unicode::kLo;
using unicode::kLt;
using unicode::kLu;
using unicode::kM;
using unicode::kN;
using unicode::kWS;
constexpr uint16_t kL = kLu | kLl | kLt | kLm | kLo;

using Spans = std::vector<std::pair<size_t, size_t>>;  // byte [begin, end) of each pre-token

// ---------------------------------------------------------------------------
// GPT-2 pattern:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
Spans pretokenize_gpt2(const std::string& text) {
  // @lab-begin lab02 Split text into pre-tokens with the GPT-2 pattern  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+  and return their byte ranges. Use decode_utf8() and the kL/kN/kWS class bits.
  std::vector<CodePoint> cps = decode_utf8(text);
  const size_t n = cps.size();
  Spans out;
  auto byte_begin = [&](size_t i) { return (size_t)cps[i].begin; };
  auto byte_end = [&](size_t i) { return i < n ? (size_t)cps[i].begin : text.size(); };
  auto is_space = [&](size_t i) { return (cps[i].cls & kWS) != 0; };
  auto is_letter = [&](size_t i) { return (cps[i].cls & kL) != 0; };
  auto is_number = [&](size_t i) { return (cps[i].cls & kN) != 0; };
  auto is_other = [&](size_t i) { return !is_space(i) && !is_letter(i) && !is_number(i); };

  size_t i = 0;
  while (i < n) {
    uint32_t c = cps[i].cp;
    // 1) English contractions (case sensitive in the GPT-2 pattern)
    if (c == '\'' && i + 1 < n) {
      uint32_t c1 = cps[i + 1].cp;
      uint32_t c2 = i + 2 < n ? cps[i + 2].cp : 0;
      size_t len = 0;
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') len = 2;
      else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) len = 3;
      if (len) {
        out.emplace_back(byte_begin(i), byte_end(i + len));
        i += len;
        continue;
      }
    }
    // 2-4) optional single space followed by a run of letters / numbers / other
    size_t j = i;
    if (c == ' ' && i + 1 < n && !is_space(i + 1)) j = i + 1;
    if (!is_space(j)) {
      size_t k = j;
      if (is_letter(j)) while (k < n && is_letter(k)) ++k;
      else if (is_number(j)) while (k < n && is_number(k)) ++k;
      else while (k < n && is_other(k)) ++k;
      out.emplace_back(byte_begin(i), byte_end(k));
      i = k;
      continue;
    }
    // 5-6) whitespace: \s+(?!\S) | \s+
    size_t k = i;
    while (k < n && is_space(k)) ++k;
    if (k < n && k - i > 1) k -= 1;  // leave the last space to prefix the next word
    out.emplace_back(byte_begin(i), byte_end(k));
    i = k;
  }
  return out;
  // @lab-stub
  //| (void)text;
  //| not_implemented("lab02: GPT-2 pre-tokenizer");
  // @lab-end
}

// ---------------------------------------------------------------------------
// Kimi / Moonlight pattern (alternatives tried in order at each position):
//   1 [\p{Han}]+
//   2 [^\r\n\p{L}\p{N}]?[Up&&^Han]*[Lo&&^Han]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   3 [^\r\n\p{L}\p{N}]?[Up&&^Han]+[Lo&&^Han]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   4 \p{N}{1,3}
//   5  ?[^\s\p{L}\p{N}]+[\r\n]*
//   6 \s*[\r\n]+
//   7 \s+(?!\S)
//   8 \s+
// where Up = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] ("upper-ish") and
//       Lo = [\p{Ll}\p{Lm}\p{Lo}\p{M}]       ("lower-ish").
// The regex engine takes the first alternative that matches, and inside an
// alternative greedy quantifiers backtrack; the code below reproduces exactly
// the match the regex would pick.
Spans pretokenize_kimi(const std::string& text) {
  std::vector<CodePoint> cps = decode_utf8(text);
  const size_t n = cps.size();
  Spans out;
  auto cls = [&](size_t i) { return cps[i].cls; };
  auto han = [&](size_t i) { return (cls(i) & kHan) != 0; };
  auto upper = [&](size_t i) { return !han(i) && (cls(i) & (kLu | kLt | kLm | kLo | kM)) != 0; };
  auto lower = [&](size_t i) { return !han(i) && (cls(i) & (kLl | kLm | kLo | kM)) != 0; };
  auto space = [&](size_t i) { return (cls(i) & kWS) != 0; };
  auto newline = [&](size_t i) { return cps[i].cp == '\r' || cps[i].cp == '\n'; };
  auto prefix_ok = [&](size_t i) { return !newline(i) && (cls(i) & (kL | kN)) == 0; };
  auto other = [&](size_t i) { return !space(i) && (cls(i) & (kL | kN)) == 0; };
  auto run = [&](size_t i, auto pred) { size_t k = i; while (k < n && pred(k)) ++k; return k; };
  auto lower_ascii = [&](size_t i) { uint32_t c = cps[i].cp; return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
  // Optional case-insensitive contraction at position e; returns the new end.
  auto contraction = [&](size_t e) {
    if (e >= n || cps[e].cp != '\'' || e + 1 >= n) return e;
    uint32_t a = lower_ascii(e + 1), b = e + 2 < n ? lower_ascii(e + 2) : 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return e + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return e + 3;
    return e;
  };
  // Alternatives 2 and 3. Returns the end, or 0 for "no match" (a match always
  // has length >= 1, and i < end, so 0 is never a valid end for i >= 0... use
  // SIZE_MAX to be explicit).
  constexpr size_t kNo = SIZE_MAX;
  auto alt2 = [&](size_t i) -> size_t {
    for (int with_prefix = 1; with_prefix >= 0; --with_prefix) {
      if (with_prefix && !prefix_ok(i)) continue;
      size_t j = i + with_prefix;
      size_t u = run(j, upper) - j;
      for (size_t b = u + 1; b-- > 0;) {  // greedy Up*, backtracking one at a time
        size_t p = j + b;
        if (p < n && lower(p)) return contraction(run(p, lower));
      }
    }
    return kNo;
  };
  auto alt3 = [&](size_t i) -> size_t {
    for (int with_prefix = 1; with_prefix >= 0; --with_prefix) {
      if (with_prefix && !prefix_ok(i)) continue;
      size_t j = i + with_prefix;
      size_t ue = run(j, upper);
      if (ue > j) return contraction(run(ue, lower));
    }
    return kNo;
  };

  size_t i = 0;
  while (i < n) {
    size_t e = kNo;
    if (han(i)) e = run(i, han);                                   // 1
    if (e == kNo) e = alt2(i);                                     // 2
    if (e == kNo) e = alt3(i);                                     // 3
    if (e == kNo && (cls(i) & kN)) {                               // 4
      e = i;
      while (e < n && e - i < 3 && (cls(e) & kN)) ++e;
    }
    if (e == kNo) {                                                // 5
      size_t j = kNo;
      if (cps[i].cp == ' ' && i + 1 < n && other(i + 1)) j = i + 1;
      else if (other(i)) j = i;
      if (j != kNo) e = run(run(j, other), newline);
    }
    if (e == kNo && space(i)) {
      size_t w = run(i, space);
      size_t last_nl = kNo;
      for (size_t p = i; p < w; ++p)
        if (newline(p)) last_nl = p;
      if (last_nl != kNo) e = last_nl + 1;                         // 6
      else if (w == n) e = n;                                      // 7 (end of text)
      else if (w - i >= 2) e = w - 1;                              // 7
      else e = w;                                                  // 8
    }
    if (e == kNo) e = i + 1;  // unreachable for valid classes; never stall
    out.emplace_back(cps[i].begin, e < n ? cps[e].begin : text.size());
    i = e;
  }
  return out;
}

// GPT-2 byte <-> unicode table: printable bytes map to themselves; the other
// 68 bytes are shifted to code points 256.. so every byte has a visible,
// non-whitespace symbol. tokenizer.json stores its vocab in this encoding.
std::unordered_map<uint32_t, unsigned char> gpt2_symbol_to_byte() {
  std::unordered_map<uint32_t, unsigned char> m;
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    m[printable ? b : 256 + extra++] = (unsigned char)b;
  }
  return m;
}

std::string base64_decode(const std::string& in) {
  static int8_t table[256];
  static bool init = false;
  if (!init) {
    std::fill(std::begin(table), std::end(table), (int8_t)-1);
    const char* chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) table[(unsigned char)chars[i]] = (int8_t)i;
    init = true;
  }
  std::string out;
  uint32_t buf = 0;
  int bits = 0;
  for (unsigned char c : in) {
    if (table[c] < 0) continue;  // skips '=' padding
    buf = (buf << 6) | (uint32_t)table[c];
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out += (char)((buf >> bits) & 0xFF);
    }
  }
  return out;
}

// Merge-list key for a pair of byte strings: a 2-byte length prefix keeps
// ("ab","c") and ("a","bc") distinct without needing a separator byte.
std::string pair_key(const std::string& l, const std::string& r) {
  std::string k;
  k.reserve(2 + l.size() + r.size());
  k += (char)(l.size() & 0xFF);
  k += (char)(l.size() >> 8);
  k += l;
  k += r;
  return k;
}

}  // namespace

// ------------------------------------------------------------------ loading

void Tokenizer::load_hf(const std::string& path) {
  auto sym2byte = gpt2_symbol_to_byte();
  auto symbols_to_bytes = [&](const std::string& sym) {
    std::string out;
    for (const auto& cp : decode_utf8(sym)) {
      auto it = sym2byte.find(cp.cp);
      if (it != sym2byte.end()) out += (char)it->second;
      else out += sym.substr(cp.begin, cp.len);
    }
    return out;
  };

  Json tj = Json::parse(read_file(path));
  const Json& model = tj["model"];
  if (model.get_string("type", "BPE") != "BPE") throw std::runtime_error("only BPE tokenizers are supported");
  const Json& pre = tj["pre_tokenizer"];
  if (pre.is_null() || pre.get_string("type", "") != "ByteLevel")
    throw std::runtime_error("unsupported pre_tokenizer in tokenizer.json (only GPT-2 ByteLevel)");
  mode_ = MergeMode::MergeList;
  pretok_ = Pretokenizer::GPT2;

  int max_id = -1;
  for (const auto& [tok, id] : model["vocab"].as_object()) max_id = std::max(max_id, (int)id.as_int());
  if (const Json* at = tj.find("added_tokens"))
    for (const auto& t : at->as_array()) max_id = std::max(max_id, (int)t["id"].as_int());
  id_to_bytes_.assign(max_id + 1, std::string());
  is_special_.assign(max_id + 1, false);

  for (const auto& [tok, id] : model["vocab"].as_object()) {
    std::string bytes = symbols_to_bytes(tok);
    bytes_to_id_[bytes] = (int)id.as_int();
    id_to_bytes_[id.as_int()] = bytes;
  }
  const auto& merges = model["merges"].as_array();
  merge_ranks_.reserve(merges.size());
  for (size_t r = 0; r < merges.size(); ++r) {
    const Json& m = merges[r];
    std::string l, rr;
    if (m.is_string()) {
      const std::string& s = m.as_string();
      size_t sp = s.find(' ');
      l = s.substr(0, sp);
      rr = s.substr(sp + 1);
    } else {
      l = m[0].as_string();
      rr = m[1].as_string();
    }
    merge_ranks_.emplace(pair_key(symbols_to_bytes(l), symbols_to_bytes(rr)), (int)r);
  }
  if (const Json* at = tj.find("added_tokens")) {
    for (const auto& t : at->as_array()) {
      int id = (int)t["id"].as_int();
      id_to_bytes_[id] = t["content"].as_string();  // added tokens decode literally
      is_special_[id] = t.get_bool("special", false);
      added_tokens_.emplace_back(t["content"].as_string(), id);
    }
  }
}

void Tokenizer::load_tiktoken(const std::string& path, const std::string& config_path) {
  mode_ = MergeMode::TiktokenRanks;
  pretok_ = Pretokenizer::Kimi;
  // Each line: "<base64 bytes> <rank>"; the rank is also the token id.
  std::istringstream in(read_file(path));
  std::string b64;
  int rank, num_base = 0;
  while (in >> b64 >> rank) {
    std::string bytes = base64_decode(b64);
    if ((int)id_to_bytes_.size() <= rank) id_to_bytes_.resize(rank + 1);
    id_to_bytes_[rank] = bytes;
    bytes_to_id_[bytes] = rank;
    num_base = std::max(num_base, rank + 1);
  }
  // Special tokens occupy the 256 (+2) ids after the base vocabulary; the
  // named ones come from tokenizer_config.json, the rest are reserved.
  const int num_special = 256 + 2;
  id_to_bytes_.resize(num_base + num_special);
  is_special_.assign(id_to_bytes_.size(), false);
  Json cfg = Json::parse(read_file(config_path));
  std::unordered_map<int, std::string> named;
  if (const Json* d = cfg.find("added_tokens_decoder"))
    for (const auto& [id, t] : d->as_object()) named[std::stoi(id)] = t["content"].as_string();
  for (int id = num_base; id < num_base + num_special; ++id) {
    auto it = named.find(id);
    std::string content = it != named.end() ? it->second : "<|reserved_token_" + std::to_string(id) + "|>";
    id_to_bytes_[id] = content;
    is_special_[id] = true;
    added_tokens_.emplace_back(content, id);
  }
}

Tokenizer::Tokenizer(const std::string& model_dir) {
  namespace fs = std::filesystem;
  const std::string cfg_path = model_dir + "/tokenizer_config.json";
  if (fs::exists(model_dir + "/tokenizer.json")) load_hf(model_dir + "/tokenizer.json");
  else if (fs::exists(model_dir + "/tiktoken.model")) load_tiktoken(model_dir + "/tiktoken.model", cfg_path);
  else throw std::runtime_error("no tokenizer.json or tiktoken.model in " + model_dir);

  for (const auto& [content, id] : added_tokens_) added_lookup_[content] = id;
  // Longest-first so "<|end_of_role|>" wins over any shorter prefix token.
  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  if (fs::exists(cfg_path)) {
    Json cfg = Json::parse(read_file(cfg_path));
    if (const Json* e = cfg.find("eos_token")) {
      std::string eos = e->is_string() ? e->as_string() : e->get_string("content", "");
      eos_id_ = token_to_id(eos);
    }
    chat_template_ = cfg.get_string("chat_template", "");
  }
}

int Tokenizer::token_to_id(const std::string& token) const {
  auto it = added_lookup_.find(token);
  if (it != added_lookup_.end()) return it->second;
  auto jt = bytes_to_id_.find(token);
  return jt == bytes_to_id_.end() ? -1 : jt->second;
}

// --------------------------------------------------------------------- BPE

int Tokenizer::pair_rank(const std::string& l, const std::string& r) const {
  if (mode_ == MergeMode::MergeList) {
    auto it = merge_ranks_.find(pair_key(l, r));
    return it == merge_ranks_.end() ? INT_MAX : it->second;
  }
  auto it = bytes_to_id_.find(l + r);  // tiktoken: rank of the merged token
  return it == bytes_to_id_.end() ? INT_MAX : it->second;
}

void Tokenizer::bpe(const std::string& word, std::vector<int>& out) const {
  {
    std::lock_guard<std::mutex> lock(cache_mu_);
    auto it = cache_.find(word);
    if (it != cache_.end()) {
      out.insert(out.end(), it->second.begin(), it->second.end());
      return;
    }
  }
  std::vector<int> ids;
  auto whole = bytes_to_id_.find(word);
  if (mode_ == MergeMode::TiktokenRanks && whole != bytes_to_id_.end()) {
    ids.push_back(whole->second);  // tiktoken short-circuits known pieces
  } else {
    // Start from single bytes; repeatedly merge the leftmost adjacent pair
    // with the lowest rank until no pair can be merged.
    std::vector<std::string> parts;
    parts.reserve(word.size());
    for (char b : word) parts.emplace_back(1, b);
    // @lab-begin lab02 Repeatedly merge the adjacent pair of parts with the lowest pair_rank() (leftmost on ties) until no pair has a rank.
    while (parts.size() > 1) {
      int best = INT_MAX;
      size_t best_i = 0;
      for (size_t i = 0; i + 1 < parts.size(); ++i) {
        int r = pair_rank(parts[i], parts[i + 1]);
        if (r < best) { best = r; best_i = i; }
      }
      if (best == INT_MAX) break;
      parts[best_i] += parts[best_i + 1];
      parts.erase(parts.begin() + best_i + 1);
    }
    // @lab-stub
    //| not_implemented("lab02: BPE merge loop");
    // @lab-end
    for (const auto& p : parts) {
      auto it = bytes_to_id_.find(p);
      if (it != bytes_to_id_.end()) {
        ids.push_back(it->second);
      } else {
        // Every single byte is in a byte-level vocabulary, so this only
        // triggers for malformed vocab files; fall back to bytes.
        for (char b : p) {
          auto jt = bytes_to_id_.find(std::string(1, b));
          if (jt != bytes_to_id_.end()) ids.push_back(jt->second);
        }
      }
    }
  }
  out.insert(out.end(), ids.begin(), ids.end());
  std::lock_guard<std::mutex> lock(cache_mu_);
  if (cache_.size() > 100000) cache_.clear();
  cache_.emplace(word, std::move(ids));
}

void Tokenizer::encode_ordinary(const std::string& text, std::vector<int>& out) const {
  Spans spans = pretok_ == Pretokenizer::Kimi ? pretokenize_kimi(text) : pretokenize_gpt2(text);
  for (auto [b, e] : spans) bpe(text.substr(b, e - b), out);
}

std::vector<int> Tokenizer::encode(const std::string& text, bool parse_special) const {
  std::vector<int> out;
  if (!parse_special || added_tokens_.empty()) {
    encode_ordinary(text, out);
    return out;
  }
  // Scan for added/special tokens; BPE-encode the text between them.
  size_t start = 0, i = 0;
  while (i < text.size()) {
    bool matched = false;
    for (const auto& [content, id] : added_tokens_) {
      if (!content.empty() && text[i] == content[0] &&
          text.compare(i, content.size(), content) == 0) {
        if (i > start) encode_ordinary(text.substr(start, i - start), out);
        out.push_back(id);
        i += content.size();
        start = i;
        matched = true;
        break;
      }
    }
    if (!matched) ++i;
  }
  if (start < text.size()) encode_ordinary(text.substr(start), out);
  return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string out;
  for (int id : ids) {
    if (id < 0 || id >= (int)id_to_bytes_.size()) continue;
    if (skip_special && is_special_[id]) continue;
    out += id_to_bytes_[id];
  }
  return out;
}

// --------------------------------------------------------- IncrementalDecoder

// Length of the longest prefix of s that does not end in a truncated UTF-8
// sequence.
static size_t complete_utf8_prefix(const std::string& s) {
  // @lab-begin lab02 Return the length of the longest prefix of s that does not end inside a multi-byte UTF-8 character (look at most 4 bytes back).
  size_t n = s.size();
  for (size_t back = 1; back <= 4 && back <= n; ++back) {
    unsigned char c = s[n - back];
    if ((c & 0xC0) == 0x80) continue;  // continuation byte, keep looking
    int need = utf8_len(c);
    return (need > (int)back) ? n - back : n;
  }
  return n;
  // @lab-stub
  //| (void)s;
  //| not_implemented("lab02: UTF-8 hold-back for streaming");
  // @lab-end
}

std::string IncrementalDecoder::push(int id) {
  if (skip_special_ && tok_->is_special(id)) return std::string();
  pending_ += tok_->token_bytes(id);
  size_t k = complete_utf8_prefix(pending_);
  std::string out = pending_.substr(0, k);
  pending_.erase(0, k);
  return out;
}

std::string IncrementalDecoder::flush() {
  std::string out;
  if (!pending_.empty()) out = "\xEF\xBF\xBD";  // U+FFFD replacement character
  pending_.clear();
  return out;
}

}  // namespace minivllm
