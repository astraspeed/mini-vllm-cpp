// Lab 2 tests: the byte-level BPE tokenizer.
//
// Compares encode() against token ids produced by HuggingFace `tokenizers`
// (tests/golden/tokenizer_granite.json), checks that decode() inverts
// encode(), and that the streaming decoder never emits half a UTF-8
// character. Needs models/granite-moe (scripts/download_model.sh granite).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "common/json.h"
#include "tokenizer/tokenizer.h"

using namespace minivllm;

static int g_fail = 0;

static void report(bool ok, const std::string& name, const std::string& detail = "") {
  std::printf("[%s] %s%s%s\n", ok ? " OK " : "FAIL", name.c_str(), detail.empty() ? "" : "  -- ",
              detail.c_str());
  if (!ok) ++g_fail;
}

static std::string show(const std::string& s) {
  std::string o;
  for (char c : s) o += c == '\n' ? std::string("\\n") : c == '\t' ? std::string("\\t") : std::string(1, c);
  return o.size() > 40 ? o.substr(0, 40) + "..." : o;
}

static std::string ids_str(const std::vector<int>& v) {
  std::string s;
  for (size_t i = 0; i < v.size() && i < 12; ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return v.size() > 12 ? s + " ..." : s;
}

int main(int argc, char** argv) {
  const std::string model = argc > 1 ? argv[1] : "models/granite-moe";
  const std::string golden = argc > 2 ? argv[2] : "tests/golden/tokenizer_granite.json";
  if (!std::filesystem::exists(model + "/tokenizer.json")) {
    std::printf("[SKIP] %s/tokenizer.json not found (run scripts/download_model.sh granite)\n",
                model.c_str());
    return 77;  // ctest: skipped
  }
  std::ifstream gf(golden);
  std::stringstream ss;
  ss << gf.rdbuf();
  Json g = Json::parse(ss.str());

  try {
    Tokenizer tok(model);
    for (const Json& c : g["cases"].as_array()) {
      const std::string& text = c["text"].as_string();
      std::vector<int> want;
      for (const Json& id : c["ids"].as_array()) want.push_back((int)id.as_int());
      std::vector<int> got;
      std::string err;
      try {
        got = tok.encode(text);
      } catch (const std::exception& e) {
        err = e.what();
      }
      report(err.empty() && got == want, "encode \"" + show(text) + "\"",
             !err.empty() ? err : got == want ? "" : "got [" + ids_str(got) + "] want [" + ids_str(want) + "]");
      if (err.empty() && got == want) {
        std::string back = tok.decode(got, /*skip_special=*/false);
        report(back == text, "decode(encode(text)) == text  \"" + show(text) + "\"");
      }
    }

    // Streaming: feed one token at a time; every chunk must be valid UTF-8
    // on its own, and the chunks must add up to the full text.
    const std::string text = "Emoji 🎉🚀 café 中文 done";
    std::string err, joined;
    bool valid = true;
    try {
      IncrementalDecoder dec(&tok);
      for (int id : tok.encode(text)) {
        std::string piece = dec.push(id);
        // A chunk must not end inside a multi-byte character.
        size_t i = 0;
        while (i < piece.size()) {
          unsigned char ch = piece[i];
          size_t len = ch < 0x80 ? 1 : (ch >> 5) == 6 ? 2 : (ch >> 4) == 14 ? 3 : 4;
          if (i + len > piece.size()) valid = false;
          i += len;
        }
        joined += piece;
      }
      joined += dec.flush();
    } catch (const std::exception& e) {
      err = e.what();
    }
    report(err.empty() && valid && joined == text, "IncrementalDecoder streams whole characters",
           err.empty() ? "" : err);
  } catch (const std::exception& e) {
    report(false, "load tokenizer", e.what());
  }
  std::printf("\n%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
  return g_fail ? 1 : 0;
}
