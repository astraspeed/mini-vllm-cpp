// Tiny command-line flag parser shared by the apps: --name value / --flag.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "engine/llm_engine.h"

namespace minivllm {

class Args {
 public:
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a.rfind("--", 0) == 0) {
        std::string key = a.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) kv_[key] = argv[++i];
        else kv_[key] = "1";
      } else {
        positional_.push_back(a);
      }
    }
  }
  bool has(const std::string& k) const { return kv_.count(k) > 0; }
  std::string str(const std::string& k, const std::string& def = "") const {
    auto it = kv_.find(k);
    return it == kv_.end() ? def : it->second;
  }
  int i(const std::string& k, int def) const { return has(k) ? std::atoi(str(k).c_str()) : def; }
  double f(const std::string& k, double def) const { return has(k) ? std::atof(str(k).c_str()) : def; }
  const std::vector<std::string>& positional() const { return positional_; }

 private:
  std::map<std::string, std::string> kv_;
  std::vector<std::string> positional_;
};

// Engine flags common to every app.
inline EngineConfig engine_config_from_args(const Args& a) {
  EngineConfig c;
  c.model_dir = a.str("model", "models/granite-moe");
  c.runner.max_num_seqs = a.i("max-num-seqs", 64);
  c.runner.max_num_batched_tokens = a.i("max-num-batched-tokens", 2048);
  c.runner.max_model_len = a.i("max-model-len", 4096);
  c.runner.block_size = a.i("block-size", 16);
  c.runner.num_kv_blocks = a.i("num-kv-blocks", 0);
  c.runner.kv_cache_memory_fraction = (float)a.f("kv-cache-fraction", 0.5);
  c.runner.use_cuda_graphs = !a.has("no-cuda-graphs");
  c.enable_prefix_caching = !a.has("no-prefix-caching");
  return c;
}

inline const char* engine_flags_help() {
  return "  --model DIR                  model directory (config.json, tokenizer.json or tiktoken.model, *.safetensors)\n"
         "  --max-num-seqs N             max sequences per batch (64)\n"
         "  --max-num-batched-tokens N   token budget per step (2048)\n"
         "  --max-model-len N            max prompt+output tokens per sequence (4096)\n"
         "  --block-size N               KV cache block size in tokens (16)\n"
         "  --num-kv-blocks N            fix the number of KV blocks (default: from free memory)\n"
         "  --kv-cache-fraction F        fraction of free GPU memory for the KV cache (0.5)\n"
         "  --no-cuda-graphs             disable CUDA graph capture for decode\n"
         "  --no-prefix-caching          disable automatic prefix caching\n";
}

}  // namespace minivllm
