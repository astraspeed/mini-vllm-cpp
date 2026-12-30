#include "model/config.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "common/json.h"

namespace minivllm {

static std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

ModelConfig ModelConfig::from_file(const std::string& path) {
  Json j = Json::parse(read_file(path));
  ModelConfig c;
  c.model_type = j.get_string("model_type", "");
  c.vocab_size = (int)j.get_int("vocab_size", 0);
  c.hidden_size = (int)j.get_int("hidden_size", 0);
  c.intermediate_size = (int)j.get_int("intermediate_size", 0);
  c.num_layers = (int)j.get_int("num_hidden_layers", 0);
  c.num_heads = (int)j.get_int("num_attention_heads", 0);
  c.num_kv_heads = (int)j.get_int("num_key_value_heads", c.num_heads);
  c.head_dim = (int)j.get_int("head_dim", c.num_heads ? c.hidden_size / c.num_heads : 0);
  c.num_experts = (int)j.get_int("num_local_experts", j.get_int("num_experts", 0));
  c.num_experts_per_tok = (int)j.get_int("num_experts_per_tok", 0);
  c.max_position_embeddings = (int)j.get_int("max_position_embeddings", 4096);
  c.rms_norm_eps = (float)j.get_double("rms_norm_eps", 1e-6);
  c.rope_theta = (float)j.get_double("rope_theta", 10000.0);
  c.tie_word_embeddings = j.get_bool("tie_word_embeddings", false);
  c.bos_token_id = (int)j.get_int("bos_token_id", -1);
  if (const Json* e = j.find("eos_token_id"); e && e->is_array()) {
    for (const auto& v : e->as_array()) c.eos_token_ids.push_back((int)v.as_int());
    c.eos_token_id = c.eos_token_ids.empty() ? -1 : c.eos_token_ids[0];
  } else {
    c.eos_token_id = (int)j.get_int("eos_token_id", -1);
    if (c.eos_token_id >= 0) c.eos_token_ids.push_back(c.eos_token_id);
  }
  c.embedding_multiplier = (float)j.get_double("embedding_multiplier", 1.0);
  c.attention_multiplier = (float)j.get_double("attention_multiplier", 0.0);
  c.residual_multiplier = (float)j.get_double("residual_multiplier", 1.0);
  c.logits_scaling = (float)j.get_double("logits_scaling", 1.0);

  // DeepSeek-V3 / Moonlight fields (absent => neutral defaults).
  if (const Json* v = j.find("q_lora_rank"); v && !v->is_null()) c.q_lora_rank = (int)v->as_int();
  if (const Json* v = j.find("kv_lora_rank"); v && !v->is_null()) c.kv_lora_rank = (int)v->as_int();
  c.qk_nope_head_dim = (int)j.get_int("qk_nope_head_dim", 0);
  c.qk_rope_head_dim = (int)j.get_int("qk_rope_head_dim", 0);
  c.v_head_dim = (int)j.get_int("v_head_dim", 0);
  c.first_k_dense_replace = (int)j.get_int("first_k_dense_replace", 0);
  c.moe_intermediate_size = (int)j.get_int("moe_intermediate_size", 0);
  if (const Json* v = j.find("n_shared_experts"); v && !v->is_null()) c.n_shared_experts = (int)v->as_int();
  if (const Json* v = j.find("n_routed_experts"); v && !v->is_null()) c.num_experts = (int)v->as_int();
  c.scoring_func = j.get_string("scoring_func", "softmax");
  c.topk_method = j.get_string("topk_method", "greedy");
  if (const Json* v = j.find("n_group"); v && !v->is_null()) c.n_group = (int)v->as_int();
  if (const Json* v = j.find("topk_group"); v && !v->is_null()) c.topk_group = (int)v->as_int();
  c.norm_topk_prob = j.get_bool("norm_topk_prob", true);
  c.routed_scaling_factor = (float)j.get_double("routed_scaling_factor", 1.0);

  // generation_config.json (next to config.json) may list extra stop tokens;
  // chat models often end a turn with a token other than the tokenizer's EOS.
  std::filesystem::path gen = std::filesystem::path(path).parent_path() / "generation_config.json";
  if (std::filesystem::exists(gen)) {
    Json g = Json::parse(read_file(gen.string()));
    auto add = [&](int id) {
      if (id >= 0 && std::find(c.eos_token_ids.begin(), c.eos_token_ids.end(), id) == c.eos_token_ids.end())
        c.eos_token_ids.push_back(id);
    };
    if (const Json* e = g.find("eos_token_id"); e && !e->is_null()) {
      if (e->is_array()) for (const auto& v : e->as_array()) add((int)v.as_int());
      else add((int)e->as_int());
    }
  }

  if (const Json* rs = j.find("rope_scaling"); rs && !rs->is_null())
    throw std::runtime_error("rope_scaling is not supported by this educational engine");
  if (c.hidden_size == 0 || c.num_layers == 0 || c.num_heads == 0)
    throw std::runtime_error("config.json is missing basic dimensions");
  if (c.num_experts == 0 || c.num_experts_per_tok == 0)
    throw std::runtime_error("expected a Mixture-of-Experts model (num_local_experts > 0)");
  return c;
}

std::string ModelConfig::summary() const {
  std::ostringstream o;
  o << model_type << ": layers=" << num_layers << " d_model=" << hidden_size;
  if (is_mla()) {
    o << " heads=" << num_heads << " MLA(kv_lora=" << kv_lora_rank << " nope=" << qk_nope_head_dim
      << " rope=" << qk_rope_head_dim << " v=" << v_head_dim << ")"
      << " experts=" << num_experts << "+" << n_shared_experts << " shared top_k=" << num_experts_per_tok
      << " d_ff=" << moe_intermediate_size << " dense_layers=" << first_k_dense_replace;
  } else {
    o << " heads=" << num_heads << "/" << num_kv_heads << " head_dim=" << head_dim
      << " experts=" << num_experts << " top_k=" << num_experts_per_tok
      << " d_ff=" << intermediate_size;
  }
  o << " vocab=" << vocab_size;
  return o.str();
}

}  // namespace minivllm
