// generate: offline text generation with the engine.
//
//   ./generate --model models/granite-moe --prompt "The capital of France is"
//   ./generate --model models/granite-moe --chat "Write a haiku about GPUs" --stream
//   ./generate --model models/granite-moe --prompts-file prompts.txt   (one per line, batched)
#include <cstdio>
#include <fstream>
#include <iostream>

#include "cli.h"
#include "common/logging.h"
#include "tokenizer/chat_template.h"

using namespace minivllm;

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (a.has("help") || (!a.has("prompt") && !a.has("chat") && !a.has("prompts-file"))) {
    std::printf(
        "usage: %s [--prompt TEXT | --chat TEXT | --prompts-file FILE] [options]\n"
        "  --max-tokens N     (128)    --temperature F (0 = greedy, default 0)\n"
        "  --top-p F  (1.0)   --top-k N (-1)   --seed N   --ignore-eos   --stream   --print-ids\n%s",
        argv[0], engine_flags_help());
    return 0;
  }
  EngineConfig cfg = engine_config_from_args(a);
  if (!a.has("max-num-seqs") && !a.has("prompts-file")) cfg.runner.max_num_seqs = 8;
  LLMEngine engine(cfg);

  SamplingParams sp;
  sp.max_tokens = a.i("max-tokens", 128);
  sp.temperature = (float)a.f("temperature", 0.0);
  sp.top_p = (float)a.f("top-p", 1.0);
  sp.top_k = a.i("top-k", -1);
  sp.seed = a.i("seed", -1);
  sp.ignore_eos = a.has("ignore-eos");

  std::vector<std::string> prompts;
  if (a.has("prompts-file")) {
    std::ifstream f(a.str("prompts-file"));
    std::string line;
    while (std::getline(f, line))
      if (!line.empty()) prompts.push_back(line);
  } else if (a.has("chat")) {
    ChatTemplate tmpl(engine.tokenizer().chat_template());
    prompts.push_back(tmpl.render({{"user", a.str("chat")}}));
  } else {
    prompts.push_back(a.str("prompt"));
  }
  const bool as_chat = a.has("chat");

  double t0 = now_seconds();
  if (a.has("stream") && prompts.size() == 1) {
    // Drive the step loop ourselves to print tokens as they are produced.
    if (!as_chat) std::printf("%s", prompts[0].c_str());
    std::fflush(stdout);
    engine.add_request(prompts[0], sp);
    int n = 0;
    while (engine.has_unfinished()) {
      for (auto& o : engine.step()) {
        std::printf("%s", o.new_text.c_str());
        std::fflush(stdout);
        n = o.num_output_tokens;
      }
    }
    double dt = now_seconds() - t0;
    std::printf("\n");
    log_info("%d tokens in %.2fs (%.1f tok/s)", n, dt, n / dt);
    return 0;
  }

  auto results = engine.generate(prompts, sp);
  double dt = now_seconds() - t0;
  size_t total = 0;
  for (size_t i = 0; i < results.size(); ++i) {
    total += results[i].token_ids.size();
    std::printf("=== [%zu] %s\n", i, as_chat ? a.str("chat").c_str() : prompts[i].c_str());
    std::printf("%s\n", results[i].text.c_str());
    std::printf("--- (%zu tokens, finish=%s)\n", results[i].token_ids.size(),
                finish_reason_str(results[i].finish_reason));
    if (a.has("print-ids")) {
      std::printf("ids:");
      for (int t : results[i].token_ids) std::printf(" %d", t);
      std::printf("\nlogprobs:");
      for (float l : results[i].logprobs) std::printf(" %.4f", l);
      std::printf("\n");
    }
  }
  EngineStats st = engine.stats();
  log_info("%zu sequences, %zu generated tokens in %.2fs (%.1f tok/s); steps=%lld preemptions=%lld "
           "prefix-cache hit rate=%.1f%%",
           results.size(), total, dt, total / dt, (long long)st.steps, (long long)st.preemptions,
           100.0 * st.prefix_hit_rate);
  return 0;
}
