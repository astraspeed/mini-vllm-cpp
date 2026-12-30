// bench: offline throughput and latency benchmark.
//
//   ./bench --model models/granite-moe --num-prompts 256 --input-len 256 --output-len 128
//   ./bench --model models/granite-moe --latency --input-len 128 --output-len 256
//
// Prompts are random token ids (as in vLLM's benchmark_throughput with
// --dataset random), and EOS is ignored so every request generates exactly
// output-len tokens.
#include <cstdio>
#include <random>

#include "cli.h"
#include "common/logging.h"

using namespace minivllm;

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (a.has("help")) {
    std::printf("usage: %s [--num-prompts 256] [--input-len 256] [--output-len 128] [--latency]\n%s",
                argv[0], engine_flags_help());
    return 0;
  }
  EngineConfig cfg = engine_config_from_args(a);
  const bool latency = a.has("latency");
  const int num_prompts = latency ? 1 : a.i("num-prompts", 256);
  const int in_len = a.i("input-len", 256), out_len = a.i("output-len", 128);
  cfg.runner.max_model_len = std::max(cfg.runner.max_model_len, in_len + out_len + 1);
  // Random prompts must not share prefixes by accident; disable caching unless asked.
  if (!a.has("prefix-caching")) cfg.enable_prefix_caching = false;
  LLMEngine engine(cfg);

  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> tok(100, engine.model_config().vocab_size - 100);
  SamplingParams sp;
  sp.max_tokens = out_len;
  sp.ignore_eos = true;
  sp.temperature = (float)a.f("temperature", 1.0);
  sp.top_p = (float)a.f("top-p", 1.0);

  auto run_once = [&](int n) {
    for (int i = 0; i < n; ++i) {
      std::vector<int> p(in_len);
      for (auto& t : p) t = tok(rng);
      engine.add_request(p, sp);
    }
    double t0 = now_seconds(), first = 0;
    double ttft_sum = 0;
    int finished = 0;
    while (engine.has_unfinished()) {
      for (auto& o : engine.step()) {
        if (o.num_output_tokens == 1) {
          ttft_sum += o.ttft;
          if (first == 0) first = now_seconds() - t0;
        }
        if (o.finished) ++finished;
      }
    }
    double dt = now_seconds() - t0;
    return std::make_tuple(dt, first, ttft_sum / std::max(1, n));
  };

  // Warm-up (CUDA graphs are already captured; this warms caches/clocks).
  {
    SamplingParams w = sp;
    w.max_tokens = 8;
    std::vector<int> p(16, 1000);
    engine.add_request(p, w);
    while (engine.has_unfinished()) engine.step();
  }

  auto [dt, first, mean_ttft] = run_once(num_prompts);
  const double gen = (double)num_prompts * out_len, prompt = (double)num_prompts * in_len;
  EngineStats s = engine.stats();
  if (latency) {
    double decode = dt - first;
    std::printf("latency: input=%d output=%d  TTFT=%.1f ms  decode=%.2f ms/token (%.1f tok/s)  total=%.2f s\n",
                in_len, out_len, first * 1e3, decode * 1e3 / std::max(1, out_len - 1),
                (out_len - 1) / decode, dt);
  } else {
    std::printf("throughput: %d prompts, input=%d output=%d\n", num_prompts, in_len, out_len);
    std::printf("  elapsed            %.2f s\n", dt);
    std::printf("  requests/s         %.2f\n", num_prompts / dt);
    std::printf("  output tokens/s    %.1f\n", gen / dt);
    std::printf("  total tokens/s     %.1f\n", (gen + prompt) / dt);
    std::printf("  mean TTFT          %.1f ms\n", mean_ttft * 1e3);
    std::printf("  engine steps       %lld   preemptions %lld\n", (long long)s.steps, (long long)s.preemptions);
  }
  return 0;
}
