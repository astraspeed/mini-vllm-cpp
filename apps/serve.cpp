// serve: OpenAI-compatible HTTP server.
//
//   ./serve --model models/granite-moe --port 8000
//   curl localhost:8000/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hi"}]}'
#include <csignal>
#include <cstdio>
#include <filesystem>

#include "cli.h"
#include "server/api_server.h"

using namespace minivllm;

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (a.has("help")) {
    std::printf("usage: %s [--host 0.0.0.0] [--port 8000] [--served-model-name NAME] [options]\n%s",
                argv[0], engine_flags_help());
    return 0;
  }
  std::signal(SIGPIPE, SIG_IGN);
  EngineConfig cfg = engine_config_from_args(a);
  LLMEngine engine(cfg);
  std::string name = a.str("served-model-name",
                           std::filesystem::path(cfg.model_dir).filename().string());
  ApiServer server(engine, name);
  server.run(a.str("host", "127.0.0.1"), a.i("port", 8000));
  return 0;
}
