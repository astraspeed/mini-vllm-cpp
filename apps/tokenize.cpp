// tokenize: encode text with the engine's C++ tokenizer and print the ids.
//
//   ./tokenize <model_dir> "some text"        # ids for the given text
//   ./tokenize <model_dir> --file input.txt   # ids for a file's contents
//   ./tokenize <model_dir> --decode 1 2 3      # text for the given ids
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "tokenizer/tokenizer.h"

using namespace minivllm;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <model_dir> <text> | --file <path> | --decode <ids...>\n", argv[0]);
    return 1;
  }
  Tokenizer tok(argv[1]);
  std::string mode = argv[2];
  if (mode == "--decode") {
    std::vector<int> ids;
    for (int i = 3; i < argc; ++i) ids.push_back(std::atoi(argv[i]));
    std::cout << tok.decode(ids, false) << std::endl;
    return 0;
  }
  std::string text;
  if (mode == "--file" && argc >= 4) {
    std::ifstream f(argv[3], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
  } else {
    text = mode;
  }
  auto ids = tok.encode(text);
  for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? " " : "", ids[i]);
  std::printf("\n");
  if (tok.decode(ids, false) != text) std::fprintf(stderr, "WARNING: round-trip mismatch\n");
  return 0;
}
