// Lab 1 tests: the safetensors reader and WeightLoader.
//
// Builds small .safetensors files by hand in a temporary directory, so no
// model download is needed. If models/granite-moe exists, also checks a few
// facts about the real checkpoint.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "model/safetensors.h"

using namespace minivllm;
namespace fs = std::filesystem;

static int g_fail = 0;

static void run(const char* name, const std::function<bool()>& f) {
  bool ok = false;
  std::string why;
  try {
    ok = f();
  } catch (const std::exception& e) {
    why = e.what();
  }
  std::printf("[%s] %s%s%s\n", ok ? " OK " : "FAIL", name, why.empty() ? "" : "  -- ", why.c_str());
  if (!ok) ++g_fail;
}

// Write a safetensors file: 8-byte length, JSON header, then the data bytes.
static void write_file(const fs::path& p, const std::string& header, const std::vector<uint8_t>& data) {
  std::ofstream f(p, std::ios::binary);
  uint64_t n = header.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(header.data(), (std::streamsize)header.size());
  f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
}

static bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::logic_error&) {
    throw;  // "not implemented yet" must surface as a failure, not as a pass
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

int main() {
  const fs::path dir = fs::temp_directory_path() / ("minivllm_lab01_" + std::to_string(getpid()));
  fs::create_directories(dir);

  // Tensor "a": F32 [2,3] (24 bytes) at offset 0; tensor "b": BF16 [4] (8
  // bytes) at offset 24. Data bytes are 0, 1, 2, ... so pointers can be checked.
  std::vector<uint8_t> data(32);
  for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t)i;
  write_file(dir / "model-1-of-2.safetensors",
             R"({"__metadata__":{"format":"pt"},)"
             R"("a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
             R"("b":{"dtype":"BF16","shape":[4],"data_offsets":[24,32]}})",
             data);
  std::vector<uint8_t> data2(6, 0xAB);
  write_file(dir / "model-2-of-2.safetensors",
             R"({"c":{"dtype":"BF16","shape":[3,1],"data_offsets":[0,6]}})", data2);

  run("parse one file: names, dtypes, shapes, sizes", [&] {
    SafeTensorsFile f((dir / "model-1-of-2.safetensors").string());
    const auto& t = f.tensors();
    if (t.size() != 2 || t.count("__metadata__")) return false;
    const TensorInfo& a = t.at("a");
    const TensorInfo& b = t.at("b");
    return a.dtype == "F32" && a.shape == std::vector<int64_t>{2, 3} && a.nbytes == 24 &&
           a.numel() == 6 && b.dtype == "BF16" && b.shape == std::vector<int64_t>{4} &&
           b.nbytes == 8;
  });
  run("data pointers start right after the header", [&] {
    SafeTensorsFile f((dir / "model-1-of-2.safetensors").string());
    const auto& t = f.tensors();
    return t.at("a").data[0] == 0 && t.at("a").data[23] == 23 && t.at("b").data[0] == 24 &&
           t.at("b").data[7] == 31;
  });
  run("WeightLoader merges shards", [&] {
    WeightLoader w(dir.string());
    return w.has("a") && w.has("b") && w.has("c") && !w.has("d") && w.get("c").data[5] == 0xAB;
  });
  run("checked(): accepts the right dtype and shape", [&] {
    WeightLoader w(dir.string());
    // upload() goes through checked() and then copies to the GPU.
    void* p = w.upload("b", "BF16", {4});
    bool ok = p != nullptr;
    cudaFree(p);
    return ok;
  });
  run("checked(): rejects a wrong dtype", [&] {
    WeightLoader w(dir.string());
    return throws([&] { w.upload("b", "F32", {4}); });
  });
  run("checked(): rejects a wrong shape", [&] {
    WeightLoader w(dir.string());
    return throws([&] { w.upload("a", "F32", {3, 2}); });
  });
  run("checked(): rejects a missing tensor", [&] {
    WeightLoader w(dir.string());
    return throws([&] { w.upload("zzz", "F32", {1}); });
  });
  run("a header longer than the file is an error", [&] {
    fs::path bad = dir / "bad" / "x.safetensors";
    fs::create_directories(bad.parent_path());
    std::ofstream f(bad, std::ios::binary);
    uint64_t n = 1000;
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << "{}";
    f.close();
    return throws([&] { SafeTensorsFile s(bad.string()); });
  });

  if (fs::exists("models/granite-moe/model.safetensors")) {
    run("real checkpoint: Granite embedding table", [&] {
      WeightLoader w("models/granite-moe");
      const TensorInfo& e = w.get("model.embed_tokens.weight");
      return e.dtype == "BF16" && e.shape == std::vector<int64_t>{49155, 1024} &&
             e.nbytes == (size_t)49155 * 1024 * 2;
    });
  } else {
    std::printf("[SKIP] real checkpoint (run scripts/download_model.sh granite)\n");
  }

  fs::remove_all(dir);
  std::printf("\n%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
  return g_fail ? 1 : 0;
}
