#include "model/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>

#include "common/cuda_utils.h"
#include "common/json.h"
#include "common/lab.h"

namespace minivllm {

SafeTensorsFile::SafeTensorsFile(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st{};
  fstat(fd, &st);
  map_size_ = static_cast<size_t>(st.st_size);
  map_ = mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);

  // @lab-begin lab01 Parse the header: an 8-byte little-endian length, then that many bytes of JSON mapping each tensor name to {dtype, shape, data_offsets}. Fill tensors_ (skip "__metadata__"); data_offsets are relative to the first byte after the header.
  const uint8_t* base = static_cast<const uint8_t*>(map_);
  uint64_t header_len = 0;
  std::memcpy(&header_len, base, 8);  // little-endian on all platforms we target
  if (8 + header_len > map_size_) throw std::runtime_error("corrupt safetensors header");

  Json header = Json::parse(std::string_view(reinterpret_cast<const char*>(base + 8), header_len));
  const uint8_t* data_start = base + 8 + header_len;
  for (const auto& [name, meta] : header.as_object()) {
    if (name == "__metadata__") continue;
    TensorInfo t;
    t.dtype = meta["dtype"].as_string();
    for (const auto& d : meta["shape"].as_array()) t.shape.push_back(d.as_int());
    const auto& off = meta["data_offsets"].as_array();
    size_t begin = off[0].as_int(), end = off[1].as_int();
    t.data = data_start + begin;
    t.nbytes = end - begin;
    tensors_.emplace(name, std::move(t));
  }
  // @lab-stub
  //| not_implemented("lab01: SafeTensorsFile header parsing");
  // @lab-end
}

SafeTensorsFile::~SafeTensorsFile() {
  if (map_ && map_ != MAP_FAILED) munmap(map_, map_size_);
}

WeightLoader::WeightLoader(const std::string& model_dir) {
  std::vector<std::string> paths;
  for (const auto& e : std::filesystem::directory_iterator(model_dir)) {
    if (e.path().extension() == ".safetensors") paths.push_back(e.path().string());
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) throw std::runtime_error("no .safetensors files in " + model_dir);
  for (const auto& p : paths) {
    files_.push_back(std::make_unique<SafeTensorsFile>(p));
    for (const auto& [name, info] : files_.back()->tensors()) index_[name] = &info;
  }
}

bool WeightLoader::has(const std::string& name) const { return index_.count(name) > 0; }

const TensorInfo& WeightLoader::get(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) throw std::runtime_error("missing weight: " + name);
  return *it->second;
}

static std::string shape_str(const std::vector<int64_t>& s) {
  std::ostringstream o;
  o << "[";
  for (size_t i = 0; i < s.size(); ++i) o << (i ? "," : "") << s[i];
  o << "]";
  return o.str();
}

const TensorInfo& WeightLoader::checked(const std::string& name, const std::string& dtype,
                                        const std::vector<int64_t>& expect_shape) const {
  // @lab-begin lab01 Look the tensor up and throw std::runtime_error if its dtype or shape differs from what the model expects.
  const TensorInfo& t = get(name);
  if (t.dtype != dtype)
    throw std::runtime_error(name + ": expected dtype " + dtype + " got " + t.dtype);
  if (t.shape != expect_shape)
    throw std::runtime_error(name + ": expected shape " + shape_str(expect_shape) + " got " +
                             shape_str(t.shape));
  return t;
  // @lab-stub
  //| (void)name, (void)dtype, (void)expect_shape;
  //| not_implemented("lab01: WeightLoader::checked");
  // @lab-end
}

void* WeightLoader::upload(const std::string& name, const std::string& dtype,
                           const std::vector<int64_t>& expect_shape) const {
  const TensorInfo& t = checked(name, dtype, expect_shape);
  void* dev = nullptr;
  CUDA_CHECK(cudaMalloc(&dev, t.nbytes));
  CUDA_CHECK(cudaMemcpy(dev, t.data, t.nbytes, cudaMemcpyHostToDevice));
  return dev;
}

size_t WeightLoader::upload_to(const std::string& name, const std::string& dtype,
                               const std::vector<int64_t>& expect_shape, void* dst) const {
  const TensorInfo& t = checked(name, dtype, expect_shape);
  CUDA_CHECK(cudaMemcpy(dst, t.data, t.nbytes, cudaMemcpyHostToDevice));
  return t.nbytes;
}

size_t WeightLoader::total_bytes() const {
  size_t n = 0;
  for (const auto& [_, t] : index_) n += t->nbytes;
  return n;
}

}  // namespace minivllm
