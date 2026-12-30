// Reader for the .safetensors format.
//
// Format: [u64 little-endian header length N][N bytes of JSON header][raw data]
// The header maps tensor name -> {dtype, shape, data_offsets:[begin,end]} where
// offsets are relative to the start of the raw data section. We mmap the file
// so that tensors can be copied straight to the GPU without an extra host copy.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace minivllm {

struct TensorInfo {
  std::string dtype;            // "BF16", "F16", "F32", ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;  // points into the mmapped file
  size_t nbytes = 0;

  int64_t numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

class SafeTensorsFile {
 public:
  explicit SafeTensorsFile(const std::string& path);
  ~SafeTensorsFile();
  SafeTensorsFile(const SafeTensorsFile&) = delete;
  SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

  const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

 private:
  void* map_ = nullptr;
  size_t map_size_ = 0;
  std::map<std::string, TensorInfo> tensors_;
};

// A model may be sharded across several files (model-00001-of-00004...).
// This class opens every *.safetensors file in a directory and exposes one
// merged name -> tensor map.
class WeightLoader {
 public:
  explicit WeightLoader(const std::string& model_dir);

  bool has(const std::string& name) const;
  const TensorInfo& get(const std::string& name) const;  // throws if missing

  // Copy a tensor to newly-allocated device memory; validates dtype and shape.
  // Returns a device pointer owned by the caller (free with cudaFree).
  void* upload(const std::string& name, const std::string& dtype,
               const std::vector<int64_t>& expect_shape) const;

  // Same checks, but copy into existing device memory at `dst` (used to stack
  // or fuse several tensors into one buffer). Returns the bytes copied.
  size_t upload_to(const std::string& name, const std::string& dtype,
                   const std::vector<int64_t>& expect_shape, void* dst) const;

  size_t total_bytes() const;

 private:
  const TensorInfo& checked(const std::string& name, const std::string& dtype,
                            const std::vector<int64_t>& expect_shape) const;
  std::vector<std::unique_ptr<SafeTensorsFile>> files_;
  std::map<std::string, const TensorInfo*> index_;
};

}  // namespace minivllm
