#include "model/model.h"

#include <stdexcept>

#include "model/deepseek_v3.h"
#include "model/granite_moe.h"

namespace minivllm {

std::unique_ptr<Model> create_model(const ModelConfig& config, const WeightLoader& weights) {
  if (config.model_type == "granitemoe") return std::make_unique<GraniteMoeModel>(config, weights);
  if (config.model_type == "deepseek_v3") return std::make_unique<DeepseekV3Model>(config, weights);
  throw std::runtime_error("unsupported model_type '" + config.model_type +
                           "' (supported: granitemoe, deepseek_v3)");
}

}  // namespace minivllm
