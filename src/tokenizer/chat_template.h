// Chat prompt formatting.
//
// HuggingFace models ship a Jinja2 chat template. Embedding a Jinja
// interpreter is out of scope for an educational engine, so we recognise the
// template *family* from tell-tale markers and render it in C++. Supported:
//   - Granite  (<|start_of_role|>role<|end_of_role|>content<|end_of_text|>)
//   - ChatML   (<|im_start|>role\ncontent<|im_end|>)   used by Qwen & friends
//   - Kimi     (<|im_user|>user<|im_middle|>content<|im_end|>)  Moonlight
#pragma once

#include <string>
#include <vector>

namespace minivllm {

struct ChatMessage {
  std::string role;     // "system" | "user" | "assistant"
  std::string content;
};

class ChatTemplate {
 public:
  enum class Style { Granite, ChatML, Kimi };

  // Picks the style by inspecting the raw Jinja template text.
  explicit ChatTemplate(const std::string& jinja_source);

  std::string render(const std::vector<ChatMessage>& messages,
                     bool add_generation_prompt = true) const;
  Style style() const { return style_; }

 private:
  Style style_;
};

}  // namespace minivllm
