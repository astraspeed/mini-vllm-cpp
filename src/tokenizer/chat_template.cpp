#include "tokenizer/chat_template.h"

#include <ctime>

namespace minivllm {

ChatTemplate::ChatTemplate(const std::string& src) {
  if (src.find("<|start_of_role|>") != std::string::npos) style_ = Style::Granite;
  else if (src.find("<|im_middle|>") != std::string::npos) style_ = Style::Kimi;
  else style_ = Style::ChatML;
}

static std::string today_long() {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_r(&t, &tm);
  char buf[64];
  std::strftime(buf, sizeof(buf), "%B %d, %Y", &tm);
  return buf;
}

std::string ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt) const {
  std::string out;
  if (style_ == Style::Granite) {
    // Mirrors granite-3.1's template for the plain (no tools/documents) case.
    size_t first = 0;
    std::string system;
    if (!messages.empty() && messages[0].role == "system") {
      system = messages[0].content;
      first = 1;
    } else {
      system = "Knowledge Cutoff Date: April 2024.\nToday's Date: " + today_long() +
               ".\nYou are Granite, developed by IBM. You are a helpful AI assistant.";
    }
    out += "<|start_of_role|>system<|end_of_role|>" + system + "<|end_of_text|>\n";
    for (size_t i = first; i < messages.size(); ++i) {
      out += "<|start_of_role|>" + messages[i].role + "<|end_of_role|>" + messages[i].content +
             "<|end_of_text|>\n";
    }
    if (add_generation_prompt) out += "<|start_of_role|>assistant<|end_of_role|>";
  } else if (style_ == Style::Kimi) {
    // Moonlight: no newlines; the role name is repeated after a role marker
    // token, and a default system prompt is inserted when none is given.
    if (!messages.empty() && messages[0].role != "system")
      out += "<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>";
    for (const auto& m : messages) {
      if (m.role == "system") out += "<|im_system|>";
      else if (m.role == "user") out += "<|im_user|>";
      else if (m.role == "assistant") out += "<|im_assistant|>";
      out += m.role + "<|im_middle|>" + m.content + "<|im_end|>";
    }
    if (add_generation_prompt) out += "<|im_assistant|>assistant<|im_middle|>";
  } else {
    for (const auto& m : messages) out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    if (add_generation_prompt) out += "<|im_start|>assistant\n";
  }
  return out;
}

}  // namespace minivllm
