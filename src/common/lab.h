// Course support. In the student starter repository, unfinished lab code
// calls not_implemented(), so the engine still builds and the lab's tests
// report which piece is missing instead of crashing.
#pragma once

#include <stdexcept>
#include <string>

namespace minivllm {

[[noreturn]] inline void not_implemented(const std::string& what) {
  throw std::logic_error("not implemented yet: " + what);
}

}  // namespace minivllm
