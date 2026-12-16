// Common diagnostics for fixed-team workspace preflight failures.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace tscf::detail {

// Reports the smallest attempted layout and the payload that prevents it
// from fitting. Both sizes exclude data already charged to the caller.
[[noreturn]] inline void insufficient_memory(const std::string& stage, int threads,
                                             std::size_t available, std::size_t minimum,
                                             const std::string& storage, const std::string& data) {
  throw std::runtime_error(stage + " memory budget too small, requested threads " +
      std::to_string(threads) + ", storage " + storage + ", " + data + " requires at least " +
      std::to_string(minimum) + " bytes, available " + std::to_string(available));
}

}  // namespace tscf::detail
