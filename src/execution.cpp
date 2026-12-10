// Initializes Libint process-wide and validates requested OpenMP team sizes.

#include "execution.hpp"

#include <libint2/initialize.h>

#include <mutex>
#include <stdexcept>

namespace tscf::detail {

void initialize_libint() {
  static std::once_flag initialized;
  std::call_once(initialized, [] { libint2::initialize(); });
}

void validate_threads(int threads) {
  if (threads < 1 || threads > 65536)
    throw std::invalid_argument("Thread count must be an integer from 1 to 65536");
}

}  // namespace tscf::detail
