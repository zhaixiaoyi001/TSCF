#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace tscf::detail {

inline std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("Calculation array size is too large");
  return a * b;
}

inline std::size_t checked_sum(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::length_error("Calculation array size is too large");
  return a + b;
}

}  // namespace tscf::detail
