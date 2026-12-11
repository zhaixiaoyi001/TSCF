// Overflow-checked sizes for integral, amplitude, and scratch storage.
#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace tscf::detail {

// Multiplies sizes, throwing std::length_error if the product would overflow.
inline std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("Calculation array size is too large");
  return a * b;
}

// Adds sizes, throwing std::length_error if the sum would overflow.
inline std::size_t checked_sum(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::length_error("Calculation array size is too large");
  return a + b;
}

// Counts entries in one triangle of an n-by-n matrix, including its diagonal.
// Divides before multiplying and throws std::length_error on overflow.
inline std::size_t triangular_size(std::size_t n) {
  const auto next = checked_sum(n, 1);
  return n % 2 == 0 ? checked_product(n / 2, next) : checked_product(n, next / 2);
}

// Returns the bytes needed for `count` elements, checking for overflow.
template <typename T>
std::size_t array_bytes(std::size_t count) {
  return checked_product(count, sizeof(T));
}

// Returns the payload bytes for one dense double matrix.
inline std::size_t matrix_bytes(std::size_t rows, std::size_t cols) {
  return array_bytes<double>(checked_product(rows, cols));
}

}  // namespace tscf::detail
