// Sizes calculation-owned storage for optional module progress reports.
#pragma once

#include "array_size.hpp"
#include "tscf/rhf.hpp"

namespace tscf::detail {

// Returns the bytes needed for `count` elements, checking for overflow.
template <typename T>
std::size_t array_bytes(std::size_t count) {
  return checked_product(count, sizeof(T));
}

// Returns the payload bytes for one dense double matrix.
inline std::size_t matrix_bytes(std::size_t rows, std::size_t cols) {
  return array_bytes<double>(checked_product(rows, cols));
}

// Estimates all AO and RHF reference bytes that survive the SCF iterations.
inline std::size_t rhf_reference_bytes(const AoIntegrals& integrals, const RhfResult& result) {
  const auto values = array_bytes<double>(checked_sum(result.coefficients.size(),
      checked_sum(result.orbital_energies.size(), result.density.size())));
  return checked_sum(integrals.retained_memory_bytes(), values);
}

// Estimates the storage required for a copy of the orbital shells.
std::size_t orbital_shell_bytes(const libint2::BasisSet& basis);

// Estimates unscreened shell-pair storage from its shell and primitive counts.
std::size_t shell_screening_bytes(std::size_t shells, std::size_t primitive_pairs);

}  // namespace tscf::detail
