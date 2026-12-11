// Estimates the AO and RHF data retained by a post-SCF calculation.
#pragma once

#include "common/array_size.hpp"
#include "tscf/rhf.hpp"

namespace tscf::detail {

// Estimates all AO and RHF reference bytes that survive the SCF iterations.
inline std::size_t rhf_reference_bytes(const AoIntegrals& integrals, const RhfResult& result) {
  const auto values = array_bytes<double>(checked_sum(result.coefficients.size(),
      checked_sum(result.orbital_energies.size(), result.density.size())));
  return checked_sum(integrals.retained_memory_bytes(), values);
}

}  // namespace tscf::detail
