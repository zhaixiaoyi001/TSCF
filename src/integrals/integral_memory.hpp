// Internal memory estimates for prepared AO integrals and the SAD guess.
#pragma once

#include "tscf/integrals.hpp"

#include <cstddef>

namespace tscf::detail {

// Estimates the storage required for a copy of the orbital shells.
std::size_t orbital_shell_bytes(const libint2::BasisSet& basis);

// Estimates unscreened shell-pair storage from its shell and primitive counts.
std::size_t shell_screening_bytes(std::size_t shells, std::size_t primitive_pairs);

// Estimates the matrices, atomic shell screening, and cached densities needed
// to form a SAD guess for the prepared molecule and its current thread count.
std::size_t sad_workspace_bytes(const AoIntegrals& integrals);

}  // namespace tscf::detail
