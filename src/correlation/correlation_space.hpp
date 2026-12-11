// Frozen-core orbital selection shared by the post-Hartree-Fock methods.
#pragma once

#include "tscf/integrals.hpp"

namespace tscf::detail {

// Counts occupied core orbitals to freeze using the selected basis and
// excluding electrons already represented by ECPs.
Eigen::Index count_frozen_core_orbitals(const AoIntegrals& integrals);

}  // namespace tscf::detail
