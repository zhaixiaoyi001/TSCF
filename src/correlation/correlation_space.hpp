// Frozen-core orbital selection shared by the post-Hartree-Fock methods.
#pragma once

#include "tscf/rhf.hpp"

namespace tscf::detail {

// Returns the ORCA 6.1 all-electron spatial core size. Throws for invalid Z.
Eigen::Index atomic_core_size(int z);

// Counts occupied core orbitals, excluding electrons represented by ECPs.
Eigen::Index count_frozen_core_orbitals(const AoIntegrals& integrals);

// Returns original RHF column indices in frozen, active occupied and virtual
// order. Requires a matching reference and the ECP-adjusted count (zero for
// full correlation). Never changes the reference or the virtual space.
Eigen::VectorX<Eigen::Index> correlation_order(const AoIntegrals& ao,
                                             const RhfResult& ref, Eigen::Index frozen,
                                             const ProgressCallback& progress = {});

struct SemicoreCharacter {
  Matrix weights;
  Eigen::Index radial_dimensions = 0;
};

// Sums active occupied projections onto explicit Sc–Zn 3s and 3p AO
// subspaces and counts the atomic directions represented by the basis.
// The input columns must be orthonormal in the AO overlap metric.
SemicoreCharacter semicore_character(const AoIntegrals& ao, const Matrix& occupied);

}  // namespace tscf::detail
