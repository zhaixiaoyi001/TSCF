// Semicanonical orbital preparation and the closed-shell
// perturbative triples correction.
#pragma once

#include "tscf/ccsd.hpp"

namespace tscf::detail {

class CcsdIntegrals;

// Estimates the bytes needed to rotate the active orbitals,
// including live inputs.
std::size_t semicanonical_workspace_bytes(std::size_t ao, std::size_t active);
// Rotates the occupied and virtual blocks independently in both matrices,
// preserving the rotated OV coupling. Throws if either diagonalization fails.
void semicanonicalize(Matrix& coefficients, Matrix& fock, Eigen::Index occupied);

// Estimates triples workspace bytes and the converged amplitudes retained
// in that stage for use in the CCSD storage budget.
std::size_t triples_workspace_bytes(std::size_t occupied, std::size_t virtuals, int threads);
// Returns the (T) energy in hartree from converged amplitudes and semicanonical
// active-space integrals. Requires nonempty occupied and virtual blocks and a
// positive thread count. `retained_bytes` adds any caller-owned live data to
// the estimate. Throws for invalid denominators or a nonfinite energy.
double ccsd_triples_energy(const Matrix& fock, const Matrix& t1, const Matrix& t2,
                           const CcsdIntegrals& integrals, int threads,
                           const ProgressCallback& progress, std::size_t retained_bytes = 0);

}  // namespace tscf::detail
