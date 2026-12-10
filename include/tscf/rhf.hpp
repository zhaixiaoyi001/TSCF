// Restricted Hartree-Fock options, reference data, and SCF entry points.
#pragma once

#include "tscf/integrals.hpp"

namespace tscf {

// Sets the iteration cap and a shared threshold for both convergence criteria.
struct RhfOptions {
  int max_iterations = 100;
  double convergence = 1e-9;
};

// Owns the last SCF energy, orbitals, and density.
// Correlation requires convergence.
struct RhfResult {
  double energy = 0.0;  // Includes nuclear repulsion, in hartree.
  Matrix coefficients;  // AO rows and MO columns, ordered by orbital energy.
  Eigen::VectorXd orbital_energies;  // Hartree, in coefficient column order.
  Matrix density;  // Per-spin AO density.
  Eigen::Index occupied = 0;
  int iterations = 0;
  bool converged = false;
};

// Solves closed-shell RHF for a singlet with an even electron count. Returns
// the last iterate if the iteration limit is reached. Throws for invalid input
// or numerical failure, including a basis with insufficient retained rank.
RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options = {},
                  const ProgressCallback& progress = {});
// Runs the same SCF calculation and writes progress to `log` when non-null.
RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options,
                  std::ostream* log);

}  // namespace tscf
