#pragma once

#include "tscf/integrals.hpp"

namespace tscf {

struct RhfOptions {
  int max_iterations = 100;
  double convergence = 1e-9;
};

struct RhfResult {
  double energy = 0.0;  // Includes nuclear repulsion, in hartree.
  Matrix coefficients;
  Eigen::VectorXd orbital_energies;
  Matrix density;  // Per-spin AO density.
  Eigen::Index occupied = 0;
  int iterations = 0;
  bool converged = false;
};

RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options = {},
                  const ProgressCallback& progress = {});
RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options,
                  std::ostream* log);

}  // namespace tscf
