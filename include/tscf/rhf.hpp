// Restricted Hartree-Fock options, reference data, and SCF entry points.
#pragma once

#include "tscf/integrals.hpp"

#include <filesystem>
#include <optional>

namespace tscf {

// All six limits must be met. Defaults follow the ORCA NormalSCF thresholds.
struct ScfCriteria {
  double tol_e = 1e-6;  // Absolute change in hartree.
  double tol_rms_p = 1e-6;
  double tol_max_p = 1e-5;
  double tol_err = 1e-5;
  double tol_g = 5e-5;  // Maximum absolute RHF orbital gradient, hartree.
  double tol_x = 5e-5;  // Largest occupied-space rotation, radians.
};

// Existing C++ callers can keep the shared relative energy and normalized
// commutator threshold. Supplying criteria replaces that convergence test.
struct RhfOptions {
  int max_iterations = 100;
  double convergence = 1e-9;
  std::optional<ScfCriteria> criteria;
  ScfIntegralOptions integrals;
  // Fitted RHF workspace budget excludes retained AO data. Disk caches
  // use a private directory below scratch_directory, removed on return.
  std::size_t memory_bytes = std::numeric_limits<std::size_t>::max();
  std::filesystem::path scratch_directory = "tmp";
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
  // Fitted references provide canonical orbitals and diagonal Fock energies.
  ScfIntegralMode integral_mode = ScfIntegralMode::four_center;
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
