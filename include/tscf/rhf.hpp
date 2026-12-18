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

// Thresholds apply to the unit-diagonal molecular overlap. The residual
// tolerance applies in the original AO metric.
struct OrthogonalizationOptions {
  OrthogonalizationMethod method = OrthogonalizationMethod::automatic;
  double s_threshold = 1e-7;
  double max_condition = 1e10;
  double cholesky_threshold = 1e-8;
  double orthogonality_tol = 1e-10;
  double diff_s_thresh = 1e-6;  // -1 disables tighter direct Fock screening.
};

enum class ScfOptimizer { automatic, diis, trah };

// Existing C++ callers can keep the shared relative energy and normalized
// commutator threshold. Supplying criteria replaces that convergence test.
struct RhfOptions {
  int max_iterations = 125;
  double convergence = 1e-9;
  std::optional<ScfCriteria> criteria;
  ScfIntegralOptions integrals;
  // RHF workspace budget excludes retained AO data. Disk caches
  // use a private directory below scratch_directory, removed on return.
  std::size_t memory_bytes = std::numeric_limits<std::size_t>::max();
  std::filesystem::path scratch_directory = "tmp";
  OrthogonalizationOptions orthogonalization;
  ScfOptimizer optimizer = ScfOptimizer::automatic;
  int auto_trah_iter = 20;  // First slow-progress check.
  int auto_trah_ninter = 10;  // Log-gradient regression window (>= 2).
  double auto_trah_tol = 1.125;  // Minimum expected improvement factor.
};

// Owns the last SCF energy, orbitals, and density.
// Correlation requires convergence.
struct RhfResult {
  double energy = 0.0;  // Includes nuclear repulsion, in hartree.
  Matrix coefficients;  // AO rows and MO columns, occupied first, sorted within blocks.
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
