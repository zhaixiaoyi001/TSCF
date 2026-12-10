// Closed-shell coupled cluster options, results, and CCSD and
// CCSD(T) entry points.
#pragma once

#include "tscf/rhf.hpp"

#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>

namespace tscf {

// Controls the correlation space, convergence, and integral storage.
struct CcsdOptions {
  bool frozen_core = true;
  int max_iterations = 100;
  double energy_convergence = 1e-9;  // Absolute energy change in hartree.
  double amplitude_convergence = 1e-7;  // Norm of the packed amplitude update.
  // Working-set budget used to select integral storage.
  std::size_t memory_bytes = std::numeric_limits<std::size_t>::max();
  // Parent of the temporary directory owned by the job.
  std::filesystem::path scratch_directory = "tmp";
};

// Owns the active-space amplitudes and energy from the final CCSD iteration.
struct CcsdResult {
  double energy = 0.0;  // Correlation energy in hartree.
  Eigen::Index frozen = 0;
  Eigen::Index occupied = 0;  // Active occupied orbitals.
  Eigen::Index virtuals = 0;
  int iterations = 0;
  bool converged = false;
  Matrix t1;  // (i,a) in the active MO basis.
  Matrix t2;  // (i * virtuals + a, j * virtuals + b), symmetric.
};

// Reports the CCSD energy and an optional perturbative triples correction.
struct CcsdTResult {
  double ccsd_energy = 0.0;  // CCSD correlation energy in hartree.
  std::optional<double> triples_energy;  // (T) correction in hartree, absent if CCSD did not converge.
  Eigen::Index frozen = 0;
  Eigen::Index occupied = 0;
  Eigen::Index virtuals = 0;
  int iterations = 0;
};

// Iterates CCSD from a converged RHF reference built with `integrals`. Returns
// the last amplitudes and convergence status, or converges at zero energy for
// an empty active space. Throws for invalid input, insufficient workspace,
// numerical failures, or scratch I/O errors.
CcsdResult run_ccsd(const AoIntegrals& integrals, const RhfResult& reference,
                    const CcsdOptions& options = {}, const ProgressCallback& progress = {});

// Runs CCSD and evaluates the (T) correction if CCSD converges. Uses the same
// reference and storage requirements as run_ccsd. A space with fewer than two
// active occupied or virtual orbitals has a zero triples correction.
CcsdTResult run_ccsd_t(const AoIntegrals& integrals, const RhfResult& reference,
                       const CcsdOptions& options = {}, const ProgressCallback& progress = {});

}  // namespace tscf
