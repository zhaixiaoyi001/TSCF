#pragma once

#include "tscf/rhf.hpp"

#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>

namespace tscf {

struct CcsdOptions {
  bool frozen_core = true;
  int max_iterations = 100;
  double energy_convergence = 1e-9;
  double amplitude_convergence = 1e-7;
  std::size_t memory_bytes = std::numeric_limits<std::size_t>::max();
  std::filesystem::path scratch_directory = "tmp";
};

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

struct CcsdTResult {
  double ccsd_energy = 0.0;  // CCSD correlation energy in hartree.
  std::optional<double> triples_energy;  // (T) correction in hartree, absent if CCSD did not converge.
  Eigen::Index frozen = 0;
  Eigen::Index occupied = 0;
  Eigen::Index virtuals = 0;
  int iterations = 0;
};

// Reference must be a converged RHF result from the same AO integrals.
CcsdResult run_ccsd(const AoIntegrals& integrals, const RhfResult& reference,
                    const CcsdOptions& options = {}, const ProgressCallback& progress = {});
CcsdTResult run_ccsd_t(const AoIntegrals& integrals, const RhfResult& reference,
                       const CcsdOptions& options = {}, const ProgressCallback& progress = {});

}  // namespace tscf
