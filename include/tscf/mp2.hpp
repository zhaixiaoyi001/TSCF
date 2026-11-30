#pragma once

#include "tscf/rhf.hpp"

#include <cstddef>

namespace tscf {

struct Mp2Options {
  bool frozen_core = true;
  bool compute_density = false;
  std::size_t memory_bytes = std::numeric_limits<std::size_t>::max();
};

enum class Mp2SkipReason { none, no_active_occupied, no_virtual };

struct Mp2Result {
  double energy = 0.0;  // Correlation energy in hartree.
  Eigen::Index frozen = 0;
  Eigen::Index occupied = 0;  // Active occupied orbitals.
  Eigen::Index virtuals = 0;
  Mp2SkipReason skip_reason = Mp2SkipReason::none;
  Matrix density;  // Optional spin-summed, unrelaxed density in the active MO basis.
};

// Reference must be a converged result from the same AO integrals.
Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options = {}, const ProgressCallback& progress = {});
Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options, std::ostream* log);

}  // namespace tscf
