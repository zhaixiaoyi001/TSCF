// Restricted MP2 options, results, and entry points for energy
// and optional density.
#pragma once

#include "tscf/rhf.hpp"

#include <cstddef>

namespace tscf {

// Controls the active space, density calculation, and virtual batch sizing.
struct Mp2Options {
  bool frozen_core = true;
  bool compute_density = false;
  std::size_t memory_bytes = std::numeric_limits<std::size_t>::max();
  CorrelationIntegralOptions integrals;
};

// Identifies an empty orbital space that yields zero correlation energy.
enum class Mp2SkipReason { none, no_active_occupied, no_virtual };

// Owns the MP2 correlation energy and optional active-space density.
struct Mp2Result {
  double energy = 0.0;  // Correlation energy in hartree.
  Eigen::Index frozen = 0;
  Eigen::Index occupied = 0;  // Active occupied orbitals.
  Eigen::Index virtuals = 0;
  Mp2SkipReason skip_reason = Mp2SkipReason::none;
  Matrix density;  // Optional spin-summed, unrelaxed density in the active MO basis.
  // Original RHF column indices in frozen, active and virtual order for density export.
  Eigen::VectorX<Eigen::Index> mo_order;
};

// Computes restricted MP2 from a converged RHF reference
// built with `integrals`.
// Returns a skip reason for an empty active occupied or virtual space. Throws
// for an invalid reference, nonpositive orbital gap, or
// insufficient batch memory.
Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options = {}, const ProgressCallback& progress = {});
// Runs the same calculation and writes progress to `log` when non-null.
Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options, std::ostream* log);

}  // namespace tscf
