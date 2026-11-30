#pragma once

#include <cstddef>
#include <functional>
#include <variant>

namespace tscf {

struct ShellPairsStarted {};
struct ShellPairsCompleted {
  std::size_t retained;
  std::size_t total;
  double elapsed_seconds;
};

struct SchwarzBoundsStarted { int kernel; };
struct SchwarzBoundsCompleted { double elapsed_seconds; };

struct OverlapConditioning {
  double condition_number;
  double conditioned_number;
  std::size_t dropped;
};

enum class ScfStage {
  sad_started,
  sad_completed,
  incremental_fock_started,
  incremental_fock_reset
};

struct SadAtomicNonconvergence {
  int atomic_number;
  int iterations;
};

struct FockPrecision {
  double requested;
  double engine;
};

struct FockIntegralCount { std::size_t integrals; };

struct ScfIteration {
  int iteration;
  double energy;  // Includes nuclear repulsion, in hartree.
  double relative_energy_change;
  double normalized_commutator;
  double elapsed_seconds;
};

struct Mp2BatchPlan {
  std::size_t width;
  std::size_t virtual_orbitals;
};

using ProgressEvent = std::variant<ShellPairsStarted, ShellPairsCompleted,
                                   SchwarzBoundsStarted, SchwarzBoundsCompleted,
                                   OverlapConditioning, ScfStage, SadAtomicNonconvergence,
                                   FockPrecision, FockIntegralCount, ScfIteration, Mp2BatchPlan>;

// Events are delivered synchronously on the calling thread. An empty callback
// disables reporting.
using ProgressCallback = std::function<void(const ProgressEvent&)>;

}  // namespace tscf
