// Typed events and the optional callback shared by preparation and solvers.
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <variant>

namespace tscf {

// Identifies a calculation module or export that reports its estimated peak.
enum class MemoryStage { ao_integrals, rhf, mp2, ccsd, triples, hf_molden };

// Estimated peak storage in bytes, split into retained inputs and this stage's
// working set. The sum excludes process overhead and disk scratch files.
struct MemoryEstimate {
  MemoryStage stage;
  std::size_t retained_bytes;
  std::size_t workspace_bytes;
};

struct ShellPairsStarted { std::size_t basis_functions = 0; };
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
  double normalized_commutator;  // Frobenius norm divided by AO matrix size.
  double elapsed_seconds;
};

struct Mp2BatchPlan {
  std::size_t width;
  std::size_t virtual_orbitals;
};

// Planned scratch volumes and block sizes. A zero volume count
// denotes RAM storage.
struct CcsdIntegralPlan {
  std::size_t half_transform_volumes;
  std::size_t virtual_volumes;
  std::size_t half_transform_block_bytes;
  std::size_t virtual_block_bytes;
  std::size_t peak_disk_bytes;
};

struct CcsdIntegralProgress {
  std::size_t bytes_read;
  std::size_t bytes_written;
  double io_seconds;
  double elapsed_seconds;
};

struct CcsdIteration {
  int iteration;
  double energy;  // Correlation energy in hartree.
  double energy_change;
  double amplitude_residual;
  std::size_t bytes_read;
  double io_seconds;
  double elapsed_seconds;
};

struct CcsdTriplesStarted { int threads; };
struct CcsdTriplesCompleted { double elapsed_seconds; };

// Stage times are summed over all virtual batches. The total also covers setup and cleanup.
struct Mp2Timing {
  double ao_to_mo_seconds = 0.0;
  double energy_seconds = 0.0;
  std::optional<double> density_seconds;
  double elapsed_seconds = 0.0;
};

// Includes amplitude initialization and DIIS.
struct CcsdIterationsTiming { double elapsed_seconds; };

struct CcsdTiming {
  bool with_triples;  // The requested method is CCSD(T).
  double elapsed_seconds;
};

using ProgressEvent = std::variant<ShellPairsStarted, ShellPairsCompleted,
                                   SchwarzBoundsStarted, SchwarzBoundsCompleted,
                                   OverlapConditioning, ScfStage, SadAtomicNonconvergence,
                                   FockPrecision, FockIntegralCount, ScfIteration, Mp2BatchPlan,
                                   CcsdIntegralPlan, CcsdIntegralProgress, CcsdIteration,
                                   CcsdTriplesStarted, CcsdTriplesCompleted, Mp2Timing,
                                   CcsdIterationsTiming, CcsdTiming, MemoryEstimate>;

// Solvers deliver each event synchronously on the calling thread. The event
// reference is valid for the call. An empty callback disables reporting.
using ProgressCallback = std::function<void(const ProgressEvent&)>;

}  // namespace tscf
