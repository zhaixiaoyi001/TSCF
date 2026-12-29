// Typed events and the optional callback shared by preparation and solvers.
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <variant>
#include <vector>
#include <string>
#include <string_view>

namespace tscf {

// Identifies a calculation module or export that reports its estimated peak.
enum class MemoryStage { ao_integrals, rhf, mp2, ccsd, triples, hf_molden, mp2_molden, dlpno_mp2, dlpno_ccsd, dlpno_triples };

// Estimated peak storage in bytes, split into retained inputs and this stage's
// working set. The sum excludes process overhead and disk scratch files.
struct MemoryEstimate {
  MemoryStage stage;
  std::size_t retained_bytes;
  std::size_t workspace_bytes;
  std::size_t peak_disk_bytes = 0;  // Live scratch or output payload.
};

// Synchronous start (resources) and completion (elapsed wall seconds) of
// a local task. Names and indices identify nested passes in redirected logs.
struct DlpnoStep {
  enum class Boundary { none, localization, domains };
  std::string name;
  std::size_t memory_bytes, disk_bytes;
  std::optional<double> seconds;
  Boundary boundary = Boundary::none;  // End of a disjoint CLI summary interval.
};

// Diagnostic after an accepted localization step or verification sweep.
struct BoysProgress {
  int sweep;
  bool second_order;
  double objective, max_angle, gradient, change, seconds;
};

struct ShellPairsStarted { std::size_t basis_functions = 0; };
struct ShellPairsCompleted {
  std::size_t retained;
  std::size_t total;
  double elapsed_seconds;
};

struct SchwarzBoundsStarted { int kernel; };
struct SchwarzBoundsCompleted { double elapsed_seconds; };

// Molecular AO overlap policy and diagnostics for the normalized spectrum.
enum class OrthogonalizationMethod { automatic, symmetric, canonical, partial_cholesky };

// Returns the input spelling for progress reports and errors.
inline const char* orthogonalization_name(OrthogonalizationMethod method) {
  switch (method) {
    case OrthogonalizationMethod::automatic: return "Auto";
    case OrthogonalizationMethod::symmetric: return "Symmetric";
    case OrthogonalizationMethod::canonical: return "Canonical";
    case OrthogonalizationMethod::partial_cholesky: return "PartialCholesky";
  }
  return "Unknown";
}

struct OverlapConditioning {
  double condition_number;
  double conditioned_number;
  std::size_t dropped;
  OrthogonalizationMethod requested{}, selected{};
  std::size_t dimension{};
  double minimum{}, maximum{}, cutoff{}, residual{};
  bool reorthogonalized{};
  // Spectral boundaries refer to the pivot submatrix for PartialCholesky.
  std::size_t dropped_pivots{};
  double smallest_retained{};
  std::optional<double> largest_rejected;
  std::string_view fallback_reason{};
  double diff_s_thresh{};
  std::optional<double> fock_precision_cap;
};

// SCF fitting is independent of the subsequent correlation integral choice.
enum class ScfIntegralMode { four_center, ri_j, ri_jk };

// Storage and generation cost of the packed AO three-center cache.
struct ScfFitPlan {
  bool disk;
  int workers;
  std::size_t cache_bytes, pair_columns, factor_rows;
  double setup_seconds;
};

// Total Fock build time includes any scratch reads. I/O includes setup writes.
struct ScfFockTiming {
  std::size_t bytes_read, bytes_written;
  double io_seconds, fock_seconds;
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

// Absolute changes between Fock inputs, the current DIIS residual and
// orbital gradient, and the proposed occupied-space rotation. Only the
// DIIS residual is defined for the initial SAD build.
struct ScfChanges {
  double energy = 0, rms_density = 0, max_density = 0, diis_error = 0;
  double orbital_gradient = 0;  // max |4 F_ai| in hartree.
  double orbital_rotation = 0;  // Largest principal angle in radians.
};

struct ScfIteration {
  int iteration;
  double energy;  // Includes nuclear repulsion, in hartree.
  double relative_energy_change;
  double normalized_commutator;  // Frobenius norm divided by AO matrix size.
  double elapsed_seconds;
  std::optional<ScfChanges> changes;  // Present for separate SCF criteria.
  double gradient_norm = 0;  // Frobenius norm of 4 F_vo.
  std::optional<double> slope{}, improvement{};
  std::string_view trah_reason{};  // Static description on entry.
  double trust_radius = 0;  // Zero during DIIS.
  int fock_builds = 0;  // Cumulative, including Hessian actions.
  bool rejected = false;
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

struct CorrelationMode { bool ri; };
struct AuxiliaryAssignment {
  std::size_t atom;  // One-based for reporting.
  std::string element, name;
  std::size_t functions;
};
struct FitMetric {
  std::size_t dimension, rank;
  double condition, seconds;
};
struct LocalDomains {
  std::size_t domains = 0, max_paos = 0, max_fit_atoms = 0;
  std::size_t distant = 0, eliminated = 0, weak = 0, strong = 0;
  double dipole_energy = 0, eliminated_energy = 0, pno_correction = 0;
  std::size_t semicore = 0;
  bool report_semicore = false;
};

// Unique occupied pairs and retained PNO dimensions.
struct DlpnoSpace {
  std::size_t pairs, min_rank, max_rank, total_rank;
};

// Unique zero-based local occupied pair (i <= j). All energies are in Eh
// and include both orientations for i != j. Occupations are borrowed
// during the callback and may be absent for a stage.
struct DlpnoPairDiagnostic {
  enum class Stage { dipole, coarse, fine, cc_space, cc_energy };
  enum class Class { candidate, eliminated, weak, strong };
  Stage stage;
  Class classification;
  std::size_t i, j;
  double energy, projected_energy;
  std::size_t paos, fitting_atoms, rank;
  const double* occupations = nullptr;
  std::size_t occupation_count = 0;
};

struct DlpnoIteration {
  int iteration;
  double energy, energy_change, update_norm, elapsed_seconds;
};

// Cumulative counters for one local store. Resident bytes include its cache.
struct DlpnoStorageStats {
  std::size_t logical = 0, resident = 0, read = 0, written = 0;
  std::size_t hits = 0, misses = 0, block_rows = 0;
  std::size_t generated_panels = 0, consumed_panels = 0, split_shell_panels = 0;
  std::size_t min_panel_rows = 0, max_panel_rows = 0;
  std::size_t expanded_rows = 0, projected_rows = 0;
  // Read time is measured on the calling thread; contraction times sum workers.
  double seconds = 0, read_seconds = 0;
  double expansion_worker_seconds = 0, contraction_worker_seconds = 0;
  bool disk = false, automatic = false;
};

// Wall times and estimated workspace peaks. Projection is a subset of
// iteration time, measured as the sum of per-sweep maximum worker times.
struct DlpnoTiming {
  DlpnoStorageStats ao;
  int workers = 0;
  std::size_t tile = 0, batch = 0;
  double cache_metric_seconds = 0, cache_three_center_seconds = 0;
  std::size_t cache_bytes = 0;
  double pair_cache_seconds = 0, screening_seconds = 0, construction_seconds = 0;
  std::size_t pair_cache_bytes = 0, cached_pair_blocks = 0;
  std::size_t metric_hits = 0, metric_cache_bytes = 0;
  double transform_seconds = 0, pno_seconds = 0, projection_seconds = 0;
  double iteration_seconds = 0, grid_seconds = 0, fitting_seconds = 0;
  std::size_t grid_bytes = 0;
  std::size_t grid_points = 0, grid_blocks = 0;
  double grid_screened_fraction = 0, grid_generation_seconds = 0;
  double grid_partition_worker_seconds = 0, grid_contraction_worker_seconds = 0;
  std::size_t transform_bytes = 0, pno_bytes = 0, projection_bytes = 0, iteration_bytes = 0;
};

// Raw residual norms, before division by Jacobi denominators.
struct DlpnoCcsdIteration {
  int iteration;
  double energy, energy_change, r1_norm, r2_norm, elapsed_seconds;
};

// Non-overlapping caller intervals and summed worker times for CC preparation.
struct DlpnoCcProfile {
  double shared_projection_seconds = 0, metric_seconds = 0, raw_transform_seconds = 0;
  double whitening_seconds = 0, frame_transform_seconds = 0, mixed_seconds = 0;
  double packing_seconds = 0, factor_write_seconds = 0;
  double compact_unpack_worker_seconds = 0, compact_read_worker_seconds = 0;
  std::size_t borrowed_panels = 0, borrowed_bytes = 0;
};

// One storage preflight or cache decision. Workspaces include retained data
// supplied to LocalStore, while ao_cache and metric_cache are already reserved.
struct DlpnoCcsdPlan {
  std::size_t budget = 0, workspace = 0, base = 0, iteration = 0;
  std::size_t ao_cache = 0, metric_cache = 0, projection = 0, factors = 0;
  bool disk = false, compact = false, accepted = false;
  std::string reason;
};

// Includes the CC integral store and the actual team and transform tile.
struct DlpnoCcsdTiming {
  DlpnoStorageStats ao, factors;
  DlpnoCcProfile profile;
  std::vector<DlpnoCcsdPlan> plans;
  double mp2_seconds = 0, integral_seconds = 0, iteration_seconds = 0, io_seconds = 0;
  std::size_t workspace_bytes = 0, integral_bytes = 0, volumes = 0;
  std::size_t bytes_read = 0, bytes_written = 0, tile = 0;
  std::size_t metric_hits = 0, projection_bytes = 0;
  int workers = 0;
};

// Unique occupied triples and retained TNO ranks for one pass.
struct TnoSpace {
  std::size_t triples = 0, min_rank = 0, max_rank = 0, total_rank = 0;
};

struct DlpnoTriplesSpace {
  std::size_t candidates = 0, excluded = 0, screened = 0, strong = 0, weak = 0;
  TnoSpace pre, refined, iterative;
};

// Evaluated energy in the iteration space and maximum block RMS.
struct DlpnoTriplesIteration {
  int iteration;
  double energy, energy_change, residual, elapsed_seconds;
};

// Caller wall times and summed worker times for one triples pass.
struct TriplesProfile {
  int workers = 0;
  std::size_t tile = 0;
  double tno_seconds = 0, metric_seconds = 0;
  double transform_worker_seconds = 0, contraction_worker_seconds = 0;
  std::size_t groups = 0, metric_batch = 0;
};

// Completed work in one local correlation pass. Counts refer to domains
// for MP2, pairs for CC integrals and individual triples for contractions.
struct DlpnoProgress {
  enum class Stage { screening, pno, cc_integrals, triples };
  Stage stage;
  std::size_t completed, total;
};

// Emitted before dispatch so streamed metric counts have a denominator.
struct TriplesDispatch {
  enum class Stage { preliminary, refined, coupled };
  Stage stage;
  std::size_t triples, groups;
};

// Peak estimated workspace across passes and cumulative scratch traffic.
struct DlpnoTriplesTiming {
  DlpnoStorageStats ao, numerators, amplitudes;
  TriplesProfile preliminary, refined, coupled;
  double orbital_cache_seconds = 0;
  std::size_t orbital_cache_bytes = 0, sampled = 0, sample_hits = 0;
  bool stopped_early = false;
  double pre_seconds = 0, refined_seconds = 0, setup_seconds = 0, iteration_seconds = 0;
  double io_seconds = 0;
  std::size_t workspace_bytes = 0, volumes = 0, bytes_read = 0, bytes_written = 0;
  std::size_t tile = 0;
  int workers = 0;
};

// Zero-based RHF columns exchanged across the frozen boundary for correlation.
struct FrozenCoreSwap {
  std::size_t released;
  std::size_t frozen;
};

using ProgressEvent = std::variant<ShellPairsStarted, ShellPairsCompleted,
                                   SchwarzBoundsStarted, SchwarzBoundsCompleted,
                                   OverlapConditioning, ScfIntegralMode, ScfFitPlan, ScfFockTiming,
                                   ScfStage, SadAtomicNonconvergence,
                                   FockPrecision, FockIntegralCount, ScfIteration, Mp2BatchPlan,
                                   CcsdIntegralPlan, CcsdIntegralProgress, CcsdIteration,
                                   CcsdTriplesStarted, CcsdTriplesCompleted, Mp2Timing,
                                   CcsdIterationsTiming, CcsdTiming, MemoryEstimate,
                                   DlpnoStep, BoysProgress, DlpnoSpace, DlpnoIteration, DlpnoTiming, DlpnoProgress,
                                   DlpnoCcsdIteration, DlpnoCcsdTiming,
                                   TriplesDispatch, DlpnoTriplesSpace, DlpnoTriplesIteration, DlpnoTriplesTiming,
                                   CorrelationMode, AuxiliaryAssignment, FitMetric, LocalDomains, FrozenCoreSwap,
                                   DlpnoPairDiagnostic>;

// Solvers deliver each event synchronously on the calling thread. The event
// reference is valid for the call. An empty callback disables reporting.
using ProgressCallback = std::function<void(const ProgressEvent&)>;

}  // namespace tscf
