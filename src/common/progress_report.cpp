// Converts typed progress events into text on a caller-supplied stream.

#include "progress_report.hpp"

#include <cmath>
#include <iomanip>
#include <optional>
#include <ostream>

namespace tscf::detail {
namespace {

// Returns the terminal label for a stage that reports memory.
std::string_view memory_stage_name(MemoryStage stage) {
  switch (stage) {
    case MemoryStage::ao_integrals: return "AO integrals";
    case MemoryStage::rhf: return "RHF";
    case MemoryStage::dlpno_ccsd: return "DLPNO-CCSD";
    case MemoryStage::dlpno_triples: return "Local triples";
    case MemoryStage::dlpno_mp2: return "PNO-MP2";
    case MemoryStage::mp2: return "MP2";
    case MemoryStage::ccsd: return "CCSD";
    case MemoryStage::triples: return "(T)";
    case MemoryStage::mp2_molden: return "MP2 Molden export";
    case MemoryStage::hf_molden: return "HF Molden export";
  }
  return {};
}

// Maps each typed progress event to the CLI format on a borrowed stream.
struct FormatProgress {
  std::ostream& output;
  bool debug;

  // Per-pair data is consumed by the dedicated diagnostics driver.
  void operator()(const DlpnoPairDiagnostic&) const {}

  // AO counters are cumulative through the named stage, including migration.
  void storage(const char* name, const DlpnoStorageStats& s) const {
    if (!s.logical) return;
    output << name << " = " << (s.disk ? "disk" : "memory");
    if (s.disk && s.automatic) output << " (automatic, memory budget)";
    output << ", logical / resident bytes " << s.logical << " / " << s.resident;
    if (s.block_rows) output << ", block rows " << s.block_rows;
    output << ", bytes read / written " << s.read << " / " << s.written
           << ", cumulative I/O time " << s.seconds << " s";
    if (s.hits || s.misses)
      output << ", cache hits " << s.hits << " / " << s.hits + s.misses << " ("
             << 100.0 * s.hits / (s.hits + s.misses) << "%)";
    output << '\n';
    if (debug && (s.generated_panels || s.consumed_panels))
      output << name << " panels generated / consumed / split-shell " << s.generated_panels
             << " / " << s.consumed_panels << " / " << s.split_shell_panels
             << ", rows min / max " << s.min_panel_rows << " / " << s.max_panel_rows
             << ", expanded / projected rows " << s.expanded_rows << " / " << s.projected_rows
             << "\n  read wall " << s.read_seconds << " s, unpack / contraction "
             << s.expansion_worker_seconds << " / " << s.contraction_worker_seconds
             << " worker-s\n";
  }

  // Show the original RHF indices in one-based notation.
  void operator()(const FrozenCoreSwap& event) const {
    output << "Frozen core correction (1-based): MO " << event.released + 1
           << " now active, MO " << event.frozen + 1 << " now frozen\n";
  }

  // Reports estimated peak and its components in the units used by %mem.
  void operator()(const MemoryEstimate& event) const {
    const auto flags = output.flags();
    const auto digits = output.precision();
    const double retained = event.retained_bytes / bytes_per_gb;
    const double workspace = event.workspace_bytes / bytes_per_gb;
    output << "Estimated peak memory (" << memory_stage_name(event.stage) << ") = "
           << std::defaultfloat << std::setprecision(6) << retained + workspace << " GB"
           << " (retained " << retained << " GB, workspace " << workspace << " GB)\n"
           << "Estimated peak disk (" << memory_stage_name(event.stage) << ") = "
           << event.peak_disk_bytes / bytes_per_gb << " GB\n"
           << std::flush;
    output.flags(flags);
    output.precision(digits);
  }

  // Reports resource requirements before dispatch and wall time on return.
  void operator()(const DlpnoStep& e) const {
    const auto flags = output.flags();
    const auto digits = output.precision();
    if (e.seconds) {
      output << e.name << " wall time = " << std::fixed << std::setprecision(9)
             << *e.seconds << " s\n";
    } else {
      output << "\n=== " << e.name << " ===\n" << std::defaultfloat << std::setprecision(6)
             << "Estimated peak memory = " << e.memory_bytes / bytes_per_gb << " GB\n"
             << "Estimated peak disk = " << e.disk_bytes / bytes_per_gb << " GB\n";
    }
    output.flags(flags);
    output.precision(digits);
    output.flush();
  }

  // Print the convergence diagnostics even when localization later fails.
  void operator()(const BoysProgress& e) const {
    output << "Boys " << e.sweep << (e.second_order ? " TrustRegion" : " Jacobi")
           << "  objective = " << e.objective << "  change = " << e.change
           << "  max angle = " << e.max_angle << "  gradient = " << e.gradient
           << "  " << e.seconds << " s\n" << std::flush;
  }

  // Opens and flushes the shell-pair screening status line.
  void operator()(const ShellPairsStarted&) const {
    output << "Computing non-negligible shell pairs ... " << std::flush;
  }

  // Completes the shell-pair status line with counts and elapsed time.
  void operator()(const ShellPairsCompleted& event) const {
    output << event.retained << " of " << event.total << " (" << event.elapsed_seconds << " s)\n";
  }

  // Opens a status line identifying the operator kernel used
  // for Schwarz bounds.
  void operator()(const SchwarzBoundsStarted& event) const {
    output << "computing Schwarz bound prerequisites (kernel=" << event.kernel << ") ... ";
  }

  // Completes the Schwarz bounds status line with elapsed time.
  void operator()(const SchwarzBoundsCompleted& event) const {
    output << "done (" << event.elapsed_seconds << " s)" << std::endl;
  }

  // Reports spectral truncation separately from discarded Cholesky pivots.
  void operator()(const OverlapConditioning& event) const {
    // Missing full spectra and empty rejection sets have no numeric value.
    const auto number = [&](std::optional<double> value) {
      if (value && !std::isnan(*value)) output << *value;
      else output << "N/A";
    };
    output << "overlap condition number = ";
    number(event.condition_number);
    output << ", orthogonalization = " << orthogonalization_name(event.selected)
           << ", removed directions = " << event.dropped << '\n';
    if (!event.fallback_reason.empty())
      output << "Warning: Auto switched to PartialCholesky because " << event.fallback_reason
             << ". Check relative energies for sensitivity to the overlap cutoff.\n";
    if (!debug) return;
    const auto flags = output.flags();
    const auto precision = output.precision();
    output << "AO overlap orthogonalization\n"
           << "  Requested method          " << orthogonalization_name(event.requested)
           << "\n  Selected method           " << orthogonalization_name(event.selected)
           << "\n  Original dimension        " << event.dimension
           << "\n  Retained dimension        " << event.dimension - event.dropped
           << "\n  Removed directions        " << event.dropped
           << "\n  Removed fraction          " << std::fixed << std::setprecision(2)
           << 100.0 * event.dropped / event.dimension << '%' << std::scientific;
    output << "\n  Minimum eigenvalue        ";
    number(event.minimum);
    output << "\n  Maximum eigenvalue        ";
    number(event.maximum);
    output << "\n  Original condition        ";
    number(event.condition_number);
    if (event.selected == OrthogonalizationMethod::partial_cholesky)
      output << "\n  Removed pivots            " << event.dropped_pivots
             << "\n  Subspace eigenvalues removed " << event.dropped - event.dropped_pivots
             << "\n  Pivot subspace spectrum";
    output << "\n  Effective cutoff          " << event.cutoff
           << "\n  Largest rejected eigenvalue  ";
    number(event.largest_rejected);
    output << "\n  Smallest retained eigenvalue " << event.smallest_retained
           << "\n  Retained condition        " << event.conditioned_number
           << "\n  Orthogonality residual    " << event.residual
           << "\n  Reorthogonalization       " << (event.reorthogonalized ? "Yes" : "No")
           << "\n  Automatic fallback        "
           << (event.fallback_reason.empty() ? "No" : event.fallback_reason)
           << "\n  DiffSThresh               " << event.diff_s_thresh
           << "\n  Fock precision cap        ";
    number(event.fock_precision_cap);
    output << '\n';
    output.flags(flags);
    output.precision(precision);
  }

  // Reports SAD and incremental Fock milestones.
  void operator()(ScfStage stage) const {
    switch (stage) {
      case ScfStage::sad_started:
        output << "Forming SAD initial guess\n" << std::flush;
        break;
      case ScfStage::sad_completed:
        output << "SAD initial guess complete\n\n" << std::flush;
        break;
      case ScfStage::incremental_fock_started:
        if (debug) output << "== started incremental fock build\n";
        break;
      case ScfStage::incremental_fock_reset:
        if (debug) output << "== reset incremental fock build\n";
        break;
    }
  }

  // Reports which atomic SAD solve fell back to its lowest-energy density.
  void operator()(const SadAtomicNonconvergence& event) const {
    output << "Atomic RHF for SAD did not converge for Z=" << event.atomic_number
           << " after " << event.iterations << " iterations. Using the lowest-energy density.\n";
  }

  // Suppresses the per-build screening threshold in the terminal report.
  void operator()(const FockPrecision&) const {}
  // Suppresses the per-build integral count in the terminal report.
  void operator()(const FockIntegralCount&) const {}

  // Writes one SCF iteration row and restores numeric formatting.
  void operator()(const ScfIteration& event) const {
    const auto flags = output.flags();
    const auto digits = output.precision();
    if (event.iteration == 1) {
      if (event.changes)
        output << "Iter         E(HF)             |Delta E|   RMS(Delta P)   Max(Delta P)"
                  "     DIIS error      Max|Grad|   Max rot(rad)    Time(s)\n";
      else
        output << "Iter         E(HF)                 D(E)/E         RMS([F,D])/nn       Time(s)\n";
    }
    output << std::setw(4) << event.iteration << std::fixed << std::setprecision(12)
           << std::setw(22) << event.energy << std::scientific;
    if (event.changes) {
      const auto& d = *event.changes;
      output << std::setprecision(6);
      for (double x : {d.energy, d.rms_density, d.max_density}) {
        output << std::setw(15);
        if (event.iteration == 1) output << "-";
        else output << x;
      }
      output << std::setw(15) << d.diis_error;
      if (event.iteration == 1)
        output << std::setw(15) << "-" << std::setw(15) << "-";
      else
        output << std::setw(15) << d.orbital_gradient << std::setw(15) << d.orbital_rotation;
    } else {
      output << std::setw(22) << event.relative_energy_change
             << std::setw(22) << event.normalized_commutator;
    }
    output << std::fixed << std::setprecision(5) << std::setw(11) << event.elapsed_seconds
           << '\n' << std::flush;
    output << "  Fock builds=" << event.fock_builds << std::scientific;
    if (event.iteration > 1) output << " |g|=" << event.gradient_norm;
    if (event.slope) output << " b=" << *event.slope << " R=" << *event.improvement;
    if (!event.trah_reason.empty()) output << " TRAH entry=" << event.trah_reason;
    if (event.trust_radius) output << " radius=" << event.trust_radius;
    if (event.rejected) output << " rejected";
    output << '\n';
    output.flags(flags);
    output.precision(digits);
  }

  // Reports the size of the MP2 virtual batch relative to the full space.
  void operator()(const Mp2BatchPlan& event) const {
    output << "Starting MP2 AO-to-MO transformation (virtual batch width "
           << event.width << " of " << event.virtual_orbitals << ")\n";
  }

  // Reports the storage mode, volume count, peak disk use, and I/O block sizes.
  void operator()(const CcsdIntegralPlan& event) const {
    output << "CCSD AO-to-MO half transform "
           << (event.half_transform_volumes ? "on disk" : "in memory")
           << ", (vv|vv) " << (event.virtual_volumes ? "on disk" : "in memory") << '\n'
           << "CCSD scratch volumes (half transform / virtual integrals) "
           << event.half_transform_volumes << " / " << event.virtual_volumes
           << ", peak " << event.peak_disk_bytes << " bytes\n"
           << "CCSD I/O blocks (half transform / virtual integrals) "
           << event.half_transform_block_bytes << " / " << event.virtual_block_bytes << " bytes\n"
           << std::flush;
  }

  // Reports transform timing and I/O totals and opens the CCSD iteration table.
  void operator()(const CcsdIntegralProgress& event) const {
    output << "CCSD AO-to-MO transformation completed in " << event.elapsed_seconds << " s"
           << " (read " << event.bytes_read << ", wrote " << event.bytes_written
           << " bytes, cumulative I/O time " << event.io_seconds << " s)\n\n"
           << "Iter          E(CCSD corr)            |Delta E|           |Delta T|"
           << "    Time(s)\n";
  }

  // Writes one CCSD iteration row with residuals and any scratch reads.
  void operator()(const CcsdIteration& event) const {
    const auto flags = output.flags();
    const auto digits = output.precision();
    output << std::setw(4) << event.iteration << std::fixed << std::setprecision(12)
           << std::setw(22) << event.energy << std::scientific << std::setprecision(5)
           << std::setw(22) << event.energy_change << std::setw(20) << event.amplitude_residual
           << std::fixed << std::setw(11) << event.elapsed_seconds;
    if (event.bytes_read)
      output << "  (read " << event.bytes_read << " bytes, cumulative I/O time "
             << event.io_seconds << " s)";
    output << '\n';
    output.flags(flags);
    output.precision(digits);
  }

  // Opens the triples section and reports the requested worker count.
  void operator()(const CcsdTriplesStarted& event) const {
    output << "=== (T) triples correction ===\n"
           << "Triples threads = " << event.threads << '\n' << std::flush;
  }

  // Reports elapsed time for the triples correction.
  void operator()(const CcsdTriplesCompleted& event) const {
    output << "CCSD(T) triples correction completed in " << event.elapsed_seconds << " s\n";
  }

  // Identifies the molecular SCF algorithm before the SAD stage.
  void operator()(ScfIntegralMode mode) const {
    output << "SCF integrals = " << (mode == ScfIntegralMode::ri_j ? "RI-J" :
        mode == ScfIntegralMode::ri_jk ? "RI-JK" : "four-center") << '\n';
  }

  // Shows the actual cache layout selected under the SCF memory limit.
  void operator()(const ScfFitPlan& e) const {
    output << "SCF RI cache = " << (e.disk ? "disk" : "memory") << ", " << e.cache_bytes
           << " bytes, workers = " << e.workers;
    if (debug)
      output << ", " << e.pair_columns << " AO pairs/block, " << e.factor_rows << " rows/block";
    output << ", setup " << e.setup_seconds << " s\n" << std::flush;
  }

  // Reports stage wall time and logical scratch transfers. I/O sums call times.
  void operator()(const ScfFockTiming& e) const {
    output << "SCF Fock builds = " << e.fock_seconds << " s, scratch read " << e.bytes_read
           << " bytes, written " << e.bytes_written << " bytes, cumulative I/O time "
           << e.io_seconds << " s\n";
  }

  // Reports the separate correlation integral choice.
  void operator()(const CorrelationMode& e) const {
    output << "Correlation integrals = " << (e.ri ? "RI" : "four-center") << '\n' << std::flush;
  }

  // Shows the resolved basis for each individual atom.
  void operator()(const AuxiliaryAssignment& e) const {
    if (!debug) return;
    output << "Auxiliary atom " << e.atom << " " << e.element << " " << e.name
           << " (" << e.functions << " functions)\n";
  }

  // Reports the retained spectrum of one fitting domain.
  void operator()(const FitMetric& e) const {
    if (!debug) return;
    output << "RI metric dimension " << e.dimension << ", rank " << e.rank
           << ", dropped " << e.dimension - e.rank << ", condition " << e.condition
           << ", fitting " << e.seconds << " s\n";
  }

  // Reports disjoint pair counts and additive energy terms in hartree.
  void operator()(const LocalDomains& e) const {
    output << e.domains << " domains, max PAOs " << e.max_paos
           << ", max fitting atoms " << e.max_fit_atoms << '\n'
           << "Pairs distant / eliminated / weak / strong = " << e.distant << " / "
           << e.eliminated << " / " << e.weak << " / " << e.strong << '\n'
           << "Dipole energy = " << e.dipole_energy << ", eliminated energy = "
           << e.eliminated_energy << ", PNO correction = " << e.pno_correction << '\n';
    if (e.report_semicore) output << "Semicore occupied orbitals = " << e.semicore << '\n';
  }

  // Summarizes the retained pair spaces.
  void operator()(const DlpnoSpace& e) const {
    output << e.pairs << " pairs, PNO ranks " << e.min_rank << " to " << e.max_rank << '\n';
  }

  // Reports the uncorrected energy and Jacobi update norm.
  void operator()(const DlpnoIteration& e) const {
    output << "PNO-MP2 " << e.iteration << "  " << e.energy << "  " << e.energy_change
           << "  " << e.update_norm << "  " << e.elapsed_seconds << " s\n" << std::flush;
  }

  // Shows the work shared between the two passes and each pass's wall time.
  void pair_preparation_timing(const DlpnoTiming& e) const {
    if (e.pair_cache_bytes) {
      write_timing(output, "Shared occupied-PAO RI projection", e.pair_cache_seconds);
      output << "Shared occupied-PAO RI cache bytes " << e.pair_cache_bytes
             << ", cached pair blocks " << e.cached_pair_blocks << '\n';
    }
    if (e.screening_seconds) write_timing(output, "Coarse pair screening", e.screening_seconds);
    if (e.construction_seconds) write_timing(output, "Pair and PNO construction", e.construction_seconds);
  }

  // Reports elapsed wall times in seconds.
  void operator()(const DlpnoTiming& e) const {
    output << "\n=== PNO-MP2 statistics ===\n";
    if (debug && e.grid_points)
      output << "Grid points " << e.grid_points << ", blocks " << e.grid_blocks
             << ", screened AO values " << 100 * e.grid_screened_fraction << "%\n"
             << "Grid generation = " << e.grid_generation_seconds << " s\n"
             << "Partition = " << e.grid_partition_worker_seconds << " worker-s\n"
             << "AO and DOI = " << e.grid_contraction_worker_seconds << " worker-s\n";
    if (e.grid_points) write_timing(output, "Grid and DOI", e.grid_seconds);
    if (e.fitting_seconds) write_timing(output, "Local fitting", e.fitting_seconds);
    if (e.metric_cache_bytes || e.metric_hits)
      output << "PNO-MP2 reused metrics " << e.metric_hits << ", retained metric bytes "
             << e.metric_cache_bytes << '\n';
    if (debug)
      output << "grid / transform / PNO / iteration bytes " << e.grid_bytes << " / "
             << e.transform_bytes << " / " << e.pno_bytes << " / " << e.iteration_bytes << '\n';
    if (e.cache_bytes) {
      output << "RI cache bytes " << e.cache_bytes << '\n';
      write_timing(output, "RI cache metric", e.cache_metric_seconds);
      write_timing(output, "AO three-center", e.cache_three_center_seconds);
    }
    storage("Packed AO through MP2", e.ao);
    if (!e.ao.logical) output << "Local MP2 needs no scratch\n";
    if (e.workers)
      output << "MP2 transform workers " << e.workers << ", tile " << e.tile
             << ", pair batch " << e.batch << '\n';
    if (e.transform_seconds) write_timing(output, "PNO-MP2 transform", e.transform_seconds);
    pair_preparation_timing(e);
    if (e.pno_seconds) write_timing(output, "PNO construction and reconstruction", e.pno_seconds);
    if (e.iteration_seconds) write_timing(output, "PNO-MP2 iterations", e.iteration_seconds);
  }

  // Shows all three local CC convergence checks at the evaluated amplitudes.
  void operator()(const DlpnoCcsdIteration& e) const {
    output << "DLPNO-CCSD " << e.iteration << "  E = " << e.energy << "  dE = "
           << e.energy_change << "  R1 = " << e.r1_norm << "  R2 = " << e.r2_norm
           << "  " << e.elapsed_seconds << " s\n" << std::flush;
  }

  // Reports stage wall times and cumulative scratch transfers.
  void operator()(const DlpnoCcsdTiming& e) const {
    output << "\n=== DLPNO-CCSD statistics ===\n";
    storage("Packed AO through CCSD", e.ao);
    storage("Local CC factors", e.factors);
    if (e.metric_hits || e.projection_bytes)
      output << "Local CC reused metrics " << e.metric_hits << ", shared projection bytes "
             << e.projection_bytes << '\n';
    output << "Local CC workers " << e.workers << ", tile " << e.tile
           << ", workspace bytes " << e.workspace_bytes << ", integral bytes "
           << e.integral_bytes << ", scratch volumes " << e.volumes << '\n'
           << "Scratch bytes read / written = " << e.bytes_read << " / "
           << e.bytes_written << ", cumulative I/O time " << e.io_seconds << " s\n";
    if (debug) {
      for (const auto& p : e.plans)
        output << "Local CC plan " << p.reason << ", budget / workspace / base / iteration "
               << p.budget << " / " << p.workspace << " / " << p.base << " / " << p.iteration
               << ", AO / metric / projection / factor bytes " << p.ao_cache << " / "
               << p.metric_cache << " / " << p.projection << " / " << p.factors
               << ", storage " << (p.disk ? "disk" : "memory")
               << (p.compact ? ", compact" : ", dense")
               << (p.accepted ? ", accepted" : ", retry") << '\n';
      const auto& p = e.profile;
      output << "Local CC borrowed panels / bytes " << p.borrowed_panels << " / "
             << p.borrowed_bytes << '\n'
             << "Local CC wall breakdown (shared projection / metric / raw / whitening / frame / mixed / packing / writes) "
             << p.shared_projection_seconds << " / " << p.metric_seconds << " / "
             << p.raw_transform_seconds << " / " << p.whitening_seconds << " / "
             << p.frame_transform_seconds << " / " << p.mixed_seconds << " / "
             << p.packing_seconds << " / " << p.factor_write_seconds << " s\n"
             << "Local CC compact iteration unpack / read "
             << p.compact_unpack_worker_seconds << " / " << p.compact_read_worker_seconds
             << " worker-s\n";
    }
    write_timing(output, "Local MP2 preparation", e.mp2_seconds);
    if (e.workers) write_timing(output, "Local CC integral transformation", e.integral_seconds);
    if (e.workers) write_timing(output, "Local CC iterations", e.iteration_seconds);
  }

  // Flush progress even when a batch scheduler redirects stdout to a file.
  void operator()(const DlpnoProgress& e) const {
    using Stage = DlpnoProgress::Stage;
    switch (e.stage) {
      case Stage::screening: output << "PNO-MP2 screening domains"; break;
      case Stage::pno: output << "PNO-MP2 construction domains"; break;
      case Stage::cc_integrals: output << "DLPNO-CCSD integral pairs"; break;
      case Stage::triples: output << "Local triples evaluated"; break;
    }
    output << " completed = " << e.completed << " / " << e.total << '\n' << std::flush;
  }

  // Returns the pass label used by both report formats.
  static const char* pass_name(const TriplesDispatch& e) {
    using Stage = TriplesDispatch::Stage;
    return e.stage == Stage::preliminary ? "Preliminary (T0)" :
           e.stage == Stage::refined ? "Refined (T0)" : "Local (T) setup";
  }

  // Identifies each pass before its local metric reports.
  void operator()(const TriplesDispatch& e) const {
    output << pass_name(e) << " starting, " << e.triples << " triples, " << e.groups
           << " groups\n" << std::flush;
  }

  // Prints each actual domain population and its rank range.
  void operator()(const DlpnoTriplesSpace& e) const {
    output << "Triples candidates / excluded / screened / strong / weak = "
           << e.candidates << " / " << e.excluded << " / " << e.screened << " / "
           << e.strong << " / " << e.weak << '\n';
    const auto ranks = [&](const char* name, const TnoSpace& s) {
      if (!debug && !s.triples) return;
      output << name << " TNO ranks " << s.min_rank << " to " << s.max_rank
             << ", sum " << s.total_rank << " for " << s.triples << " triples\n";
    };
    ranks("Preliminary", e.pre);
    ranks("Refined", e.refined);
    ranks("Iterative", e.iterative);
  }

  // Reports the synchronous energy and largest triple residual.
  void operator()(const DlpnoTriplesIteration& e) const {
    output << "Local (T) " << e.iteration << "  E = " << e.energy << "  dE = "
           << e.energy_change << "  max RMS = " << e.residual << "  "
           << e.elapsed_seconds << " s\n";
  }

  // Show the screening decision only when a sample was taken.
  void screening_summary(const DlpnoTriplesTiming& e) const {
    if (e.sampled)
      output << "AutoTriplesPre hits " << e.sample_hits << " / " << e.sampled
             << (e.stopped_early ? ", refine all" : ", continue screening") << '\n';
  }

  // Reports the peak plan and total I/O over all triples passes.
  void operator()(const DlpnoTriplesTiming& e) const {
    output << "\n=== Local triples statistics ===\n";
    storage("Packed AO through projection", e.ao);
    storage("Triples W/V", e.numerators);
    storage("Triples T3", e.amplitudes);
    output << "Triples workers " << e.workers << ", tile " << e.tile
           << ", workspace bytes " << e.workspace_bytes << ", scratch volumes " << e.volumes
           << "\nTriples bytes read / written = " << e.bytes_read << " / "
           << e.bytes_written << ", cumulative I/O time " << e.io_seconds << " s\n";
    if (e.orbital_cache_bytes)
      output << "LMO/PAO RI cache bytes " << e.orbital_cache_bytes << ", projection "
             << e.orbital_cache_seconds << " s\n";
    screening_summary(e);
    // Projection and contraction counters sum across workers, unlike stage times.
    const auto profile = [&](const char* name, const TriplesProfile& p) {
      if (!p.groups) return;
      if (p.metric_batch) output << name << " metric batch capacity " << p.metric_batch << '\n';
      output << name << " groups " << p.groups << ", workers " << p.workers
             << ", tile " << p.tile << '\n'
             << name << " TNO construction = " << p.tno_seconds << " s\n";
      if (p.metric_seconds) output << name << " metric = " << p.metric_seconds << " s\n";
      output << name << " integral transform = " << p.transform_worker_seconds << " worker-s\n"
             << name << " contraction = " << p.contraction_worker_seconds << " worker-s\n";
    };
    profile("Preliminary", e.preliminary);
    profile("Refined", e.refined);
    profile("Iterative", e.coupled);
    if (e.preliminary.groups) write_timing(output, "Preliminary (T0)", e.pre_seconds);
    if (e.refined.groups) write_timing(output, "Refined (T0)", e.refined_seconds);
    if (e.coupled.groups) write_timing(output, "Local (T) setup", e.setup_seconds);
    if (e.coupled.groups) write_timing(output, "Local (T) iterations", e.iteration_seconds);
  }

  // Reports MP2 stage times and the method total.
  void operator()(const Mp2Timing& event) const {
    write_timing(output, "MP2 AO-to-MO transformation time", event.ao_to_mo_seconds);
    write_timing(output, "MP2 correlation energy time", event.energy_seconds);
    if (event.density_seconds)
      write_timing(output, "MP2 density matrix time", *event.density_seconds);
    write_timing(output, "MP2 total wall time", event.elapsed_seconds);
  }

  // Reports the time spent initializing and iterating the amplitudes.
  void operator()(const CcsdIterationsTiming& event) const {
    write_timing(output, "CCSD amplitude iteration time", event.elapsed_seconds);
  }

  // Reports total coupled cluster wall time under the requested method name.
  void operator()(const CcsdTiming& event) const {
    write_timing(output, event.with_triples ? "CCSD(T) total wall time" : "CCSD total wall time",
                 event.elapsed_seconds);
  }
};

// Keep the SCF and export formats while grouping local work by solver.
// The full visitor remains available for per-task diagnostics in debug jobs.
struct TriplesReport : FormatProgress {
  using FormatProgress::operator();
  std::optional<BoysProgress> last_sweep;
  bool triples_started = false;

  // RI projection may precede dispatch, and screening can remove all triples.
  void start_triples() {
    if (!triples_started) output << "\n=== Local triples correction ===\n";
    triples_started = true;
  }

  // Identify each nonempty pass before the corresponding resource estimate.
  void operator()(const TriplesDispatch& e) {
    start_triples();
    output << pass_name(e) << " triples = " << e.triples << ", groups = " << e.groups
           << '\n' << std::flush;
  }

  // Report classification even when there are no active triples.
  void operator()(const DlpnoTriplesSpace& e) {
    start_triples();
    FormatProgress::operator()(e);
  }

  // Retain the final localization diagnostic until the outer task completes.
  void operator()(const BoysProgress& e) { last_sweep = e; }

  // Nested tasks share resources and overlap in time. Only report the outer
  // localization result here. The job summary accounts for elapsed time.
  void operator()(const DlpnoStep& e) const {
    if (e.boundary == DlpnoStep::Boundary::localization && last_sweep) {
      output << "Boys localization sweeps = " << last_sweep->sweep
             << ", final gradient = " << last_sweep->gradient << '\n' << std::flush;
    }
  }

  // Show the plan for each pass before dispatch, including scratch if used.
  void operator()(const MemoryEstimate& e) {
    if (e.stage == MemoryStage::dlpno_ccsd) output << "\n=== DLPNO-CCSD ===\n";
    if (e.stage == MemoryStage::dlpno_triples) start_triples();
    if (e.stage != MemoryStage::dlpno_mp2 && e.stage != MemoryStage::dlpno_ccsd &&
        e.stage != MemoryStage::dlpno_triples)
      return FormatProgress::operator()(e);
    const auto flags = output.flags();
    const auto digits = output.precision();
    output << std::defaultfloat << std::setprecision(6)
           << "Estimated peak memory (" << memory_stage_name(e.stage) << ") = "
           << (e.retained_bytes + e.workspace_bytes) / bytes_per_gb << " GB";
    if (e.peak_disk_bytes)
      output << ", peak disk = " << e.peak_disk_bytes / bytes_per_gb << " GB";
    output << '\n' << std::flush;
    output.flags(flags);
    output.precision(digits);
  }

  // Keep periodic updates for slow passes. Dispatch already gives the triple count.
  void operator()(const DlpnoProgress& e) const {
    using Stage = DlpnoProgress::Stage;
    if (e.completed == 0) {
      if (e.stage == Stage::triples) return;
      const char* label = e.stage == Stage::screening ? "Screening domains" :
                          e.stage == Stage::pno ? "PNO construction domains" : "Integral pairs";
      output << label << " = " << e.total << '\n' << std::flush;
      return;
    }
    if (e.completed == e.total) return;
    FormatProgress::operator()(e);
  }

  // Semicanonical preparation reports a single set of pair ranks.
  void operator()(const DlpnoSpace& e) const {
    output << "Pairs = " << e.pairs << ", PNO ranks = " << e.min_rank << " to " << e.max_rank << '\n';
  }

  // Omit fitting dimensions for four-center jobs and keep the pair counts
  // together with the reconstructed CC space.
  void operator()(const LocalDomains& e) const {
    output << "Domains = " << e.domains << ", max PAOs = " << e.max_paos;
    if (e.max_fit_atoms) output << ", max fitting atoms = " << e.max_fit_atoms;
    output << "\nPairs distant / eliminated / weak / strong = " << e.distant << " / "
           << e.eliminated << " / " << e.weak << " / " << e.strong << '\n';
    if (e.report_semicore) output << "Semicore occupied orbitals = " << e.semicore << '\n';
  }

  // Use the same column widths and precision conventions as the SCF table.
  template<class Iteration>
  void row(const Iteration& e, const char* energy, const char* residual, double norm,
           std::optional<double> r2 = {}) const {
    if (e.iteration == 1) {
      output << "\nIter" << std::setw(21) << energy << std::setw(15) << "Delta E"
             << std::setw(15) << residual;
      if (r2) output << std::setw(15) << "R2";
      output << std::setw(11) << "Time(s)" << '\n';
    }
    const auto flags = output.flags();
    const auto digits = output.precision();
    output << std::setw(4) << e.iteration << std::fixed << std::setprecision(12)
           << std::setw(21) << e.energy << std::scientific << std::setprecision(6)
           << std::setw(15) << e.energy_change << std::setw(15) << norm;
    if (r2) output << std::setw(15) << *r2;
    output << std::fixed << std::setprecision(5) << std::setw(11) << e.elapsed_seconds
           << '\n' << std::flush;
    output.flags(flags);
    output.precision(digits);
  }

  // Show the uncorrected MP2 energy and update norm.
  void operator()(const DlpnoIteration& e) const {
    row(e, "E(PNO-MP2)", "Update norm", e.update_norm);
  }

  // Show the pair energy before the additive corrections.
  void operator()(const DlpnoCcsdIteration& e) const {
    row(e, "E(CCSD pairs)", "R1", e.r1_norm, e.r2_norm);
  }

  // The iteration-space energy is only one part of the final correction.
  void operator()(const DlpnoTriplesIteration& e) const {
    row(e, "E(T) iterative", "max RMS", e.residual);
  }

  // Include cumulative transfers so disk-backed runs expose actual reuse.
  void scratch(const char* name, const DlpnoStorageStats& s) const {
    if (s.disk) storage(name, s);
  }

  // Reports preparation subphases and identifies disk-backed AO data.
  void operator()(const DlpnoTiming& e) const {
    scratch("Packed AO through MP2", e.ao);
    pair_preparation_timing(e);
  }

  // Identify any disk stores used during CC iterations.
  void operator()(const DlpnoCcsdTiming& e) const {
    scratch("Packed AO through CCSD", e.ao);
    scratch("Local CC factors", e.factors);
    if (e.projection_bytes) output << "Local CC shared projection bytes " << e.projection_bytes << '\n';
    if (e.integral_seconds) write_timing(output, "Local CC integral transformation", e.integral_seconds);
    if (e.iteration_seconds) write_timing(output, "Local CC iterations", e.iteration_seconds);
  }

  // Report actual disk use and the screening decision once for all passes.
  void operator()(const DlpnoTriplesTiming& e) const {
    scratch("Packed AO through projection", e.ao);
    scratch("Triples W/V", e.numerators);
    scratch("Triples T3", e.amplitudes);
    screening_summary(e);
    if (e.orbital_cache_bytes)
      write_timing(output, "Triples occupied and PAO projection", e.orbital_cache_seconds);
    if (e.preliminary.groups) write_timing(output, "Preliminary (T0)", e.pre_seconds);
    if (e.refined.groups) write_timing(output, "Refined (T0)", e.refined_seconds);
    if (e.coupled.groups) {
      write_timing(output, "Local (T) setup", e.setup_seconds);
      write_timing(output, "Local (T) iterations", e.iteration_seconds);
    }
  }
};

}  // namespace

ProgressCallback local_triples_progress(std::ostream& output) {
  return [formatter = TriplesReport{{output, false}, {}}](const ProgressEvent& event) mutable {
    std::visit(formatter, event);
  };
}

ProgressCallback stream_progress(std::ostream* output, bool debug) {
  if (!output) return {};
  return [formatter = FormatProgress{*output, debug}](const ProgressEvent& event) {
    std::visit(formatter, event);
  };
}

void write_timing(std::ostream& output, std::string_view label, double seconds) {
  const auto flags = output.flags();
  const auto digits = output.precision();
  output << label << " = " << std::fixed << std::setprecision(5) << seconds << " s\n";
  output.flags(flags);
  output.precision(digits);
}

}  // namespace tscf::detail
