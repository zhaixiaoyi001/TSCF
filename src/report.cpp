// Renders typed progress and method results as CLI or stream-based reports.

#include "report.hpp"

#include <iomanip>
#include <ostream>
#include <utility>

namespace tscf {
namespace {

constexpr double bytes_per_gb = 1024.0 * 1024 * 1024;

// Returns the terminal label for a stage that reports memory.
std::string_view memory_stage_name(MemoryStage stage) {
  switch (stage) {
    case MemoryStage::ao_integrals: return "AO integrals";
    case MemoryStage::rhf: return "RHF";
    case MemoryStage::mp2: return "MP2";
    case MemoryStage::ccsd: return "CCSD";
    case MemoryStage::triples: return "(T)";
    case MemoryStage::hf_molden: return "HF Molden export";
  }
  return {};
}

// Returns the display text for an MP2 skip reason, or an empty
// view for success.
std::string_view skip_message(Mp2SkipReason reason) {
  switch (reason) {
    case Mp2SkipReason::no_active_occupied: return "no active occupied orbitals";
    case Mp2SkipReason::no_virtual: return "no virtual orbitals";
    case Mp2SkipReason::none: return {};
  }
  return {};
}

// Writes a timing in seconds and restores the stream's numeric formatting.
void write_timing(std::ostream& output, std::string_view label, double seconds) {
  const auto flags = output.flags();
  const auto digits = output.precision();
  output << label << " = " << std::fixed << std::setprecision(5) << seconds << " s\n";
  output.flags(flags);
  output.precision(digits);
}

// Writes a labeled threshold with an optional unit and
// restores stream formatting.
void write_threshold(std::ostream& output, std::string_view label, double value,
                     std::string_view unit = {}) {
  const auto flags = output.flags();
  const auto digits = output.precision();
  output << label << " convergence threshold = " << std::scientific << std::setprecision(6)
         << value << unit << '\n';
  output.flags(flags);
  output.precision(digits);
}

// Maps each typed progress event to the CLI format on a borrowed stream.
struct FormatProgress {
  std::ostream& output;

  // Reports estimated peak and its components in the units used by %mem.
  void operator()(const MemoryEstimate& event) const {
    const auto flags = output.flags();
    const auto digits = output.precision();
    const double retained = event.retained_bytes / bytes_per_gb;
    const double workspace = event.workspace_bytes / bytes_per_gb;
    output << "Estimated peak memory (" << memory_stage_name(event.stage) << ") = "
           << std::defaultfloat << std::setprecision(6) << retained + workspace << " GB"
           << " (retained " << retained << " GB, workspace " << workspace << " GB)\n"
           << std::flush;
    output.flags(flags);
    output.precision(digits);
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

  // Reports overlap conditioning and any AO directions removed.
  void operator()(const OverlapConditioning& event) const {
    output << "overlap condition number = " << event.condition_number;
    if (event.dropped > 0)
      output << " (dropped " << event.dropped << " "
             << (event.dropped > 1 ? "fns" : "fn") << " to reduce to "
             << event.conditioned_number << ")";
    output << '\n';
  }

  // Reports SAD and incremental Fock milestones and opens the SCF table.
  void operator()(ScfStage stage) const {
    switch (stage) {
      case ScfStage::sad_started:
        output << "Forming SAD initial guess\n";
        break;
      case ScfStage::sad_completed:
        output << "SAD initial guess complete\n\n"
               << "Iter         E(HF)                 D(E)/E         RMS([F,D])/nn       Time(s)\n";
        break;
      case ScfStage::incremental_fock_started:
        output << "== started incremental fock build\n";
        break;
      case ScfStage::incremental_fock_reset:
        output << "== reset incremental fock build\n";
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
    output << std::setw(4) << event.iteration << std::fixed << std::setprecision(12)
           << std::setw(22) << event.energy << std::scientific
           << std::setw(22) << event.relative_energy_change
           << std::setw(22) << event.normalized_commutator
           << std::fixed << std::setprecision(5) << std::setw(11) << event.elapsed_seconds << '\n';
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
           << " bytes in " << event.io_seconds << " s)\n\n"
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
      output << "  (read " << event.bytes_read << " bytes in " << event.io_seconds << " s)";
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

// Binds the CLI formatter to a stream that must outlive the callback.
// Returns an empty callback for a null stream.
ProgressCallback stream_progress(std::ostream* output) {
  if (!output) return {};
  return [output](const ProgressEvent& event) { std::visit(FormatProgress{*output}, event); };
}

}  // namespace

namespace cli {

ProgressCallback Report::progress_callback() const { return stream_progress(&output_); }

void Report::usage(std::string_view program) const {
  output_ << "Usage: " << program << " job.inp\n\n"
          << "Start with ! METHOD BASIS (either order) or ! METHOD with a %basis block.\n"
          << "Then give %np N, %mem NMB or NGB,\n"
          << "and two integers for charge and multiplicity. End with coordinates in\n"
          << "angstrom, enclosed by two standalone %xyz lines.\n\n"
          << "Methods: HF (RHF), MP2, CCSD, CCSD(T).\n"
          << "Before the coordinates, optional blocks end with %end.\n"
          << "In %basis, write one comma-separated element list and one basis name\n"
          << "per line. Every element in the geometry requires an assignment.\n"
          << "Put %mp2 on its own line, followed by full or frozen-core (default)\n"
          << "and optionally natural-orbitals. For CCSD and CCSD(T), the %ccsd block\n"
          << "accepts full or frozen-core (default). Use %ecp for ELEMENT=FILE entries.\n";
}

void Report::resources(int threads, std::size_t memory_limit) const {
  const auto flags = output_.flags();
  const auto digits = output_.precision();
  output_ << "Requested CPU threads = " << threads << '\n'
          << "Process address-space limit = " << std::defaultfloat << std::setprecision(12)
          << memory_limit / bytes_per_gb << " GB\n" << std::flush;
  output_.flags(flags);
  output_.precision(digits);
}

void Report::basis_functions(std::size_t count) const {
  output_ << "Number of basis functions = " << count << '\n';
}

void Report::molecule(const AoIntegrals& integrals) const {
  output_ << "# of electrons = " << integrals.electron_count() << '\n';
  const auto& cores = integrals.ecp_core_electrons();
  for (std::size_t i = 0; i < cores.size(); ++i) {
    if (cores[i] != 0)
      output_ << "ECP on atom " << i + 1 << " replaces " << cores[i] << " core electrons\n";
  }
  output_ << std::fixed << std::setprecision(12)
          << "Nuclear repulsion energy = " << integrals.nuclear_repulsion() << '\n';
}

void Report::input_file(std::string_view text) const {
  output_ << "\n=== INPUT ===\n" << text;
  if (!text.empty() && text.back() != '\n') output_ << '\n';
  output_ << '\n';
}

void Report::rhf_started(const RhfOptions& options) const {
  output_ << "=== RHF SCF ===\n";
  write_threshold(output_, "Relative energy change", options.convergence);
  write_threshold(output_, "Normalized commutator", options.convergence);
  output_ << std::flush;
}

void Report::mp2_started() const {
  output_ << "=== MP2 ===\n" << std::flush;
}

void Report::ccsd_started(const CcsdOptions& options, bool with_triples) const {
  output_ << (with_triples ? "=== CCSD(T) ===\n" : "=== CCSD ===\n");
  write_threshold(output_, "CCSD energy change", options.energy_convergence, " hartree");
  write_threshold(output_, "CCSD amplitude residual", options.amplitude_convergence);
  output_ << std::flush;
}

void Report::rhf_result(const RhfResult& result) const {
  output_ << "** Hartree-Fock energy = " << result.energy << "\n\n";
}

void Report::mp2_result(const RhfResult& hf, const Mp2Result& mp2, bool frozen_core) const {
  if (mp2.skip_reason != Mp2SkipReason::none)
    output_ << "** MP2 skipped: " << skip_message(mp2.skip_reason) << '\n';
  output_ << "** MP2 mode = " << (frozen_core ? "Frozen core" : "Full") << '\n'
          << "** Frozen occupied orbitals = " << mp2.frozen << '\n'
          << "** Correlated occupied orbitals = " << mp2.occupied << '\n'
          << "** MP2 correction energy = " << mp2.energy << '\n'
          << "** Total energy = " << hf.energy + mp2.energy << '\n';
}

void Report::ccsd_result(const RhfResult& hf, const CcsdResult& ccsd, bool frozen_core) const {
  output_ << "** CCSD mode = " << (frozen_core ? "Frozen core" : "Full") << '\n'
          << "** Frozen occupied orbitals = " << ccsd.frozen << '\n'
          << "** Correlated occupied orbitals = " << ccsd.occupied << '\n'
          << "** CCSD correlation energy = " << ccsd.energy << '\n'
          << "** Total energy = " << hf.energy + ccsd.energy << '\n';
}

void Report::ccsd_t_result(const RhfResult& hf, const CcsdTResult& ccsd_t, bool frozen_core) const {
  const double triples = ccsd_t.triples_energy.value();
  output_ << "** CCSD(T) mode = " << (frozen_core ? "Frozen core" : "Full") << '\n'
          << "** Frozen occupied orbitals = " << ccsd_t.frozen << '\n'
          << "** Correlated occupied orbitals = " << ccsd_t.occupied << '\n'
          << "** CCSD correlation energy = " << ccsd_t.ccsd_energy << '\n'
          << "** (T) correction energy = " << triples << '\n'
          << "** Total energy = " << hf.energy + ccsd_t.ccsd_energy + triples << '\n';
}

void Report::hf_orbitals_written(std::string_view filename) const {
  output_ << "wrote HF orbitals to " << filename << '\n';
}

void Report::mp2_natural_orbitals_written(std::string_view filename) const {
  output_ << "wrote MP2 natural orbitals to " << filename << '\n';
}

void Report::job_wall_time(double seconds) const {
  write_timing(output_, "Total job wall time", seconds);
}

void Report::rhf_not_converged(int iterations) const {
  output_ << "RHF did not converge in " << iterations << " iterations\n";
}

void Report::ccsd_not_converged(int iterations) const {
  output_ << "CCSD did not converge in " << iterations << " iterations\n";
}

void Report::mp2_natural_orbitals_skipped(Mp2SkipReason reason) const {
  output_ << "Cannot export MP2 natural orbitals: MP2 was skipped (" << skip_message(reason)
          << ")\n";
}

void Report::memory_error() const { error("Memory allocation failed within the %mem process limit"); }
void Report::unknown_error() const { error("Unknown calculation error"); }
void Report::error(std::string_view message) const { output_ << message << '\n'; }

}  // namespace cli

// Stream-based calls use the same formatter as the CLI.
AoIntegrals::AoIntegrals(Molecule molecule, BasisOptions basis, int threads, std::ostream* log)
    : AoIntegrals(std::move(molecule), std::move(basis), threads, stream_progress(log)) {}

Matrix AoIntegrals::sad_guess(std::ostream* log) const { return sad_guess(stream_progress(log)); }

Matrix AoIntegrals::rhf_fock_contribution(const Matrix& density, double precision,
                                          std::ostream* log) const {
  return rhf_fock_contribution(density, precision, stream_progress(log));
}

RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options, std::ostream* log) {
  return run_rhf(integrals, options, stream_progress(log));
}

Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options, std::ostream* log) {
  return run_mp2(integrals, reference, options, stream_progress(log));
}

}  // namespace tscf
