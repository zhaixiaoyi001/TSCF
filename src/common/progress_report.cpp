// Converts typed progress events into text on a caller-supplied stream.

#include "progress_report.hpp"

#include <iomanip>
#include <ostream>

namespace tscf::detail {
namespace {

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

}  // namespace

ProgressCallback stream_progress(std::ostream* output) {
  if (!output) return {};
  return [output](const ProgressEvent& event) { std::visit(FormatProgress{*output}, event); };
}

void write_timing(std::ostream& output, std::string_view label, double seconds) {
  const auto flags = output.flags();
  const auto digits = output.precision();
  output << label << " = " << std::fixed << std::setprecision(5) << seconds << " s\n";
  output.flags(flags);
  output.precision(digits);
}

}  // namespace tscf::detail
