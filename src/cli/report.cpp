// Writes terminal reports for single-point jobs.

#include "report.hpp"

#include "common/progress_report.hpp"

#include <iomanip>
#include <ostream>

namespace tscf::cli {
namespace {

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

}  // namespace

ProgressCallback Report::progress_callback() const { return detail::stream_progress(&output_); }

void Report::usage(std::string_view program) const {
  output_ << "Usage: " << program << " job.inp\n\n"
          << "Start with ! METHOD BASIS (either order) or ! METHOD with a %basis block.\n"
          << "Then give %np N, %mem NMB or NGB,\n"
          << "and two integers for charge and multiplicity. End with coordinates in\n"
          << "angstrom, enclosed by two standalone %xyz lines.\n\n"
          << "Methods: HF (RHF), MP2, RI-MP2, DLPNO-MP2, RI-DLPNO-MP2, CCSD, CCSD(T).\n"
          << "RI methods require a /C basis on ! or NewAuxCGTO assignments.\n"
          << "Use %SCF Convergence Tight MaxIter 125 %end to override NormalSCF.\n"
          << "SCF requires TolE, TolRMSP, TolMaxP, TolErr, TolG and TolX (ConvCheckMode 0).\n"
          << "Local methods accept %DLPNO with LoosePNO, NormalPNO or TightPNO.\n"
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
          << memory_limit / detail::bytes_per_gb << " GB\n" << std::flush;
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

void Report::rhf_started(const RhfOptions& options, std::string_view preset) const {
  const auto& c = options.criteria.value();
  output_ << "=== RHF SCF ===\n"
          << "SCF base preset = " << preset << "\nMaxIter = " << options.max_iterations
          << "\nConvCheckMode = 0\n";
  write_threshold(output_, "TolE", c.tol_e, " hartree");
  write_threshold(output_, "TolRMSP", c.tol_rms_p);
  write_threshold(output_, "TolMaxP", c.tol_max_p);
  write_threshold(output_, "TolErr", c.tol_err);
  write_threshold(output_, "TolG", c.tol_g, " hartree");
  write_threshold(output_, "TolX", c.tol_x, " rad");
  output_ << "Required checks = all of TolE, TolRMSP, TolMaxP, TolErr, TolG, TolX\n";
  output_ << std::flush;
}

void Report::mp2_started(bool ri, bool local) const {
  output_ << "=== " << (ri ? "RI-" : "") << (local ? "DLPNO-" : "") << "MP2 ===\n" << std::flush;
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
  detail::write_timing(output_, "Total job wall time", seconds);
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

}  // namespace tscf::cli
