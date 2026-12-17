// CLI text reporting for job input, progress, energies, timings, and errors.
#pragma once

#include "tscf/ccsd.hpp"
#include "tscf/mp2.hpp"
#include "tscf/dlpno.hpp"

#include <iosfwd>
#include <vector>
#include <utility>
#include <string_view>

namespace tscf::cli {

// Disjoint wall intervals, in chronological order, for the final summary.
using JobTimes = std::vector<std::pair<std::string_view, double>>;

// Writes report sections to a stream owned by the caller.
class Report {
 public:
  // Borrows `output` for the lifetime of this report.
  explicit Report(std::ostream& output) : output_(output) {}

  // Borrows the output stream. Enable debug for per-domain diagnostics.
  ProgressCallback progress_callback(bool debug) const;

  // Writes the command syntax and supported input directives.
  void usage(std::string_view program) const;
  // Reports and flushes the requested CPU thread count and applied byte limit.
  void resources(int threads, std::size_t memory_limit) const;
  // Reports the AO count once the basis has been prepared.
  void basis_functions(std::size_t count) const;
  // Reports explicit electrons, ECP core counts, and nuclear repulsion.
  void molecule(const AoIntegrals& integrals) const;
  // Echoes the original input text as its own report section.
  void input_file(std::string_view text) const;
  // Reports the base preset and effective CLI thresholds after all overrides.
  void rhf_started(const RhfOptions& options, std::string_view preset) const;
  // Writes and flushes the MP2 section heading.
  void mp2_started(bool ri, bool local) const;
  // Writes the requested coupled cluster heading and convergence thresholds.
  void ccsd_started(const CcsdOptions& options, bool with_triples) const;
  // Reports effective pair selection and convergence controls.
  void local_cc_started(const DlpnoCcsdTOptions& options, bool triples) const;
  // Prints CC and optional triples contributions and a single final total.
  void local_cc_result(const RhfResult& hf, const DlpnoCcsdTResult& result, bool triples,
                       DlpnoTriplesMode mode) const;
  // Reports the RHF total energy in hartree.
  void rhf_result(const RhfResult& result) const;
  // Reports the MP2 correlation and total energies and any skip reason.
  void mp2_result(const RhfResult& hf, const Mp2Result& mp2, bool frozen_core) const;
  // Reports the CCSD orbital counts, correlation energy, and total energy.
  void ccsd_result(const RhfResult& hf, const CcsdResult& ccsd, bool frozen_core) const;
  // Reports the CCSD(T) energy components. Requires a
  // present triples correction.
  void ccsd_t_result(const RhfResult& hf, const CcsdTResult& ccsd_t, bool frozen_core) const;
  // Confirms where the RHF orbital file was written.
  void hf_orbitals_written(std::string_view filename) const;
  // Confirms where the MP2 natural orbital file was written.
  void mp2_natural_orbitals_written(std::string_view filename) const;
  // Lists completed phases, with unassigned work in a separate row.
  void timing_summary(const JobTimes& times, double seconds) const;
  // Reports elapsed wall time for the whole job in seconds.
  void job_wall_time(double seconds) const;

  // Reports that RHF exhausted its iteration budget.
  void rhf_not_converged(int iterations) const;
  // Reports that CCSD exhausted its iteration budget.
  void ccsd_not_converged(int iterations) const;
  // Explains why a skipped MP2 calculation cannot supply natural orbitals.
  void mp2_natural_orbitals_skipped(Mp2SkipReason reason) const;
  // Reports a memory allocation failure in the CLI job.
  void memory_error() const;
  // Reports an exception that supplied no recognized diagnostic.
  void unknown_error() const;
  // Writes a supplied diagnostic as a single report entry.
  void error(std::string_view message) const;

 private:
  std::ostream& output_;
};

}  // namespace tscf::cli
