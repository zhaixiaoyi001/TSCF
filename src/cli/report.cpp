// Writes terminal reports for single-point jobs.

#include "report.hpp"
#include "input.hpp"

#include "common/progress_report.hpp"

#include <algorithm>
#include <iomanip>
#include <ostream>

namespace tscf::cli {
namespace {

// Names the base preset before individual domain and screening overrides.
std::string_view pno_name(PnoPreset preset) {
  switch (preset) {
    case PnoPreset::loose: return "LoosePNO";
    case PnoPreset::normal: return "NormalPNO";
    case PnoPreset::tight: return "TightPNO";
    case PnoPreset::very_tight: return "VeryTightPNO";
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

ProgressCallback Report::progress_callback(const Job& job) const {
  if (job.local_triples && !job.debug) return detail::local_triples_progress(output_);
  return detail::stream_progress(&output_, job.debug);
}

void Report::usage(std::string_view program) const {
  output_ << "Usage: " << program << " job.inp\n\n"
          << "Start with ! METHOD BASIS (either order) or ! METHOD with a %basis block.\n"
          << "Add debug anywhere on the ! line for detailed integral, grid and local task diagnostics.\n"
          << "Then give %np N, %mem NMB or NGB,\n"
          << "and two integers for charge and multiplicity. End with coordinates in\n"
          << "angstrom, enclosed by two standalone %xyz lines.\n\n"
          << "Methods: HF (RHF), MP2, RI-MP2, DLPNO-MP2, RI-DLPNO-MP2, CCSD, CCSD(T),\n"
          << "         DLPNO-CCSD, RI-DLPNO-CCSD, DLPNO-CCSD(T0), RI-DLPNO-CCSD(T0),\n"
          << "         DLPNO-CCSD(T), RI-DLPNO-CCSD(T).\n"
          << "SCF defaults to four-center. Add RI-J with /J or RI-JK with /JK, e.g.\n"
          << "! HF RI-J def2-SVP def2/J or ! RI-MP2 RI-JK cc-pVDZ cc-pVDZ/JK cc-pVDZ/C\n"
          << "RI correlation methods require a separate /C basis. Auxiliary keywords\n"
          << "are NewAuxJGTO, NewAuxJKGTO and NewAuxCGTO. In %basis, write one\n"
          << "KEYWORD ELEMENT NAME per line without 'end'. On a coordinate line,\n"
          << "append KEYWORD NAME end for each atom-specific override.\n"
          << "%SCF accepts Optimizer Auto, DIIS or TRAH and AutoTRAHIter, AutoTRAHNInter, AutoTRAHTol.\n"
          << "HF defaults to NormalSCF, post-HF to VeryTightSCF (MaxIter 125).\n"
          << "SCF requires TolE, TolRMSP, TolMaxP, TolErr, TolG and TolX (ConvCheckMode 0).\n"
          << "%SCF Orthogonalization Auto|Symmetric|Canonical|PartialCholesky end\n"
          << "Auto uses Canonical below the overlap cutoff (SThreshold 1e-7 by default),\n"
          << "including zero eigenvalues, and Symmetric otherwise. Check reaction energies\n"
          << "with tighter cutoffs, especially after automatic PartialCholesky fallback.\n"
          << "%SCF DiffSThresh 1e-6 end caps direct Fock screening at 1e-12 below this\n"
          << "overlap eigenvalue. Set DiffSThresh -1 to disable the cap.\n"
          << "Local methods accept %DLPNO with LoosePNO, NormalPNO, TightPNO or VeryTightPNO.\n"
          << "MaxIter limits standalone local MP2 iterations.\n"
          << "Local CC accepts TCutPairs, TCutPairsMP2, CCMaxIter,\n"
          << "CCEnergyTol, CCR1Tol and CCR2Tol in %DLPNO. TCutMKN requires RI.\n"
          << "CCFactorLayout Auto|Dense|Compact selects RI local CC strong-pair factors.\n"
          << "Before the coordinates, optional blocks end with %end.\n"
          << "For orbital bases in %basis, write one comma-separated element list\n"
          << "and one basis name per line. Cover every element in the geometry.\n"
          << "Put %mp2 on its own line, followed by full or frozen-core (default)\n"
          << "and optionally natural-orbitals. For all CC methods, the %ccsd block\n"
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
          << "\nConvCheckMode = 0\nOptimizer = " << (options.optimizer == ScfOptimizer::automatic ? "Auto" :
                                   options.optimizer == ScfOptimizer::diis ? "DIIS" : "TRAH")
          << "\n";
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

void Report::local_cc_started(const Job& job) const {
  const auto& t = job.local;
  const bool triples = job.local_triples;
  const auto& cc = t.ccsd;
  const bool iterative = t.mode == DlpnoTriplesMode::iterative;
  const auto& m = cc.mp2;
  const auto flags = output_.flags();
  output_ << "=== " << (m.integrals.ri ? "RI-" : "") << "DLPNO-CCSD"
          << (triples ? (iterative ? "(T)" : "(T0)") : "") << " ===\n"
          << "Core mode = " << (m.orbitals.frozen_core ? "Frozen core" : "Full")
          << std::defaultfloat << ", PNO base preset = " << pno_name(m.preset)
          << "\nCCSD model = semicanonical MP2, energy-only weak pairs"
          << "\nStrong-pair Fock with diagonal pair dressing, TCutPNOSingles = "
          << m.singles_pno_cutoff()
          << "\nTScalePNOCore = " << m.t_scale_pno_core
          << ", semicore TCutPNO = " << m.t_scale_pno_core * m.t_cut_pno
          << ", semicore TCutPNOSingles = " << m.t_scale_pno_core * m.singles_pno_cutoff()
          << "\nCCMaxIter = " << cc.max_iterations << ", CCEnergyTol = " << cc.energy_convergence
          << ", CCR1Tol = " << cc.r1_convergence << ", CCR2Tol = " << cc.r2_convergence
          << "\nCCFactorLayout = " << (cc.factor_layout == DlpnoCcFactorLayout::automatic ? "Auto" :
              cc.factor_layout == DlpnoCcFactorLayout::dense ? "Dense" : "Compact") << '\n';
  if (triples && !job.debug) {
    output_ << "TCutPairs = " << m.t_cut_pairs << ", TCutPNO = " << m.t_cut_pno
            << ", TCutTNO = " << t.t_cut_tno << '\n';
    if (iterative)
      output_ << "Iterative TNO cutoffs (strong / weak) = " << t.iterative_tno_cutoff(false)
              << " / " << t.iterative_tno_cutoff(true)
              << "\nTriplesEnergyTol = " << t.energy_convergence
              << ", TriplesResidualTol = " << t.residual_convergence << '\n';
    output_ << "\n=== Local orbitals and PNO-MP2 ===\n" << std::flush;
    output_.flags(flags);
    return;
  }
  output_ << "Localize = " << m.orbitals.localize << ", FineGrid = " << m.fine_grid << '\n'
          << "LocTol = " << m.orbitals.loc_tol
          << ", LocTolRel = " << m.orbitals.loc_tol_rel << ", LocMaxIter = " << m.orbitals.loc_max_iter
          << "\nStorage = " << (cc.storage_mode() == DlpnoStorageMode::automatic ? "Auto" :
              cc.storage_mode() == DlpnoStorageMode::disk ? "Disk" : "Memory")
          << ", LocOptimizer = " << (m.orbitals.optimizer == LocOptimizer::automatic ? "Auto" :
              m.orbitals.optimizer == LocOptimizer::jacobi ? "Jacobi" : "TrustRegion")
          << "\nPAONormThresh = " << m.orbitals.pao_norm_thresh
          << ", PAOOverlapThresh = " << m.orbitals.pao_overlap_thresh
          << "\nTCutPairs = " << m.t_cut_pairs
          << ", TCutPairsMP2 = " << m.t_cut_pairs_mp2 << ", TCutPNO = " << m.t_cut_pno
          << ", diagonal TCutPNO = " << m.diagonal_pno_cutoff()
          << ", TCutDO = " << m.t_cut_do;
  if (m.integrals.ri) output_ << ", TCutMKN = " << m.t_cut_mkn;
  output_ << "\nTCutDOij = " << m.t_cut_do_ij << ", TCutPre = " << m.t_cut_pre
          << ", TCutDOPre = " << m.t_cut_do_pre << '\n';
  if (triples) {
    output_ << "TCutTNOPre = " << t.t_cut_tno_pre << ", TCutTNO = " << t.t_cut_tno
            << ", MinTNOs = " << t.min_tnos << ", TriplesMaxWeakPairs = " << t.max_weak_pairs
            << "\nTCutDOTriplesPre = " << t.t_cut_do_pre << ", TCutDOTriples = " << t.t_cut_do;
    if (m.integrals.ri)
      output_ << ", TCutMKNTriplesPre = " << t.t_cut_mkn_pre << ", TCutMKNTriples = " << t.t_cut_mkn;
    output_ << "\nTCutTriplesWeak = " << t.t_cut_triples_weak
            << ", AutoTriplesPre = " << t.auto_triples_pre << '\n';
    if (iterative)
      output_ << "TCutTNOStrongScale = " << t.t_cut_tno_strong_scale
              << ", TCutTNOWeakScale = " << t.t_cut_tno_weak_scale
              << ", FCutT = " << t.f_cut_t << ", TCutIter = " << t.t_cut_iter
              << "\nIterative TNO cutoffs (strong / weak) = " << t.iterative_tno_cutoff(false)
              << " / " << t.iterative_tno_cutoff(true)
              << "\nTriplesMaxIter = " << t.max_iterations
              << ", TriplesEnergyTol = " << t.energy_convergence
              << ", TriplesResidualTol = " << t.residual_convergence << '\n';
  }
  output_ << std::flush;
  output_.flags(flags);
}

void Report::local_cc_result(const RhfResult& hf, const DlpnoCcsdTResult& t, const Job& job) const {
  const bool triples = job.local_triples;
  const auto mode = job.local.mode;
  const auto& r = t.ccsd;
  const bool compact = triples && !job.debug;
  if (compact) output_ << "\n=== Energy summary (hartree) ===\n";
  output_ << "** Frozen occupied orbitals = " << r.mp2.frozen << '\n';
  if (compact) {
    output_ << "** Hartree-Fock reference = " << hf.energy << '\n';
  } else {
    const auto& d = r.mp2.domains;
    output_ << "** Strong pair energy = " << r.strong_energy << '\n'
            << "** Weak pair energy = " << r.weak_energy << '\n'
            << "** Eliminated pair energy = " << d.eliminated_energy << '\n'
            << "** Dipole correction = " << d.dipole_energy << '\n'
            << "** PNO correction = " << d.pno_correction << '\n';
  }
  output_ << "** DLPNO-CCSD correlation energy = " << r.corrected_energy.value() << '\n';
  if (triples) {
    const bool iterative = mode == DlpnoTriplesMode::iterative;
    if (job.debug) {
      output_ << "** Screened (T0) = " << t.screened_energy << '\n'
              << "** Refined (T0) = " << t.refined_energy << '\n';
      if (iterative)
        output_ << "** Iteration-space (T0) = " << t.iteration_t0_energy << '\n'
                << "** Iteration-space (T) = " << t.iteration_energy << '\n';
    }
    const auto* suffix = iterative ? "(T)" : "(T0)";
    output_ << "** " << suffix << " correction = " << t.triples_energy.value() << '\n'
            << "** DLPNO-CCSD" << suffix << " correlation energy = "
            << t.corrected_energy.value() << '\n';
  }
  output_ << "** Total energy = " << hf.energy +
      (triples ? t.corrected_energy.value() : r.corrected_energy.value()) << '\n';
  if (compact) output_ << '\n';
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

void Report::timing_summary(const JobTimes& times, double seconds) const {
  output_ << "\n=== Timing summary (wall time) ===\n";
  for (const auto& [name, duration] : times) {
    detail::write_timing(output_, name, duration);
    seconds -= duration;
  }
  detail::write_timing(output_, "Other overhead", std::max(0., seconds));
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
