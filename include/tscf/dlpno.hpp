// Local occupied orbitals and projected atomic orbital (PAO) domains for
// closed-shell local MP2, CCSD and triples. All returned data is caller-owned.
#pragma once

#include "tscf/rhf.hpp"
#include "tscf/grid.hpp"

#include <filesystem>
#include <optional>
#include <utility>
#include <vector>

namespace tscf {

// Shared by all local correlation stages. SCF chooses its own backend.
enum class DlpnoStorageMode { automatic, memory, disk };
// Resident or spilled local CC factors; weak pairs are always compact in RI.
enum class DlpnoCcFactorLayout { automatic, dense, compact };

enum class LocOptimizer { automatic, jacobi, trust_region };

struct DlpnoOptions {
  bool frozen_core = true;
  bool localize = true;  // Foster–Boys, otherwise retain canonical orbitals.
  double loc_tol = 1e-6;  // Maximum Jacobi angle in radians.
  double loc_tol_rel = 1e-8;  // Relative change of centered Boys objective.
  int loc_max_iter = 128;  // Outer steps including verification sweeps.
  double pao_norm_thresh = 1e-10;  // Discard projected norms at or below this.
  // Absolute domain overlap eigenvalue cutoff, bounded below by the
  // eigensolver roundoff scale for each domain.
  double pao_overlap_thresh = 1e-8;
  // Optional orthogonal active-space rotation, applied before any localization.
  std::optional<Matrix> initial_rotation;
  LocOptimizer optimizer = LocOptimizer::automatic;
  // When separating semicore for CC, select entire occupied columns by
  // their projected character before localizing the two blocks. By default
  // the eigenspace of the projected character operator defines the block.
  bool select_semicore_columns = false;
};

struct BoysSweep {
  double objective;  // Sum of squared orbital centroids in bohr².
  double max_angle;  // Largest absolute rotation in this sweep, in radians.
};

struct DlpnoOrbitals {
  double pao_overlap_thresh = 0;  // Copied from preparation for domain selection.
  Eigen::Index frozen = 0;
  Matrix rotation;  // Active canonical occupied -> local occupied.
  Matrix occupied;  // AO rows, active occupied columns.
  Matrix fock;  // Active occupied Fock matrix in hartree.
  std::vector<BoysSweep> sweeps;  // Empty when no rotation search was needed.
  std::vector<Eigen::Index> pao_sources;  // Original AO index of each PAO.
  Matrix paos;  // Normalized PAO columns in retained canonical virtual coordinates.
  // Original RHF column indices for the rows of rotation.
  Eigen::VectorX<Eigen::Index> active_indices;
  // Active occupied indices assigned to the explicit 3s/3p semicore space.
  std::vector<bool> semicore;
};

struct PaoDomain {
  Matrix virtuals;  // Orthonormal RHF virtual rows, domain columns.
  Matrix transform;  // Selected normalized PAOs -> semicanonical orbitals.
  Matrix coefficients;  // AO rows, semicanonical columns.
  Eigen::VectorXd energies;  // Ascending virtual energies in hartree.
};

// Borrows a converged RHF solution for these integrals. Rotates only active
// occupied orbitals and projects AOs into the retained virtual space. Throws
// for invalid inputs, nonfinite results or failure to converge.
DlpnoOrbitals prepare_dlpno_orbitals(const AoIntegrals& integrals,
                                     const RhfResult& reference,
                                     const DlpnoOptions& options = {},
                                     const ProgressCallback& progress = {});

// Builds independent domains in input order using the same reference and
// orbitals as preparation. Each list selects distinct zero-based columns of
// orbitals.paos. Empty or fully discarded domains return zero columns.
// Throws for invalid selections, incompatible dimensions or numerical failure.
std::vector<PaoDomain> semicanonicalize_domains(
    const AoIntegrals& integrals, const RhfResult& reference,
    const DlpnoOrbitals& orbitals, const std::vector<std::vector<Eigen::Index>>& domains);

enum class PnoPreset { loose, normal, tight, very_tight };

// Weak pairs are fixed. Their double amplitudes can be omitted while retaining
// their graph connections, or their MP2 contributions can enter only the energy.
enum class DlpnoWeakPairMode { coupled, zero_doubles, energy_only };

struct DlpnoMp2Options {
  DlpnoOptions orbitals;
  bool retain_all_pnos = true;  // Includes zero occupations.
  double t_cut_pno = 1e-8;
  int min_pnos = 1;  // Positive, capped at the full virtual dimension.
  int max_iterations = 100;
  double energy_convergence = 1e-11;
  double amplitude_convergence = 1e-10;
  int diis_history = 6;  // Zero disables extrapolation.
  double denominator_threshold = 1e-12;
  std::size_t memory_bytes = std::numeric_limits<std::size_t>::max();
  CorrelationIntegralOptions integrals;
  DlpnoStorageMode storage = DlpnoStorageMode::automatic;
  // For standalone MP2. CC jobs use the enclosing CC scratch settings.
  std::filesystem::path scratch_directory = "tmp";
  std::size_t volume_bytes = std::size_t{4} << 30;
  // Zero domain and screening thresholds preserve the full-domain C++ path.
  double t_cut_do = 0, t_cut_mkn = 0, t_cut_do_ij = 0, t_cut_pre = 0;
  double t_cut_do_pre = 0.03;
  bool fine_grid = false;
  std::optional<GridOptions> grid;  // Explicit quadrature overrides fine_grid.
  bool prepare_cc = false;
  PnoPreset preset = PnoPreset::normal;
  double t_cut_pairs_mp2 = 1e-5, t_cut_pairs = 1e-4;
  double coarse_fit_scale = 100;  // Multiplier of TCutMKN in the coarse MP2 screen.
  bool screen_ordered_pairs = false;  // Compare unweighted ordered-pair energies to cutoffs.
  bool classify_coarse_pairs = false;  // Classify strong pairs with the coarse MP2 energy.
  bool report_pairs = false;  // Emit synchronous per-pair diagnostics.
  // Collect per-row worker timings; the CLI enables this with debug.
  bool detailed_profile = false;
  bool semicanonical_singles = false;  // Build an independent T1 basis from diagonal MP2.
  // Overrides 0.03 * TCutPNO for the independent singles space, before semicore scaling.
  std::optional<double> t_cut_pno_singles;
  bool semicanonical_doubles = false;  // Build the CC doubles basis before local MP2 iteration.
  bool semicanonical_mp2 = false;  // Use the projected semicanonical MP2 guess directly.
  DlpnoWeakPairMode weak_pairs = DlpnoWeakPairMode::coupled;
  // Tighten the PNO cutoff for integral-only weak frames, without changing the
  // strong spaces or the semicanonical MP2 energy assigned to weak pairs.
  double weak_integral_pno_scale = 1;
  // Include all occupied indices in CC contractions. With zero_doubles,
  // screened pairs supply integral frames. With energy_only, only strong
  // pairs supply frames, but the occupied sums still cover the full list.
  bool full_occupied_interactions = false;
  // Optional explicit strong-pair set for a verified occupied replay. Uses
  // unique zero-based (i,j), i <= j, and includes every diagonal pair.
  std::optional<std::vector<std::pair<Eigen::Index, Eigen::Index>>> strong_pair_mask;
  bool spin_summed_pno_density = false;  // Use 4T - 2Tᵀ for the MP2 pair density.
  // Scale for CC pairs involving 3d-metal 3s/3p orbitals. One disables
  // semicore selection and separate Boys localization.
  double t_scale_pno_core = 1;

  // Independent singles use a fraction of the effective doubles cutoff
  // unless an explicit cutoff was supplied. Semicore scaling follows.
  double singles_pno_cutoff() const {
    return t_cut_pno_singles.value_or(0.03 * t_cut_pno);
  }

  // Shared T1/T2 diagonal spaces use the tighter singles cutoff.
  double diagonal_pno_cutoff() const {
    return prepare_cc && !semicanonical_doubles ? 0.03 * t_cut_pno : t_cut_pno;
  }

  // Sets the CC pair threshold and derives the distant and coarse pair
  // screens from it. Apply any independent screen overrides afterwards.
  void set_cc_pair_cutoff(double cutoff);
};

// Selects local MP2 domains and PNOs for the configured integral type.
// With prepare_cc, selects semicanonical CC preparation instead. Use the
// enclosing options overload for a CCSD or triples calculation.
void apply_pno_preset(DlpnoMp2Options& options, PnoPreset preset);

// One unique CC input pair, in the retained canonical virtual coordinates.
// Reversing i and j transposes the amplitude matrix.
struct CcPairSpace {
  Eigen::Index i, j;
  bool weak;
  Matrix coefficients, amplitudes, integrals;
  Eigen::VectorXd energies;
  std::size_t id = 0;  // Index within this rebuilt set of CC spaces.
  // Original AO sources, fitting atom indices and common occupied neighbors.
  // All three lists use zero-based indices.
  std::vector<Eigen::Index> paos, fitting_atoms, neighbors;
  double weak_projection = 0;  // Ordered MP2 projection loss assigned to the weak energy.
  bool screened = false;  // Integral-only frame for the full-occupied diagnostic.
};

// The orthonormal semicanonical T1 basis of one active occupied orbital.
struct CcSinglesSpace {
  Matrix coefficients;  // Rows are the retained canonical virtual orbitals.
  Eigen::VectorXd energies;
};

// All energies are correlation contributions in hartree. On iteration
// exhaustion energy and residual describe the last evaluated amplitudes.
struct DlpnoMp2Result {
  double energy = 0;
  double initial_energy = 0;  // Semicanonical estimate before truncation.
  double pno_correction = 0;  // Includes projection loss at CC reconstruction.
  std::optional<double> corrected_energy;  // Available only on convergence.
  bool converged = false;
  int iterations = 0;
  double residual = 0;  // Euclidean norm of the unique-pair Jacobi updates.
  Eigen::Index frozen = 0;
  DlpnoSpace space{};
  LocalDomains domains;
  std::vector<CcPairSpace> cc_pairs;  // Populated on successful CC preparation.
  std::vector<CcSinglesSpace> cc_singles;  // Empty when T1 uses diagonal pair spaces.
  Matrix occupied_fock;  // Active localized occupied block, in hartree.
  Matrix occupied_rotation;  // CC active canonical to localized columns.
  // Original RHF column indices for the rows of occupied_rotation.
  Eigen::VectorX<Eigen::Index> active_indices;
  std::vector<bool> semicore;  // Labels for the columns of occupied_rotation.
};

// Borrows a matching converged RHF reference. Uses the selected correlation
// integrals, local domains and pair screens. Throws on
// invalid input, incomplete PAO span, unsafe denominators, numerical failure
// or insufficient workspace. Empty active spaces converge at zero energy.
DlpnoMp2Result run_dlpno_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                             const DlpnoMp2Options& options = {},
                             const ProgressCallback& progress = {});

// The MP2 subobject owns all shared orbital, integral and memory controls.
struct DlpnoCcsdOptions {
  // Starts with full domains, all PNOs and only strong pairs.
  DlpnoCcsdOptions();
  DlpnoMp2Options mp2;
  // Diagnose the linear T1 part of R1 using mixed singles-space integrals.
  // Each interacting occupied orbital retains its own T1 virtual space.
  bool mixed_singles_integrals = false;
  // Project both legs of the linear R1 interaction through each strong
  // doubles space. Requires independent singles and energy-only weak pairs.
  bool pair_singles_fock = false;
  // With pair_singles_fock, contract the T1-dependent virtual and
  // occupied-virtual Fock blocks in diagonal doubles spaces. The bare
  // singles Fock matrix and T1 denominators retain the independent basis.
  bool diagonal_pair_dressing = false;
  bool freeze_singles = false;  // Hold T1 at zero for a doubles-only diagnostic.
  int max_iterations = 100, diis_history = 6;
  double energy_convergence = 1e-9, r1_convergence = 1e-7, r2_convergence = 1e-7;
  double denominator_threshold = 1e-12;
  std::filesystem::path scratch_directory = "tmp";
  DlpnoCcFactorLayout factor_layout = DlpnoCcFactorLayout::automatic;
  bool force_disk = false;  // Legacy alias, incompatible with mp2.storage == memory.
  // Resolves the legacy flag before starting any calculation.
  DlpnoStorageMode storage_mode() const;
  std::size_t volume_bytes = std::size_t{4} << 30;
};

// Selects semicanonical pair preparation and strong-pair CCSD with independent
// singles. Set the integral type first and apply custom cutoffs afterwards.
void apply_pno_preset(DlpnoCcsdOptions& options, PnoPreset preset);

// Owns the projected starting solution, final singles in the selected T1 spaces, and
// unique final doubles in the same order as mp2.cc_pairs. Energies are Eh.
struct DlpnoCcsdResult {
  DlpnoMp2Result mp2;
  std::vector<Eigen::VectorXd> singles;
  std::vector<Matrix> doubles;
  bool converged = false;
  int iterations = 0;
  double r1_norm = 0, r2_norm = 0;
  double strong_energy = 0, weak_energy = 0;
  // Adds the eliminated, dipole and rebuilt PNO terms from mp2.domains.
  std::optional<double> corrected_energy;
  DlpnoCcsdTiming timing;
};

// Borrows a matching converged RHF reference and runs local MP2 then CCSD.
// Exhaustion returns diagnostics without a final energy. Empty active spaces
// converge at zero. Invalid data, unsafe gaps, budget and I/O errors throw.
DlpnoCcsdResult run_dlpno_ccsd(const AoIntegrals& integrals, const RhfResult& reference,
                              const DlpnoCcsdOptions& options = {},
                              const ProgressCallback& progress = {});

enum class DlpnoTriplesMode { t0, iterative };

// Zero cutoffs keep complete domains, including zero-occupation directions.
// The CC budget, scratch policy and denominator safety floor apply throughout.
struct DlpnoCcsdTOptions {
  DlpnoCcsdOptions ccsd;
  DlpnoTriplesMode mode = DlpnoTriplesMode::iterative;
  double t_cut_tno_pre = 0, t_cut_tno = 0;
  int min_tnos = 9, max_weak_pairs = 3;
  double t_cut_do_pre = 0, t_cut_do = 0, t_cut_mkn_pre = 0, t_cut_mkn = 0;
  double t_cut_triples_weak = 0;
  // Probe a deterministic subset before committing to a full preliminary pass.
  bool auto_triples_pre = true;
  double t_cut_tno_strong_scale = 10, t_cut_tno_weak_scale = 100;
  double f_cut_t = 0, t_cut_iter = 0;
  int max_iterations = 100;
  double energy_convergence = 1e-9, residual_convergence = 1e-7;

  // Returns the effective occupation cutoff for an iterative triple.
  double iterative_tno_cutoff(bool weak) const {
    return t_cut_tno * (weak ? t_cut_tno_weak_scale : t_cut_tno_strong_scale);
  }
};

// Selects CC pair and triples screens for the configured mode and integral
// type. Preserves localization, iteration limits and convergence tolerances.
void apply_pno_preset(DlpnoCcsdTOptions& options, PnoPreset preset);

// Owns the underlying CC solution. Energies are in Eh. The two iteration
// terms share the same domains. Final energies require all stages to converge.
struct DlpnoCcsdTResult {
  DlpnoCcsdResult ccsd;
  double screened_energy = 0, refined_energy = 0;
  double iteration_t0_energy = 0, iteration_energy = 0;
  std::optional<double> triples_energy, corrected_energy;
  bool converged = false;
  int iterations = 0;
  double residual = 0;
  DlpnoTriplesSpace space;
  DlpnoTriplesTiming timing;
};

// Borrows matching AO data and a converged RHF solution. Runs local CCSD
// followed by semicanonical or coupled triples. Exhaustion returns diagnostics
// without final energies. Invalid inputs, budget, numerical and I/O errors throw.
DlpnoCcsdTResult run_dlpno_ccsd_t(const AoIntegrals& ao, const RhfResult& reference,
                                 const DlpnoCcsdTOptions& options = {},
                                 const ProgressCallback& progress = {});

}  // namespace tscf
