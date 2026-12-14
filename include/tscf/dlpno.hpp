// Local occupied orbitals and projected atomic orbital (PAO) domains for
// closed-shell local PNO-MP2. All returned data is caller-owned.
#pragma once

#include "tscf/rhf.hpp"

#include <optional>
#include <vector>

namespace tscf {

struct DlpnoOptions {
  bool frozen_core = true;
  bool localize = true;  // Foster–Boys, otherwise retain canonical orbitals.
  double loc_tol = 1e-6;  // Maximum Jacobi angle in radians.
  double loc_tol_rel = 1e-8;  // Relative change of centered Boys objective.
  int loc_max_iter = 128;  // Complete sweeps.
  double pao_norm_thresh = 1e-10;  // Discard projected norms at or below this.
  // Absolute domain overlap eigenvalue cutoff, bounded below by the
  // eigensolver roundoff scale for each domain.
  double pao_overlap_thresh = 1e-8;
  // Optional orthogonal active-space rotation, applied before any localization.
  std::optional<Matrix> initial_rotation;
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
                                     const DlpnoOptions& options = {});

// Builds independent domains in input order using the same reference and
// orbitals as preparation. Each list selects distinct zero-based columns of
// orbitals.paos. Empty or fully discarded domains return zero columns.
// Throws for invalid selections, incompatible dimensions or numerical failure.
std::vector<PaoDomain> semicanonicalize_domains(
    const AoIntegrals& integrals, const RhfResult& reference,
    const DlpnoOrbitals& orbitals, const std::vector<std::vector<Eigen::Index>>& domains);

enum class PnoPreset { loose, normal, tight };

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
  // Zero domain and screening thresholds preserve the full-domain C++ path.
  double t_cut_do = 0, t_cut_mkn = 0, t_cut_do_ij = 0, t_cut_pre = 0;
  double t_cut_do_pre = 0.03;
  bool fine_grid = false;
  bool prepare_cc = false;
  PnoPreset preset = PnoPreset::normal;
  double t_cut_pairs_mp2 = 1e-6, t_cut_pairs = 1e-4;
};

// Applies the selected MP2 or CC preset without changing localization or
// independent screening controls. Enables physical domain and PNO selection.
void apply_pno_preset(DlpnoMp2Options& options, PnoPreset preset);

// One unique CC input pair, in the retained canonical virtual coordinates.
// Reversing i and j transposes the amplitude matrix.
struct CcPairSpace {
  Eigen::Index i, j;
  bool weak;
  Matrix coefficients, amplitudes, integrals;
  Eigen::VectorXd energies;
};

// All energies are correlation contributions in hartree. On iteration
// exhaustion energy and residual describe the last evaluated amplitudes.
struct DlpnoMp2Result {
  double energy = 0;
  double initial_energy = 0;  // Semicanonical estimate before truncation.
  double pno_correction = 0;  // Initial energy minus its projected value.
  std::optional<double> corrected_energy;  // Available only on convergence.
  bool converged = false;
  int iterations = 0;
  double residual = 0;  // Euclidean norm of the unique-pair Jacobi updates.
  Eigen::Index frozen = 0;
  DlpnoSpace space{};
  LocalDomains domains;
  std::vector<CcPairSpace> cc_pairs;  // Populated on successful CC preparation.
  Matrix occupied_rotation;  // CC active canonical to localized columns.
};

// Borrows a matching converged RHF reference. Uses the selected correlation
// integrals, local domains and pair screens. Throws on
// invalid input, incomplete PAO span, unsafe denominators, numerical failure
// or insufficient workspace. Empty active spaces converge at zero energy.
DlpnoMp2Result run_dlpno_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                             const DlpnoMp2Options& options = {},
                             const ProgressCallback& progress = {});

}  // namespace tscf
