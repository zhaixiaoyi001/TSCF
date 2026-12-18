// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Runs closed-shell RHF with a conditioned overlap basis, a SAD
// guess, DIIS and trust-region orbital optimization.

#include "common/workspace.hpp"
#include "tscf/rhf.hpp"
#include "fock.hpp"
#include "residual.hpp"
#include "trah.hpp"

#include "common/array_size.hpp"
#include "common/linalg.hpp"
#include "common/progress_report.hpp"
#include "integrals/integral_memory.hpp"
#include "runtime/execution.hpp"

#include <Eigen/Eigenvalues>
#include <cassert>  // Required by libint2/diis.h.
#include <libint2/basis.h>
#include <libint2/diis.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tscf {

Matrix detail::occupied_residual(const Matrix& F, const Matrix& X, const Matrix& c_occ,
                                 const Matrix& orbitals, Matrix& f_occ) {
  // Coccᵀ S X = Uoccᵀ. Contract through the occupied index to avoid
  // forming the AO commutator and projecting two dense square matrices.
  f_occ.noalias() = X.transpose() * (F * c_occ);
  const Matrix product = f_occ * orbitals.leftCols(c_occ.cols()).transpose();
  return product - product.transpose();
}

namespace {

constexpr unsigned diis_history = 5;

// Rejects invalid controls before allocating the SCF working set.
void validate_options(const RhfOptions& options) {
  if (options.auto_trah_iter < 1 || options.auto_trah_ninter < 2 ||
      !(options.auto_trah_tol > 0) || !std::isfinite(options.auto_trah_tol))
    throw std::invalid_argument("Invalid AutoTRAH settings");
  if (options.max_iterations < 1)
    throw std::invalid_argument("RHF requires a positive iteration limit");
  if (!options.criteria) {
    if (!std::isfinite(options.convergence) || options.convergence <= 0)
      throw std::invalid_argument("RHF requires a finite positive convergence threshold");
    return;
  }
  const auto& c = *options.criteria;
  for (double x : {c.tol_e, c.tol_rms_p, c.tol_max_p, c.tol_err, c.tol_g, c.tol_x})
    if (!(x > 0) || !std::isfinite(x))
      throw std::invalid_argument("RHF thresholds must be finite and positive");
}

// Factors the block-diagonal per-spin SAD as B Bᵀ for RI-JK exchange.
// Fractional occupations enter B through their square roots. This avoids two
// dense AO-square products per auxiliary function on the first iteration.
// Fall back to the density contraction if a block cannot be factored to
// roundoff. As in compute_sad_guess, each atom owns contiguous shells.
Matrix sad_factors(const AoIntegrals& ao, const Matrix& density) {
  const auto& basis = ao.basis();
  const auto& offsets = basis.shell2bf();
  Matrix factors = Matrix::Zero(density.rows(), density.cols());
  Eigen::Index rank = 0;
  for (const auto& shells : basis.atom2shell(ao.molecule().atoms)) {
    const auto first = offsets[shells.front()];
    const Eigen::Index size = offsets[shells.back()] + basis[shells.back()].size() - first;
    const auto block = density.block(first, first, size, size);
    Eigen::SelfAdjointEigenSolver<Matrix> solver(block);
    if (solver.info() != Eigen::Success) return {};
    const auto& values = solver.eigenvalues();
    const double noise = std::numeric_limits<double>::epsilon() * size * values.maxCoeff();
    if (values.minCoeff() < -noise) return {};
    const Eigen::Index count = (values.array() > noise).count();
    factors.block(first, rank, size, count) =
        solver.eigenvectors().rightCols(count) * values.tail(count).cwiseSqrt().asDiagonal();
    rank += count;
  }
  factors.conservativeResize(Eigen::NoChange, rank);
  return factors;
}

// Measures the gradient of the current determinant and the proposed DIIS
// step. Both MO frames are expressed in the retained orthonormal basis X.
// The initial SAD density has no such frame, so call only from step two.
void orbital_changes(const Matrix& f_occ, const Matrix& current,
                     const Eigen::MatrixXd& next, Eigen::Index occupied,
                     ScfChanges& changes, double& norm) {
  const auto virtuals = current.cols() - occupied;
  if (!occupied || !virtuals) return;
  const auto virt = current.rightCols(virtuals);
  {
    // For real closed-shell orbital rotations dE/dx_ai = 4 F_ai. Use the
    // physical Fock operator before DIIS and the orbitals that generated D.
    const Matrix gradient = virt.transpose() * f_occ;
    if (!gradient.allFinite()) throw std::runtime_error("Nonfinite RHF orbital gradient");
    norm = 4 * gradient.norm();
    changes.orbital_gradient = 4 * gradient.cwiseAbs().maxCoeff();
  }

  // The singular values of V_old^T O_new are the sines of the principal
  // angles. This avoids loss of precision from acos near zero rotation and
  // ignores sign changes and rotations internal to either orbital space.
  const Matrix mix = virt.transpose() * next.leftCols(occupied);
  Matrix gram;
  if (occupied <= virtuals)
    gram.noalias() = mix.transpose() * mix;
  else
    gram.noalias() = mix * mix.transpose();
  Eigen::SelfAdjointEigenSolver<Matrix> angles(gram, Eigen::EigenvaluesOnly);
  if (angles.info() != Eigen::Success || !angles.eigenvalues().allFinite())
    throw std::runtime_error("Could not determine RHF orbital rotation");
  const double sin2 = std::clamp(angles.eigenvalues().maxCoeff(), 0.0, 1.0);
  changes.orbital_rotation = std::asin(std::sqrt(sin2));
}

}  // namespace

bool detail::meets_criteria(const ScfCriteria& c, const ScfChanges& d) {
  for (double x : {d.energy, d.rms_density, d.max_density, d.diis_error,
                   d.orbital_gradient, d.orbital_rotation})
    if (!std::isfinite(x)) throw std::runtime_error("Nonfinite RHF convergence diagnostic");
  return d.energy < c.tol_e && d.rms_density < c.tol_rms_p && d.max_density < c.tol_max_p &&
         d.diis_error < c.tol_err && d.orbital_gradient < c.tol_g && d.orbital_rotation < c.tol_x;
}

namespace {
// Estimates RHF storage using the full AO dimension as an upper bound on the
// conditioned rank. The AO matrices and screening data are tracked separately.
std::size_t rhf_workspace_bytes(const AoIntegrals& integrals, const RhfOptions& options) {
  using detail::checked_product;
  using detail::checked_sum;
  const std::size_t ao = integrals.overlap().rows();
  const auto square = detail::matrix_bytes(ao, ao);
  const auto vectors = detail::array_bytes<double>(checked_product(5, ao));
  const auto conditioning = checked_sum(checked_product(8, square), vectors);
  const auto sad = checked_sum(checked_product(2, square), detail::sad_workspace_bytes(integrals));

  // X, D, the density increment, F, the previous orbital frame and its
  // occupied AO block, plus pairs of Fock and residual matrices in DIIS.
  const auto history = std::min<unsigned>(diis_history, options.max_iterations);
  const auto persistent = checked_product(6 + 2 * history, square);
  const auto shells = integrals.basis().size();
  // The fitted builder budgets its own worker matrices (including direct K).
  const int direct_workers = options.integrals.mode == ScfIntegralMode::four_center
                                 ? integrals.threads() : 0;
  const auto fock = checked_sum(checked_product(direct_workers + 1, square),
                               detail::matrix_bytes(shells, shells));
  // The orbital diagnostics also need temporary occupied blocks and a
  // small Gram eigensolve, bounded by two additional AO matrices.
  const auto diagonalization = checked_sum(checked_product(7, square), vectors);
  const auto diis = checked_sum(persistent, std::max(fock, diagonalization));
  // Davidson stores 20 directions and images of size ov <= n²/4.
  // Also reserve trial and accepted states, response and rotation temporaries.
  const auto trah = options.optimizer == ScfOptimizer::diis ? 0 :
      checked_sum(checked_product(32, square), fock);
  const auto trend = detail::array_bytes<double>(
      std::min(options.max_iterations, std::max(10, options.auto_trah_ninter)));
  return checked_sum(std::max({conditioning, sad, diis, trah}), trend);
}

}  // namespace

RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options,
                  const ProgressCallback& progress) {
  if (integrals.molecule().multiplicity != 1 || integrals.electron_count() % 2 != 0)
    throw std::invalid_argument("RHF requires a positive even electron count and singlet multiplicity");
  validate_options(options);

  const auto mode = options.integrals.mode;
  const bool full_occupied = mode == ScfIntegralMode::ri_jk;
  const auto base = rhf_workspace_bytes(integrals, options);
  if (options.memory_bytes < base)
    detail::insufficient_memory(mode == ScfIntegralMode::four_center ? "RHF" : "SCF RI",
        integrals.threads(), options.memory_bytes, base, "memory", "RHF matrices and optimizer workspace");
  if (progress && mode == ScfIntegralMode::four_center)
    progress(MemoryEstimate{MemoryStage::rhf, integrals.retained_memory_bytes(), base});
  const detail::ScopedThreads scope(integrals.threads());
  const Matrix& S = integrals.overlap();
  const Matrix& H = integrals.core_hamiltonian();
  const double enuc = integrals.nuclear_repulsion();
  constexpr double epsilon = std::numeric_limits<double>::epsilon();
  RhfResult result;
  result.integral_mode = mode;
  result.occupied = integrals.electron_count() / 2;
  auto [X, overlap] =
      detail::conditioning_orthogonalizer(S, options.orthogonalization, result.occupied);
  const bool reduced = X.cols() < S.rows();
  Matrix previous_orbitals;
  // Screen direct J/K (only K for RI-J) using the spectrum before truncation.
  // A failed full eigensolve leaves the minimum unknown even after pivoting.
  if (mode != ScfIntegralMode::ri_jk && overlap.diff_s_thresh > 0 &&
      (!std::isfinite(overlap.minimum) || overlap.minimum < overlap.diff_s_thresh))
    overlap.fock_precision_cap = 1e-12;
  if (progress) progress(overlap);
  const double precision_limit = std::min(1e-3 / overlap.conditioned_number,
                                          overlap.fock_precision_cap.value_or(1e-7));

  detail::RhfFock builder(integrals, options, base, progress);
  Matrix current_occupied;
  if (progress) progress(ScfStage::sad_started);
  Matrix D = integrals.sad_guess(progress);
  if (progress) progress(ScfStage::sad_completed);
  if (full_occupied) current_occupied = sad_factors(integrals, D);
  Matrix D_diff = D;
  Matrix F = H;
  auto diis = std::make_unique<libint2::DIIS<Matrix>>(3, diis_history);
  detail::Trend trend;
  const auto n2 = X.cols() * X.cols();
  bool reset_incremental = false;
  bool incremental_started = false;
  double next_reset_threshold = 0.0;
  int last_reset_iteration = 0;
  double rms_error = 1.0;
  double ehf = 0.0;

  while (result.iterations < options.max_iterations) {
    const auto start = std::chrono::steady_clock::now();
    const int iter = ++result.iterations;
    if (iter == 2 && options.optimizer == ScfOptimizer::trah) {
      ScfIteration entry{};
      entry.iteration = iter;
      entry.fock_builds = 1;
      entry.trah_reason = "requested";
      if (options.criteria) {
        entry.changes.emplace();
        entry.changes->rms_density = 2 * D_diff.norm() / D.rows();
        entry.changes->max_density = 2 * D_diff.cwiseAbs().maxCoeff();
      }
      entry.energy = ehf + enuc;
      diis.reset();
      D.resize(0, 0);
      D_diff.resize(0, 0);
      F.resize(0, 0);
      current_occupied.resize(0, 0);
      return detail::run_trah(integrals, options, builder, X, std::move(previous_orbitals),
                              std::move(result), entry, progress, precision_limit);
    }
    const double last_energy = ehf;
    // Capture the spin-summed ΔP = 2ΔD before a full Fock build resets D_diff.
    ScfChanges changes;
    if (options.criteria && iter > 1) {
      changes.rms_density = 2 * D_diff.norm() / D.rows();
      changes.max_density = 2 * D_diff.cwiseAbs().maxCoeff();
    }
    // Near convergence, apply 2J - K to the density change. Periodic full
    // rebuilds limit the accumulation of integral screening errors. RI-JK
    // always uses the full occupied space since a density change can be indefinite.
    if (!full_occupied && !incremental_started && rms_error < 1e-5) {
      incremental_started = true;
      reset_incremental = false;
      last_reset_iteration = iter - 1;
      next_reset_threshold = rms_error / 10.0;
      if (progress) progress(ScfStage::incremental_fock_started);
    }
    if (reset_incremental || !incremental_started) {
      F = H;
      if (!full_occupied) D_diff = D;
    }
    if (reset_incremental && incremental_started) {
      reset_incremental = false;
      last_reset_iteration = iter;
      next_reset_threshold = rms_error / 10.0;
      if (progress) progress(ScfStage::incremental_fock_reset);
    }

    const double precision = std::min(precision_limit,
                                      std::max(rms_error / 1e4, epsilon));
    F += builder.contribution(full_occupied ? D : D_diff, current_occupied, precision, progress);
    // D is per spin, so the electronic energy contracts D with H + F.
    ehf = D.cwiseProduct(H + F).sum();
    const double energy_change = ehf == 0.0 ? std::abs(last_energy)
                                             : std::abs((ehf - last_energy) / ehf);
    Matrix commutator, f_occ;
    if (reduced && iter > 1) {
      commutator = detail::occupied_residual(F, X, current_occupied, previous_orbitals, f_occ);
    } else {
      // SAD may have fractional occupations outside the retained space.
      // Full-rank DIIS always uses the original AO residual.
      const Matrix FDS = F * D * S;
      commutator = FDS - FDS.transpose();
      if (reduced) commutator = (X.transpose() * commutator * X).eval();
    }
    rms_error = commutator.norm() / n2;
    if (!std::isfinite(ehf) || !std::isfinite(energy_change) || !std::isfinite(rms_error))
      throw std::runtime_error("RHF produced a non-finite energy or convergence residual");
    if (rms_error < next_reset_threshold || iter - last_reset_iteration >= 8)
      reset_incremental = true;

    // Extrapolate a copy for diagonalization. The next incremental build
    // must start from the Fock matrix that corresponds to D.
    Matrix extrapolated = F;
    ScfIteration step{iter, ehf + enuc, energy_change, rms_error, 0, {}};
    step.fock_builds = iter;
    const bool automatic = options.optimizer == ScfOptimizer::automatic;
    try {
      diis->extrapolate(extrapolated, commutator);
      if (!extrapolated.allFinite()) throw std::domain_error("Nonfinite DIIS extrapolation");
    } catch (const std::domain_error&) {
      if (!automatic || iter == 1) throw;
      step.trah_reason = "DIIS failure";
      extrapolated = F;
    }
    Eigen::SelfAdjointEigenSolver<Matrix> solver(X.transpose() * extrapolated * X);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Could not diagonalize the RHF Fock matrix");
    changes.diis_error = 2 * commutator.cwiseAbs().maxCoeff();
    if (iter > 1) {
      changes.energy = std::abs(ehf - last_energy);
      if (!reduced && result.occupied < X.cols()) {
        const Matrix c_occ = X * previous_orbitals.leftCols(result.occupied);
        f_occ.noalias() = X.transpose() * (F * c_occ);
      }
      orbital_changes(f_occ, previous_orbitals, solver.eigenvectors(), result.occupied,
                      changes, step.gradient_norm);
    }
    const bool converged = options.criteria
        ? iter > 1 && detail::meets_criteria(*options.criteria, changes)
        : energy_change <= options.convergence && rms_error <= options.convergence;
    if (options.criteria) step.changes = changes;
    if (iter > 1) {
      const auto reason = trend.observe(step, options);
      if (automatic && step.trah_reason.empty()) step.trah_reason = reason;
    }
    if (converged || iter == options.max_iterations) step.trah_reason = {};
    if (!step.trah_reason.empty()) {
      diis.reset();
      D.resize(0, 0);
      if (!full_occupied) F.resize(0, 0);
      D_diff.resize(0, 0);
      current_occupied.resize(0, 0);
      extrapolated.resize(0, 0);
      commutator.resize(0, 0);
      f_occ.resize(0, 0);
      step.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      return detail::run_trah(integrals, options, builder, X, std::move(previous_orbitals),
                              std::move(result), step, progress, precision_limit, std::move(F));
    }
    // The occupied projection and DIIS inputs are no longer needed while
    // constructing the new density and final MO coefficients.
    f_occ.resize(0, 0);
    commutator.resize(0, 0);
    extrapolated.resize(0, 0);
    const bool final_iteration = converged || iter == options.max_iterations;
    // Density construction needs only occupied orbitals. Return the complete
    // retained space from the last diagonalization, including at the iteration cap.
    const Eigen::Index columns = final_iteration ? X.cols() : result.occupied;
    Matrix coefficients = X * solver.eigenvectors().leftCols(columns);
    const auto occupied = coefficients.leftCols(result.occupied);
    Matrix density = occupied * occupied.transpose();
    D_diff = density - D;
    D.swap(density);
    if (!final_iteration) {
      if (full_occupied || reduced) current_occupied.swap(coefficients);
      previous_orbitals = solver.eigenvectors();
    }

    result.energy = ehf + enuc;
    if (progress) {
      const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
      step.elapsed_seconds = elapsed.count();
      progress(step);
    }
    if (final_iteration) {
      result.orbital_energies = solver.eigenvalues();
      result.coefficients = std::move(coefficients);
      result.converged = converged;
      break;
    }
  }

  if (progress) progress(builder.timing());
  result.density = std::move(D);
  return result;
}

RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options, std::ostream* log) {
  return run_rhf(integrals, options, detail::stream_progress(log));
}

}  // namespace tscf
