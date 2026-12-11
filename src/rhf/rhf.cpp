// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Runs closed-shell RHF with a conditioned overlap basis, a SAD
// guess, and DIIS.

#include "tscf/rhf.hpp"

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
namespace {

constexpr unsigned diis_history = 5;

// Estimates RHF storage using the full AO dimension as an upper bound on the
// conditioned rank. The AO matrices and screening data are tracked separately.
std::size_t rhf_workspace_bytes(const AoIntegrals& integrals, const RhfOptions& options) {
  using detail::checked_product;
  using detail::checked_sum;
  const std::size_t ao = integrals.overlap().rows();
  const auto square = detail::matrix_bytes(ao, ao);
  const auto vectors = detail::array_bytes<double>(checked_product(5, ao));
  const auto conditioning = checked_sum(checked_product(6, square), vectors);
  const auto sad = checked_sum(checked_product(2, square), detail::sad_workspace_bytes(integrals));

  // Allow for the overlap transforms, densities, Fock, and final coefficients,
  // along with pairs of Fock and residual matrices held by DIIS.
  const auto history = std::min<unsigned>(diis_history, options.max_iterations);
  const auto persistent = checked_product(6 + 2 * history, square);
  const auto shells = integrals.basis().size();
  const auto fock = checked_sum(checked_product(integrals.threads() + 1, square),
                               detail::matrix_bytes(shells, shells));
  const auto diagonalization = checked_sum(checked_product(5, square), vectors);
  return std::max({conditioning, sad, checked_sum(persistent, std::max(fock, diagonalization))});
}

}  // namespace

RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options,
                  const ProgressCallback& progress) {
  if (integrals.molecule().multiplicity != 1 || integrals.electron_count() % 2 != 0)
    throw std::invalid_argument("RHF requires a positive even electron count and singlet multiplicity");
  if (options.max_iterations < 1 || !std::isfinite(options.convergence) ||
      options.convergence <= 0.0)
    throw std::invalid_argument("RHF requires positive iteration and convergence limits");

  if (progress) progress(MemoryEstimate{MemoryStage::rhf, integrals.retained_memory_bytes(),
                                        rhf_workspace_bytes(integrals, options)});
  const detail::ScopedThreads scope(integrals.threads());
  const Matrix& S = integrals.overlap();
  const Matrix& H = integrals.core_hamiltonian();
  const double enuc = integrals.nuclear_repulsion();
  constexpr double epsilon = std::numeric_limits<double>::epsilon();
  const auto [X, Xinv, conditioned_overlap] =
      detail::conditioning_orthogonalizer(S, 1.0 / epsilon, progress);
  RhfResult result;
  result.occupied = integrals.electron_count() / 2;
  if (result.occupied > X.cols())
    throw std::invalid_argument("Orbital basis cannot accommodate " +
                                std::to_string(result.occupied) + " occupied orbitals");

  if (progress) progress(ScfStage::sad_started);
  Matrix D = integrals.sad_guess(progress);
  if (progress) progress(ScfStage::sad_completed);
  Matrix D_diff = D;
  Matrix F = H;
  libint2::DIIS<Matrix> diis(3, diis_history);
  const auto n2 = D.size();
  bool reset_incremental = false;
  bool incremental_started = false;
  double next_reset_threshold = 0.0;
  int last_reset_iteration = 0;
  double rms_error = 1.0;
  double ehf = 0.0;

  while (result.iterations < options.max_iterations) {
    const auto start = std::chrono::steady_clock::now();
    const int iter = ++result.iterations;
    const double last_energy = ehf;
    // Near convergence, apply 2J - K to the density change. Periodic full
    // rebuilds limit the accumulation of integral screening errors.
    if (!incremental_started && rms_error < 1e-5) {
      incremental_started = true;
      reset_incremental = false;
      last_reset_iteration = iter - 1;
      next_reset_threshold = rms_error / 10.0;
      if (progress) progress(ScfStage::incremental_fock_started);
    }
    if (reset_incremental || !incremental_started) {
      F = H;
      D_diff = D;
    }
    if (reset_incremental && incremental_started) {
      reset_incremental = false;
      last_reset_iteration = iter;
      next_reset_threshold = rms_error / 10.0;
      if (progress) progress(ScfStage::incremental_fock_reset);
    }

    const double precision = std::min(std::min(1e-3 / conditioned_overlap, 1e-7),
                                      std::max(rms_error / 1e4, epsilon));
    F += integrals.rhf_fock_contribution(D_diff, precision, progress);
    // D is per spin, so the electronic energy contracts D with H + F.
    ehf = D.cwiseProduct(H + F).sum();
    const double energy_change = ehf == 0.0 ? std::abs(last_energy)
                                             : std::abs((ehf - last_energy) / ehf);
    Matrix commutator;
    {
      // F, D, and S are symmetric, so S * D * F is the transpose of F * D * S.
      const Matrix FDS = F * D * S;
      commutator = FDS - FDS.transpose();
    }
    rms_error = commutator.norm() / n2;
    if (!std::isfinite(ehf) || !std::isfinite(energy_change) || !std::isfinite(rms_error))
      throw std::runtime_error("RHF produced a non-finite energy or convergence residual");
    if (rms_error < next_reset_threshold || iter - last_reset_iteration >= 8)
      reset_incremental = true;

    // Extrapolate a copy for diagonalization. The next incremental build
    // must start from the Fock matrix that corresponds to D.
    Matrix extrapolated = F;
    diis.extrapolate(extrapolated, commutator);
    Eigen::SelfAdjointEigenSolver<Matrix> solver(X.transpose() * extrapolated * X);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Could not diagonalize the RHF Fock matrix");
    const bool converged = energy_change <= options.convergence && rms_error <= options.convergence;
    const bool final_iteration = converged || iter == options.max_iterations;
    // Density construction needs only occupied orbitals. Return the complete
    // retained space from the last diagonalization, including at the iteration cap.
    const Eigen::Index columns = final_iteration ? X.cols() : result.occupied;
    Matrix coefficients = X * solver.eigenvectors().leftCols(columns);
    const auto occupied = coefficients.leftCols(result.occupied);
    Matrix density = occupied * occupied.transpose();
    D_diff = density - D;
    D.swap(density);

    result.energy = ehf + enuc;
    if (progress) {
      const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
      progress(ScfIteration{iter, result.energy, energy_change, rms_error, elapsed.count()});
    }
    if (final_iteration) {
      result.orbital_energies = solver.eigenvalues();
      result.coefficients = std::move(coefficients);
      result.converged = converged;
      break;
    }
  }

  result.density = std::move(D);
  return result;
}

RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options, std::ostream* log) {
  return run_rhf(integrals, options, detail::stream_progress(log));
}

}  // namespace tscf
