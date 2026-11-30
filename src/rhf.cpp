/*
 *  Original file: hartree-fock++.cc
 *  Modified by Xiaoyi Zhai, code for MP2 energy calculation was added.
 *  Copyright (C) 2004-2026 Edward F. Valeev
 *
 *  This file is part of Libint library.
 *
 *  Libint library is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Libint library is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 *
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with Libint library.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include "tscf/rhf.hpp"

#include "execution.hpp"
#include "linalg.hpp"

#include <Eigen/Eigenvalues>
#include <libint2/diis.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tscf {

RhfResult run_rhf(const AoIntegrals& integrals, const RhfOptions& options,
                  const ProgressCallback& progress) {
  if (integrals.molecule().multiplicity != 1 || integrals.electron_count() % 2 != 0)
    throw std::invalid_argument("RHF requires a positive even electron count and singlet multiplicity");
  if (options.max_iterations < 1 || !std::isfinite(options.convergence) ||
      options.convergence <= 0.0)
    throw std::invalid_argument("RHF requires positive iteration and convergence limits");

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
  libint2::DIIS<Matrix> diis(3);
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
    ehf = D.cwiseProduct(H + F).sum();
    const double energy_change = ehf == 0.0 ? std::abs(last_energy)
                                             : std::abs((ehf - last_energy) / ehf);
    Matrix commutator = F * D * S - S * D * F;
    rms_error = commutator.norm() / n2;
    if (!std::isfinite(ehf) || !std::isfinite(energy_change) || !std::isfinite(rms_error))
      throw std::runtime_error("RHF produced a non-finite energy or convergence residual");
    if (rms_error < next_reset_threshold || iter - last_reset_iteration >= 8)
      reset_incremental = true;

    Matrix extrapolated = F;
    diis.extrapolate(extrapolated, commutator);
    Eigen::SelfAdjointEigenSolver<Matrix> solver(X.transpose() * extrapolated * X);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Could not diagonalize the RHF Fock matrix");
    result.orbital_energies = solver.eigenvalues();
    result.coefficients = X * solver.eigenvectors();
    const auto occupied = result.coefficients.leftCols(result.occupied);
    Matrix density = occupied * occupied.transpose();
    D_diff = density - D;
    D.swap(density);

    result.energy = ehf + enuc;
    if (progress) {
      const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
      progress(ScfIteration{iter, result.energy, energy_change, rms_error, elapsed.count()});
    }
    if (energy_change <= options.convergence && rms_error <= options.convergence) {
      result.converged = true;
      break;
    }
  }

  result.density = std::move(D);
  return result;
}

}  // namespace tscf
