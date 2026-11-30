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

#include "tscf/mp2.hpp"

#include "array_size.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tscf {

namespace {

Eigen::Index count_frozen_core_orbitals(const std::vector<libint2::Atom>& atoms,
                               const std::string& basisname,
                               const std::vector<int>& core_electrons) {
  std::string basis_family;
  for (const unsigned char ch : basisname) {
    if (ch != '+') basis_family += static_cast<char>(std::tolower(ch));
  }
  const bool freeze_g2 = basis_family.rfind("6-31g", 0) == 0 ||
                         basis_family.rfind("6-311g", 0) == 0 ||
                         basis_family.rfind("mc-311g", 0) == 0;

  struct CoreRange {
    int last_atomic_number;
    int default_count;
    int g2_count;
  };
  // Gaussian FC counts. K/Ca and Rb/Sr retain their outer core s and p shells.
  // Extend the G2 filled d-shell rule to In-I for Libint2's Pople basis sets.
  static constexpr CoreRange core_ranges[] = {
      {2, 0, 0},    // H-He
      {10, 1, 1},   // Li-Ne
      {20, 5, 5},   // Na-Ca
      {30, 9, 9},   // Sc-Zn
      {36, 9, 14},  // Ga-Kr
      {38, 14, 14}, // Rb-Sr
      {48, 18, 18}, // Y-Cd
      {53, 18, 23}, // In-I
      // PySCF's chemcore_atm convention for Xe and heavier elements.
      {70, 18, 18},   // Xe-Yb
      {80, 23, 23},   // Lu-Hg
      {103, 34, 34},  // Tl-Lr
      {112, 50, 50},  // Rf-Cn
      {118, 55, 55},  // Nh-Og
  };

  Eigen::Index count = 0;
  for (size_t i = 0; i < atoms.size(); ++i) {
    const auto z = atoms[i].atomic_number;
    const auto range = std::find_if(
        std::begin(core_ranges), std::end(core_ranges), [z](const CoreRange& core) {
          return z <= core.last_atomic_number;
        });
    if (z < 1 || range == std::end(core_ranges))
      throw std::invalid_argument("Invalid atomic number for frozen core: " +
                                  std::to_string(z));
    const auto all_electron_count = freeze_g2 ? range->g2_count : range->default_count;
    count += std::max(0, all_electron_count - core_electrons[i] / 2);
  }
  return count;
}

void accumulate_mp2_density(const std::vector<double>& mo_ints,
                            const Eigen::VectorXd& eps, size_t first_b,
                            size_t width, Matrix& amplitudes,
                            Matrix& spin_adapted, Matrix& density) {
    const size_t n_occ = amplitudes.rows();
    const size_t n_virt = amplitudes.cols();
    const size_t o_batch = n_occ * width;
    auto occupied = density.topLeftCorner(n_occ, n_occ);
    auto virtuals = density.bottomRightCorner(n_virt, n_virt);

    // For each fixed (j,b), both free indices (i,a) span the full active
    // space. Only the summed b index is tiled in the AO-to-MO transform.
    for (size_t j = 0; j < n_occ; ++j) {
        for (size_t b = 0; b < width; ++b) {
            for (size_t i = 0; i < n_occ; ++i) {
                for (size_t a = 0; a < n_virt; ++a) {
                    const double direct = mo_ints[(i * n_virt + a) * o_batch + j * width + b];
                    // (ib|ja) = (ja|ib), so the exchange uses the same batch.
                    const double exchange = mo_ints[(j * n_virt + a) * o_batch + i * width + b];
                    const double den = eps(i) + eps(j) - eps(n_occ + a) -
                                       eps(n_occ + first_b + b);
                    amplitudes(i, a) = direct / den;
                    spin_adapted(i, a) = (2.0 * direct - exchange) / den;
                }
            }
            occupied.noalias() -= amplitudes * spin_adapted.transpose();
            virtuals.noalias() += amplitudes.transpose() * spin_adapted;
        }
    }
}

size_t mp2_batch_width(size_t n_ao, size_t n_occ, size_t n_virt,
                        const Mp2Options& options) {
  using detail::checked_product;
  using detail::checked_sum;
  const size_t n_active = checked_sum(n_occ, n_virt);
  const size_t ov = checked_product(n_occ, n_virt);
  const size_t n_ao_pairs = checked_product(n_ao, checked_sum(n_ao, 1)) / 2;
  // Coefficients and energies are held throughout the calculation. The
  // half-transformed and final integrals scale with the number of b orbitals.
  size_t fixed = checked_sum(checked_product(n_ao, n_active), n_active);
  if (options.compute_density) {
    fixed = checked_sum(fixed, checked_product(n_active, n_active));
    fixed = checked_sum(fixed, checked_product(2, ov));
  }
  fixed = checked_product(fixed, sizeof(double));
  const size_t per_virtual = checked_product(
      checked_product(n_occ, checked_sum(n_ao_pairs, ov)), sizeof(double));
  if (fixed > options.memory_bytes || per_virtual > options.memory_bytes - fixed)
    throw std::runtime_error("MP2 memory budget is too small for one virtual orbital batch");
  return std::min(n_virt, (options.memory_bytes - fixed) / per_virtual);
}

}  // namespace

Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options, const ProgressCallback& progress) {
  if (!reference.converged)
    throw std::invalid_argument("MP2 requires a converged RHF reference");
  const auto n_ao = integrals.overlap().rows();
  const auto n_mo = reference.coefficients.cols();
  if (integrals.molecule().multiplicity != 1 || integrals.electron_count() % 2 != 0 ||
      reference.coefficients.rows() != n_ao || reference.orbital_energies.size() != n_mo ||
      reference.occupied != integrals.electron_count() / 2 || reference.occupied > n_mo ||
      !reference.coefficients.allFinite() || !reference.orbital_energies.allFinite())
    throw std::invalid_argument("MP2 reference does not match the AO basis and electron count");

  Mp2Result result;
  if (options.frozen_core)
    result.frozen = count_frozen_core_orbitals(integrals.molecule().atoms,
                                              integrals.basis_name(),
                                              integrals.ecp_core_electrons());
  if (result.frozen > reference.occupied)
    throw std::invalid_argument("Frozen core count exceeds the number of occupied orbitals");
  result.occupied = reference.occupied - result.frozen;
  result.virtuals = n_mo - reference.occupied;
  if (result.occupied == 0) {
    result.skip_reason = Mp2SkipReason::no_active_occupied;
    return result;
  }
  if (result.virtuals == 0) {
    result.skip_reason = Mp2SkipReason::no_virtual;
    return result;
  }
  if (reference.orbital_energies.head(reference.occupied).maxCoeff() >=
      reference.orbital_energies.tail(result.virtuals).minCoeff())
    throw std::runtime_error("MP2 requires a positive occupied–virtual orbital energy gap");

  const int threads = integrals.threads();
  const detail::ScopedThreads scope(threads);
  const size_t n_occ = result.occupied;
  const size_t n_virt = result.virtuals;
  const size_t batch_width = mp2_batch_width(n_ao, n_occ, n_virt, options);
  const Matrix C_occ = reference.coefficients.middleCols(result.frozen, result.occupied);
  const Matrix C_virt = reference.coefficients.rightCols(result.virtuals);
  const Eigen::VectorXd eps = reference.orbital_energies.tail(n_occ + n_virt);
  Matrix amplitudes, spin_adapted;
  if (options.compute_density) {
    result.density.setZero(n_occ + n_virt, n_occ + n_virt);
    amplitudes.resize(n_occ, n_virt);
    spin_adapted.resize(n_occ, n_virt);
  }
  if (progress) progress(Mp2BatchPlan{batch_width, n_virt});

  for (size_t first_b = 0; first_b < n_virt; first_b += batch_width) {
    const size_t width = std::min(batch_width, n_virt - first_b);
    const size_t o_batch = n_occ * width;
    const auto mo_ints = transform_ovov(integrals, C_occ, C_virt, first_b, width);
    double batch_energy = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) reduction(+:batch_energy) collapse(2)
#endif
    for (size_t i = 0; i < n_occ; ++i) {
      for (size_t j = 0; j < n_occ; ++j) {
        for (size_t a = 0; a < n_virt; ++a) {
          for (size_t b = 0; b < width; ++b) {
            const double iajb = mo_ints[(i * n_virt + a) * o_batch + j * width + b];
            const double jaib = mo_ints[(j * n_virt + a) * o_batch + i * width + b];
            const double den = eps(i) + eps(j) - eps(n_occ + a) - eps(n_occ + first_b + b);
            batch_energy += iajb * (2.0 * iajb - jaib) / den;
          }
        }
      }
    }
    result.energy += batch_energy;
    if (options.compute_density)
      accumulate_mp2_density(mo_ints, eps, first_b, width, amplitudes, spin_adapted,
                             result.density);
  }
  if (options.compute_density) {
    // Add the transposed correction and the RHF occupations in place.
    for (Eigen::Index i = 0; i < result.density.rows(); ++i) {
      for (Eigen::Index j = 0; j < i; ++j) {
        const double value = result.density(i, j) + result.density(j, i);
        result.density(i, j) = result.density(j, i) = value;
      }
      result.density(i, i) *= 2.0;
    }
    result.density.diagonal().head(result.occupied).array() += 2.0;
  }
  if (!std::isfinite(result.energy) || !result.density.allFinite())
    throw std::runtime_error("MP2 produced a non-finite energy or density");
  return result;
}

}  // namespace tscf
