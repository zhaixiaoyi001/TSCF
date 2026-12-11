// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Computes restricted MP2 energy and optional unrelaxed density
// in virtual batches.

#include "tscf/mp2.hpp"

#include "common/array_size.hpp"
#include "common/progress_report.hpp"
#include "correlation/correlation_space.hpp"
#include "integrals/ao2mo.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"

#include <libint2/basis.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tscf {

namespace {

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

// Adds one virtual batch's occupied and virtual density corrections in place,
// overwriting the two caller-provided amplitude work matrices.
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

// Selected batch width and the arrays used to choose it.
struct Mp2Batch {
  std::size_t width;
  std::size_t fixed_bytes;
  std::size_t per_virtual_bytes;
  int energy_workers;
};

// Returns the largest affordable last-virtual batch and its storage sizes.
// Uses spare memory for energy workers after choosing the batch width.
// Requires a nonempty active space and room for at least one virtual column.
Mp2Batch plan_mp2_batch(size_t n_ao, size_t n_occ, size_t n_virt, int energy_worker_limit,
                        const Mp2Options& options) {
  using detail::checked_product;
  using detail::checked_sum;
  const size_t n_active = checked_sum(n_occ, n_virt);
  const size_t ov = checked_product(n_occ, n_virt);
  const size_t n_ao_pairs = detail::triangular_size(n_ao);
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
  const auto available = options.memory_bytes - fixed;
  const auto width = std::min(n_virt, available / per_virtual);
  const auto headroom = available - width * per_virtual;
  const auto workers = std::min<std::size_t>(energy_worker_limit, headroom / sizeof(double));
  if (workers > 1) fixed = checked_sum(fixed, detail::array_bytes<double>(workers));
  return {width, fixed, per_virtual, static_cast<int>(std::max<std::size_t>(1, workers))};
}

// Estimates the larger of the ket and bra transform working sets for the
// selected batch. Only the bra pass holds the final MO integrals.
std::size_t mp2_workspace_bytes(const AoIntegrals& integrals, std::size_t occupied,
                                std::size_t virtuals, const Mp2Batch& batch) {
  using detail::array_bytes;
  using detail::checked_product;
  using detail::checked_sum;
  using detail::matrix_bytes;
  const auto& basis = integrals.basis();
  const auto pairs = detail::ao_pair_counts(basis);
  const std::size_t ao = basis.nbf();
  const std::size_t threads = integrals.threads();
  const auto ao_square = matrix_bytes(ao, ao);
  const auto batch_pairs = checked_product(occupied, batch.width);
  const auto metadata = checked_sum(array_bytes<detail::AoPair>(pairs.ao_pairs), checked_sum(
      array_bytes<detail::AoShellPair>(checked_product(2, pairs.shell_pairs)),
      array_bytes<std::size_t>(basis.size())));
  const auto half = matrix_bytes(pairs.ao_pairs, batch_pairs);
  const auto ket_worker = checked_sum(checked_product(pairs.max_shell_pairs, ao_square),
      checked_sum(matrix_bytes(ao, std::min(occupied, batch.width)),
                  array_bytes<double>(batch_pairs)));
  const auto ket = checked_sum(half,
      checked_product(std::min(threads, pairs.shell_pairs), ket_worker));
  const auto bra_worker = checked_sum(ao_square,
      checked_sum(matrix_bytes(ao, std::min(occupied, virtuals)), matrix_bytes(occupied, virtuals)));
  const auto bra = checked_sum(checked_product(batch.per_virtual_bytes, batch.width),
      checked_product(std::min(threads, batch_pairs), bra_worker));
  return checked_sum(checked_sum(batch.fixed_bytes, metadata), std::max(ket, bra));
}

// Validates the reference, selects active orbitals, and computes batch sums.
// Accumulates transformation, energy, and optional density timings in `timing`.
Mp2Result compute_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                      const Mp2Options& options, const ProgressCallback& progress,
                      Mp2Timing& timing) {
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
    result.frozen = detail::count_frozen_core_orbitals(integrals);
  if (result.frozen > reference.occupied)
    throw std::invalid_argument("Frozen core count exceeds the number of occupied orbitals");
  result.occupied = reference.occupied - result.frozen;
  result.virtuals = n_mo - reference.occupied;
  const auto retained = progress ? detail::rhf_reference_bytes(integrals, reference) : 0;
  if (result.occupied == 0 || result.virtuals == 0) {
    result.skip_reason = result.occupied == 0 ? Mp2SkipReason::no_active_occupied
                                              : Mp2SkipReason::no_virtual;
    if (progress) progress(MemoryEstimate{MemoryStage::mp2, retained, 0});
    return result;
  }
  if (reference.orbital_energies.head(reference.occupied).maxCoeff() >=
      reference.orbital_energies.tail(result.virtuals).minCoeff())
    throw std::runtime_error("MP2 requires a positive occupied–virtual orbital energy gap");

  const int threads = integrals.threads();
  const detail::ScopedThreads scope(threads);
  const size_t n_occ = result.occupied;
  const size_t n_virt = result.virtuals;
  const auto occupied_pairs = detail::checked_product(n_occ, n_occ);
  const auto energy_worker_limit = static_cast<int>(std::min<std::size_t>(omp_get_max_threads(),
                                                                          occupied_pairs));
  const auto batch = plan_mp2_batch(n_ao, n_occ, n_virt, energy_worker_limit, options);
  const auto batch_width = batch.width;
  if (progress) progress(MemoryEstimate{MemoryStage::mp2, retained,
      mp2_workspace_bytes(integrals, n_occ, n_virt, batch)});
  const Matrix C_occ = reference.coefficients.middleCols(result.frozen, result.occupied);
  const Matrix C_virt = reference.coefficients.rightCols(result.virtuals);
  const Eigen::VectorXd eps = reference.orbital_energies.tail(n_occ + n_virt);
  double serial_energy = 0.0;
  std::vector<double> parallel_energy(batch.energy_workers > 1 ? batch.energy_workers : 0);
  auto* partial_energy = batch.energy_workers > 1 ? parallel_energy.data() : &serial_energy;
  Matrix amplitudes, spin_adapted;
  if (options.compute_density) {
    timing.density_seconds = 0.0;
    result.density.setZero(n_occ + n_virt, n_occ + n_virt);
    amplitudes.resize(n_occ, n_virt);
    spin_adapted.resize(n_occ, n_virt);
  }
  if (progress) progress(Mp2BatchPlan{batch_width, n_virt});
  // Samples the clock only when timing will be reported.
  const auto now = [&progress] { return progress ? Clock::now() : Clock::time_point{}; };

  for (size_t first_b = 0; first_b < n_virt; first_b += batch_width) {
    const size_t width = std::min(batch_width, n_virt - first_b);
    const size_t o_batch = n_occ * width;
    const auto transform_start = now();
    const auto mo_ints = transform_ovov(integrals, C_occ, C_virt, first_b, width);
    const auto energy_start = now();
    timing.ao_to_mo_seconds += Seconds(energy_start - transform_start).count();
    std::fill_n(partial_energy, batch.energy_workers, 0.0);
    detail::parallel_ranges(occupied_pairs, batch.energy_workers, [&](size_t begin, size_t end, int id) {
      double energy = 0.0;
      for (size_t ij = begin; ij < end; ++ij) {
        const auto i = ij / n_occ, j = ij % n_occ;
        for (size_t a = 0; a < n_virt; ++a) {
          for (size_t b = 0; b < width; ++b) {
            const double iajb = mo_ints[(i * n_virt + a) * o_batch + j * width + b];
            const double jaib = mo_ints[(j * n_virt + a) * o_batch + i * width + b];
            const double den = eps(i) + eps(j) - eps(n_occ + a) - eps(n_occ + first_b + b);
            energy += iajb * (2.0 * iajb - jaib) / den;
          }
        }
      }
      partial_energy[id] = energy;
    });
    result.energy += std::accumulate(partial_energy, partial_energy + batch.energy_workers, 0.0);
    const auto energy_end = now();
    timing.energy_seconds += Seconds(energy_end - energy_start).count();
    if (options.compute_density) {
      accumulate_mp2_density(mo_ints, eps, first_b, width, amplitudes, spin_adapted,
                             result.density);
      *timing.density_seconds += Seconds(now() - energy_end).count();
    }
  }
  if (options.compute_density) {
    const auto density_start = now();
    // Add the transposed correction and the RHF occupations in place.
    for (Eigen::Index i = 0; i < result.density.rows(); ++i) {
      for (Eigen::Index j = 0; j < i; ++j) {
        const double value = result.density(i, j) + result.density(j, i);
        result.density(i, j) = result.density(j, i) = value;
      }
      result.density(i, i) *= 2.0;
    }
    result.density.diagonal().head(result.occupied).array() += 2.0;
    *timing.density_seconds += Seconds(now() - density_start).count();
  }
  if (!std::isfinite(result.energy) || !result.density.allFinite())
    throw std::runtime_error("MP2 produced a non-finite energy or density");
  return result;
}

}  // namespace

Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options, const ProgressCallback& progress) {
  const auto start = progress ? Clock::now() : Clock::time_point{};
  Mp2Timing timing;
  auto result = compute_mp2(integrals, reference, options, progress, timing);
  if (progress && result.skip_reason == Mp2SkipReason::none) {
    timing.elapsed_seconds = Seconds(Clock::now() - start).count();
    progress(timing);
  }
  return result;
}

Mp2Result run_mp2(const AoIntegrals& integrals, const RhfResult& reference,
                  const Mp2Options& options, std::ostream* log) {
  return run_mp2(integrals, reference, options, detail::stream_progress(log));
}

}  // namespace tscf
