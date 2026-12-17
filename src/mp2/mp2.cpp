// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Computes restricted MP2 energy and optional unrelaxed density
// in virtual batches.

#include "common/workspace.hpp"
#include "tscf/mp2.hpp"
#include "tscf/correlation_integrals.hpp"

#include "common/array_size.hpp"
#include "common/progress_report.hpp"
#include "correlation/correlation_space.hpp"
#include "integrals/ao2mo.hpp"
#include "integrals/ri_tiles.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"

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

// Accumulates a contiguous range of (j,b) into one worker's density.
// Only the summed b index is tiled, so both free indices span the full space.
void accumulate_mp2_density(const std::vector<double>& mo_ints,
                            const Eigen::VectorXd& eps, size_t first_b,
                            size_t width, size_t n_occ, size_t begin, size_t end,
                            Matrix& density) {
  const size_t n_virt = density.rows() - n_occ;
  const size_t o_batch = n_occ * width;
  Matrix amplitudes(n_occ, n_virt), spin_adapted(n_occ, n_virt);
  auto occupied = density.topLeftCorner(n_occ, n_occ);
  auto virtuals = density.bottomRightCorner(n_virt, n_virt);
  for (size_t jb = begin; jb < end; ++jb) {
    const size_t j = jb / width, b = jb % width;
    for (size_t i = 0; i < n_occ; ++i) {
      for (size_t a = 0; a < n_virt; ++a) {
        const double direct = mo_ints[(i * n_virt + a) * o_batch + jb];
        // (ib|ja) = (ja|ib), so the exchange uses the same batch.
        const double exchange = mo_ints[(j * n_virt + a) * o_batch + i * width + b];
        const double den = eps(i) + eps(j) - eps(n_occ + a) - eps(n_occ + first_b + b);
        amplitudes(i, a) = direct / den;
        spin_adapted(i, a) = (2.0 * direct - exchange) / den;
      }
    }
    occupied.noalias() -= amplitudes * spin_adapted.transpose();
    virtuals.noalias() += amplitudes.transpose() * spin_adapted;
  }
}

// Batch width and the corresponding peak workspace at fixed concurrency.
struct Mp2Batch {
  std::size_t width;
  std::size_t workspace_bytes;
  bool cache;
  size_t eri_bytes;
  bool fused;
  int density_workers;
};

// Returns the largest affordable last-virtual batch and its storage sizes.
// Reserves reduction slots for every energy worker before sizing batches.
// Requires a nonempty active space and room for at least one virtual column.
Mp2Batch plan_mp2_batch(const AoIntegrals& ao, size_t n_occ, size_t n_virt, int energy_workers,
                        const Mp2Options& options, const CorrelationIntegrals& provider,
                        size_t auxiliary) {
  const size_t n_ao = ao.overlap().rows();
  const int threads = ao.threads();
  using detail::checked_product;
  using detail::checked_sum;
  const size_t n_active = checked_sum(n_occ, n_virt);
  const size_t ov = checked_product(n_occ, n_virt);
  // Coefficients and energies are held throughout the calculation. The
  // half-transformed and final integrals scale with the number of b orbitals.
  size_t fixed = checked_sum(checked_product(n_ao, n_active), n_active);
  if (options.compute_density) {
    fixed = checked_sum(fixed, checked_product(n_active, n_active));
    fixed = checked_sum(fixed, checked_product(2, ov));
  }
  fixed = checked_sum(checked_product(fixed, sizeof(double)),
                      detail::array_bytes<Eigen::Index>(n_ao));
  size_t per_virtual = detail::matrix_bytes(ov, n_occ);
  if (energy_workers > 1)
    fixed = checked_sum(fixed, detail::array_bytes<double>(energy_workers));
  bool cache = false;
  size_t setup = 0;
  if (auxiliary) {
    const auto factor_column = detail::matrix_bytes(auxiliary, n_occ);
    const auto full = checked_product(n_virt, factor_column);
    setup = checked_sum(fixed, provider.fit_bytes(threads));
    // fit_bytes includes five square metric arrays. Only the whitening
    // matrix survives factorization. Keep the worker allowance throughout.
    fixed = setup - detail::metric_scratch_bytes(auxiliary);
    const auto construction = checked_sum(fixed, checked_product(2, full));
    cache = std::max(construction, checked_sum(checked_sum(fixed, full), per_virtual))
            <= options.memory_bytes;
    if (cache) {
      setup = std::max(setup, construction);
      fixed = checked_sum(fixed, full);
    } else {
      // Both whitened tiles, one raw tile and a virtual coefficient slice.
      per_virtual = checked_sum(per_virtual, checked_sum(checked_product(3, factor_column),
                                                       detail::matrix_bytes(n_ao, 1)));
    }
  }
  // Fusing the first bra contraction trades the packed half transform for
  // one smaller accumulator per worker. Choose it only if it saves ERI passes.
  const auto required = [&](size_t width, bool fused) {
    if (auxiliary) return std::max(setup, checked_sum(fixed, checked_product(width, per_virtual)));
    return checked_sum(fixed, fused
        ? detail::fused_workspace_bytes(ao, n_occ, n_virt, width)
        : detail::ovov_workspace_bytes(ao, n_occ, n_virt, width, threads));
  };
  const auto affordable = [&](bool fused) {
    size_t low = 0;
    size_t high = auxiliary ? std::min<size_t>(32, (n_virt + 1) / 2) : n_virt;
    while (low < high) {
      const auto mid = low + (high - low + 1) / 2;
      if (required(mid, fused) <= options.memory_bytes) low = mid;
      else high = mid - 1;
    }
    return low;
  };
  size_t width = affordable(false);
  bool fused = false;
  if (!auxiliary && width < n_virt) {
    const auto candidate = affordable(true);
    if (candidate && (!width || (n_virt - 1) / candidate < (n_virt - 1) / width)) {
      width = candidate;
      fused = true;
    }
  }
  if (!width)
    detail::insufficient_memory(auxiliary ? "RI-MP2" : "MP2", threads, options.memory_bytes,
        auxiliary ? required(1, false) : std::min(required(1, false), required(1, true)),
        "memory", "one virtual orbital batch and worker buffers");
  const auto bytes = required(width, fused);
  const auto eri = auxiliary || fused ? 0 : detail::eri_cache_bytes(n_ao, options.memory_bytes - bytes);
  // Additional density workers may use only the slack left after selecting
  // batches and caches. Tight budgets retain the original serial path.
  size_t peak = bytes + eri;
  int density_workers = 1;
  if (options.compute_density && threads > 1) {
    const auto scratch = checked_sum(detail::matrix_bytes(n_active, n_active),
                                     detail::matrix_bytes(2, ov));
    const auto limit = std::min<size_t>(threads, n_occ * width);
    const auto extra = std::min(limit - 1, (options.memory_bytes - peak) / scratch);
    density_workers += extra;
    peak += extra * scratch;
  }
  return {width, peak, cache, eri, fused, density_workers};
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

  CorrelationIntegrals provider(integrals, options.integrals, progress);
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
  const auto energy_workers = static_cast<int>(
      std::min<size_t>(omp_get_max_threads(), occupied_pairs));
  const auto batch = plan_mp2_batch(integrals, n_occ, n_virt, energy_workers, options,
                                     provider, provider.select());
  const auto batch_width = batch.width;
  if (progress) progress(MemoryEstimate{MemoryStage::mp2, retained, batch.workspace_bytes});
  auto order = detail::correlation_order(integrals, reference, result.frozen, progress);
  const Matrix C_occ = reference.coefficients(
      Eigen::placeholders::all, order.segment(result.frozen, result.occupied));
  const Matrix C_virt = reference.coefficients.rightCols(result.virtuals);
  const Eigen::VectorXd eps = reference.orbital_energies(order.tail(n_occ + n_virt));
  if (options.compute_density) result.mo_order = std::move(order);
  double serial_energy = 0.0;
  std::vector<double> parallel_energy(energy_workers > 1 ? energy_workers : 0);
  auto* partial_energy = energy_workers > 1 ? parallel_energy.data() : &serial_energy;
  std::vector<Matrix> partial_density(batch.density_workers - 1);
  if (options.compute_density) {
    timing.density_seconds = 0.0;
    result.density.setZero(n_occ + n_virt, n_occ + n_virt);
    for (auto& part : partial_density) part.setZero(n_occ + n_virt, n_occ + n_virt);
  }
  if (progress) progress(Mp2BatchPlan{batch_width, n_virt});
  // Samples the clock only when timing will be reported.
  const auto now = [&progress] { return progress ? Clock::now() : Clock::time_point{}; };

  if (progress) progress(CorrelationMode{options.integrals.ri});
  provider.factor(threads, progress);
  Matrix factors;
  if (batch.cache) {
    const auto start = now();
    factors = provider.factors(C_occ, C_virt, threads);
    timing.ao_to_mo_seconds += Seconds(now() - start).count();
  }
  std::optional<detail::RiTiles> tiles;
  if (options.integrals.ri && !batch.cache)
    tiles.emplace(provider, C_occ, C_virt, threads, batch_width);
  std::optional<detail::AoPairSource> source;
  if (batch.fused) source.emplace(integrals);
  for (size_t first_b = 0; first_b < n_virt; first_b += batch_width) {
    const size_t width = std::min(batch_width, n_virt - first_b);
    const size_t o_batch = n_occ * width;
    const auto transform_start = now();
    std::vector<double> mo_ints;
    if (source)
      mo_ints = detail::fused_ovov(*source, C_occ, C_virt, first_b, width, threads);
    else if (tiles)
      mo_ints = tiles->ovov(first_b);
    else if (batch.cache)
      mo_ints = provider.ovov(C_occ, C_virt, first_b, width, threads, &factors);
    else
      mo_ints = detail::ovov_batch(integrals, C_occ, C_virt, first_b, width, batch.eri_bytes);
    const auto energy_start = now();
    timing.ao_to_mo_seconds += Seconds(energy_start - transform_start).count();
    std::fill_n(partial_energy, energy_workers, 0.0);
    detail::parallel_ranges(occupied_pairs, energy_workers, [&](size_t begin, size_t end, int id) {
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
    result.energy += std::accumulate(partial_energy, partial_energy + energy_workers, 0.0);
    const auto energy_end = now();
    timing.energy_seconds += Seconds(energy_end - energy_start).count();
    if (options.compute_density) {
      detail::parallel_ranges(o_batch, batch.density_workers, [&](size_t begin, size_t end, int id) {
        accumulate_mp2_density(mo_ints, eps, first_b, width, n_occ, begin, end,
                               id == 0 ? result.density : partial_density[id - 1]);
      });
      *timing.density_seconds += Seconds(now() - energy_end).count();
    }
  }
  if (options.compute_density) {
    const auto density_start = now();
    for (const auto& part : partial_density) result.density += part;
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
