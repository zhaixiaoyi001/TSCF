// Coupled local MP2 Jacobi iterations with optional packed-vector DIIS.
#include "common/step.hpp"
#include "stability.hpp"
#include "pairs.hpp"
#include "overlaps.hpp"
#include "runtime/dynamic.hpp"

#include <cassert>
#include <libint2/diis.h>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tscf::detail {

Matrix project_pair(const Matrix& target, const Matrix& source,
                    const Eigen::Ref<const Matrix>& amplitudes, bool reverse) {
  const Matrix overlap = target.transpose() * source;
  Matrix projected = overlap * amplitudes * overlap.transpose();
  if (reverse) projected.transposeInPlace();
  return projected;
}

namespace {

// Views one immutable block in the packed vector for this sweep.
Eigen::Map<const Matrix> block(const PnoPair& p, const Eigen::VectorXd& x) {
  return {x.data() + p.offset, p.integrals.rows(), p.integrals.cols()};
}

// Visits exactly the occupied Fock couplings used by every Jacobi sweep.
template<class Visit>
void couplings(const PnoPair& p, size_t count, const Matrix& fock,
               const std::vector<size_t>& slots, Visit visit) {
  const auto subtract = [&](Eigen::Index i, Eigen::Index j, double weight) {
    if (weight == 0) return;
    const auto slot = slots[pair_slot(i, j)];
    if (slot != count) visit(slot, i > j, weight);
  };
  for (Eigen::Index k = 0; k < fock.rows(); ++k) {
    if (k != p.i) subtract(k, p.j, fock(p.i, k));
    if (k != p.j) subtract(p.i, k, fock(k, p.j));
  }
}

}  // namespace

void cache_pair_overlaps(LocalOverlaps& overlaps, const std::vector<PnoPair>& pairs,
                         const Matrix& fock) {
  std::vector<size_t> slots(triangular_size(fock.rows()), pairs.size());
  for (size_t k = 0; k < pairs.size(); ++k) slots[pair_slot(pairs[k].i, pairs[k].j)] = k;
  for (size_t k = 0; k < pairs.size(); ++k) {
    const auto& p = pairs[k];
    if (p.fixed) continue;
    couplings(p, pairs.size(), fock, slots, [&](size_t slot, bool, double) {
      overlaps.add(k, slot, p.coefficients, pairs[slot].coefficients);
    });
  }
}

void iterate_pairs(std::vector<PnoPair>& pairs, const Matrix& fock, int threads,
                   const DlpnoMp2Options& options, const ProgressCallback& progress,
                   DlpnoMp2Result& result, DlpnoTiming& timing,
                   size_t memory, size_t disk, const LocalOverlaps& overlaps) {
  std::vector<size_t> slots(triangular_size(fock.rows()), pairs.size());
  for (size_t k = 0; k < pairs.size(); ++k) slots[pair_slot(pairs[k].i, pairs[k].j)] = k;
  Eigen::Index size = 0;
  for (auto& p : pairs) {
    p.offset = size;
    size += p.initial.size();
  }
  Eigen::VectorXd x(size), step(size), trial(size);
  for (auto& p : pairs) {
    Eigen::Map<Matrix>(x.data() + p.offset, p.initial.rows(), p.initial.cols()) = p.initial;
    p.initial.resize(0, 0);
  }
  std::optional<libint2::DIIS<Eigen::VectorXd>> diis;
  const int history = std::min(options.diis_history, options.max_iterations);
  if (history > 1) diis.emplace(1, history);
  // Core/valence mixing can produce oscillatory Jacobi modes. Under-relax
  // the DIIS trial, keeping the convergence test and fallback undamped.
  const double relaxation = diis ? 0.45 : 1.0;
  // Larger PNO spaces have costlier projections. Keep fixed pairs last
  // and leave packed offsets and the energy reduction in original order.
  std::vector<size_t> order(pairs.size());
  std::iota(order.begin(), order.end(), size_t{0});
  if (threads > 1)
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
      const auto& p = pairs[i];
      const auto& q = pairs[j];
      if (p.fixed != q.fixed) return !p.fixed;
      return p.integrals.rows() > q.integrals.rows();
    });
  std::vector<double> energies(pairs.size());
  std::vector<double> projections(std::min<std::size_t>(threads, pairs.size()));
  double previous = result.initial_energy - result.pno_correction;
  while (result.iterations < options.max_iterations) {
    detail::Step iteration(progress, "PNO-MP2 iteration " +
                           std::to_string(result.iterations + 1), memory, disk);
    std::fill(projections.begin(), projections.end(), 0.0);
    parallel_queue(pairs.size(), threads, [&](int worker, auto next) {
      double elapsed = 0;
      for (auto task = next(); task < order.size(); task = next()) {
        const auto n = order[task];
        const auto& p = pairs[n];
        const auto t = block(p, x);
        energies[n] = (p.i == p.j ? 1 : 2) * pair_energy(p.integrals, t);
        if (p.fixed) {
          step.segment(p.offset, t.size()).setZero();
          trial.segment(p.offset, t.size()) = x.segment(p.offset, t.size());
          continue;
        }
        // The diagonal virtual and occupied contributions combine to -D*T.
        Matrix residual = p.integrals - p.denominators.cwiseProduct(t);
        const double begin = progress ? steady_seconds() : 0;
        couplings(p, pairs.size(), fock, slots, [&](size_t slot, bool reverse, double weight) {
          const auto& q = pairs[slot];
          Matrix tmp;
          const auto& overlap = overlaps.get(n, slot, p.coefficients, q.coefficients, tmp);
          Matrix projected = overlap * block(q, x) * overlap.transpose();
          if (reverse) projected.transposeInPlace();
          residual -= weight * projected;
        });
        if (progress) elapsed += steady_seconds() - begin;
        Eigen::Map<Matrix> update(step.data() + p.offset, t.rows(), t.cols());
        update = residual.cwiseQuotient(p.denominators);
        Eigen::Map<Matrix>(trial.data() + p.offset, t.rows(), t.cols()) = t + relaxation * update;
      }
      projections[worker] = elapsed;
    });
    timing.projection_seconds += *std::max_element(projections.begin(), projections.end());
    result.energy = 0;
    for (double value : energies) result.energy += value;
    result.residual = step.norm();
    const double change = result.energy - previous;
    if (!std::isfinite(change) || !std::isfinite(result.residual) || !trial.allFinite())
      throw std::runtime_error("Nonfinite PNO-MP2 iteration");
    ++result.iterations;
    // Include the update and extrapolation, including the terminal path.
    const auto complete = [&] {
      const double seconds = iteration.finish();
      if (progress) progress(DlpnoIteration{result.iterations, result.energy, change,
                                           result.residual, seconds});
    };
    if (std::abs(change) < options.energy_convergence &&
        result.residual < options.amplitude_convergence) {
      result.converged = true;
      if (options.prepare_cc)
        for (auto& p : pairs) p.initial = block(p, x);
      result.corrected_energy = result.energy + result.pno_correction +
                                result.domains.dipole_energy + result.domains.eliminated_energy;
      if (!std::isfinite(*result.corrected_energy))
        throw std::runtime_error("Nonfinite corrected PNO-MP2 energy");
      complete();
      return;
    }
    if (result.iterations == options.max_iterations) {
      complete();
      return;
    }
    previous = result.energy;
    if (diis) {
      // Libint skips Gram normalization below a fixed squared norm. Keep
      // small updates above that floor with one common scale for all sweeps,
      // preserving the DIIS minimizer and relative history weights.
      constexpr double scale = 1e10;
      step *= scale;
      try {
        diis->extrapolate(trial, step);
      } catch (const std::domain_error&) {
        trial.setConstant(std::numeric_limits<double>::quiet_NaN());
      }
      if (!safe_diis_step(trial, x, relaxation * result.residual)) {
        diis.emplace(1, history);
        trial = x + (relaxation / scale) * step;
      }
    }
    // Preserve fixed weak amplitudes exactly under DIIS roundoff.
    for (const auto& p : pairs)
      if (p.fixed) trial.segment(p.offset, p.integrals.size()) = x.segment(p.offset, p.integrals.size());
    x.swap(trial);
    complete();
  }
}

}  // namespace tscf::detail
