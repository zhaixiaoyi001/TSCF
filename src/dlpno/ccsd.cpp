// Closed-shell local CCSD driver. MP2 preparation and CC iteration have
// separate histories, storage lifetimes and convergence tests.
#include "common/step.hpp"
#include "stability.hpp"
#include "rhf/rhf_memory.hpp"
#include "cc.hpp"
#include "domains.hpp"
#include "runtime/execution.hpp"

#include <cassert>
#include <libint2/diis.h>
#include <cmath>
#include <stdexcept>

namespace tscf {
namespace {

using namespace detail;

// Validates CC-specific settings before the expensive MP2 preparation.
void validate_cc(const DlpnoCcsdOptions& o) {
  if (o.factor_layout != DlpnoCcFactorLayout::automatic &&
      o.factor_layout != DlpnoCcFactorLayout::dense &&
      o.factor_layout != DlpnoCcFactorLayout::compact)
    throw std::invalid_argument("Invalid local CC factor layout");
  if (o.factor_layout != DlpnoCcFactorLayout::automatic && !o.mp2.integrals.ri)
    throw std::invalid_argument("CCFactorLayout requires an RI- method");
  if (o.diagonal_pair_dressing && !o.pair_singles_fock)
    throw std::invalid_argument("Diagonal pair dressing requires pair singles Fock");
  if (o.pair_singles_fock && (o.mixed_singles_integrals || !o.mp2.semicanonical_singles ||
      o.mp2.weak_pairs != DlpnoWeakPairMode::energy_only))
    throw std::invalid_argument("Pair singles Fock requires independent singles, energy-only weak pairs and no mixed singles integrals");
  if (o.max_iterations < 1 || o.diis_history < 0 || o.volume_bytes < sizeof(double))
    throw std::invalid_argument("Invalid local CC iteration, DIIS or volume limit");
  for (double x : {o.energy_convergence, o.r1_convergence, o.r2_convergence, o.denominator_threshold})
    if (!std::isfinite(x) || x <= 0)
      throw std::invalid_argument("Local CC tolerances must be finite and positive");
}

// Initializes T1 and T2 and builds denominators in fixed singles-then-strong
// order. The weak doubles are never packed into either DIIS vector.
Vector initialize(const PairGraph& graph, DlpnoCcsdResult& state, double threshold) {
  const auto& f = state.mp2.occupied_fock;
  state.singles.resize(f.rows());
  Index size = 0;
  for (const auto& p : graph.pairs) {
    if (p.i == p.j) {
      const auto rank = graph.singles(p.i).energies.size();
      state.singles[p.i] = Vector::Zero(rank);
      size += rank;
    }
    state.doubles.push_back(p.amplitudes);
    if (!p.weak) size += p.amplitudes.size();
  }
  Vector gaps(size);
  Index pos = 0;
  for (Index i = 0; i < f.rows(); ++i) {
    const auto& e = graph.singles(i).energies;
    gaps.segment(pos, e.size()).array() = f(i, i) - e.array();
    pos += e.size();
  }
  for (const auto& p : graph.pairs) {
    if (p.weak) continue;
    for (double a : p.energies)
      for (double b : p.energies)
        gaps[pos++] = f(p.i, p.i) + f(p.j, p.j) - a - b;
  }
  if (!gaps.allFinite() || gaps.maxCoeff() >= -threshold)
    throw std::runtime_error("Unsafe DLPNO-CCSD denominator");
  return gaps;
}

// Contracts the unique pair including both occupied orientations.
double cc_pair_energy(const PairGraph& g, const DlpnoCcsdResult& state, const Pair& p) {
  if (p.screened) return 0;
  if (!g.use_doubles(p)) return 2 * (pair_energy(p.integrals, state.doubles[p.id]) + p.weak_projection);
  const Vector a = g.single_overlap(p, p.i) * state.singles[p.i];
  const Vector b = g.single_overlap(p, p.j) * state.singles[p.j];
  return (p.i == p.j ? 1 : 2) *
      pair_energy(p.integrals, state.doubles[p.id] + a * b.transpose());
}

// Collects the raw residuals and the energy before preconditioning.
void evaluate(const PairGraph& g, const LocalResidual& residual, DlpnoCcsdResult& state,
              Vector& x, Vector& error, bool freeze_singles) {
  state.r1_norm = state.r2_norm = state.strong_energy = state.weak_energy = 0;
  Index pos = 0;
  for (size_t i = 0; i < state.singles.size(); ++i) {
    const auto& s = state.singles[i];
    x.segment(pos, s.size()) = s;
    if (freeze_singles) {
      error.segment(pos, s.size()).setZero();
    } else {
      state.r1_norm += residual.singles[i].squaredNorm();
      error.segment(pos, s.size()) = residual.singles[i];
    }
    pos += s.size();
  }
  for (const auto& p : g.pairs) {
    const auto& t = state.doubles[p.id];
    const double weight = p.i == p.j ? 1 : 2;
    const double energy = cc_pair_energy(g, state, p);
    if (p.weak) {
      state.weak_energy += energy;
      continue;
    }
    state.strong_energy += energy;
    const auto& r = residual.doubles[p.id];
    state.r2_norm += weight * r.squaredNorm();
    x.segment(pos, t.size()) = Eigen::Map<const Vector>(t.data(), t.size());
    error.segment(pos, t.size()) = Eigen::Map<const Vector>(r.data(), r.size());
    pos += t.size();
  }
  state.r1_norm = std::sqrt(state.r1_norm);
  state.r2_norm = std::sqrt(state.r2_norm);
}

// Installs the next Jacobi or DIIS trial without touching weak doubles.
void install(const Vector& x, DlpnoCcsdResult& state) {
  Index pos = 0;
  for (auto& s : state.singles) {
    s = x.segment(pos, s.size());
    pos += s.size();
  }
  for (const auto& p : state.mp2.cc_pairs) {
    if (p.weak) continue;
    auto& t = state.doubles[p.id];
    Eigen::Map<Vector>(t.data(), t.size()) = x.segment(pos, t.size());
    pos += t.size();
  }
}

// Evaluates convergence at the returned amplitudes. DIIS uses the Jacobi
// displacement, scaled uniformly to avoid the small Gram-matrix floor.
void iterate(const PairGraph& graph, const LocalStore& store, const Vector& gaps,
             const DlpnoCcsdOptions& o, DlpnoCcsdResult& state, const ProgressCallback& progress,
             size_t memory, size_t disk) {
  const int history = std::min(o.diis_history, o.max_iterations);
  std::optional<libint2::DIIS<Vector>> diis;
  if (history > 1) diis.emplace(1, history);
  double previous = state.mp2.energy;
  Vector x(gaps.size()), error(gaps.size());
  while (state.iterations < o.max_iterations) {
    detail::Step iteration(progress, "DLPNO-CCSD iteration " +
                           std::to_string(state.iterations + 1), memory, disk);
    evaluate(graph, cc_residual(graph, store, state, state.timing.workers,
                                o.mp2.detailed_profile ? &state.timing.profile : nullptr),
             state, x, error, o.freeze_singles);
    const double energy = state.strong_energy + state.weak_energy;
    const double change = energy - previous;
    if (!std::isfinite(change) || !std::isfinite(state.r1_norm) || !std::isfinite(state.r2_norm))
      throw std::runtime_error("Nonfinite DLPNO-CCSD energy or residual");
    ++state.iterations;
    // Include the update and extrapolation, including the terminal path.
    const auto complete = [&] {
      const double seconds = iteration.finish();
      if (progress) progress(DlpnoCcsdIteration{state.iterations, energy, change, state.r1_norm,
                                                state.r2_norm, seconds});
    };
    if (std::abs(change) < o.energy_convergence && state.r1_norm < o.r1_convergence &&
        state.r2_norm < o.r2_convergence) {
      const auto& d = state.mp2.domains;
      state.corrected_energy = energy + d.eliminated_energy + d.dipole_energy + d.pno_correction;
      if (!std::isfinite(*state.corrected_energy))
        throw std::runtime_error("Nonfinite corrected DLPNO-CCSD energy");
      state.converged = true;
      complete();
      return;
    }
    if (state.iterations == o.max_iterations) {
      complete();
      return;
    }
    previous = energy;
    error.array() /= gaps.array();
    x += error;
    if (!x.allFinite()) throw std::runtime_error("Nonfinite DLPNO-CCSD Jacobi trial");
    if (diis) {
      Vector trial = x;
      const double jacobi_norm = error.norm();
      error *= 1e9;
      try {
        diis->extrapolate(trial, error);
        if (safe_diis_step(trial, x, jacobi_norm)) x.swap(trial);
        else diis.emplace(1, history);
      } catch (const std::domain_error&) {
        diis.emplace(1, history);
      }
    }
    install(x, state);
    complete();
  }
}

}  // namespace

DlpnoCcsdResult run_dlpno_ccsd(const AoIntegrals& ao, const RhfResult& ref,
                              const DlpnoCcsdOptions& options, const ProgressCallback& progress) {
  return detail::local_ccsd(ao, ref, options, progress, nullptr);
}

DlpnoCcsdResult detail::local_ccsd(const AoIntegrals& ao, const RhfResult& ref,
    const DlpnoCcsdOptions& options, const ProgressCallback& progress,
    TriplesPreparation* triples) {
  validate_cc(options);
  DlpnoCcsdResult result;
  auto& timing = result.timing;
  auto mp2 = options.mp2;
  mp2.prepare_cc = true;
  mp2.storage = options.storage_mode();
  mp2.scratch_directory = options.scratch_directory;
  mp2.volume_bytes = options.volume_bytes;
  const double start = steady_seconds();
  std::unique_ptr<CorrelationIntegrals> fit;
  MetricCache metrics;
  result.mp2 = detail::local_mp2(ao, ref, mp2, progress, triples, &fit, &metrics);
  const double prepared = steady_seconds();
  timing.mp2_seconds = prepared - start;
  if (result.mp2.converged && !result.mp2.cc_pairs.empty()) {
    const detail::ScopedThreads threads(ao.threads());
    detail::PairGraph graph(result.mp2, mp2.weak_pairs);
    graph.pair_singles_fock = options.pair_singles_fock;
    graph.diagonal_pair_dressing = options.diagonal_pair_dressing;
    detail::LocalStore store(ao, ref, options, graph, result, progress,
                             triples ? triples->bytes() : 0, fit.get(), &metrics);
    const auto released = !triples && fit ? fit->cache_bytes() : 0;
    if (triples) triples->fit = std::move(fit);
    else fit.reset();  // The final AO access was in LocalStore construction.
    const detail::ScopedThreads team(timing.workers);
    auto workspace = store.iteration_bytes() - released;
    if (options.max_iterations > 1)
      workspace += store.cache_factors(mp2.memory_bytes - workspace, timing);
    timing.workspace_bytes = std::max(timing.workspace_bytes, workspace);
    // The final plan includes AO release and any reload of spilled factors.
    timing.plans.back().iteration = workspace;
    timing.plans.back().workspace = timing.workspace_bytes;
    const double built = steady_seconds();
    timing.integral_seconds = built - prepared;
    const auto memory = checked_sum(rhf_reference_bytes(ao, ref), workspace);
    const auto disk = checked_sum(triples ? disk_bytes(timing.ao) : 0, timing.factors.written);
    Step setup(progress, "Local CC amplitude initialization", memory, disk);
    const auto gaps = initialize(graph, result, options.denominator_threshold);
    setup.finish();
    iterate(graph, store, gaps, options, result, progress, memory, disk);
    if (mp2.report_pairs && progress && result.converged)
      for (const auto& p : graph.pairs) {
        using D = DlpnoPairDiagnostic;
        const double energy = cc_pair_energy(graph, result, p);
        progress(D{D::Stage::cc_energy, p.screened ? D::Class::eliminated :
                    p.weak ? D::Class::weak : D::Class::strong,
            size_t(p.i), size_t(p.j), energy, energy, p.paos.size(), p.fitting_atoms.size(),
            size_t(p.energies.size())});
      }
    timing.iteration_seconds = steady_seconds() - built;
    store.report(timing);
    if (triples && mp2.weak_pairs == DlpnoWeakPairMode::energy_only) {
      auto& mp = result.mp2;
      std::vector<bool> present(triangular_size(mp.occupied_fock.rows()));
      for (const auto& p : mp.cc_pairs) present[pair_slot(p.i, p.j)] = true;
      for (auto& p : mp.cc_pairs) {
        p.neighbors.clear();
        for (Index i = 0; i < mp.occupied_fock.rows(); ++i)
          if (present[pair_slot(p.i, i)] && present[pair_slot(p.j, i)]) p.neighbors.push_back(i);
      }
    }
  } else if (result.mp2.converged) {
    result.converged = true;
    result.corrected_energy = 0;
  }
  if (progress) progress(timing);
  return result;
}

}  // namespace tscf
