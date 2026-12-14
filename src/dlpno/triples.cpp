// Local triples driver. Retained CC edges determine the occupied graph.
// Each pass rebuilds its PAO, fitting and natural-orbital spaces independently.
#include "triples.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <algorithm>

namespace tscf {
namespace {

using namespace detail;

// Rejects invalid controls before entering the MP2 and CCSD solvers.
void validate_triples(const DlpnoCcsdTOptions& o) {
  if (o.mode != DlpnoTriplesMode::t0 && o.mode != DlpnoTriplesMode::iterative)
    throw std::invalid_argument("Unknown triples mode");
  if (o.min_tnos < 1 || o.max_weak_pairs < 0 || o.max_weak_pairs > 3 || o.max_iterations < 1)
    throw std::invalid_argument("Invalid local triples rank, weak pair or iteration limit");
  if (!o.ccsd.mp2.integrals.ri && (o.t_cut_mkn || o.t_cut_mkn_pre))
    throw std::invalid_argument("Triples MKN thresholds require RI");
  for (double x : {o.t_cut_tno_pre, o.t_cut_tno, o.t_cut_do_pre, o.t_cut_do, o.t_cut_mkn_pre,
                   o.t_cut_mkn, o.t_cut_triples_weak, o.f_cut_t, o.t_cut_iter})
    if (!std::isfinite(x) || x < 0)
      throw std::invalid_argument("Triples thresholds must be finite and nonnegative");
  for (double x : {o.energy_convergence, o.residual_convergence, o.t_cut_tno_strong_scale,
                   o.t_cut_tno_weak_scale})
    if (!std::isfinite(x) || x <= 0)
      throw std::invalid_argument("Triples scales and tolerances must be finite and positive");
}

// Rejects an unaffordable graph or orbital workspace before construction.
void require_workspace(size_t bytes, size_t budget) {
  if (bytes > budget)
    throw std::runtime_error("Local triples require at least " + std::to_string(bytes) +
                             " workspace bytes");
}

// Enumerates each retained triangle once. Count weak edges by position,
// including both occurrences of ij in the triple iij.
std::vector<Triple> triangles(const PairGraph& graph, int limit, DlpnoTriplesSpace& space,
                              size_t& base, size_t budget, size_t atoms) {
  std::vector<Triple> triples;
  for (const auto& edge : graph.pairs) {
    const auto i = edge.i, j = edge.j;
    for (auto k : edge.neighbors) {
      if (k < j || i == k) continue;
      ++space.candidates;
      if (edge.weak + graph.get(i, k).weak + graph.get(j, k).weak > limit) {
        ++space.excluded;
        continue;
      }
      // Bound the neighbor vector, both copies of the fitting domain, and
      // the per-triple descriptors before materializing the occupied graph.
      const auto lists = array_bytes<Index>(2 * (edge.neighbors.size() + atoms));
      base = checked_sum(base, checked_sum(1024, lists));
      require_workspace(base, budget);
      Triple p;
      p.key = {i, j, k};
      for (auto m : edge.neighbors)
        if (graph.find(k, m)) p.neighbors.push_back(m);
      triples.push_back(std::move(p));
    }
  }
  std::sort(triples.begin(), triples.end(),
            [](const Triple& a, const Triple& b) { return a.key < b.key; });
  return triples;
}

// Combines three atom-complete domains without duplicating repeated edges.
Indices combine(const std::vector<Indices>& domains, TripleKey key) {
  if (domains.empty()) return {};
  return domain_union(domain_union(domains[key[0]], domains[key[1]]), domains[key[2]]);
}

// Projects the density after contraction in the pair space. Projecting T2
// first would discard paths through directions outside the triple domain.
void select_tnos(Triple& p, const PaoDomain& domain, const PairGraph& graph,
                 const DlpnoCcsdResult& cc, int minimum, double cutoff, double floor) {
  Index rank = domain.energies.size();
  if (!rank) throw std::runtime_error("Empty triples PAO domain");
  // Retaining the complete domain makes both rotations unnecessary.
  if (cutoff == 0 || rank <= minimum) {
    p.coefficients = domain.virtuals;
    p.energies = domain.energies;
  } else {
    Matrix density = Matrix::Zero(rank, rank);
    for (int u = 0; u < 3; ++u) {
      const auto& q = graph.get(p.key[u], p.key[(u + 1) % 3]);
      const auto& t = cc.doubles[q.id];
      const Matrix b = 2 * t - t.transpose();
      const Matrix d = b * t.transpose() + b.transpose() * t;
      const Matrix s = domain.virtuals.transpose() * q.coefficients;
      density.noalias() += ((q.i == q.j ? 0.5 : 1.0) / 3) * s * d * s.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Matrix> solver(density);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Triples density eigensolve failed");
    rank = std::max<Index>(minimum, (solver.eigenvalues().array() >= cutoff).count());
    const Matrix u = solver.eigenvectors().rightCols(rank);
    solver.compute(u.transpose() * domain.energies.asDiagonal() * u);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Triples Fock eigensolve failed");
    p.coefficients = domain.virtuals * u * solver.eigenvectors();
    p.energies = solver.eigenvalues();
  }
  p.occupied_sum = 0;
  for (auto i : p.key) p.occupied_sum += cc.mp2.occupied_fock(i, i);
  if (!(3 * p.energies[0] - p.occupied_sum > floor) ||
      !std::isfinite(3 * p.energies[rank - 1] - p.occupied_sum))
    throw std::runtime_error("Unsafe local triples denominator");
}

// Accounts for shared orbitals, both CC solutions, pair and triangle
// metadata, selections and the largest PAO/density eigensolver workspace.
size_t resident_bytes(const DlpnoCcsdResult& cc, size_t a, size_t retained) {
  size_t bytes = checked_sum(retained, checked_product(32, matrix_bytes(a, a)));
  for (const auto& p : cc.mp2.cc_pairs) {
    const size_t r = p.energies.size();
    bytes = checked_sum(bytes, checked_sum(1024, checked_product(6, matrix_bytes(a, r))));
    bytes = checked_sum(
        bytes, array_bytes<Index>(p.paos.size() + p.fitting_atoms.size() + p.neighbors.size()));
  }
  return bytes;
}

// Runs one set of TNO transformations in groups sharing a metric. All
// callbacks and reductions run on the caller in a fixed order.
struct Pass {
  enum class Stage { preliminary, refined, coupled };
  const AoIntegrals& ao;
  const RhfResult& ref;
  const DlpnoCcsdTOptions& o;
  const ProgressCallback& progress;
  const PairGraph& graph;
  const TriplesPreparation& prep;
  DlpnoCcsdTResult& result;
  size_t resident;

  // Builds and evaluates all surviving triples at the selected thresholds.
  void run(std::vector<Triple>& triples, TnoSpace& ranks, Stage stage) const {
    const auto start = omp_get_wtime();
    const bool pre = stage == Stage::preliminary, coupled = stage == Stage::coupled;
    if (triples.empty()) return;
    const auto& cc = result.ccsd;
    const auto& orbitals = prep.orbitals;
    auto& timing = result.timing;
    const double doi = pre ? o.t_cut_do_pre : o.t_cut_do;
    const auto selection = select_domains(prep.locality, doi, pre ? o.t_cut_mkn_pre : o.t_cut_mkn);
    size_t base = resident;
    std::map<Indices, std::vector<size_t>> groups;
    for (size_t z = 0; z < triples.size(); ++z) {
      auto& p = triples[z];
      const auto paos = combine(selection.paos, p.key);
      p.fit = combine(selection.fitting_atoms, p.key);
      groups[p.fit].push_back(z);
      const auto domains = semicanonicalize_domains(ao, ref, orbitals, {paos});
      const auto& d = domains.front();
      if (!doi && d.energies.size() != orbitals.paos.rows())
        throw std::runtime_error("Incomplete triples PAO span");
      double cutoff = pre ? o.t_cut_tno_pre : o.t_cut_tno;
      if (coupled) cutoff = o.iterative_tno_cutoff(p.weak);
      if (!std::isfinite(cutoff)) throw std::invalid_argument("Nonfinite TNO cutoff");
      select_tnos(p, d, graph, cc, o.min_tnos, cutoff, o.ccsd.denominator_threshold);
      const size_t rank = p.energies.size();
      ranks.min_rank = ranks.triples ? std::min(rank, ranks.min_rank) : rank;
      ranks.max_rank = std::max(rank, ranks.max_rank);
      ranks.total_rank += rank;
      ++ranks.triples;
      base = checked_sum(base, matrix_bytes(1 + orbitals.paos.rows(), rank));
      require_workspace(base, o.ccsd.mp2.memory_bytes);
    }
    CorrelationIntegrals fit(ao, o.ccsd.mp2.integrals);
    const auto plan = plan_triples(ao, o.ccsd, triples, base, fit, coupled);
    if (plan.bytes >= timing.workspace_bytes) {
      timing.workspace_bytes = plan.bytes;
      timing.workers = plan.workers;
      timing.tile = plan.tile;
    }
    TripleStore store(o.ccsd, plan.disk_bytes);
    if (progress)
      progress(
          MemoryEstimate{MemoryStage::dlpno_triples, rhf_reference_bytes(ao, ref), plan.bytes});
    std::vector<TripleState> state(coupled ? triples.size() : 0);
    std::vector<std::vector<TripleBlock>> blocks(triples.size());
    for (size_t z = 0; z < triples.size(); ++z) {
      const auto& p = triples[z];
      const size_t r = p.energies.size();
      if (coupled) {
        auto& s = state[z];
        for (auto block : {&s.w, &s.v, &s.amplitudes[0], &s.amplitudes[1]})
          store.reserve(*block, matrix_bytes(r, checked_product(r, r)));
      }
      for (size_t first = 0; first < r; first += plan.tile) {
        auto& block = blocks[z].emplace_back();
        store.reserve(block, integral_bytes(r, p.neighbors.size(), std::min(plan.tile, r - first)));
      }
    }
    const Matrix virt = ref.coefficients.rightCols(orbitals.paos.rows());
    std::unique_ptr<AoPairSource> source;
    if (!o.ccsd.mp2.integrals.ri) source = std::make_unique<AoPairSource>(ao);
    for (const auto& [atoms, slots] : groups) {
      fit.select(atoms);
      fit.factor(plan.workers, progress);
      parallel_do(std::min<size_t>(slots.size(), plan.workers), [&](int id, int team) {
        for (size_t u = id; u < slots.size(); u += team) {
          const auto z = slots[u];
          build_triple(triples[z], graph, cc, orbitals.occupied, virt, source.get(), fit, plan.tile,
                       store, blocks[z], coupled ? &state[z] : nullptr);
        }
      });
    }
    if (coupled) {
      for (const auto& p : triples) result.iteration_t0_energy += p.energy;
      const double built = omp_get_wtime();
      timing.setup_seconds = built - start;
      if (progress) progress(result.space);
      iterate_triples(triples, state, store, plan.workers, o, result, progress);
      timing.iteration_seconds = omp_get_wtime() - built;
    }
    store.report(timing);
    for (auto& p : triples) {
      p.coefficients.resize(0, 0);
      p.energies.resize(0);
    }
  }
};

}  // namespace

DlpnoCcsdTResult run_dlpno_ccsd_t(const AoIntegrals& ao, const RhfResult& ref,
                                  const DlpnoCcsdTOptions& o, const ProgressCallback& progress) {
  validate_triples(o);
  DlpnoCcsdTResult result;
  detail::TriplesPreparation prep;
  prep.need_doi = o.t_cut_do || (o.t_cut_triples_weak && o.t_cut_do_pre);
  result.ccsd = detail::local_ccsd(ao, ref, o.ccsd, progress, &prep);
  if (!result.ccsd.converged) return result;
  const detail::ScopedThreads serial(1);
  const detail::PairGraph graph(result.ccsd.mp2);
  size_t base = resident_bytes(result.ccsd, ref.coefficients.rows(), prep.bytes());
  auto triples = triangles(graph, o.max_weak_pairs, result.space, base, o.ccsd.mp2.memory_bytes,
                           ao.molecule().atoms.size());
  const Pass pass{ao, ref, o, progress, graph, prep, result, base};
  if (o.t_cut_triples_weak) {
    const auto start = omp_get_wtime();
    pass.run(triples, result.space.pre, Pass::Stage::preliminary);
    triples.erase(std::remove_if(triples.begin(), triples.end(),
                                 [&](const Triple& p) {
                                   if (std::abs(p.energy) >= o.t_cut_triples_weak) return false;
                                   ++result.space.screened;
                                   result.screened_energy += p.energy;
                                   return true;
                                 }),
                  triples.end());
    result.timing.pre_seconds = omp_get_wtime() - start;
  }
  const auto start = omp_get_wtime();
  pass.run(triples, result.space.refined, Pass::Stage::refined);
  for (const auto& p : triples) result.refined_energy += p.energy;
  result.timing.refined_seconds = omp_get_wtime() - start;
  if (o.mode == DlpnoTriplesMode::iterative && !triples.empty()) {
    detail::classify_triples(triples, result.space);
    pass.run(triples, result.space.iterative, Pass::Stage::coupled);
  } else {
    result.converged = true;
    if (progress) progress(result.space);
  }
  if (progress) progress(result.timing);
  if (result.converged) {
    const double delta = result.iteration_energy - result.iteration_t0_energy;
    result.triples_energy = result.screened_energy + result.refined_energy + delta;
    result.corrected_energy = *result.ccsd.corrected_energy + *result.triples_energy;
    if (!std::isfinite(*result.corrected_energy))
      throw std::runtime_error("Nonfinite corrected local triples energy");
  }
  return result;
}

}  // namespace tscf
