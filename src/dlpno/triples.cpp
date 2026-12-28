// Local triples driver. Retained CC edges determine the occupied graph.
// Each pass rebuilds its PAO, fitting and natural-orbital spaces independently.
#include "common/step.hpp"
#include "stability.hpp"
#include "common/workspace.hpp"
#include "pass_progress.hpp"
#include "triples.hpp"
#include "orbitals.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <mutex>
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
void require_workspace(size_t bytes, size_t budget, int threads, const char* data) {
  if (bytes > budget)
    insufficient_memory("Local triples", threads, budget, bytes, "memory", data);
}

// Enumerates each retained triangle once. Count weak edges by position,
// including both occurrences of ij in the triple iij.
std::vector<Triple> triangles(const PairGraph& graph, int limit, DlpnoTriplesSpace& space,
                              size_t& base, size_t budget, size_t atoms,
                              CorrelationIntegrals* provider, int threads,
                              const ProgressCallback& progress, size_t reference) {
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
      while (base > budget && provider) {
        const auto cached = provider->cache_bytes();
        if (!provider->shrink_ao(progress, checked_sum(reference, base))) break;
        base = checked_sum(base - cached, provider->cache_bytes());
      }
      require_workspace(base, budget, threads, "occupied graph");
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
                 const DlpnoCcsdResult& cc, const std::vector<Matrix>& densities,
                 int minimum, double cutoff, double floor) {
  Index rank = domain.energies.size();
  if (!rank) throw std::runtime_error("Empty triples PAO domain");
  // Retaining the complete domain makes both rotations unnecessary.
  if (cutoff == 0 || rank <= minimum) {
    if (!p.paos.empty()) p.rotation = domain.transform;
    p.coefficients = domain.virtuals;
    p.energies = domain.energies;
  } else {
    Matrix density = Matrix::Zero(rank, rank);
    double source_scale = 0;
    for (int u = 0; u < 3; ++u) {
      const auto& q = graph.get(p.key[u], p.key[(u + 1) % 3]);
      Matrix local;
      if (densities.empty()) local = pair_density(cc.doubles[q.id], q.i == q.j);
      const Matrix& d = densities.empty() ? local : densities[q.id];
      source_scale = std::max(source_scale, d.cwiseAbs().maxCoeff());
      const Matrix s = domain.virtuals.transpose() * q.coefficients;
      density.noalias() += (1.0 / 3) * s * d * s.transpose();
    }
    if (!density.allFinite()) throw std::runtime_error("Nonfinite TNO density");
    Eigen::SelfAdjointEigenSolver<Matrix> solver(density);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Triples density eigensolve failed");
    check_occupations(solver.eigenvalues(), "TNO", source_scale);
    rank = std::max<Index>(minimum, (solver.eigenvalues().array() >= cutoff).count());
    const Matrix u = solver.eigenvectors().rightCols(rank);
    solver.compute(u.transpose() * domain.energies.asDiagonal() * u);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Triples Fock eigensolve failed");
    if (!p.paos.empty()) p.rotation = domain.transform * u * solver.eigenvectors();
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
  // The graph holds a second copy of the independent T1 basis, in addition
  // to the input coefficients, energies and converged single amplitudes.
  for (const auto& s : cc.mp2.cc_singles) {
    const size_t rank = s.energies.size();
    bytes = checked_sum(bytes, checked_sum(1024,
        checked_sum(checked_product(2, matrix_bytes(a, rank)), array_bytes<double>(3 * rank))));
  }
  return bytes;
}

// Form a per-atom union over both domain selections before dropping the
// packed AO rows. The iterative pass uses the refined fitting and PAO sets.
void cache_orbitals(TriplesPreparation& prep, const RhfResult& ref, int workers,
                    const std::vector<Triple>& triples, const DlpnoCcsdTOptions& options,
                    size_t& base, DlpnoTriplesTiming& timing,
                    const ProgressCallback& progress, size_t reference) {
  const double start = steady_seconds();
  auto& fit = *prep.fit;
  const auto& o = prep.orbitals;
  auto& cache = prep.orbital_cache;
  const auto budget = options.ccsd.mp2.memory_bytes;
  const size_t a = ref.coefficients.rows(), atoms = prep.locality.atom_paos.size();
  size_t bytes = checked_product(atoms, checked_sum(sizeof(OrbitalBlock),
                                                    array_bytes<Index>(o.paos.cols())));
  const auto shrink = [&] {
    return fit.shrink_ao(progress, checked_sum(reference, checked_sum(base, fit.cache_bytes())));
  };
  while (checked_sum(base, checked_sum(fit.cache_bytes(), bytes)) > budget && shrink()) {}
  require_workspace(checked_sum(base, checked_sum(fit.cache_bytes(), bytes)), budget, workers,
                    "LMO/PAO cache metadata");
  Step selection(progress, "LMO/PAO projection domain selection",
                 checked_sum(reference, checked_sum(base, checked_sum(fit.cache_bytes(), bytes))),
                 disk_bytes(fit.ao_stats()));
  cache.resize(atoms);
  for (auto& block : cache) block.pao_column.assign(o.paos.cols(), -1);
  // Mark required PAOs independently of the threshold ordering chosen by the user.
  const auto include = [&](double doi, double mkn) {
    const auto selection = select_domains(prep.locality, doi, mkn);
    for (const auto& p : triples) {
      const auto paos = combine(selection.paos, p.key);
      for (auto atom : combine(selection.fitting_atoms, p.key))
        for (auto u : paos) cache[atom].pao_column[u] = 0;
    }
  };
  if (options.t_cut_triples_weak) include(options.t_cut_do_pre, options.t_cut_mkn_pre);
  include(options.t_cut_do, options.t_cut_mkn);
  const auto metadata = bytes;
  for (Index atom = 0; atom < Index(atoms); ++atom) {
    auto& block = cache[atom];
    block.width = o.occupied.cols();
    for (auto& col : block.pao_column)
      if (col == 0) col = block.width++;
    if (block.width == o.occupied.cols()) continue;
    const size_t rows = fit.select({atom});
    bytes = checked_sum(bytes, matrix_bytes(rows, checked_product(block.width, block.width)));
  }
  size_t peak = 0;
  for (;;) {
    size_t live = checked_sum(base, checked_sum(fit.cache_bytes(), metadata));
    peak = live;
    for (Index atom = 0; atom < Index(atoms); ++atom) {
      const auto width = cache[atom].width;
      if (width != o.occupied.cols()) {
        const auto count = fit.select({atom});
        live = checked_sum(live, matrix_bytes(count, checked_product(width, width)));
        peak = std::max(peak, checked_sum(live, checked_sum(matrix_bytes(a, width),
                                                           fit.fit_bytes(workers))));
      }
      live -= fit.atom_bytes(atom);
    }
    if (peak <= budget) break;
    if (!shrink()) require_workspace(peak, budget, workers, "LMO/PAO cache");
  }
  selection.finish();
  // The CC iterations released the AO read cache. Restore enough rows to
  // keep the projection team busy, bounded by the atom-by-atom peak above.
  const auto panel = checked_product(2 * size_t(workers), array_bytes<double>(triangular_size(a)));
  peak += fit.grow_ao(std::min(panel, budget - peak));
  const auto disk = disk_bytes(fit.ao_stats());
  if (progress) progress(MemoryEstimate{MemoryStage::dlpno_triples, reference, peak, disk});
  Step projection(progress, "LMO/PAO projection", checked_sum(reference, peak), disk);
  const Matrix paos = ref.coefficients.rightCols(o.paos.rows()) * o.paos;
  for (Index atom = 0; atom < Index(atoms); ++atom) {
    auto& block = cache[atom];
    if (block.width == o.occupied.cols()) {
      fit.release_atom(atom);
      continue;
    }
    Step block_step(progress, "Projection atom " + std::to_string(atom + 1),
                    checked_sum(reference, peak), disk);
    Matrix frame(a, block.width);
    frame.leftCols(o.occupied.cols()) = o.occupied;
    for (Index u = 0; u < paos.cols(); ++u)
      if (block.pao_column[u] >= 0) frame.col(block.pao_column[u]) = paos.col(u);
    fit.select({atom});
    block.rows = fit.three_center(frame, frame, workers);
    block_step.finish();
    fit.release_atom(atom);
  }
  timing.ao = fit.ao_stats();
  fit.release_ao();
  base = checked_sum(base, checked_sum(fit.cache_bytes(), bytes));
  timing.orbital_cache_bytes = bytes;
  projection.finish();
  timing.orbital_cache_seconds = steady_seconds() - start;
  timing.workspace_bytes = peak;
  timing.workers = workers;
}

// Runs one set of TNO transformations in groups sharing a metric. All
// callbacks and reductions run on the caller in a fixed order.
struct Pass {
  using Stage = TriplesDispatch::Stage;
  const AoIntegrals& ao;
  const RhfResult& ref;
  const DlpnoCcsdTOptions& o;
  const ProgressCallback& progress;
  const PairGraph& graph;
  const TriplesPreparation& prep;
  DlpnoCcsdTResult& result;
  size_t resident;
  const std::vector<Matrix>& densities;
  // Keep one shared span in the first eigensolver's reserved workspace.
  // A different domain releases it before starting another solve.
  Indices cached_paos{};
  PaoDomain cached_domain{};
  // Refined and coupled passes have identical fitting selections. Consume
  // each retained factor once in the coupled pass, in fitting-domain order.
  MetricCache metrics{};

  // Builds and evaluates all surviving triples at the selected thresholds.
  void run(std::vector<Triple>& triples, TnoSpace& ranks, Stage stage,
           size_t first = 0, size_t limit = SIZE_MAX) {
    const auto start = steady_seconds();
    const bool pre = stage == Stage::preliminary, coupled = stage == Stage::coupled;
    limit = std::min(limit, triples.size());
    if (first >= limit) return;
    const auto& cc = result.ccsd;
    const auto& orbitals = prep.orbitals;
    auto& timing = result.timing;
    auto& profile = pre ? timing.preliminary : coupled ? timing.coupled : timing.refined;
    const bool ri = o.ccsd.mp2.integrals.ri;
    const double doi = pre ? o.t_cut_do_pre : o.t_cut_do;
    const auto reference = rhf_reference_bytes(ao, ref);
    const std::string name = pre ? "Preliminary (T0)" : coupled ? "Local (T)" : "Refined (T0)";
    const auto carried = metrics.bytes();
    size_t base = checked_sum(resident, carried);
    Step selection_step(progress, name + " domain selection", checked_sum(reference, base));
    const auto selection = select_domains(prep.locality, doi, pre ? o.t_cut_mkn_pre : o.t_cut_mkn);
    const size_t a = ref.coefficients.rows(), workers = std::min<size_t>(ao.threads(), limit - first);
    const auto budget = o.ccsd.mp2.memory_bytes;
    // The 32 AO squares in resident_bytes include 12 shared, four for
    // optional pair densities and 16 for the first eigensolver and output.
    const auto scratch = checked_product(16 * (workers - 1), matrix_bytes(a, a));
    const bool save_metrics = ri && stage == Stage::refined && o.mode == DlpnoTriplesMode::iterative;
    size_t coupled_output = 0;
    std::map<Indices, std::vector<size_t>> groups, domains;
    size_t keys = 0;
    for (size_t z = first; z < limit; ++z) {
      auto& p = triples[z];
      auto paos = combine(selection.paos, p.key);
      p.fit = combine(selection.fitting_atoms, p.key);
      groups[p.fit].push_back(z);
      if (ri) base = checked_sum(base, array_bytes<Index>(paos.size()));
      auto& slots = domains[paos];
      if (slots.empty()) keys = checked_sum(keys, array_bytes<Index>(paos.size()));
      slots.push_back(z);
      // The coupled pass can retain more TNOs. Bound its output by every
      // PAO span before letting optional metrics survive the next solve.
      if (save_metrics)
        coupled_output = checked_sum(coupled_output,
            matrix_bytes(1 + orbitals.paos.rows() + paos.size(), paos.size()));
      if (ri) p.paos = std::move(paos);
      require_workspace(checked_sum(base, checked_sum(keys, scratch)), budget, ao.threads(), "TNO domains");
    }
    // Solve each distinct PAO span once. Limit the number of live domains
    // to the team size, then distribute even a single shared domain's triples.
    const auto tno_base = checked_sum(base, checked_sum(keys, scratch));
    selection_step.finish();
    size_t batch_id = 0, domain_id = 0;
    const bool reuse = domains.size() == 1 && cached_paos == domains.begin()->first &&
                       cached_domain.energies.size();
    if (!reuse) {
      cached_domain = {};
      cached_paos = {};
    }
    auto next = domains.begin();
    while (next != domains.end()) {
      std::vector<const Indices*> inputs;
      std::vector<std::pair<size_t, size_t>> tasks;
      while (next != domains.end() && inputs.size() < workers) {
        const auto& [indices, slots] = *next++;
        for (auto z : slots) tasks.emplace_back(z, inputs.size());
        inputs.push_back(&indices);
      }
      // Before diagonalization, bound each retained rank by its PAO span.
      auto upper = checked_sum(base, checked_sum(keys, scratch));
      for (const auto& [z, d] : tasks)
        upper = checked_sum(upper, matrix_bytes(1 + orbitals.paos.rows() + triples[z].paos.size(),
                                               inputs[d]->size()));
      const auto estimate = checked_sum(reference, upper);
      Step batch(progress, name + " TNO batch " + std::to_string(++batch_id), estimate);
      std::vector<double> seconds(inputs.size());
      std::vector<std::string> labels;
      for (size_t i = 0; i < inputs.size(); ++i) {
        labels.push_back(name + (reuse ? " cached PAO domain " : " PAO domain ") +
                         std::to_string(++domain_id));
        if (progress) progress(DlpnoStep{labels.back(), estimate, 0, {}});
      }
      std::vector<PaoDomain> solved(inputs.size());
      const auto solve = [&](size_t i, int) {
        const auto begin = steady_seconds();
        if (reuse) solved[i] = std::move(cached_domain);
        else solved[i] = solve_domain(ref, orbitals, *inputs[i], false);
        seconds[i] = steady_seconds() - begin;
        if (!doi && solved[i].energies.size() != orbitals.paos.rows())
          throw std::runtime_error("Incomplete triples PAO span");
      };
      if (inputs.size() == 1) solve(0, 0);
      else parallel_dynamic(inputs.size(), workers, solve);
      if (progress)
        for (size_t i = 0; i < inputs.size(); ++i)
          progress(DlpnoStep{labels[i], estimate, 0, seconds[i]});
      Step tno(progress, name + " TNO construction", estimate);
      std::mutex accounting;
      parallel_dynamic(tasks.size(), workers, [&](size_t i, int) {
        const auto [z, domain] = tasks[i];
        auto& p = triples[z];
        double cutoff = pre ? o.t_cut_tno_pre : o.t_cut_tno;
        if (coupled) cutoff = o.iterative_tno_cutoff(p.weak);
        if (!std::isfinite(cutoff)) throw std::invalid_argument("Nonfinite TNO cutoff");
        select_tnos(p, solved[domain], graph, cc, densities, o.min_tnos, cutoff,
                    o.ccsd.denominator_threshold);
        // Transfer each completed output from worker scratch to retained
        // storage before allowing the worker to take another task.
        const auto bytes = matrix_bytes(1 + orbitals.paos.rows() + p.paos.size(), p.energies.size());
        std::lock_guard<std::mutex> lock(accounting);
        base = checked_sum(base, bytes);
        require_workspace(checked_sum(base, checked_sum(keys, scratch)), budget, ao.threads(), "TNO domains");
      });
      tno.finish();
      if (domains.size() == 1 && !coupled && (pre || o.mode == DlpnoTriplesMode::iterative)) {
        cached_paos = *inputs.front();
        cached_domain = std::move(solved.front());
      }
      batch.finish();
    }
    domains.clear();
    const auto tno_peak = checked_sum(base, checked_sum(keys, scratch));
    timing.workspace_bytes = std::max(timing.workspace_bytes, tno_peak);
    for (size_t z = first; z < limit; ++z) {
      const size_t rank = triples[z].energies.size();
      ranks.min_rank = ranks.triples ? std::min(rank, ranks.min_rank) : rank;
      ranks.max_rank = std::max(rank, ranks.max_rank);
      ranks.total_rank += rank;
      ++ranks.triples;
    }
    profile.tno_seconds += steady_seconds() - start;
    profile.groups += groups.size();
    if (progress) progress(TriplesDispatch{stage, limit - first, groups.size()});
    auto& fit = *prep.fit;
    // Optional factors must fit alongside the current plan, and cannot
    // force a smaller contraction batch or a spill of coupled amplitudes.
    auto plan = plan_triples(ao, o.ccsd, triples, base - carried, fit, coupled, groups.size());
    metrics.trim(budget - plan.bytes);
    plan.bytes += metrics.bytes();
    size_t factor_budget = 0;
    if (save_metrics) {
      const auto next_tno = checked_sum(tno_base, coupled_output);
      const auto spare = budget - std::min(budget, std::max(next_tno, plan.bytes));
      for (const auto& group : groups) {
        if (factor_budget == spare) break;
        const auto q = fit.select(group.first);
        const auto bytes = MetricCache::entry_bytes(group.first, checked_product(q, q));
        factor_budget += std::min(bytes, spare - factor_budget);
      }
      plan.bytes += factor_budget;
    }
    if (!timing.tile || plan.bytes >= timing.workspace_bytes) {
      timing.workspace_bytes = std::max(timing.workspace_bytes, plan.bytes);
      timing.workers = plan.workers;
      timing.tile = plan.tile;
    }
    profile.workers = plan.workers;
    profile.tile = plan.tile;
    if (ri) profile.metric_batch = std::max(profile.metric_batch, plan.metric_batch);
    const auto memory = checked_sum(reference, plan.bytes);
    Step setup(progress, name + " integral storage", memory, plan.disk_bytes);
    TripleStore store(o.ccsd, plan.disk_bytes, plan.spill_t);
    // The scratch root now exists, but no payload has been written yet.
    if (progress) progress(MemoryEstimate{MemoryStage::dlpno_triples, reference,
                                          std::max(plan.bytes, tno_peak), plan.disk_bytes});
    std::vector<TripleState> state(coupled ? triples.size() : 0);
    std::vector<size_t> order;
    if (coupled) {
      for (auto* stats : {&timing.numerators, &timing.amplitudes}) {
        stats->logical = plan.persistent / 2;
        stats->automatic = o.ccsd.storage_mode() == DlpnoStorageMode::automatic;
      }
      order = prepare_triple_storage(triples, state, cc.mp2.occupied_fock, o.f_cut_t,
                                     store, plan, timing);
    }
    const Matrix virt = ri ? Matrix{} : Matrix(ref.coefficients.rightCols(orbitals.paos.rows()));
    std::unique_ptr<AoPairSource> source;
    if (!ri) {
      source = std::make_unique<AoPairSource>(ao);
      source->cache_quartets(plan.eri_bytes, plan.workers);
    }
    // Batch independent fitting domains. Keep metric callbacks on the caller
    // and schedule individual triples across domains, even for singleton groups.
    std::vector<TriplesProfile> counters(plan.workers);
    std::vector<RiPanels> panels(plan.workers);
    for (auto& panel : panels) panel.rows = plan.ri_rows;
    PassProgress status(progress, DlpnoProgress::Stage::triples, limit - first);
    setup.finish();
    batch_id = 0;
    auto group = groups.begin();
    while (group != groups.end()) {
      Step batch(progress, name + " integral batch " + std::to_string(++batch_id),
                 memory, plan.disk_bytes);
      std::vector<const Indices*> fits;
      std::vector<std::pair<size_t, size_t>> tasks;
      while (group != groups.end() && fits.size() < plan.metric_batch) {
        const auto& [atoms, slots] = *group++;
        for (auto z : slots) tasks.emplace_back(z, fits.size());
        fits.push_back(&atoms);
      }
      std::vector<Matrix> factors(fits.size());
      if (ri) {
        Step domain(progress, name + " fitting batch " + std::to_string(batch_id),
                    memory, plan.disk_bytes);
        size_t hits = 0;
        factors = factor_domains(fit, fits, o.ccsd.mp2.integrals.metric_cutoff,
                                 plan.workers, progress, coupled ? &metrics : nullptr, &hits);
        const auto seconds = domain.finish();
        if (hits < fits.size()) profile.metric_seconds += seconds;
      }
      Step contractions(progress, name + " transformation and contraction", memory, plan.disk_bytes);
      // Start expensive TNO spaces early. Results and energies are still
      // stored by original triple index and reduced in the original order.
      if (ri && tasks.size() > size_t(plan.workers))
        std::stable_sort(tasks.begin(), tasks.end(), [&](const auto& left, const auto& right) {
          return triples[left.first].energies.size() > triples[right.first].energies.size();
        });
      parallel_dynamic(tasks.size(), plan.workers, [&](size_t index, int id) {
        const auto [z, domain] = tasks[index];
        build_triple(triples[z], graph, cc, orbitals.occupied, virt, source.get(),
                     prep.orbital_cache, factors[domain], counters[id], panels[id], plan.tile, store,
                     plan.reuse, coupled ? &state[z] : nullptr);
      });
      contractions.finish();
      if (factor_budget)
        for (size_t i = 0; i < factors.size(); ++i)
          if (MetricCache::entry_bytes(*fits[i], factors[i].size()) <= factor_budget - metrics.bytes())
            metrics.save(*fits[i], std::move(factors[i]));
      batch.finish();
      status.advance(tasks.size());
    }
    for (const auto& c : counters) {
      profile.transform_worker_seconds += c.transform_worker_seconds;
      profile.contraction_worker_seconds += c.contraction_worker_seconds;
    }
    panels.clear();
    source.reset();
    if (coupled) {
      for (const auto& p : triples) result.iteration_t0_energy += p.energy;
      const double built = steady_seconds();
      timing.setup_seconds = built - start;
      if (progress) progress(result.space);
      // Transformation panels are gone. Reuse their allowance without
      // changing the storage tier, worker count or overall peak.
      const auto spare = plan.bytes - plan.iteration_bytes;
      const auto iteration_memory = checked_sum(reference, plan.bytes);
      Step solver(progress, "Local (T) amplitude solver", iteration_memory, plan.disk_bytes);
      iterate_triples(triples, state, store, plan.workers, o, result, progress,
                      iteration_memory, plan.disk_bytes, spare, order);
      solver.finish();
      timing.iteration_seconds = steady_seconds() - built;
    }
    store.report(timing);
    for (size_t z = first; z < limit; ++z) {
      auto& p = triples[z];
      p.rotation.resize(0, 0);
      Indices{}.swap(p.paos);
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
  // Independent tasks use single-threaded BLAS inside parallel_dynamic.
  // Leave caller-side PAO products and singleton solves the full team.
  const detail::ScopedThreads threads(ao.threads());
  const detail::PairGraph graph(result.ccsd.mp2);
  size_t base = resident_bytes(result.ccsd, ref.coefficients.rows(), prep.bytes());
  const auto cache = prep.fit ? prep.fit->cache_bytes() : 0;
  base = checked_sum(base, cache);
  const auto reference = rhf_reference_bytes(ao, ref);
  size_t graph_bound = base;
  for (const auto& edge : graph.pairs) {
    const auto lists = array_bytes<Index>(2 * (edge.neighbors.size() + ao.molecule().atoms.size()));
    graph_bound = checked_sum(graph_bound, checked_product(edge.neighbors.size(), checked_sum(1024, lists)));
  }
  Step screening(progress, "Occupied triples screening", checked_sum(reference, graph_bound),
                 prep.fit ? disk_bytes(prep.fit->ao_stats()) : 0);
  auto triples = triangles(graph, o.max_weak_pairs, result.space, base, o.ccsd.mp2.memory_bytes,
                           ao.molecule().atoms.size(), prep.fit.get(), ao.threads(), progress, reference);
  screening.finish();
  if (!triples.empty() && o.ccsd.mp2.integrals.ri) {
    base -= prep.fit->cache_bytes();  // Projection replaces the AO payload with the orbital cache.
    cache_orbitals(prep, ref, ao.threads(), triples, o, base, result.timing, progress, reference);
  }
  // One of the six a-by-r buffers per pair holds coefficients. Three
  // cover MP2 amplitudes, integrals and CC doubles. Use the remaining two
  // and four shared AO squares for densities and temporary products.
  // Otherwise form densities on demand inside TNO worker scratch.
  Step density_step(progress, "Triples pair densities", checked_sum(reference, base));
  std::vector<Matrix> densities;
  size_t bytes = array_bytes<Matrix>(graph.pairs.size()), allowance = 0, largest = 0;
  const size_t a = ref.coefficients.rows();
  for (const auto& q : graph.pairs) {
    const size_t rank = q.energies.size();
    const auto square = matrix_bytes(rank, rank);
    bytes = checked_sum(bytes, square);
    largest = std::max(largest, square);
    allowance = checked_sum(allowance, checked_product(2, matrix_bytes(a, rank)));
  }
  const auto team = std::min<size_t>(graph.pairs.size(), ao.threads());
  const auto peak = checked_sum(bytes, checked_product(3 * team, largest));
  if (!triples.empty() && peak <= checked_sum(allowance, checked_product(4, matrix_bytes(a, a))) &&
      (o.t_cut_tno || (o.t_cut_triples_weak && o.t_cut_tno_pre))) {
    densities.resize(graph.pairs.size());
    detail::parallel_dynamic(graph.pairs.size(), ao.threads(), [&](size_t i, int) {
      const auto& q = graph.pairs[i];
      densities[q.id] = detail::pair_density(result.ccsd.doubles[q.id], q.i == q.j);
    });
  }
  density_step.finish();
  Pass pass{ao, ref, o, progress, graph, prep, result, base, densities};
  if (o.t_cut_triples_weak) {
    const auto start = steady_seconds();
    auto& timing = result.timing;
    // Sample evenly across the ordered graph. If fewer than one in four
    // would be screened, refine everything, including the sampled triples.
    // Otherwise reuse the sample and screen only the remaining candidates.
    if (o.auto_triples_pre && triples.size() > 16) {
      timing.sampled = std::min<size_t>(32, triples.size() / 4);
      for (size_t i = 0; i < timing.sampled; ++i)
        std::swap(triples[i], triples[i * triples.size() / timing.sampled]);
      pass.run(triples, result.space.pre, Pass::Stage::preliminary, 0, timing.sampled);
      for (size_t i = 0; i < timing.sampled; ++i)
        if (std::abs(triples[i].energy) < o.t_cut_triples_weak) ++timing.sample_hits;
      timing.stopped_early = timing.sample_hits * 4 < timing.sampled;
    }
    if (!timing.stopped_early)
      pass.run(triples, result.space.pre, Pass::Stage::preliminary, timing.sampled);
    // Undo the sample permutation before summation and stable classification.
    for (size_t i = timing.sampled; i-- > 0;)
      std::swap(triples[i], triples[i * triples.size() / timing.sampled]);
    if (!timing.stopped_early) {
      // Preserve the coarse energy only for triples omitted from refinement.
      const auto screened = [&](const Triple& p) {
        if (std::abs(p.energy) >= o.t_cut_triples_weak) return false;
        ++result.space.screened;
        result.screened_energy += p.energy;
        return true;
      };
      triples.erase(std::remove_if(triples.begin(), triples.end(), screened), triples.end());
    }
    result.timing.pre_seconds = steady_seconds() - start;
  }
  const auto start = steady_seconds();
  pass.run(triples, result.space.refined, Pass::Stage::refined);
  for (const auto& p : triples) result.refined_energy += p.energy;
  result.timing.refined_seconds = steady_seconds() - start;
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
