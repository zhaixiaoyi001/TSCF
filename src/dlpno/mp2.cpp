// Screened occupied-pair MP2 and optional CC pair-space preparation.
#include "common/step.hpp"
#include "boys.hpp"
#include "common/workspace.hpp"
#include "pass_progress.hpp"
#include "pairs.hpp"
#include "overlaps.hpp"
#include "domains.hpp"
#include "orbitals.hpp"
#include "integrals/ao2mo.hpp"
#include "integrals/ri_tiles.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"
#include "tscf/correlation_integrals.hpp"

#include <cmath>
#include <map>
#include <stdexcept>

namespace tscf {
namespace {

using namespace detail;
using Eigen::Index;

// Checks solver controls before orbital preparation.
void validate(const DlpnoMp2Options& o) {
  if (o.volume_bytes < sizeof(double) ||
      (o.storage != DlpnoStorageMode::automatic && o.storage != DlpnoStorageMode::memory &&
       o.storage != DlpnoStorageMode::disk))
    throw std::invalid_argument("Invalid DLPNO storage mode or volume limit");
  if (o.min_pnos < 1 || o.max_iterations < 1 || o.diis_history < 0)
    throw std::invalid_argument("Invalid PNO-MP2 rank, iteration or history setting");
  for (double t : {o.energy_convergence, o.amplitude_convergence, o.denominator_threshold})
    if (!std::isfinite(t) || t <= 0)
      throw std::invalid_argument("PNO-MP2 tolerances must be finite and positive");
  for (double t : {o.t_cut_pno, o.t_cut_do, o.t_cut_mkn, o.t_cut_do_ij, o.t_cut_pre,
                   o.t_cut_do_pre, o.t_cut_pairs_mp2, o.t_cut_pairs})
    if (!std::isfinite(t) || t < 0)
      throw std::invalid_argument("Local thresholds must be finite and nonnegative");
  if (!o.integrals.ri && o.t_cut_mkn)
    throw std::invalid_argument("TCutMKN requires RI");
}

// Accounts for both orientations of distinct occupied orbitals.
double weight(Index i, Index j) { return i == j ? 1 : 2; }

// Bounds the retained pair payload in the common orthonormal virtual basis.
size_t pair_bytes(size_t v, size_t rank) {
  return checked_sum(matrix_bytes(v, rank), checked_product(3, matrix_bytes(rank, rank)));
}

// Shared data for the two screening passes. The factorization is scoped to
// one fitting domain, and all raw integral blocks die before iteration.
struct Preparation {
  const AoIntegrals& ao;
  const RhfResult& ref;
  const DlpnoOrbitals& orbitals;
  const DlpnoMp2Options& options;
  const ProgressCallback& progress;
  CorrelationIntegrals& provider;
  DlpnoTiming& timing;
  LocalDomains& stats;
  size_t base;

  // Replace the cache reservation in both the current and next pass.
  bool shrink(size_t& retained) {
    const auto before = provider.cache_bytes();
    if (!provider.shrink_ao(progress, checked_sum(rhf_reference_bytes(ao, ref), retained))) return false;
    base = checked_sum(base - before, provider.cache_bytes());
    retained = checked_sum(retained - before, provider.cache_bytes());
    return true;
  }

  // Processes all pairs sharing one fitting and PAO domain in affordable
  // batches. Shrinks batches and tiles before rejecting the budget.
  void group(const std::string& name, const Indices& fit, const Indices& paos, const std::vector<size_t>& slots,
             const std::vector<Candidate>& candidates, const DlpnoMp2Options& controls,
             std::vector<PnoPair>& pairs, bool coarse, size_t& retained, PaoDomain& d) {
    const auto reference = rhf_reference_bytes(ao, ref);
    const size_t aux = provider.select(fit);
    const size_t v = orbitals.paos.rows(), n = orbitals.occupied.cols();
    const int workers = ao.threads();
    // Use the untruncated domain for the initial estimate. Reuse the same
    // model with the measured rank when planning the individual batches.
    const auto footprint = [&](size_t r, size_t batch, size_t width) {
      const size_t count = std::min(n, checked_product(2, batch));
      const auto blocks = checked_product(batch, matrix_bytes(r, r));
      const auto fixed = checked_sum(retained, blocks);
      const auto transform = checked_sum(fixed, aux ?
          checked_sum(provider.fit_bytes(workers),
                      checked_product(width == r ? 2 : 3,
                                      matrix_bytes(aux, checked_product(count, width)))) :
          ovov_workspace_bytes(ao, std::min(n, batch), r, width, workers));
      const auto build = checked_sum(fixed, checked_sum(matrix_bytes(aux, aux),
          checked_sum(coarse ? 0 : checked_product(batch, pair_bytes(v, r)),
                      checked_product(12 * std::min<size_t>(workers, batch), matrix_bytes(r, r)))));
      return std::make_pair(transform, build);
    };
    const auto rank = std::min(v, paos.size());
    const auto [transform_bound, build_bound] = footprint(rank, slots.size(), rank);
    const auto bound = std::min(options.memory_bytes, std::max(transform_bound, build_bound));
    Step domain(progress, name, checked_sum(reference, bound), disk_bytes(provider.ao_stats()));
    if (!d.energies.size()) {
      Step span(progress, "PAO semicanonicalization", checked_sum(reference, retained),
                disk_bytes(provider.ao_stats()));
      d = solve_domain(ref, orbitals, paos, true);
      span.finish();
    }
    const size_t r = d.energies.size();
    if (!r || (!options.t_cut_do && r != v))
      throw std::runtime_error("Empty or incomplete PAO domain");
    size_t batch = slots.size(), width = r;
    size_t batch_id = 0;
    for (size_t first = 0; first < slots.size(); first += batch) {
      batch = std::min(batch, slots.size() - first);
      size_t transform_peak = 0, build_peak = 0, eri = 0;
      for (;;) {
        const auto [transform, build] = footprint(r, batch, width);
        if (std::max(transform, build) <= options.memory_bytes) {
          const auto extra = provider.grow_ao(options.memory_bytes - std::max(transform, build));
          base += extra;
          retained += extra;
          timing.workers = workers;
          timing.batch = batch;
          timing.tile = width;
          if (!aux) eri = eri_cache_bytes(ao.overlap().rows(), options.memory_bytes - transform - extra);
          transform_peak = checked_sum(reference, transform + extra + eri);
          build_peak = checked_sum(reference, build + extra);
          timing.transform_bytes = std::max(timing.transform_bytes, transform + extra + eri);
          timing.pno_bytes = std::max(timing.pno_bytes, build + extra);
          break;
        }
        if (shrink(retained)) continue;
        if (batch > 1) batch = (batch + 1) / 2;
        else if (width > 1) width = (width + 1) / 2;
        else insufficient_memory("PNO-MP2", ao.threads(), options.memory_bytes,
                                 std::max(transform, build), provider.ao_stats().disk ? "disk" : "memory",
                                 "pair transform and PNO eigensolver");
      }
      const auto disk = disk_bytes(provider.ao_stats());
      Step batch_step(progress, "PNO-MP2 batch " + std::to_string(++batch_id) +
                      " (" + std::to_string(batch) + " pairs)",
                      std::max(transform_peak, build_peak), disk);
      std::vector<CorrelationIntegrals::Pair> requests;
      for (size_t k = first; k < first + batch; ++k) {
        const auto [i, j] = candidates[slots[k]];
        requests.emplace_back(i, j);
      }
      if (aux) {
        Step metric(progress, "Local metric factorization", transform_peak, disk);
        provider.factor(workers, progress);
        timing.fitting_seconds += metric.finish();
      }
      Step transform_step(progress, "Pair integral transformation", transform_peak, disk);
      // During contraction, reuse the eigensolver allowance in fit_bytes
      // for distant RI tiles. The fixed budget still covers whitening.
      const auto cache = aux ? metric_scratch_bytes(aux) : eri;
      const auto blocks = provider.pair_blocks(orbitals.occupied, d.coefficients, requests,
                                               workers, width, cache);
      timing.transform_seconds += transform_step.finish();
      Step build_step(progress, coarse ? "Pair screening energy" : "PNO construction",
                      build_peak, disk);
      parallel_ranges(batch, workers, [&](auto begin, auto end, int) {
        for (auto k = begin; k < end; ++k) {
          const auto [i, j] = requests[k];
          const double sum = orbitals.fock(i, i) + orbitals.fock(j, j);
          auto& p = pairs[slots[first + k]];
          if (coarse) {
            p.i = i;
            p.j = j;
            p.before = semicanonical_energy(blocks[k], d.energies, sum,
                                             controls.denominator_threshold);
          } else {
            p = build_pno_pair(i, j, blocks[k], d.energies, sum, controls);
            // Each domain uses its own PAO coordinates. All interpair
            // overlaps must instead use the same orthonormal virtual rows.
            p.coefficients = d.virtuals * p.coefficients;
            p.occupations.resize(0);
            if (options.prepare_cc) {
              p.paos = paos;
              p.fitting_atoms = fit;
            }
          }
        }
      });
      if (!coarse) {
        for (size_t k = first; k < first + batch; ++k)
          retained = checked_sum(retained, pair_bytes(v, pairs[slots[k]].initial.rows()));
      }
      timing.pno_seconds += build_step.finish();
      batch_step.finish();
    }
    domain.finish();
  }

  // Sorts work by auxiliary domain first so the same submetric is factored
  // once. Restores the original unique-pair order through the slot indices.
  std::vector<PnoPair> pass(const Locality& data, const std::vector<Candidate>& candidates,
                            bool coarse) {
    const auto reference = rhf_reference_bytes(ao, ref);
    Step selection_step(progress, coarse ? "Coarse domain selection" : "PNO domain selection",
                        checked_sum(base, reference), disk_bytes(provider.ao_stats()));
    const auto selection = select_domains(data, options.t_cut_do * (coarse ? 2 : 1),
                                         options.t_cut_mkn * (coarse ? 100 : 1));
    using Key = std::pair<Indices, Indices>;
    std::map<Key, std::vector<size_t>> groups;
    for (size_t k = 0; k < candidates.size(); ++k) {
      const auto [i, j] = candidates[k];
      Key key;
      if (options.integrals.ri)
        key.first = domain_union(selection.fitting_atoms[i], selection.fitting_atoms[j]);
      key.second = domain_union(selection.paos[i], selection.paos[j]);
      groups[std::move(key)].push_back(k);
    }
    auto controls = options;
    if (options.prepare_cc && !controls.retain_all_pnos)
      controls.t_cut_pno = std::min(controls.t_cut_pno, 1e-10);
    size_t retained = checked_sum(base, array_bytes<PnoPair>(candidates.size()));
    for (const auto& entry : groups) {
      const auto domain = array_bytes<Index>(entry.first.first.size() + entry.first.second.size());
      const auto copies = options.prepare_cc && !coarse ? 1 + entry.second.size() : 1;
      retained = checked_sum(retained, checked_sum(checked_product(copies, domain),
                                                   array_bytes<size_t>(entry.second.size())));
    }
    while (retained > options.memory_bytes && shrink(retained)) {}
    if (retained > options.memory_bytes)
      insufficient_memory("PNO-MP2", ao.threads(), options.memory_bytes, retained,
                          provider.ao_stats().disk ? "disk" : "memory", "pair metadata and cache");
    selection_step.finish();
    size_t domain = 0;
    std::vector<PnoPair> pairs(candidates.size());
    using Stage = DlpnoProgress::Stage;
    detail::PassProgress status(progress, coarse ? Stage::screening : Stage::pno, groups.size());
    // Consecutive fitting domains can share the same PAO span. Retain
    // just one solve in the existing domain workspace.
    const Indices* previous = nullptr;
    PaoDomain solved;
    for (const auto& [key, slots] : groups) {
      if (!coarse) {
        ++stats.domains;
        stats.max_fit_atoms = std::max(stats.max_fit_atoms, key.first.size());
        stats.max_paos = std::max(stats.max_paos, key.second.size());
      }
      const auto name = std::string(coarse ? "Screening" : "PNO") +
          " domain " + std::to_string(++domain) + " / " + std::to_string(groups.size());
      if (previous && *previous != key.second) solved = {};
      group(name, key.first, key.second, slots, candidates, controls, pairs, coarse, retained, solved);
      previous = &key.second;
      status.advance();
    }
    return pairs;
  }
};

// Counts packed Jacobi and DIIS storage using the actual truncated ranks.
int iteration_workers(const std::vector<PnoPair>& pairs, size_t base, size_t cached, int workers,
                      const DlpnoMp2Options& opts, DlpnoTiming& timing) {
  size_t packed = 0, largest = 0, stored = checked_sum(base, array_bytes<PnoPair>(pairs.size()));
  for (const auto& p : pairs) {
    const auto bytes = matrix_bytes(p.initial.rows(), p.initial.cols());
    packed = checked_sum(packed, bytes);
    largest = std::max(largest, bytes);
    stored = checked_sum(stored, pair_bytes(p.coefficients.rows(), p.initial.rows()));
    if (opts.prepare_cc)
      stored = checked_sum(stored, array_bytes<Index>(p.paos.size() + p.fitting_atoms.size()));
  }
  const size_t h = std::min(opts.diis_history, opts.max_iterations);
  const auto diis = h > 1 ? checked_sum(checked_product(2 * h, packed),
      checked_product(8, matrix_bytes(h + 1, h + 1))) : 0;
  const auto vectors = checked_sum(checked_product(3, packed), array_bytes<size_t>(pairs.size()));
  const auto fixed = checked_sum(stored, checked_sum(diis, vectors));
  workers = std::min<size_t>(workers, pairs.size());
  timing.projection_bytes = checked_product(3 * workers, largest);
  timing.iteration_bytes = checked_sum(fixed, checked_product(4 * workers, largest));
  if (opts.prepare_cc)
    timing.iteration_bytes = std::max(timing.iteration_bytes,
        checked_sum(checked_sum(stored, stored - cached), checked_product(12, largest)));
  return timing.iteration_bytes <= opts.memory_bytes ? workers : 0;
}

// Adds one retained dimension to the summary.
void record_rank(DlpnoSpace& space, size_t rank) {
  space.min_rank = space.pairs ? std::min(space.min_rank, rank) : rank;
  space.max_rank = std::max(space.max_rank, rank);
  space.total_rank += rank;
  ++space.pairs;
}

// Projects the converged solution into the CC spaces. Use the difference
// from the corrected retained-pair energy once, replacing the MP2 correction.
void prepare_cc_spaces(const std::vector<PnoPair>& pairs, const DlpnoOrbitals& o,
                       const DlpnoMp2Options& options, DlpnoMp2Result& result) {
  const double untruncated = result.energy + result.pno_correction;
  result.active_indices = o.active_indices;
  result.occupied_rotation = o.rotation;
  result.occupied_fock = o.fock;
  std::vector<bool> present(triangular_size(o.fock.rows()));
  for (const auto& p : pairs) present[pair_slot(p.i, p.j)] = true;
  result.cc_pairs.reserve(pairs.size());
  result.energy = 0;
  result.space = {};
  for (const auto& p : pairs) {
    auto q = rebuild_cc(p, o.fock(p.i, p.i) + o.fock(p.j, p.j), options);
    q.id = result.cc_pairs.size();
    // Keep original AO indices so the caller need not retain the compact
    // normalized PAO table from MP2 preparation.
    q.paos.reserve(p.paos.size());
    for (auto u : p.paos) q.paos.push_back(o.pao_sources[u]);
    q.fitting_atoms = p.fitting_atoms;
    for (Index k = 0; k < o.fock.rows(); ++k)
      if (present[pair_slot(p.i, k)] && present[pair_slot(p.j, k)])
        q.neighbors.push_back(k);
    result.energy += weight(p.i, p.j) * pair_energy(q.integrals, q.amplitudes);
    record_rank(result.space, q.amplitudes.rows());
    result.cc_pairs.push_back(std::move(q));
  }
  result.pno_correction = untruncated - result.energy;
}

}  // namespace

DlpnoMp2Result run_dlpno_mp2(const AoIntegrals& ao, const RhfResult& ref,
                             const DlpnoMp2Options& options, const ProgressCallback& progress) {
  return detail::local_mp2(ao, ref, options, progress, nullptr);
}

DlpnoMp2Result detail::local_mp2(const AoIntegrals& ao, const RhfResult& ref,
    const DlpnoMp2Options& options, const ProgressCallback& progress,
    TriplesPreparation* triples, std::unique_ptr<CorrelationIntegrals>* handoff) {
  validate(options);
  const detail::ScopedThreads threads(ao.threads());
  DlpnoMp2Result result;
  result.frozen = detail::validate_orbitals(ao, ref, options.orbitals);
  const Index n = ref.occupied - result.frozen, v = ref.coefficients.cols() - ref.occupied;
  if (progress) progress(CorrelationMode{options.integrals.ri});
  if (!n || !v) {
    resolve_auxiliary_basis(ao.molecule(), options.integrals);
    result.converged = true;
    result.corrected_energy = 0;
    if (progress) {
      progress(MemoryEstimate{MemoryStage::dlpno_mp2, detail::rhf_reference_bytes(ao, ref), 0});
      progress(result.space);
      progress(DlpnoTiming{});
    }
    return result;
  }
  if (ref.orbital_energies.head(ref.occupied).maxCoeff() >=
      ref.orbital_energies.tail(v).minCoeff())
    throw std::runtime_error("PNO-MP2 requires a positive RHF gap");
  const auto a = ao.overlap().rows();
  const auto reference = rhf_reference_bytes(ao, ref);
  auto preparation = orbital_bytes(a, n, options.orbitals.optimizer);
  auto base = preparation;
  if (base > options.memory_bytes)
    insufficient_memory("PNO-MP2 preparation", ao.threads(), options.memory_bytes, base,
                        "memory", "PAO and localization matrices");
  Moments position;
  const auto saved = checked_product(3, matrix_bytes(a, a));
  const bool reuse = options.t_cut_do_ij && options.t_cut_pre && options.orbitals.localize &&
                     n > 1 && saved <= options.memory_bytes - preparation;
  if (reuse) preparation += saved;
  auto o = prepare_orbitals(ao, ref, options.orbitals, progress, reuse ? &position : nullptr);
  base = checked_product(20, matrix_bytes(a, a));
  if (!o.paos.cols()) throw std::runtime_error("Empty PAO space");
  DlpnoTiming timing;
  auto& stats = result.domains;
  std::vector<PnoPair> pairs;
  {
    const auto memory = checked_sum(reference, base);
    Step auxiliary(progress, "Correlation integral setup", checked_sum(reference, preparation));
    auto provider = std::make_unique<CorrelationIntegrals>(ao, options.integrals, progress);
    auxiliary.finish();
    auto data = measure_locality(ao, ref, o, options, timing, triples && triples->need_doi,
                                 progress, &position);
    Step screening(progress, "Pair prescreening", memory);
    auto candidates = prescreen(ao, ref, o, data, options, stats, &position);
    position = {};
    screening.finish(DlpnoStep::Boundary::domains);
    provider->cache_ao(ao.threads(), options.memory_bytes - base, timing, options,
                       triples != nullptr, progress, memory);
    base = checked_sum(base, timing.cache_bytes);
    Preparation prep{ao, ref, o, options, progress, *provider, timing, stats, base};
    if (options.prepare_cc && options.t_cut_pairs_mp2 > 0) {
      const auto coarse = prep.pass(data, candidates, true);
      candidates.clear();
      for (const auto& p : coarse) {
        const double energy = weight(p.i, p.j) * p.before;
        if (p.i != p.j && std::abs(energy) < options.t_cut_pairs_mp2) {
          ++stats.eliminated;
          stats.eliminated_energy += energy;
        } else candidates.push_back({p.i, p.j});
      }
    }
    pairs = prep.pass(data, candidates, false);
    timing.ao = provider->ao_stats();
    timing.cache_bytes = provider->cache_bytes();
    base = prep.base;
    if (handoff) *handoff = std::move(provider);
    else base -= timing.cache_bytes;
    if (triples) {
      data.occupied_doi.resize(0, 0);
      triples->locality = std::move(data);
    }
  }
  for (auto& p : pairs) {
    const double energy = weight(p.i, p.j) * p.before;
    p.weak = options.prepare_cc && p.i != p.j && std::abs(energy) < options.t_cut_pairs;
    p.fixed = p.weak && (options.preset == PnoPreset::loose || options.preset == PnoPreset::normal);
    if (p.weak) ++stats.weak;
    else ++stats.strong;
    record_rank(result.space, p.integrals.rows());
    result.initial_energy += energy;
    result.pno_correction += weight(p.i, p.j) * (p.before - p.after);
  }
  int workers;
  while (!(workers = iteration_workers(pairs, base, handoff ? timing.cache_bytes : 0,
                                       ao.threads(), options, timing))) {
    if (!handoff || !(*handoff)->shrink_ao(progress, checked_sum(reference, base)))
      insufficient_memory("DLPNO-MP2 iterations", ao.threads(), options.memory_bytes,
                          timing.iteration_bytes, timing.ao.disk ? "disk" : "memory", "Jacobi and DIIS");
    base -= timing.cache_bytes;
    timing.cache_bytes = (*handoff)->cache_bytes();
    base = checked_sum(base, timing.cache_bytes);
    timing.ao = (*handoff)->ao_stats();
  }
  LocalOverlaps overlaps(options.memory_bytes - timing.iteration_bytes);
  if (options.max_iterations > 1) cache_pair_overlaps(overlaps, pairs, o.fock);
  timing.iteration_bytes += overlaps.bytes();
  timing.projection_bytes += overlaps.bytes();
  if (progress) {
    const auto peak = std::max({preparation, timing.grid_bytes, timing.transform_bytes, timing.pno_bytes,
                                timing.iteration_bytes});
    progress(MemoryEstimate{MemoryStage::dlpno_mp2, reference, peak, disk_bytes(timing.ao)});
    progress(result.space);
  }
  const auto memory = checked_sum(reference, timing.iteration_bytes);
  const auto disk = handoff ? disk_bytes(timing.ao) : 0;
  Step iterations(progress, "PNO-MP2 amplitude solver", memory, disk);
  detail::iterate_pairs(pairs, o.fock, workers, options, progress, result, timing, memory, disk, overlaps);
  timing.iteration_seconds = iterations.finish();
  if (result.converged && options.prepare_cc) {
    Step rebuild(progress, "CC pair space reconstruction", memory, disk);
    prepare_cc_spaces(pairs, o, options, result);
    if (triples) {
      triples->orbitals.pao_overlap_thresh = o.pao_overlap_thresh;
      triples->orbitals.occupied = std::move(o.occupied);
      triples->orbitals.paos = std::move(o.paos);
    }
    timing.pno_seconds += rebuild.finish();
    if (progress) progress(result.space);
  }
  stats.pno_correction = result.pno_correction;
  if (progress) {
    progress(stats);
    progress(timing);
  }
  return result;
}

}  // namespace tscf
