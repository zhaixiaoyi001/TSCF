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
#include "runtime/dynamic.hpp"
#include "tscf/correlation_integrals.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace tscf {
namespace {

using namespace detail;
using Eigen::Index;
using Groups = std::map<std::pair<Indices, Indices>, std::vector<size_t>>;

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
  if (!std::isfinite(o.coarse_fit_scale) || o.coarse_fit_scale < 1 ||
      (o.classify_coarse_pairs && !o.prepare_cc))
    throw std::invalid_argument("Invalid coarse MP2 screening controls");
  if ((!o.prepare_cc && (o.semicanonical_singles || o.semicanonical_doubles ||
                         o.weak_pairs != DlpnoWeakPairMode::coupled)) ||
      (o.semicanonical_mp2 && !o.semicanonical_doubles))
    throw std::invalid_argument("Invalid semicanonical CC preparation controls");
  if (o.t_cut_pno_singles && (!o.semicanonical_singles ||
      !std::isfinite(*o.t_cut_pno_singles) || *o.t_cut_pno_singles < 0))
    throw std::invalid_argument("The singles PNO threshold requires independent singles and a finite nonnegative cutoff");
  if (!(o.weak_integral_pno_scale >= 0 && o.weak_integral_pno_scale <= 1) ||
      (o.weak_integral_pno_scale != 1 &&
       (!o.semicanonical_mp2 || o.weak_pairs != DlpnoWeakPairMode::zero_doubles)))
    throw std::invalid_argument("Weak integral PNO scaling requires semicanonical MP2 and zero weak doubles");
  if (o.strong_pair_mask && !o.prepare_cc)
    throw std::invalid_argument("An explicit strong-pair mask requires CC preparation");
  if (o.full_occupied_interactions &&
      (!o.semicanonical_mp2 || o.weak_pairs == DlpnoWeakPairMode::coupled))
    throw std::invalid_argument("Full occupied interactions require semicanonical MP2 without weak doubles");
  if (!(o.t_scale_pno_core > 0 && o.t_scale_pno_core <= 1) ||
      (!o.prepare_cc && o.t_scale_pno_core != 1))
    throw std::invalid_argument("TScalePNOCore requires CC and must be in (0, 1]");
}

// Accounts for both orientations of distinct occupied orbitals.
double weight(Index i, Index j) { return i == j ? 1 : 2; }

// Compares the absolute pair energy in the selected screening convention.
bool below_pair_cutoff(const PnoPair& p, double cutoff, const DlpnoMp2Options& options) {
  return p.i != p.j &&
      std::abs(p.before) * (options.screen_ordered_pairs ? 1.0 : 2.0) < cutoff;
}

// Classifies a retained pair after coarse screening and any explicit replay.
bool weak_pair(const PnoPair& p, const DlpnoMp2Options& options,
               const std::vector<bool>& strong, const std::vector<bool>& coarse_weak) {
  const auto slot = pair_slot(p.i, p.j);
  if (!strong.empty()) return !strong[slot];
  return options.prepare_cc && (coarse_weak.empty()
      ? below_pair_cutoff(p, options.t_cut_pairs, options) : coarse_weak[slot]);
}

// Validates a supplied strong set before the screened pair preparation.
std::vector<bool> strong_mask(const DlpnoMp2Options& options, Index n) {
  if (!options.strong_pair_mask) return {};
  std::vector<bool> mask(triangular_size(n));
  for (const auto& [i, j] : *options.strong_pair_mask) {
    if (i < 0 || i > j || j >= n || mask[pair_slot(i, j)])
      throw std::invalid_argument("Invalid or duplicate strong-pair mask entry");
    mask[pair_slot(i, j)] = true;
  }
  for (Index i = 0; i < n; ++i)
    if (!mask[pair_slot(i, i)]) throw std::invalid_argument("Strong-pair mask omits a diagonal pair");
  return mask;
}

// Reports a unique weighted pair with an optional borrowed occupation spectrum.
void report_pair(const ProgressCallback& progress, const PnoPair& p,
                 DlpnoPairDiagnostic::Stage stage, DlpnoPairDiagnostic::Class classification,
                 double after, size_t paos, size_t fit, size_t rank) {
  const double w = weight(p.i, p.j);
  progress(DlpnoPairDiagnostic{stage, classification, size_t(p.i), size_t(p.j),
      w * p.before, w * after, paos, fit, rank, p.occupations.data(),
      size_t(p.occupations.size())});
}

// Only pairs involving an explicit semicore direction get the tighter cutoff.
bool semicore_pair(const DlpnoOrbitals& o, Index i, Index j) {
  return !o.semicore.empty() && (o.semicore[i] || o.semicore[j]);
}

// Bounds the retained pair payload in the common orthonormal virtual basis.
size_t pair_bytes(size_t v, size_t rank) {
  return checked_sum(matrix_bytes(v, rank), checked_product(3, matrix_bytes(rank, rank)));
}

// Bounds retained semicanonical T1 and optional independent T2 data.
size_t extra_pair_bytes(const PnoPair& p, size_t v) {
  const auto rank = p.singles.energies.size();
  const auto singles = checked_sum(matrix_bytes(v, rank), array_bytes<double>(rank));
  return checked_sum(singles, p.semicanonical_cc ? pair_bytes(v, p.semicanonical_cc->energies.size()) : 0);
}

// Raw occupied-major (i,u) integrals in normalized PAOs for one fitting atom.
// Negative entries mark columns absent from the union of both MP2 passes.
struct PairProjection {
  Indices occupied, paos;
  Index width = 0;
  Matrix integrals;
};

// Shared data for the two screening passes. Only whitening factors may
// survive both passes for subsequent semicanonical CC preparation.
struct Preparation {
  const AoIntegrals& ao;
  const RhfResult& ref;
  const DlpnoOrbitals& orbitals;
  const DlpnoMp2Options& options;
  const ProgressCallback& progress;
  CorrelationIntegrals& provider;
  DlpnoTiming& timing;
  LocalDomains& stats;
  const std::vector<bool>& strong, &coarse_weak, &screened;
  size_t base;
  MetricCache* metrics;
  std::vector<PairProjection> projection;
  size_t projection_bytes = 0;

  // Plans and builds one raw projection per fitting atom. Include all
  // fine-domain candidates to make screening independent of cache contents.
  void cache_projection(const Locality& data, const std::vector<Candidate>& candidates) {
    if (!options.integrals.ri || !options.prepare_cc || !options.t_cut_pairs_mp2 ||
        candidates.size() < 2) return;
    const size_t n = orbitals.occupied.cols(), p = orbitals.paos.cols();
    const size_t a = orbitals.occupied.rows(), atoms = data.atom_paos.size();
    const size_t budget = options.memory_bytes - base;
    size_t bytes = checked_product(atoms, checked_sum(sizeof(PairProjection),
                                                        array_bytes<Index>(n + p)));
    const auto staging = checked_sum(provider.fit_bytes(ao.threads()),
        checked_sum(matrix_bytes(a, n), checked_product(2, matrix_bytes(a, p))));
    const auto require_projection = [&] {
      const auto need = checked_sum(bytes, staging);
      if (need > budget)
        insufficient_memory("PNO-MP2", ao.threads(), options.memory_bytes, checked_sum(base, need),
                            provider.ao_stats().disk ? "disk" : "memory", "shared RI projection");
    };
    require_projection();
    projection.resize(atoms);
    for (auto& block : projection) {
      block.occupied.assign(n, -1);
      block.paos.assign(p, -1);
    }
    for (const double scale : {1.0, 2.0}) {
      const auto s = select_domains(data, options.t_cut_do * scale,
                                    options.t_cut_mkn * (scale == 1 ? 1 : options.coarse_fit_scale));
      for (const auto& [i, j] : candidates) {
        const auto paos = domain_union(s.paos[i], s.paos[j]);
        for (const auto atom : domain_union(s.fitting_atoms[i], s.fitting_atoms[j])) {
          auto& block = projection[atom];
          block.occupied[i] = block.occupied[j] = 0;
          for (auto u : paos) block.paos[u] = 0;
        }
      }
    }
    for (Index atom = 0; atom < Index(atoms); ++atom) {
      auto& block = projection[atom];
      Index occupied = 0;
      for (auto& i : block.occupied) if (i >= 0) i = occupied++;
      for (auto& u : block.paos) if (u >= 0) u = block.width++;
      if (!occupied) continue;
      bytes = checked_sum(bytes, matrix_bytes(provider.select({atom}),
                                               checked_product(occupied, block.width)));
      require_projection();
    }
    const auto panel = checked_product(2 * size_t(ao.threads()), array_bytes<double>(triangular_size(a)));
    const auto before = provider.cache_bytes();
    const auto growth = provider.grow_ao(std::min(panel, budget - bytes - staging));
    const auto peak = checked_sum(base + growth, checked_sum(bytes, staging));
    Step step(progress, "Shared occupied-PAO RI projection",
              checked_sum(rhf_reference_bytes(ao, ref), peak), disk_bytes(provider.ao_stats()));
    const Matrix normalized = ref.coefficients.rightCols(orbitals.paos.rows()) * orbitals.paos;
    for (Index atom = 0; atom < Index(atoms); ++atom) {
      auto& block = projection[atom];
      if (!block.width) continue;
      Indices occupied, paos;
      for (Index i = 0; i < Index(n); ++i) if (block.occupied[i] >= 0) occupied.push_back(i);
      for (Index u = 0; u < Index(p); ++u) if (block.paos[u] >= 0) paos.push_back(u);
      provider.select({atom});
      block.integrals = provider.three_center(orbitals.occupied(Eigen::placeholders::all, occupied),
          normalized(Eigen::placeholders::all, paos), ao.threads());
    }
    timing.pair_cache_seconds = step.finish();
    // The next passes consume the projection, so return the read buffers.
    if (growth) {
      while (provider.shrink_ao()) {}
      base = checked_sum(base - before, provider.cache_bytes());
    }
    timing.pair_cache_bytes = projection_bytes = bytes;
    timing.transform_bytes = std::max(timing.transform_bytes, peak);
  }

  // Gathers the raw rows of this domain, rotates the PAOs and whitens each
  // distinct occupied leg once. The fitting atom order matches the provider.
  std::vector<Matrix> projected_blocks(const Indices& fit, const Indices& paos,
      const Matrix& rotation, const std::vector<CorrelationIntegrals::Pair>& requests,
      const Matrix& whitening, int workers) const {
    const Index aux = whitening.cols();
    Indices slots(orbitals.occupied.cols(), -1), occupied;
    for (const auto& [i, j] : requests)
      for (const auto index : {i, j})
        if (slots[index] < 0) {
          slots[index] = occupied.size();
          occupied.push_back(index);
        }
    std::vector<Matrix> factors(occupied.size());
    parallel_ranges(occupied.size(), workers, [&](size_t first, size_t last, int) {
      Matrix raw(aux, paos.size()), rotated(aux, rotation.cols());
      for (size_t k = first; k < last; ++k) {
        Index row = 0;
        for (auto atom : fit) {
          const auto& b = projection[atom];
          const auto i = b.occupied[occupied[k]];
          for (Index u = 0; u < Index(paos.size()); ++u)
            raw.col(u).segment(row, b.integrals.rows()) =
                b.integrals.col(i * b.width + b.paos[paos[u]]);
          row += b.integrals.rows();
        }
        rotated.noalias() = raw * rotation;
        factors[k].noalias() = whitening * rotated;
      }
    });
    std::vector<Matrix> blocks(requests.size());
    parallel_ranges(requests.size(), workers, [&](size_t first, size_t last, int) {
      for (size_t k = first; k < last; ++k) {
        const auto [i, j] = requests[k];
        blocks[k].noalias() = factors[slots[i]].transpose() * factors[slots[j]];
      }
    });
    return blocks;
  }

  // Builds one independent screening result or PNO pair in its original slot.
  // All inputs except the destination are read-only during parallel dispatch.
  void build_pair(PnoPair& p, CorrelationIntegrals::Pair request, const Matrix& block,
                  const Indices& fit, const Indices& paos, const PaoDomain& d,
                  const DlpnoMp2Options& controls, const DlpnoMp2Options& semicore_controls,
                  bool coarse) const {
    const auto [i, j] = request;
    const double sum = orbitals.fock(i, i) + orbitals.fock(j, j);
    if (coarse) {
      p.i = i;
      p.j = j;
      p.before = semicanonical_energy(block, d.energies, sum,
                                       controls.denominator_threshold);
    } else {
      const bool semicore = semicore_pair(orbitals, i, j);
      const auto& pair_options = semicore ? semicore_controls : controls;
      p = build_pno_pair(i, j, block, d.energies, sum, pair_options);
      if (options.weak_integral_pno_scale != 1 &&
          ((!screened.empty() && screened[pair_slot(i, j)]) ||
           weak_pair(p, options, strong, coarse_weak))) {
        auto wide = pair_options;
        wide.t_cut_pno *= options.weak_integral_pno_scale;
        wide.retain_all_pnos |= options.weak_integral_pno_scale == 0;
        p = {};
        p = build_pno_pair(i, j, block, d.energies, sum, wide);
      }
      if (!options.report_pairs) p.occupations.resize(0);
      // Each domain uses its own PAO coordinates. All interpair
      // overlaps must instead use the same orthonormal virtual rows.
      p.coefficients = d.virtuals * p.coefficients;
      if (options.prepare_cc) {
        p.paos = paos;
        p.fitting_atoms = fit;
      }
      if ((options.semicanonical_singles && i == j) ||
          (options.semicanonical_doubles && !options.semicanonical_mp2)) {
        auto cc_options = options;
        if (semicore) cc_options.t_cut_pno *= options.t_scale_pno_core;
        if (options.semicanonical_doubles && !options.semicanonical_mp2)
          p.semicanonical_cc = cc_pair_space(
              build_pno_pair(i, j, block, d.energies, sum, cc_options), d.virtuals, sum);
        if (options.semicanonical_singles && i == j) {
          cc_options.t_cut_pno = options.singles_pno_cutoff();
          if (semicore) cc_options.t_cut_pno *= options.t_scale_pno_core;
          cc_options.semicanonical_doubles = true;  // Use the explicit cutoff as supplied.
          if (options.t_cut_pno_singles == 0.0) cc_options.retain_all_pnos = true;
          const auto s = build_pno_pair(i, i, block, d.energies, sum, cc_options);
          p.singles = {d.virtuals * s.coefficients, (sum - s.denominators.diagonal().array()) * 0.5};
        }
      }
    }
  }

  // Reports borrowed occupations on the caller before releasing them. Only
  // the fine pass retains numerical pair data beyond this batch.
  void finish_pair(PnoPair& p, size_t paos, size_t fit, bool coarse, size_t& retained) const {
    using Diagnostic = DlpnoPairDiagnostic;
    if (options.report_pairs && progress) {
      const auto classification = coarse && below_pair_cutoff(p, options.t_cut_pairs_mp2, options)
          ? Diagnostic::Class::eliminated : Diagnostic::Class::candidate;
      report_pair(progress, p, coarse ? Diagnostic::Stage::coarse : Diagnostic::Stage::fine,
                  classification, coarse ? p.before : p.after, paos, fit, p.initial.rows());
    }
    p.occupations.resize(0);
    if (!coarse) {
      const size_t v = orbitals.paos.rows();
      retained = checked_sum(retained, checked_sum(pair_bytes(v, p.initial.rows()), extra_pair_bytes(p, v)));
    }
  }

  // Bounds retained numerical data before any natural occupations are known.
  size_t payload_bytes(size_t rank) const {
    const auto copies = 1 + options.semicanonical_singles +
        (options.semicanonical_doubles && !options.semicanonical_mp2);
    return checked_sum(checked_product(copies, pair_bytes(orbitals.paos.rows(), rank)),
                       options.report_pairs ? array_bytes<double>(rank) : 0);
  }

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
             const DlpnoMp2Options& semicore_controls, std::vector<PnoPair>& pairs, bool coarse,
             size_t& retained, PaoDomain& d) {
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
          checked_sum(provider.fit_bytes(workers), checked_product(width == r ? 2 : 3,
                                        matrix_bytes(aux, checked_product(count, width)))) :
          ovov_workspace_bytes(ao, std::min(n, batch), r, width, workers));
      const auto build = checked_sum(fixed, checked_sum(matrix_bytes(aux, aux),
          checked_sum(coarse ? 0 : checked_product(batch, payload_bytes(r)),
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
          build_pair(pairs[slots[first + k]], requests[k], blocks[k], fit, paos, d,
                     controls, semicore_controls, coarse);
        }
      });
      for (size_t k = first; k < first + batch; ++k)
        finish_pair(pairs[slots[k]], paos.size(), fit.size(), coarse, retained);
      timing.pno_seconds += build_step.finish();
      batch_step.finish();
    }
    domain.finish();
  }

  // Charge retained matrices once per distinct domain and scratch once per
  // active worker. Metric, PAO, transform and PNO tasks use disjoint phases.
  std::pair<size_t, size_t> cached_bytes(const Groups::value_type& group, bool coarse,
                                         bool new_fit, bool new_span) const {
    const auto& [key, slots] = group;
    const size_t v = orbitals.paos.rows(), p = key.second.size(), rank = std::min(v, p);
    const size_t a = std::max(v, p), count = slots.size();
    size_t aux = 0;
    for (auto atom : key.first) aux = checked_sum(aux, projection[atom].integrals.rows());
    const auto metric = new_fit ? MetricCache::entry_bytes(key.first, checked_product(aux, aux)) : 0;
    const auto pao = new_span ? matrix_bytes(1 + v + p, rank) : 0;
    const auto legs = std::min<size_t>(orbitals.occupied.cols(), checked_product(2, count));
    const auto panels = matrix_bytes(aux, checked_product(legs, p + 2 * rank));
    const auto block = matrix_bytes(rank, rank);
    const auto scratch = std::max({metric_scratch_bytes(aux), checked_product(12, matrix_bytes(a, a)),
                                   panels});
    const auto output = checked_product(count, checked_sum(block, coarse ? 0 : payload_bytes(rank)));
    return {checked_sum(checked_sum(metric, pao), output), scratch};
  }

  // Processes several small cached domains per team. The provider's current
  // selection is mutable, so snapshot each distinct submetric on the caller.
  // The workers share only read-only inputs and populate disjoint output slots.
  // Reserve a complete team first. Additional domains share worker scratch.
  size_t cached_batch(Groups::const_iterator first, Groups::const_iterator end,
                      const std::vector<Candidate>& candidates, const DlpnoMp2Options& controls,
                      const DlpnoMp2Options& semicore_controls, std::vector<PnoPair>& pairs,
                      bool coarse, size_t& retained, size_t batch_id,
                      MetricCache::Weights& future_refs) {
    struct Task {
      const Groups::value_type& group;
      size_t metric, span;
      std::vector<CorrelationIntegrals::Pair> requests;
      std::vector<Matrix> blocks;
    };
    const int workers = ao.threads();
    std::vector<Task> tasks;
    std::vector<const Indices*> fits, spans;
    std::map<Indices, size_t> span_ids;
    std::vector<std::pair<size_t, size_t>> jobs;
    size_t bound = retained, live = retained, scratch = 0;
    for (auto it = first; it != end; ++it) {
      const auto& [key, slots] = *it;
      const bool new_fit = fits.empty() || *fits.back() != key.first;
      const auto [bytes, temporary] = cached_bytes(*it, coarse, new_fit, !span_ids.count(key.second));
      const auto count = std::min<size_t>(workers, tasks.size() + 1);
      const auto pairs_in_flight = std::min<size_t>(workers, checked_sum(jobs.size(), slots.size()));
      const auto v = orbitals.paos.rows();
      const auto build = checked_product(12 * pairs_in_flight, matrix_bytes(v, v));
      const auto next = checked_sum(checked_sum(live, bytes),
          std::max(build, checked_product(count, std::max(scratch, temporary))));
      // Evict optional factors before rejecting a required worker. Never
      // silently switch to a smaller team when the requested one cannot fit.
      if (tasks.size() >= size_t(workers) &&
          next > options.memory_bytes - (metrics ? metrics->bytes() : 0)) break;
      if (next > options.memory_bytes)
        insufficient_memory("PNO-MP2", workers, options.memory_bytes, next,
                            provider.ao_stats().disk ? "disk" : "memory", "parallel RI domains");
      if (metrics && metrics->bytes() > options.memory_bytes - next) {
        // Build counts only on the first eviction in this pass. Rescanning
        // all remaining groups per batch is quadratic under tight budgets.
        if (future_refs.empty())
          for (auto future = first; future != end; ++future) ++future_refs[future->first.first];
        metrics->trim(options.memory_bytes - next, future_refs);
      }
      live += bytes;
      scratch = std::max(scratch, temporary);
      bound = next;
      if (new_fit) fits.push_back(&key.first);
      const auto [span, added] = span_ids.emplace(key.second, spans.size());
      if (added) spans.push_back(&key.second);
      tasks.push_back({*it, fits.size() - 1, span->second, {}, {}});
      auto& requests = tasks.back().requests;
      for (auto slot : slots) {
        jobs.emplace_back(tasks.size() - 1, requests.size());
        const auto [i, j] = candidates[slot];
        requests.emplace_back(i, j);
      }
    }
    if (metrics) bound = checked_sum(bound, metrics->bytes());
    const auto peak = checked_sum(rhf_reference_bytes(ao, ref), bound);
    const auto disk = disk_bytes(provider.ao_stats());
    Step batch(progress, "PNO-MP2 batch " + std::to_string(batch_id) + " (" +
               std::to_string(jobs.size()) + " pairs)", peak, disk);
    Step metric(progress, "Local metric factorization", peak, disk);
    auto factors = factor_domains(provider, fits, options.integrals.metric_cutoff,
                                  workers, progress, metrics, &timing.metric_hits);
    timing.fitting_seconds += metric.finish();

    Step span(progress, "PAO semicanonicalization", peak, disk);
    std::vector<PaoDomain> solved(spans.size());
    parallel_dynamic(spans.size(), workers, [&](size_t i, int) {
      solved[i] = solve_domain(ref, orbitals, *spans[i], false);
      const auto r = solved[i].energies.size();
      if (!r || (!options.t_cut_do && r != orbitals.paos.rows()))
        throw std::runtime_error("Empty or incomplete PAO domain");
    });
    span.finish();
    Step transform(progress, "Pair integral transformation", peak, disk);
    // A single shared domain can still distribute its distinct occupied
    // legs and pair products across the team.
    const auto transform_domain = [&](size_t i, int team) {
      auto& task = tasks[i];
      const auto& [fit, paos] = task.group.first;
      const auto& w = factors[task.metric];
      task.blocks = projected_blocks(fit, paos, solved[task.span].transform, task.requests,
                                     w, team);
    };
    if (tasks.size() == 1) transform_domain(0, workers);
    else parallel_dynamic(tasks.size(), workers, [&](size_t i, int) { transform_domain(i, 1); });
    timing.transform_seconds += transform.finish();
    Step build(progress, coarse ? "Pair screening energy" : "PNO construction", peak, disk);
    parallel_dynamic(jobs.size(), workers, [&](size_t k, int) {
      const auto [i, j] = jobs[k];
      const auto& task = tasks[i];
      const auto& [key, slots] = task.group;
      build_pair(pairs[slots[j]], task.requests[j], task.blocks[j], key.first, key.second,
                 solved[task.span], controls, semicore_controls, coarse);
    });
    for (const auto& task : tasks) {
      const auto& [key, slots] = task.group;
      if (!future_refs.empty()) --future_refs.at(key.first);
      for (auto slot : slots)
        finish_pair(pairs[slot], key.second.size(), key.first.size(), coarse, retained);
    }
    timing.pno_seconds += build.finish();
    timing.transform_bytes = std::max(timing.transform_bytes, bound);
    timing.pno_bytes = std::max(timing.pno_bytes, bound);
    timing.cached_pair_blocks += jobs.size();
    if (metrics)
      for (size_t i = 0; i < fits.size(); ++i) metrics->save(*fits[i], std::move(factors[i]));
    timing.workers = workers;
    timing.batch = jobs.size();
    timing.tile = solved[tasks.back().span].energies.size();
    batch.finish();
    return tasks.size();
  }

  // Sorts work by auxiliary domain first so the same submetric is factored
  // once. Restores the original unique-pair order through the slot indices.
  std::vector<PnoPair> pass(const Locality& data, const std::vector<Candidate>& candidates,
                            bool coarse) {
    const auto reference = rhf_reference_bytes(ao, ref);
    Step selection_step(progress, coarse ? "Coarse domain selection" : "PNO domain selection",
                        checked_sum(base, reference), disk_bytes(provider.ao_stats()));
    const auto selection = select_domains(data, options.t_cut_do * (coarse ? 2 : 1),
                                         options.t_cut_mkn * (coarse ? options.coarse_fit_scale : 1));
    Groups groups;
    for (size_t k = 0; k < candidates.size(); ++k) {
      const auto [i, j] = candidates[k];
      Groups::key_type key;
      if (options.integrals.ri)
        key.first = domain_union(selection.fitting_atoms[i], selection.fitting_atoms[j]);
      key.second = domain_union(selection.paos[i], selection.paos[j]);
      groups[std::move(key)].push_back(k);
    }
    auto controls = options;
    auto semicore_controls = options;
    if (options.prepare_cc) {
      semicore_controls.t_cut_pno *= options.t_scale_pno_core;
      if (!options.semicanonical_mp2) {
        controls.semicanonical_doubles = semicore_controls.semicanonical_doubles = false;
        controls.t_cut_pno = std::min(controls.t_cut_pno, 1e-10);
        semicore_controls.t_cut_pno = std::min(semicore_controls.t_cut_pno, 1e-10);
      }
    }
    // The coarse and fine selections can differ. Drop coarse-only matrices
    // before sizing the next queue, preserving exact shared domains.
    if (metrics && !coarse)
      metrics->retain([&](const Indices& atoms) {
        const auto it = groups.lower_bound({atoms, {}});
        return it != groups.end() && it->first.first == atoms;
      });
    size_t retained = checked_sum(checked_sum(base, projection_bytes),
                                  array_bytes<PnoPair>(candidates.size()));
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
    if (!coarse)
      for (const auto& [key, slots] : groups) {
        ++stats.domains;
        stats.max_fit_atoms = std::max(stats.max_fit_atoms, key.first.size());
        stats.max_paos = std::max(stats.max_paos, key.second.size());
      }
    MetricCache::Weights future_refs;
    size_t batch_id = 0;
    for (auto it = groups.begin(); it != groups.end();) {
      if (projection_bytes) {
        const auto count = cached_batch(it, groups.end(), candidates, controls, semicore_controls,
                                        pairs, coarse, retained, batch_id + 1, future_refs);
        ++batch_id;
        domain += count;
        std::advance(it, count);
        status.advance(count);
        continue;
      }
      const auto& [key, slots] = *it++;
      const auto name = std::string(coarse ? "Screening" : "PNO") +
          " domain " + std::to_string(++domain) + " / " + std::to_string(groups.size());
      if (previous && *previous != key.second) solved = {};
      group(name, key.first, key.second, slots, candidates, controls, semicore_controls,
            pairs, coarse, retained, solved);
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
    stored = checked_sum(stored, extra_pair_bytes(p, p.coefficients.rows()));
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
void prepare_cc_spaces(std::vector<PnoPair>& pairs, const DlpnoOrbitals& o,
                       const DlpnoMp2Options& options, DlpnoMp2Result& result,
                       const ProgressCallback& progress) {
  const double untruncated = result.energy + result.pno_correction;
  result.active_indices = o.active_indices;
  result.occupied_rotation = o.rotation;
  result.occupied_fock = o.fock;
  result.semicore = o.semicore;
  std::vector<bool> present(triangular_size(o.fock.rows()));
  for (const auto& p : pairs)
    present[pair_slot(p.i, p.j)] = options.weak_pairs != DlpnoWeakPairMode::energy_only || !p.weak;
  result.cc_pairs.reserve(pairs.size());
  if (options.semicanonical_singles) result.cc_singles.resize(o.fock.rows());
  result.energy = 0;
  result.space = {};
  auto semicore_controls = options;
  semicore_controls.t_cut_pno *= options.t_scale_pno_core;
  for (auto& p : pairs) {
    const double sum = o.fock(p.i, p.i) + o.fock(p.j, p.j);
    const bool add_weak_projection = p.weak && options.weak_pairs != DlpnoWeakPairMode::coupled;
    const double weak_mp2 = add_weak_projection
        ? pair_energy(p.integrals, p.initial) + p.before - p.after : 0;
    CcPairSpace q;
    if (p.semicanonical_cc) {
      q = std::move(*p.semicanonical_cc);
      q.amplitudes = project_pair(q.coefficients, p.coefficients, p.initial, false);
    } else if (options.semicanonical_mp2) {
      q = {p.i, p.j, p.weak, std::move(p.coefficients), std::move(p.initial),
           std::move(p.integrals), (sum - p.denominators.diagonal().array()) * 0.5};
    } else {
      q = rebuild_cc(p, sum, semicore_pair(o, p.i, p.j) ? semicore_controls : options,
                     options.report_pairs ? &p.occupations : nullptr);
    }
    q.weak = p.weak;
    q.screened = p.screened;
    if (options.semicanonical_singles && p.i == p.j) result.cc_singles[p.i] = std::move(p.singles);
    q.id = result.cc_pairs.size();
    // Keep original AO indices so the caller need not retain the compact
    // normalized PAO table from MP2 preparation.
    q.paos.reserve(p.paos.size());
    for (auto u : p.paos) q.paos.push_back(o.pao_sources[u]);
    q.fitting_atoms = p.fitting_atoms;
    for (Index k = 0; k < o.fock.rows(); ++k)
      if (options.full_occupied_interactions ||
          (present[pair_slot(p.i, k)] && present[pair_slot(p.j, k)]))
        q.neighbors.push_back(k);
    const double energy = p.screened ? 0 : pair_energy(q.integrals, q.amplitudes);
    if (add_weak_projection && !p.screened) q.weak_projection = weak_mp2 - energy;
    result.energy += weight(p.i, p.j) * (energy + q.weak_projection);
    if (options.report_pairs && progress) {
      using Diagnostic = DlpnoPairDiagnostic;
      report_pair(progress, p, Diagnostic::Stage::cc_space,
                  p.screened ? Diagnostic::Class::eliminated :
                      p.weak ? Diagnostic::Class::weak : Diagnostic::Class::strong,
                  energy, q.paos.size(), q.fitting_atoms.size(), q.energies.size());
      p.occupations.resize(0);
    }
    if (!p.screened) record_rank(result.space, q.amplitudes.rows());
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
    TriplesPreparation* triples, std::unique_ptr<CorrelationIntegrals>* handoff,
    MetricCache* metrics) {
  validate(options);
  if (triples && options.full_occupied_interactions && options.weak_pairs == DlpnoWeakPairMode::zero_doubles)
    throw std::invalid_argument("Screened integral frames currently require a CCSD-only calculation");
  const detail::ScopedThreads threads(ao.threads());
  DlpnoMp2Result result;
  result.frozen = detail::validate_orbitals(ao, ref, options.orbitals);
  const Index n = ref.occupied - result.frozen, v = ref.coefficients.cols() - ref.occupied;
  const auto strong = strong_mask(options, n);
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
  auto o = prepare_orbitals(ao, ref, options.orbitals, progress, reuse ? &position : nullptr,
                            options.t_scale_pno_core < 1);
  base = checked_product(20, matrix_bytes(a, a));
  if (!o.paos.cols()) throw std::runtime_error("Empty PAO space");
  DlpnoTiming timing;
  auto& stats = result.domains;
  stats.semicore = std::count(o.semicore.begin(), o.semicore.end(), true);
  stats.report_semicore = options.prepare_cc;
  std::vector<PnoPair> pairs;
  std::vector<bool> coarse_weak;
  const bool include_screened = options.full_occupied_interactions &&
                                options.weak_pairs == DlpnoWeakPairMode::zero_doubles;
  std::vector<bool> screened(include_screened ? triangular_size(n) : 0);
  {
    const auto memory = checked_sum(reference, base);
    Step auxiliary(progress, "Correlation integral setup", checked_sum(reference, preparation));
    auto provider = std::make_unique<CorrelationIntegrals>(ao, options.integrals, progress);
    auxiliary.finish();
    auto data = measure_locality(ao, ref, o, options, timing, triples && triples->need_doi,
                                 progress, &position);
    Step screening(progress, "Pair prescreening", memory);
    auto candidates = prescreen(ao, ref, o, data, options, stats, &position, progress,
                                screened.empty() ? nullptr : &screened);
    position = {};
    screening.finish(DlpnoStep::Boundary::domains);
    provider->cache_ao(ao.threads(), options.memory_bytes - base, timing, options,
                       triples != nullptr, progress, memory);
    base = checked_sum(base, timing.cache_bytes);
    Preparation prep{ao, ref, o, options, progress, *provider, timing, stats,
                     strong, coarse_weak, screened, base, options.semicanonical_mp2 ? metrics : nullptr, {}};
    if (screened.empty()) prep.cache_projection(data, candidates);
    // A zero elimination cutoff keeps every pair. The coarse energies can
    // still be needed to distinguish weak pairs from strong ones.
    if (options.prepare_cc && (options.t_cut_pairs_mp2 > 0 ||
        (options.classify_coarse_pairs && options.t_cut_pairs > 0))) {
      const double start = steady_seconds();
      const auto coarse = prep.pass(data, candidates, true);
      if (options.classify_coarse_pairs) coarse_weak.resize(triangular_size(n));
      candidates.clear();
      for (const auto& p : coarse) {
        const double energy = weight(p.i, p.j) * p.before;
        if (below_pair_cutoff(p, options.t_cut_pairs_mp2, options)) {
          ++stats.eliminated;
          stats.eliminated_energy += energy;
          if (!screened.empty()) screened[pair_slot(p.i, p.j)] = true;
        } else candidates.push_back({p.i, p.j});
        if (options.classify_coarse_pairs)
          coarse_weak[pair_slot(p.i, p.j)] = below_pair_cutoff(p, options.t_cut_pairs, options);
      }
      timing.screening_seconds = steady_seconds() - start;
    }
    if (!screened.empty()) {
      candidates.clear();
      for (Index j = 0; j < n; ++j)
        for (Index i = 0; i <= j; ++i) candidates.push_back({i, j});
    }
    const double construction_start = steady_seconds();
    pairs = prep.pass(data, candidates, false);
    if (metrics) timing.metric_cache_bytes = metrics->bytes();
    timing.construction_seconds = steady_seconds() - construction_start;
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
    if (!screened.empty() && screened[pair_slot(p.i, p.j)]) {
      p.weak = p.fixed = p.screened = true;
      continue;
    }
    const double energy = weight(p.i, p.j) * p.before;
    p.weak = weak_pair(p, options, strong, coarse_weak);
    p.fixed = p.weak && (options.preset == PnoPreset::loose || options.preset == PnoPreset::normal);
    if (p.weak) ++stats.weak;
    else ++stats.strong;
    record_rank(result.space, p.integrals.rows());
    result.initial_energy += energy;
    result.pno_correction += weight(p.i, p.j) * (p.before - p.after);
  }
  if (options.strong_pair_mask && stats.strong != options.strong_pair_mask->size())
    throw std::runtime_error("A prescribed strong pair was removed by prescreening");
  if (options.semicanonical_mp2) {
    if (progress) {
      const auto peak = std::max({preparation, timing.grid_bytes, timing.transform_bytes, timing.pno_bytes});
      progress(MemoryEstimate{MemoryStage::dlpno_mp2, reference, peak, disk_bytes(timing.ao)});
    }
    result.energy = result.initial_energy - result.pno_correction;
    result.corrected_energy = result.initial_energy + stats.dipole_energy + stats.eliminated_energy;
    result.converged = true;
  } else {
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
  }
  if (result.converged && options.prepare_cc) {
    Step rebuild(progress, "CC pair space reconstruction",
                 checked_sum(reference, std::max({base, timing.iteration_bytes, timing.pno_bytes})),
                 handoff ? disk_bytes(timing.ao) : 0);
    prepare_cc_spaces(pairs, o, options, result, progress);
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
