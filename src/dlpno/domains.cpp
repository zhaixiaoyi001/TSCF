// Differential overlap quadrature, modified Mulliken populations, local
// fitting metrics and transition-dipole estimates for distant occupied pairs.
#include "common/step.hpp"
#include "rhf/rhf_memory.hpp"
#include "domains.hpp"
#include "common/array_size.hpp"
#include "runtime/dynamic.hpp"
#include "integrals/quadrature.hpp"

#include <libint2/basis.h>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace tscf::detail {
namespace {
using Eigen::Index;

// Splits each off-diagonal overlap population in proportion to the diagonal
// populations. Zero coefficients contribute nothing, including a zero/zero pair.
Matrix populations(const AoIntegrals& ao, const Matrix& occ, const Indices& atom) {
  const auto& s = ao.overlap();
  Matrix out = Matrix::Zero(occ.cols(), ao.molecule().atoms.size());
  parallel_ranges(occ.cols(), ao.threads(), [&](Index first, Index end, int) {
    for (Index i = first; i < end; ++i) {
      const auto c = occ.col(i);
      const Eigen::VectorXd d = c.cwiseProduct(c).cwiseProduct(s.diagonal());
      for (Index u = 0; u < c.size(); ++u) {
        out(i, atom[u]) += d[u];
        for (Index v = 0; v < u; ++v) {
          if (d[u] + d[v] == 0) continue;
          const double w = 2 * c[u] * s(u, v) * c[v] / (d[u] + d[v]);
          out(i, atom[u]) += w * d[u];
          out(i, atom[v]) += w * d[v];
        }
      }
    }
  });
  if (!out.allFinite()) throw std::runtime_error("Nonfinite modified Mulliken populations");
  return out;
}

struct Transition {
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Matrix moment;  // 3 × local virtual dimension.
  Eigen::VectorXd gaps;
};

// Contracts the dipole tensor in the two independent prescreening domains.
// The spectral norm of I - 3 rrᵀ is 2. A small upper bound, rather than
// accidental angular cancellation, is required to discard the pair.
std::optional<double> distant_energy(const Transition& a, const Transition& b, double cutoff) {
  if (!a.gaps.size() || !b.gaps.size()) return {};
  Eigen::Vector3d r = a.center - b.center;
  const double distance = r.norm();
  if (distance < 1e-6) return {};
  r /= distance;
  double estimate = 0, bound = 0;
  for (Index u = 0; u < a.gaps.size(); ++u)
    for (Index v = 0; v < b.gaps.size(); ++v) {
      const double gap = a.gaps[u] + b.gaps[v];
      if (!(gap > 1e-12)) return {};
      const auto x = a.moment.col(u), y = b.moment.col(v);
      const double k = x.dot(y) - 3 * x.dot(r) * y.dot(r);
      estimate += k * k / gap;
      bound += 4 * x.squaredNorm() * y.squaredNorm() / gap;
    }
  const double weight = 4 / std::pow(distance, 6);
  if (!(bound > 0 && weight * bound < cutoff) || !std::isfinite(estimate)) return {};
  return -weight * estimate;
}

}  // namespace

size_t TriplesPreparation::bytes() const {
  size_t size = array_bytes<Indices>(locality.atom_paos.capacity());
  for (const auto& list : locality.atom_paos)
    size = checked_sum(size, array_bytes<Index>(list.capacity()));
  size = checked_sum(size, array_bytes<Index>(locality.pao_atom.capacity()));
  for (const auto* matrix : {&orbitals.occupied, &orbitals.paos, &locality.pao_doi,
                             &locality.populations})
    size = checked_sum(size, array_bytes<double>(matrix->size()));
  return size;
}

Locality measure_locality(const AoIntegrals& ao, const RhfResult& ref, const DlpnoOrbitals& o,
                          const DlpnoMp2Options& opts, DlpnoTiming& timing, bool triples_doi,
                          const ProgressCallback& progress, std::array<Matrix, 3>* position) {
  const auto retained = rhf_reference_bytes(ao, ref);
  const auto saved = position ? checked_product(3, array_bytes<double>((*position)[0].size())) : 0;
  Step setup(progress, "Orbital domain populations", checked_sum(checked_sum(retained, saved),
      checked_product(10, matrix_bytes(o.occupied.rows(), o.occupied.rows()))));
  Locality data;
  const auto& basis = ao.basis();
  const auto atoms = basis.shell2atom(ao.molecule().atoms);
  Indices atom;
  for (size_t s = 0; s < basis.size(); ++s) atom.insert(atom.end(), basis[s].size(), atoms[s]);
  data.atom_paos.resize(ao.molecule().atoms.size());
  for (auto index : o.pao_sources) {
    data.atom_paos[atom[index]].push_back(data.pao_atom.size());
    data.pao_atom.push_back(atom[index]);
  }
  if (opts.integrals.ri) data.populations = populations(ao, o.occupied, atom);
  const Index n = o.occupied.cols(), p = o.paos.cols(), a = o.occupied.rows();
  data.pao_doi = Matrix::Zero(n, p);
  data.occupied_doi = Matrix::Zero(n, n);
  setup.finish();
  if (!triples_doi && !opts.t_cut_do && !(opts.t_cut_do_ij && opts.t_cut_pre)) return data;

  const auto start = steady_seconds();
  const auto options = opts.grid.value_or(grid_options(opts.fine_grid));
  // Allow for packed coefficients, shell and AO indices, accumulated products
  // and the largest Cartesian/pure polynomial scratch in each worker.
  const auto fixed = checked_sum(checked_product(10, matrix_bytes(a, a)), matrix_bytes(a, 2));
  const auto local = checked_sum(matrix_bytes(n + a, n + p), matrix_bytes(a, 4));
  const auto plan = plan_grid(ao.molecule(), options, ao.threads(), opts.memory_bytes,
                              fixed, local, matrix_bytes(1, 64 + 3 * a + 2 * n + p));
  const int workers = plan.workers;
  timing.grid_bytes = plan.bytes;
  if (saved <= opts.memory_bytes - plan.bytes) timing.grid_bytes += saved;
  else *position = {};
  Step grid(progress, "Grid and DOI", checked_sum(retained, timing.grid_bytes));
  const GridEvaluator evaluator(ao, options);
  std::vector<double> contraction(workers), active_values(workers);
  Matrix coefficients(a, n + p);
  coefficients.leftCols(n) = o.occupied;
  coefficients.rightCols(p).noalias() = ref.coefficients.rightCols(o.paos.rows()) * o.paos;
  std::vector<Matrix> partial(workers, Matrix::Zero(n, n + p));
  const auto stats = traverse_grid(ao.molecule(), plan, [&](int id, const GridBlock& b) {
    const double tick = steady_seconds();
    size_t active;
    Matrix square = evaluator.orbitals(b.points, coefficients, &active);
    active_values[id] += active * b.points.rows();
    square.array() *= square.array();
    partial[id].noalias() += square.leftCols(n).transpose() * b.weights.asDiagonal() * square;
    contraction[id] += steady_seconds() - tick;
  });
  timing.grid_points = stats.points;
  timing.grid_blocks = stats.blocks;
  timing.grid_generation_seconds = stats.generation_seconds;
  timing.grid_partition_worker_seconds = stats.partition_worker_seconds;
  timing.grid_contraction_worker_seconds = std::accumulate(contraction.begin(), contraction.end(), 0.);
  timing.grid_screened_fraction = 1 - std::accumulate(active_values.begin(), active_values.end(), 0.) /
                                         (double(stats.points) * a);
  for (int i = 1; i < workers; ++i) partial.front() += partial[i];
  const auto& sums = partial.front();
  if (!sums.allFinite()) throw std::runtime_error("Nonfinite differential overlap");
  data.pao_doi = sums.rightCols(p).cwiseMax(0).cwiseSqrt();
  data.occupied_doi = sums.leftCols(n).cwiseMax(0).cwiseSqrt();
  grid.finish();
  timing.grid_seconds = steady_seconds() - start;
  return data;
}

Selection select_domains(const Locality& data, double pao_cut, double fit_cut) {
  Selection s;
  const Index n = data.pao_doi.rows();
  s.paos.resize(n);
  s.pao_occupied.resize(data.pao_atom.size());
  if (data.populations.size()) {
    s.fitting_atoms.resize(n);
    s.atom_occupied.resize(data.atom_paos.size());
  }
  for (Index i = 0; i < n; ++i) {
    std::vector<bool> selected(data.atom_paos.size(), false);
    Index best = 0;
    if (data.pao_doi.cols()) {
      data.pao_doi.row(i).maxCoeff(&best);
      selected[data.pao_atom[best]] = true;
    }
    for (Index u = 0; u < data.pao_doi.cols(); ++u)
      if (data.pao_doi(i, u) >= pao_cut) selected[data.pao_atom[u]] = true;
    for (size_t a = 0; a < selected.size(); ++a) {
      if (!selected[a]) continue;
      for (auto u : data.atom_paos[a]) {
        s.paos[i].push_back(u);
        s.pao_occupied[u].push_back(i);
      }
    }
    if (!data.populations.size()) continue;
    data.populations.row(i).cwiseAbs().maxCoeff(&best);
    for (Index a = 0; a < data.populations.cols(); ++a)
      if (std::abs(data.populations(i, a)) >= fit_cut || a == best) {
        s.fitting_atoms[i].push_back(a);
        s.atom_occupied[a].push_back(i);
      }
  }
  return s;
}

Indices domain_union(const Indices& a, const Indices& b) {
  Indices result;
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(result));
  return result;
}

size_t MetricCache::entry_bytes(const Indices& atoms, size_t elements) {
  return checked_sum(128, checked_sum(array_bytes<Index>(atoms.size()), array_bytes<double>(elements)));
}

void MetricCache::save(const Indices& atoms, Matrix factor) {
  const auto size = entry_bytes(atoms, factor.size());
  if (entries_.try_emplace(atoms, std::move(factor)).second) bytes_ = checked_sum(bytes_, size);
}

Matrix MetricCache::take(const Indices& atoms) {
  auto node = entries_.extract(atoms);
  if (node.empty()) return {};
  bytes_ -= entry_bytes(atoms, node.mapped().size());
  return std::move(node.mapped());
}

void MetricCache::trim(size_t limit) {
  while (bytes_ > limit) take(entries_.begin()->first);
}

void MetricCache::trim(size_t limit, const Weights& weights) {
  if (bytes_ <= limit) return;
  std::vector<std::map<Indices, Matrix>::iterator> order;
  order.reserve(entries_.size());
  for (auto it = entries_.begin(); it != entries_.end(); ++it) order.push_back(it);
  const auto weight_of = [&](const Indices& atoms) {
    const auto it = weights.find(atoms);
    return it == weights.end() ? size_t{0} : it->second;
  };
  std::sort(order.begin(), order.end(), [&](auto a, auto b) {
    const auto wa = weight_of(a->first), wb = weight_of(b->first);
    if (wa != wb) return wa < wb;
    const auto ba = entry_bytes(a->first, a->second.size());
    const auto bb = entry_bytes(b->first, b->second.size());
    if (ba != bb) return ba > bb;
    return a->first < b->first;
  });
  for (const auto it : order) {
    if (bytes_ <= limit) break;
    take(it->first);
  }
}

std::vector<Matrix> factor_domains(CorrelationIntegrals& provider,
    const std::vector<const Indices*>& domains, double cutoff, int workers,
    const ProgressCallback& progress, MetricCache* cache, size_t* hits) {
  std::vector<Matrix> factors(domains.size());
  std::vector<size_t> missing;
  for (size_t i = 0; i < domains.size(); ++i) {
    if (cache) factors[i] = cache->take(*domains[i]);
    if (!factors[i].size()) missing.push_back(i);
    else if (hits) ++*hits;
  }
  if (missing.size() == 1) {
    const auto i = missing.front();
    provider.select(*domains[i]);
    provider.factor(workers, progress);
    factors[i] = provider.take_factor();
    return factors;
  }
  // Selection mutates the integral provider. Copy only the small submetrics
  // here, then run independent single-threaded eigensolvers across domains.
  std::vector<FitMetric> info(domains.size());
  for (auto i : missing) {
    provider.select(*domains[i]);
    factors[i] = provider.metric(1);
  }
  parallel_dynamic(missing.size(), workers, [&](size_t task, int) {
    const auto i = missing[task];
    const double start = steady_seconds();
    factors[i] = whiten_metric(factors[i], cutoff, info[i]);
    info[i].seconds = steady_seconds() - start;
  });
  if (progress)
    for (auto i : missing) progress(info[i]);
  return factors;
}

std::vector<Candidate> prescreen(const AoIntegrals& ao, const RhfResult& ref,
    const DlpnoOrbitals& o, const Locality& data, const DlpnoMp2Options& opts,
    LocalDomains& stats, const std::array<Matrix, 3>* cached, const ProgressCallback& progress,
    std::vector<bool>* screened) {
  const Index n = o.occupied.cols();
  std::vector<Candidate> pairs;
  std::vector<Transition> transitions;
  const bool screen = opts.t_cut_do_ij && opts.t_cut_pre;
  if (screen) {
    const auto pre = select_domains(data, opts.t_cut_do_pre, 0);
    std::array<Matrix, 3> generated;
    if (!cached || !(*cached)[0].size()) {
      generated = ao.position();
      cached = &generated;
    }
    const auto& position = *cached;
    transitions.resize(n);
    for (Index i = 0; i < n; ++i) {
      // A fallback atom keeps the physical PAO space usable, but it is not
      // evidence that a transition moment is reliable for pair screening.
      if (data.pao_doi.row(i).maxCoeff() < opts.t_cut_do_pre) continue;
      const auto domains = semicanonicalize_domains(ao, ref, o, {pre.paos[i]});
      const auto& d = domains.front();
      auto& t = transitions[i];
      t.gaps = d.energies.array() - o.fock(i, i);
      t.moment.resize(3, d.energies.size());
      for (int k = 0; k < 3; ++k) {
        const Eigen::RowVectorXd bra = o.occupied.col(i).transpose() * position[k];
        t.center[k] = bra * o.occupied.col(i);
        t.moment.row(k) = bra * d.coefficients;
      }
    }
  }
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i <= j; ++i) {
      if (screen && i != j && data.occupied_doi(i, j) < opts.t_cut_do_ij) {
        if (auto energy = distant_energy(transitions[i], transitions[j], opts.t_cut_pre)) {
          stats.dipole_energy += *energy;
          ++stats.distant;
          if (screened) (*screened)[triangular_size(j) + i] = true;
          if (opts.report_pairs && progress)
            progress(DlpnoPairDiagnostic{DlpnoPairDiagnostic::Stage::dipole,
                DlpnoPairDiagnostic::Class::eliminated, size_t(i), size_t(j), *energy, 0, 0, 0, 0});
          continue;
        }
      }
      pairs.push_back({i, j});
    }
  return pairs;
}

}  // namespace tscf::detail
