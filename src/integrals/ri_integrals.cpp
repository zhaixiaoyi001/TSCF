// Evaluates two- and three-center Coulomb integrals in a shared fitting domain.
#include "ri_integrals.hpp"
#include "ri_tiles.hpp"
#include "tscf/ri.hpp"
#include "basis_data.hpp"
#include "integral_memory.hpp"
#include "common/array_size.hpp"
#include "common/step.hpp"
#include "runtime/dynamic.hpp"

#include <libint2.hpp>
#if !LIBINT2_CONSTEXPR_STATICS
#include <libint2/statics_definition.h>
#endif
#include <numeric>

namespace tscf::detail {
using Eigen::Index;
namespace {

// Restores the lower triangle with contiguous copies. Transpose small tiles
// while both sides fit in cache, avoiding a full-height strided column store.
void unpack_ao(const double* data, Eigen::Ref<Matrix> slice) {
  constexpr Index tile = 32;
  const auto n = slice.rows();
  for (Index i = 0; i < n; ++i) {
    std::copy_n(data, i + 1, slice.row(i).data());
    data += i + 1;
  }
  for (Index i = 0; i < n; i += tile) {
    const Index count = std::min(tile, n - i);
    for (Index j = 0; j < i; j += tile)
      slice.block(j, i, tile, count).noalias() = slice.block(i, j, count, tile).transpose();
    for (Index j = i; j < i + count; ++j)
      for (Index k = i; k < j; ++k) slice(k, j) = slice(j, k);
  }
}

// Evaluates selected auxiliary shells with thread-private Libint engines.
// The caller consumes each shell's blocks synchronously via visit().
template<class Consumer>
void visit_shells(const libint2::BasisSet& ao, const libint2::BasisSet& basis,
                  const std::vector<Index>& shells, int workers, Consumer consume) {
  const auto& bf = ao.shell2bf();
  // The auxiliary angular momentum can grow Libint's shared Boys table.
  // Initialize it on the caller, then copy a private engine for each worker.
  const libint2::Engine prototype(libint2::Operator::coulomb,
                                  std::max(ao.max_nprim(), basis.max_nprim()),
                                  std::max(ao.max_l(), basis.max_l()), 0, 1e-16, {},
                                  libint2::BraKet::xs_xx);
  parallel_queue(shells.size(), workers, [&](int, auto next) {
    auto engine = prototype;
    for (auto s = next(); s < shells.size(); s = next()) {
      const auto& p = basis[shells[s]];
      // Only shell pairs touching the requested packed interval are needed.
      const auto visit = [&](size_t begin, size_t limit, auto block) {
        for (size_t i = 0; i < ao.size(); ++i) {
          const auto ni = ao[i].size();
          if (triangular_size(bf[i]) >= limit) break;
          if (triangular_size(bf[i] + ni) <= begin) continue;
          for (size_t j = 0; j <= i; ++j) {
            const auto nj = ao[j].size();
            if (triangular_size(bf[i]) + bf[j] >= limit) break;
            if (triangular_size(bf[i] + ni - 1) + bf[j] + nj <= begin) continue;
            const auto data = engine.compute(p, ao[i], ao[j])[0];
            if (!data) continue;
            block(i, j, ni, nj, data);
          }
        }
      };
      consume(s, p, visit);
    }
  });
}

}  // namespace

RiIntegrals::RiIntegrals(const AoIntegrals& ao, const std::vector<std::string>& names,
                         double threshold, const ProgressCallback& progress)
    : ao_(ao), basis(load_auxiliary(ao.molecule(), names, progress)), cutoff(threshold),
      basis_bytes(checked_sum(orbital_shell_bytes(basis),
          array_bytes<Index>(checked_product(5, basis.size())))),
      atom_shells(basis.atom2shell(ao.molecule().atoms)) {
  select();
}

std::size_t RiIntegrals::select(const std::vector<Index>& atoms) {
  std::vector<Index> selected;
  if (atoms.empty()) {
    selected.resize(basis.size());
    std::iota(selected.begin(), selected.end(), 0);
  } else {
    Index previous = -1;
    for (auto a : atoms) {
      if (a <= previous || a >= Index(atom_shells.size()))
        throw std::invalid_argument("Invalid RI domain atom list");
      previous = a;
      const auto& selected_shells = atom_shells[a];
      selected.insert(selected.end(), selected_shells.begin(), selected_shells.end());
    }
  }
  if (selected != shells) {
    shells = std::move(selected);
    offsets = {0};
    for (auto s : shells) offsets.push_back(offsets.back() + basis[s].size());
    whitening.resize(0, 0);
  }
  return offsets.back();
}

std::size_t RiIntegrals::fit_bytes(int workers) const {
  validate_threads(workers);
  const auto n = offsets.back(), a = ao_.overlap().rows();
  // The AO leg is contracted into occupied columns one fitting shell at a
  // time. Bound the number of occupied columns by the AO dimension.
  return checked_sum(checked_sum(basis_bytes, checked_sum(metric_scratch_bytes(n), matrix_bytes(n, n))),
      checked_product(workers, checked_product(2 * basis.max_l() + 4, matrix_bytes(a, a))));
}

std::vector<Index> RiIntegrals::rows() const {
  std::vector<Index> result;
  result.reserve(dimension());
  for (auto s : shells)
    for (size_t i = 0; i < basis[s].size(); ++i)
      result.push_back(basis.shell2bf()[s] + i);
  return result;
}

Matrix RiIntegrals::metric(int workers) const {
  validate_threads(workers);
  if (full_metric.size()) {
    const auto selected = rows();
    return full_metric(selected, selected);
  }
  Matrix v = Matrix::Zero(offsets.back(), offsets.back());
  // The auxiliary angular momentum can grow Libint's shared Boys table.
  // Initialize it on the caller, then copy a private engine for each worker.
  const libint2::Engine prototype(libint2::Operator::coulomb, basis.max_nprim(), basis.max_l(),
                                  0, 1e-16, {}, libint2::BraKet::xs_xs);
  parallel_queue(shells.size(), workers, [&](int, auto next) {
    auto engine = prototype;
    // Start the longest triangular rows first.
    for (auto task = next(); task < shells.size(); task = next()) {
      const auto i = shells.size() - 1 - task;
      const auto& p = basis[shells[i]];
      for (size_t j = 0; j <= i; ++j) {
        const auto& q = basis[shells[j]];
        if (auto data = engine.compute(p, q)[0]) {
          const Eigen::Map<const Matrix> block(data, p.size(), q.size());
          v.block(offsets[i], offsets[j], p.size(), q.size()) = block;
          if (i != j) v.block(offsets[j], offsets[i], q.size(), p.size()) = block.transpose();
        }
      }
    }
  });
  return v;
}

FitMetric RiIntegrals::factor(int workers, const ProgressCallback& progress) {
  if (whitening.size()) {
    auto cached = info;
    cached.seconds = 0;
    return cached;
  }
  const auto start = steady_seconds();
  whitening = whiten_metric(metric(workers), cutoff, info);
  info.seconds = steady_seconds() - start;
  if (progress) progress(info);
  return info;
}

Matrix RiIntegrals::three_center(const Matrix& occ, const Matrix& virt, int workers) const {
  const auto& ao = ao_.basis();
  if (!occ.cols() || !virt.cols() || occ.rows() != ao.nbf() || virt.rows() != ao.nbf() ||
      !occ.allFinite() || !virt.allFinite())
    throw std::invalid_argument("Invalid RI coefficient matrices");
  validate_threads(workers);
  Matrix b(offsets.back(), checked_product(occ.cols(), virt.cols()));
  if (packed_ao.size() || packed_rows) {
    const auto selected = rows();
    // CCSD requests a half transform to reuse its AO leg across pair spaces.
    const bool keep_ao = virt.cols() == virt.rows() && virt.isIdentity(0);
    const bool expand = keep_ao && occ.cols() == occ.rows() && occ.isIdentity(0);
    // Restore one symmetric AO slice per worker. The same packed rows serve
    // all fitting domains, including noncontiguous auxiliary shell lists.
    const auto contract = [&](size_t first, const std::vector<const double*>& panel) {
      auto& stats = packed_rows->stats;
      ++stats.consumed_panels;
      stats.min_panel_rows = stats.consumed_panels == 1 ? panel.size()
                                                        : std::min(stats.min_panel_rows, panel.size());
      stats.max_panel_rows = std::max(stats.max_panel_rows, panel.size());
      stats.expanded_rows += panel.size();
      if (!expand) stats.projected_rows += panel.size();
      std::vector<double> expansion(detailed_profile ? workers : 0);
      std::vector<double> contraction(detailed_profile ? workers : 0);
      parallel_ranges(panel.size(), workers, [&](auto begin, auto end, int worker) {
        const Index n = occ.rows();
        Matrix slice, half;
        if (!expand) slice.resize(n, n);
        if (!keep_ao) half.resize(occ.cols(), n);
        for (auto q = begin; q < end; ++q) {
          Eigen::Map<Matrix> out(b.row(first + q).data(), occ.cols(), virt.cols());
          auto start = detailed_profile ? steady_seconds() : 0.0;
          if (expand) {
            unpack_ao(panel[q], out);
          } else {
            unpack_ao(panel[q], slice);
          }
          if (detailed_profile) expansion[worker] += steady_seconds() - start;
          if (!expand) {
            if (detailed_profile) start = steady_seconds();
            if (keep_ao) out.noalias() = occ.transpose() * slice;
            else {
              half.noalias() = occ.transpose() * slice;
              out.noalias() = half * virt;
            }
            if (detailed_profile) contraction[worker] += steady_seconds() - start;
          }
          if (!out.allFinite()) throw std::runtime_error("Nonfinite cached three-center integrals");
        }
      });
      if (detailed_profile)
        for (int worker = 0; worker < workers; ++worker) {
          stats.expansion_worker_seconds += expansion[worker];
          stats.contraction_worker_seconds += contraction[worker];
        }
    };
    if (packed_ao.size()) {
      std::vector<const double*> panel;
      panel.reserve(selected.size());
      for (auto q : selected) panel.push_back(packed_ao.row(q).data());
      contract(0, panel);
    } else {
      packed_rows->panels(selected, contract);
    }
    return b;
  }
  const auto& bf = ao.shell2bf();
  visit_shells(ao, basis, shells, workers, [&](auto s, const auto& p, auto visit) {
    Matrix half = Matrix::Zero(p.size() * occ.cols(), ao.nbf());
    visit(0, triangular_size(ao.nbf()), [&](auto i, auto j, auto ni, auto nj, auto data) {
      for (size_t k = 0; k < p.size(); ++k) {
        const Eigen::Map<const Matrix> block(data + k * ni * nj, ni, nj);
        auto row = half.middleRows(k * occ.cols(), occ.cols());
        row.middleCols(bf[j], nj).noalias() += occ.middleRows(bf[i], ni).transpose() * block;
        if (i != j)
          row.middleCols(bf[i], ni).noalias() +=
              occ.middleRows(bf[j], nj).transpose() * block.transpose();
      }
    });
    Eigen::Map<Matrix>(b.row(offsets[s]).data(), half.rows(), virt.cols()).noalias() = half * virt;
  });
  if (!b.allFinite()) throw std::runtime_error("Nonfinite three-center integrals");
  return b;
}

Matrix RiIntegrals::packed(size_t first, size_t width, int workers) const {
  return packed_range(first, width, workers, 0, dimension());
}

Matrix RiIntegrals::packed_range(size_t first, size_t width, int workers,
                                 size_t begin, size_t count) const {
  validate_threads(workers);
  const auto& ao = ao_.basis();
  const auto& bf = ao.shell2bf();
  const auto end = checked_sum(first, width);
  if (!width || end > triangular_size(ao.nbf()))
    throw std::invalid_argument("Invalid RI AO pair interval");
  Matrix result = Matrix::Zero(count, width);
  const auto stop_row = checked_sum(begin, count);
  const auto lo = std::upper_bound(offsets.begin(), offsets.end(), Index(begin)) - offsets.begin() - 1;
  const auto hi = std::lower_bound(offsets.begin(), offsets.end(), Index(stop_row)) - offsets.begin();
  const std::vector<Index> subset(shells.begin() + lo, shells.begin() + hi);
  visit_shells(ao, basis, subset, workers, [&](auto s, const auto& p, auto visit) {
    const size_t origin = offsets[s + lo];
    const size_t k0 = std::max(begin, origin) - origin;
    const size_t k1 = std::min(stop_row - origin, p.size());
    visit(first, end, [&](auto i, auto j, auto ni, auto nj, auto data) {
      for (size_t u = 0; u < ni; ++u) {
        const auto start = triangular_size(bf[i] + u) + bf[j];
        const auto stop = start + (i == j ? u + 1 : nj);
        for (auto col = std::max(first, start); col < std::min(end, stop); ++col)
          for (size_t k = k0; k < k1; ++k)
            result(origin + k - begin, col - first) = data[(k * ni + u) * nj + col - start];
      }
    });
  });
  if (!result.allFinite()) throw std::runtime_error("Nonfinite three-center integrals");
  return result;
}

}  // namespace tscf::detail
