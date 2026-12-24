// Evaluates two- and three-center Coulomb integrals in a shared fitting domain.
#include "ri_integrals.hpp"
#include "ri_tiles.hpp"
#include "tscf/ri.hpp"
#include "basis_data.hpp"
#include "integral_memory.hpp"
#include "common/array_size.hpp"
#include "runtime/dynamic.hpp"

#include <libint2.hpp>
#if !LIBINT2_CONSTEXPR_STATICS
#include <libint2/statics_definition.h>
#endif
#include <numeric>

namespace tscf::detail {
using Eigen::Index;
namespace {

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
  const auto start = omp_get_wtime();
  whitening = whiten_metric(metric(workers), cutoff, info);
  info.seconds = omp_get_wtime() - start;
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
    const auto contract = [&](size_t first, size_t count, const Matrix& packed, Index origin) {
      parallel_ranges(count, workers, [&](auto begin, auto end, int) {
        const Index n = occ.rows();
        Matrix slice(n, n), half(occ.cols(), n);
        for (auto q = first + begin; q < first + end; ++q) {
          const double* data = packed.row(selected[q] - origin).data();
          for (Index i = 0; i < n; ++i) {
            slice.row(i).head(i + 1) = Eigen::Map<const Eigen::RowVectorXd>(data, i + 1);
            slice.col(i).head(i) = slice.row(i).head(i).transpose();
            data += i + 1;
          }
          Eigen::Map<Matrix> out(b.row(q).data(), occ.cols(), virt.cols());
          if (expand) {
            out = slice;
            continue;
          }
          half.noalias() = occ.transpose() * slice;
          if (keep_ao) out = half;
          else out.noalias() = half * virt;
        }
      });
    };
    if (packed_ao.size()) {
      contract(0, selected.size(), packed_ao, 0);
    } else {
      for (size_t first = 0; first < selected.size();) {
        const auto& block = packed_rows->load(packed_rows->index.at(selected[first]));
        size_t end = first + 1;
        while (end < selected.size() && size_t(selected[end]) < block.first + block.count) ++end;
        contract(first, end - first, block.data, block.first);
        first = end;
      }
    }
    if (!b.allFinite()) throw std::runtime_error("Nonfinite cached three-center integrals");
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
