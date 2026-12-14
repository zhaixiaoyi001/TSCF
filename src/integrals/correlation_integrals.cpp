// Two- and three-center Coulomb kernels and blocked OVOV integral supply.
#include "tscf/correlation_integrals.hpp"
#include "basis_data.hpp"
#include "ao2mo.hpp"
#include "integral_memory.hpp"
#include "common/array_size.hpp"
#include "runtime/execution.hpp"

#include <libint2.hpp>
#if !LIBINT2_CONSTEXPR_STATICS
#include <libint2/statics_definition.h>
#endif
#include <numeric>

namespace tscf {
using Eigen::Index;

struct CorrelationIntegrals::Fit {
  libint2::BasisSet basis;
  double cutoff;
  size_t basis_bytes;
  std::vector<long> shell_atom;
  std::vector<std::vector<long>> atom_shells;
  std::vector<Index> shells, offsets;
  Matrix whitening;
  FitMetric info{};
};

CorrelationIntegrals::CorrelationIntegrals(const AoIntegrals& ao,
    const CorrelationIntegralOptions& options, const ProgressCallback& progress) : ao_(ao) {
  if (!options.ri) {
    resolve_auxiliary_basis(ao.molecule(), options);
    return;
  }
  fit_ = std::make_unique<Fit>();
  fit_->basis = detail::load_auxiliary(ao.molecule(), options, progress);
  fit_->cutoff = options.metric_cutoff;
  fit_->basis_bytes = detail::checked_sum(detail::orbital_shell_bytes(fit_->basis),
      detail::array_bytes<Index>(detail::checked_product(5, fit_->basis.size())));
  fit_->shell_atom = fit_->basis.shell2atom(ao.molecule().atoms);
  fit_->atom_shells = fit_->basis.atom2shell(ao.molecule().atoms);
  select();
}

CorrelationIntegrals::~CorrelationIntegrals() = default;

std::size_t CorrelationIntegrals::select(const std::vector<Index>& atoms) {
  if (!fit_) {
    if (!atoms.empty()) throw std::invalid_argument("Fitting atoms require RI");
    return 0;
  }
  auto& f = *fit_;
  std::vector<Index> selected;
  if (atoms.empty()) {
    selected.resize(f.basis.size());
    std::iota(selected.begin(), selected.end(), 0);
  } else {
    Index previous = -1;
    for (auto a : atoms) {
      if (a <= previous || a >= Index(f.atom_shells.size()))
        throw std::invalid_argument("Invalid RI domain atom list");
      previous = a;
      const auto& shells = f.atom_shells[a];
      selected.insert(selected.end(), shells.begin(), shells.end());
    }
  }
  if (selected != f.shells) {
    f.shells = std::move(selected);
    f.offsets = {0};
    for (auto s : f.shells) f.offsets.push_back(f.offsets.back() + f.basis[s].size());
    f.whitening.resize(0, 0);
  }
  return f.offsets.back();
}

std::size_t CorrelationIntegrals::shell_count() const {
  return fit_ ? fit_->shells.size() : 0;
}

std::size_t CorrelationIntegrals::fit_bytes(int workers) const {
  if (!fit_) return 0;
  detail::validate_threads(workers);
  using namespace detail;
  const auto n = fit_->offsets.back(), a = ao_.overlap().rows();
  // The AO leg is contracted into occupied columns one fitting shell at a
  // time. Bound the number of occupied columns by the AO dimension.
  return checked_sum(checked_sum(fit_->basis_bytes, checked_product(5, matrix_bytes(n, n))),
      checked_product(workers, checked_product(2 * fit_->basis.max_l() + 4, matrix_bytes(a, a))));
}

Matrix CorrelationIntegrals::metric(int workers) const {
  if (!fit_) throw std::logic_error("Coulomb metric requires RI");
  detail::validate_threads(workers);
  const auto& f = *fit_;
  Matrix v = Matrix::Zero(f.offsets.back(), f.offsets.back());
  detail::parallel_ranges(f.shells.size(), workers, [&](auto first, auto end, int) {
    libint2::Engine engine(libint2::Operator::coulomb, f.basis.max_nprim(), f.basis.max_l(),
                           0, 1e-16, {}, libint2::BraKet::xs_xs);
    for (auto i = first; i < end; ++i) {
      const auto& p = f.basis[f.shells[i]];
      for (size_t j = 0; j <= i; ++j) {
        const auto& q = f.basis[f.shells[j]];
        if (auto data = engine.compute(p, q)[0]) {
          const Eigen::Map<const Matrix> block(data, p.size(), q.size());
          v.block(f.offsets[i], f.offsets[j], p.size(), q.size()) = block;
          if (i != j) v.block(f.offsets[j], f.offsets[i], q.size(), p.size()) = block.transpose();
        }
      }
    }
  });
  return v;
}

FitMetric CorrelationIntegrals::factor(int workers, const ProgressCallback& progress) {
  if (!fit_) return {};
  auto& f = *fit_;
  if (f.whitening.size()) {
    auto cached = f.info;
    cached.seconds = 0;
    return cached;
  }
  const auto start = omp_get_wtime();
  f.whitening = whiten_metric(metric(workers), f.cutoff, f.info);
  f.info.seconds = omp_get_wtime() - start;
  if (progress) progress(f.info);
  return f.info;
}

Matrix CorrelationIntegrals::three_center(const Matrix& occ, const Matrix& virt, int workers) const {
  const auto& ao = ao_.basis();
  if (!fit_ || !occ.cols() || !virt.cols() || occ.rows() != ao.nbf() || virt.rows() != ao.nbf() ||
      !occ.allFinite() || !virt.allFinite())
    throw std::invalid_argument("Invalid RI coefficient matrices or missing auxiliary basis");
  detail::validate_threads(workers);
  const auto& f = *fit_;
  Matrix b(f.offsets.back(), detail::checked_product(occ.cols(), virt.cols()));
  const auto& bf = ao.shell2bf();
  detail::parallel_ranges(f.shells.size(), workers, [&](auto first, auto end, int) {
    libint2::Engine engine(libint2::Operator::coulomb, std::max(ao.max_nprim(), f.basis.max_nprim()),
                           std::max(ao.max_l(), f.basis.max_l()), 0, 1e-16, {},
                           libint2::BraKet::xs_xx);
    for (auto s = first; s < end; ++s) {
      const auto& p = f.basis[f.shells[s]];
      Matrix half = Matrix::Zero(p.size() * occ.cols(), ao.nbf());
      for (size_t i = 0; i < ao.size(); ++i) {
        const auto ni = ao[i].size();
        for (size_t j = 0; j <= i; ++j) {
          const auto nj = ao[j].size();
          const auto data = engine.compute(p, ao[i], ao[j])[0];
          if (!data) continue;
          for (size_t k = 0; k < p.size(); ++k) {
            const Eigen::Map<const Matrix> block(data + k * ni * nj, ni, nj);
            auto row = half.middleRows(k * occ.cols(), occ.cols());
            row.middleCols(bf[j], nj).noalias() += occ.middleRows(bf[i], ni).transpose() * block;
            if (i != j)
              row.middleCols(bf[i], ni).noalias() +=
                  occ.middleRows(bf[j], nj).transpose() * block.transpose();
          }
        }
      }
      Eigen::Map<Matrix>(b.row(f.offsets[s]).data(), half.rows(), virt.cols()).noalias() =
          half * virt;
    }
  });
  if (!b.allFinite()) throw std::runtime_error("Nonfinite three-center integrals");
  return b;
}

Matrix CorrelationIntegrals::factors(const Matrix& occ, const Matrix& virt, int workers) const {
  if (!fit_ || !fit_->whitening.size()) throw std::logic_error("RI metric has not been factored");
  return fit_->whitening * three_center(occ, virt, workers);
}

std::vector<double> CorrelationIntegrals::ovov(const Matrix& occ, const Matrix& virt,
    Index first, Index width, int workers, const Matrix* cached) const {
  detail::validate_threads(workers);
  if (!fit_) return transform_ovov(ao_, occ, virt, first, width);
  const Index n = occ.cols(), v = virt.cols();
  if (occ.rows() != ao_.overlap().rows() || virt.rows() != occ.rows() || n == 0 ||
      first < 0 || width <= 0 || first > v - width || !fit_->whitening.size() ||
      (cached && (cached->cols() != n * v || cached->rows() != fit_->whitening.rows())))
    throw std::invalid_argument("Invalid RI OVOV batch or factor dimensions");
  std::vector<double> out(detail::checked_product(n * v, n * width));
  Eigen::Map<Matrix> k(out.data(), n * v, n * width);
  if (cached) {
    for (Index j = 0; j < n; ++j)
      k.middleCols(j * width, width).noalias() =
          cached->transpose() * cached->middleCols(j * v + first, width);
  } else {
    const Matrix right = factors(occ, virt.middleCols(first, width), workers);
    for (Index a = 0; a < v; a += width) {
      const Index count = std::min(width, v - a);
      const Matrix left = factors(occ, virt.middleCols(a, count), workers);
      for (Index i = 0; i < n; ++i)
        k.middleRows(i * v + a, count).noalias() =
            left.middleCols(i * count, count).transpose() * right;
    }
  }
  return out;
}

std::vector<Matrix> CorrelationIntegrals::pair_blocks(const Matrix& occ, const Matrix& virt,
    const std::vector<Pair>& requests, int workers, Index tile_width) const {
  detail::validate_threads(workers);
  const Index n = occ.cols(), v = virt.cols(), a = ao_.overlap().rows();
  if (tile_width == 0) tile_width = v;
  if (!v || tile_width < 1 || occ.rows() != a || virt.rows() != a || !occ.allFinite() || !virt.allFinite())
    throw std::invalid_argument("Invalid local integral coefficients");
  std::vector<Matrix> result(requests.size());
  if (requests.empty()) return result;
  std::vector<Index> slot(n, -1), columns;
  const auto include = [&](Index i) {
    if (slot[i] < 0) {
      slot[i] = columns.size();
      columns.push_back(i);
    }
  };
  for (const auto& [i, j] : requests) {
    if (i < 0 || j < 0 || i >= n || j >= n) throw std::invalid_argument("Invalid occupied pair");
    if (fit_) include(i);
    include(j);
  }
  Matrix selected(a, columns.size());
  for (Index c = 0; c < selected.cols(); ++c) selected.col(c) = occ.col(columns[c]);
  for (auto& k : result) k.resize(v, v);
  if (fit_) {
    // Cache each distinct three-center block for this batch. When the
    // entire domain fits, both sides borrow the same factor matrix.
    for (Index b = 0; b < v; b += tile_width) {
      const Index nb = std::min(tile_width, v - b);
      const Matrix right = factors(selected, virt.middleCols(b, nb), workers);
      for (Index u = 0; u < v; u += tile_width) {
        const Index nu = std::min(tile_width, v - u);
        Matrix extra;
        if (u != b) extra = factors(selected, virt.middleCols(u, nu), workers);
        const Matrix& left = u == b ? right : extra;
        detail::parallel_ranges(requests.size(), workers, [&](auto first, auto end, int) {
          for (auto k = first; k < end; ++k) {
            const auto [i, j] = requests[k];
            result[k].block(u, b, nu, nb).noalias() =
                left.middleCols(slot[i] * nu, nu).transpose() * right.middleCols(slot[j] * nb, nb);
          }
        });
      }
    }
    return result;
  }

  const detail::AoPairSource source(ao_);
  const auto& pairs = source.ao_pairs();
  std::vector<std::vector<size_t>> by_ket(columns.size());
  for (size_t k = 0; k < requests.size(); ++k) by_ket[slot[requests[k].second]].push_back(k);
  // Each ket column feeds only its requested bra orbitals. Writing distinct
  // output columns avoids reductions and any four-index global tensor.
  for (Index b = 0; b < v; b += tile_width) {
    const Index width = std::min(tile_width, v - b);
    const Matrix half = source.half_transform(selected, virt.middleCols(b, width), workers);
    detail::parallel_ranges(half.cols(), workers, [&](Index first, Index end, int) {
      Matrix triangle(a, a);
      for (Index jb = first; jb < end; ++jb) {
        for (size_t k = 0; k < pairs.size(); ++k)
          triangle(pairs[k].first, pairs[k].second) = half(k, jb);
        for (const auto k : by_ket[jb / width]) {
          const Index i = requests[k].first;
          result[k].col(b + jb % width) =
              detail::transform_ao_pair(triangle, occ.col(i), virt).transpose();
        }
      }
    });
  }
  return result;
}

}  // namespace tscf
