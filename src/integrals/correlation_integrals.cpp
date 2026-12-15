// Supplies conventional or fitted MO integral blocks to correlation methods.
#include "tscf/correlation_integrals.hpp"
#include "ri_integrals.hpp"
#include "ao2mo.hpp"
#include "common/array_size.hpp"
#include "runtime/execution.hpp"

namespace tscf {
using Eigen::Index;

CorrelationIntegrals::CorrelationIntegrals(const AoIntegrals& ao,
    const CorrelationIntegralOptions& options, const ProgressCallback& progress) : ao_(ao) {
  auto names = resolve_auxiliary_basis(ao.molecule(), options);
  if (options.ri)
    fit_ = std::make_unique<detail::RiIntegrals>(ao, names, options.metric_cutoff, progress);
}

CorrelationIntegrals::~CorrelationIntegrals() = default;

void CorrelationIntegrals::cache_ao(int workers, size_t available, DlpnoTiming& timing) {
  if (!fit_) return;
  const auto q = select(), pairs = detail::triangular_size(ao_.overlap().rows());
  const auto bytes = detail::checked_sum(detail::matrix_bytes(q, q), detail::matrix_bytes(q, pairs));
  const auto required = detail::checked_sum(bytes, fit_->shell_bytes());
  if (required > available)
    throw std::runtime_error("DLPNO RI cache requires " + std::to_string(required) +
                             " bytes, available " + std::to_string(available));
  const double start = omp_get_wtime();
  fit_->full_metric = metric(workers);
  const double built = omp_get_wtime();
  fit_->packed_ao = fit_->packed(0, pairs, workers);
  timing.cache_metric_seconds = built - start;
  timing.cache_three_center_seconds = omp_get_wtime() - built;
  timing.cache_bytes = bytes;
}

void CorrelationIntegrals::release_ao() {
  if (fit_) fit_->packed_ao.resize(0, 0);
}

std::size_t CorrelationIntegrals::cache_bytes() const {
  return fit_ ? detail::array_bytes<double>(detail::checked_sum(
                    fit_->packed_ao.size(), fit_->full_metric.size())) : 0;
}

Matrix CorrelationIntegrals::take_factor() {
  if (!fit_ || !fit_->inverse_root().size()) throw std::logic_error("Missing RI factor");
  return fit_->take_factor();
}

std::size_t CorrelationIntegrals::select(const std::vector<Index>& atoms) {
  if (fit_) return fit_->select(atoms);
  if (!atoms.empty()) throw std::invalid_argument("Fitting atoms require RI");
  return 0;
}

std::size_t CorrelationIntegrals::shell_count() const {
  return fit_ ? fit_->shell_count() : 0;
}

std::size_t CorrelationIntegrals::fit_bytes(int workers) const {
  return fit_ ? fit_->fit_bytes(workers) : 0;
}

Matrix CorrelationIntegrals::metric(int workers) const {
  if (!fit_) throw std::logic_error("Coulomb metric requires RI");
  return fit_->metric(workers);
}

FitMetric CorrelationIntegrals::factor(int workers, const ProgressCallback& progress) {
  return fit_ ? fit_->factor(workers, progress) : FitMetric{};
}

Matrix CorrelationIntegrals::three_center(const Matrix& occ, const Matrix& virt, int workers) const {
  if (!fit_) throw std::invalid_argument("Missing auxiliary basis");
  return fit_->three_center(occ, virt, workers);
}

Matrix CorrelationIntegrals::factors(const Matrix& occ, const Matrix& virt, int workers) const {
  if (!fit_ || !fit_->inverse_root().size()) throw std::logic_error("RI metric has not been factored");
  return fit_->inverse_root() * three_center(occ, virt, workers);
}

std::vector<double> CorrelationIntegrals::ovov(const Matrix& occ, const Matrix& virt,
    Index first, Index width, int workers, const Matrix* cached) const {
  detail::validate_threads(workers);
  if (!fit_) return transform_ovov(ao_, occ, virt, first, width);
  const Index n = occ.cols(), v = virt.cols();
  if (occ.rows() != ao_.overlap().rows() || virt.rows() != occ.rows() || n == 0 ||
      first < 0 || width <= 0 || first > v - width || !fit_->inverse_root().size() ||
      (cached && (cached->cols() != n * v || cached->rows() != fit_->inverse_root().rows())))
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
