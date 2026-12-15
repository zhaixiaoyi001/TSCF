// Contracted Gaussian values and conservative shell screening on grid blocks.
#include "tscf/grid.hpp"

#include <libint2/basis.h>
#include <libint2/cgshell_ordering.h>
#include <libint2/solidharmonics.h>
#include <cmath>

namespace tscf {
namespace {
using Eigen::Index;

// Beyond the maximum of r^l exp(-alpha_min r²), this envelope decreases
// monotonically. Bound cancellations and pure-shell transforms by row sums.
double extent2(const libint2::Shell& shell, double tolerance) {
  if (!tolerance) return std::numeric_limits<double>::infinity();
  const auto& c = shell.contr.front();
  double sum = 0, transform = 1;
  for (double v : c.coeff) sum += std::abs(v);
  if (c.pure) {
    const auto& t = libint2::solidharmonics::SolidHarmonicsCoefficients<double>::instance(c.l);
    for (size_t i = 0; i < c.size(); ++i) {
      double norm = 0;
      for (size_t j = 0; j < t.nnz(i); ++j) norm += std::abs(t.row_values(i)[j]);
      transform = std::max(transform, norm);
    }
  }
  const double alpha = *std::min_element(shell.alpha.begin(), shell.alpha.end());
  const double log_ratio = std::log(sum * transform) - std::log(tolerance);
  const auto outside = [&](double r2) {
    return log_ratio + 0.5 * c.l * std::log(r2) < alpha * r2;
  };
  double low = 0.5 * c.l / alpha, high = std::max(1., low);
  while (!outside(high)) {
    high *= 2;
    if (!std::isfinite(high)) return high;
  }
  for (int i = 0; i < 32; ++i) {
    const double mid = (low + high) / 2;
    if (outside(mid)) high = mid;
    else low = mid;
  }
  return high;
}

// Packs whole shells whose support intersects the point bounding box.
// When requested, indices map packed columns back into the full AO basis.
Matrix evaluate(const AoIntegrals& ao, const Matrix& points,
                const std::vector<double>* limits, std::vector<Index>* indices) {
  if (points.cols() != 3 || !points.allFinite()) throw std::invalid_argument("Invalid AO grid");
  const auto& basis = ao.basis();
  std::vector<size_t> shells;
  Index columns = 0, source = 0;
  if (points.rows() == 0) return Matrix(0, indices ? 0 : basis.nbf());
  const Eigen::RowVector3d lo = points.colwise().minCoeff(), hi = points.colwise().maxCoeff();
  for (size_t i = 0; i < basis.size(); ++i) {
    const auto& shell = basis[i];
    const Eigen::Map<const Eigen::RowVector3d> center(shell.O.data());
    const double d2 = (center - center.cwiseMax(lo).cwiseMin(hi)).squaredNorm();
    if (!limits || d2 <= (*limits)[i]) {
      shells.push_back(i);
      columns += shell.size();
      if (indices)
        for (size_t j = 0; j < shell.size(); ++j) indices->push_back(source + j);
    }
    source += shell.size();
  }
  Matrix values(points.rows(), columns);
  Index first = 0;
  for (auto i : shells) {
    const auto& shell = basis[i];
    const auto& c = shell.contr.front();
    const Index cart = c.cartesian_size();
    Matrix polynomial(points.rows(), cart);
    const Matrix delta = points.rowwise() - Eigen::Map<const Eigen::RowVector3d>(shell.O.data());
    const Eigen::ArrayXd r2 = delta.rowwise().squaredNorm();
    Eigen::ArrayXd radial = Eigen::ArrayXd::Zero(points.rows());
    // Shell coefficients already incorporate primitive normalization.
    for (size_t p = 0; p < shell.nprim(); ++p)
      radial += c.coeff[p] * (-shell.alpha[p] * r2).exp();
    for (int x = 0; x <= c.l; ++x)
      for (int y = 0; y <= c.l - x; ++y) {
        auto col = polynomial.col(libint2::INT_CARTINDEX(c.l, x, y));
        col = radial.matrix();
        for (int k = 0; k < c.l; ++k)
          col.array() *= delta.col(k < x ? 0 : k < x + y ? 1 : 2).array();
      }
    if (c.pure) {
      Matrix pure(points.rows(), c.size());
      libint2::solidharmonics::tform_cols(points.rows(), c.l, polynomial.data(), pure.data());
      values.middleCols(first, c.size()) = pure;
    } else {
      values.middleCols(first, cart) = polynomial;
    }
    first += c.size();
  }
  return values;
}

}  // namespace

Matrix evaluate_aos(const AoIntegrals& ao, const Matrix& points) {
  return evaluate(ao, points, nullptr, nullptr);
}

GridEvaluator::GridEvaluator(const AoIntegrals& ao, const GridOptions& options) : ao_(ao) {
  if (!(options.ao_screening >= 0 && std::isfinite(options.ao_screening)))
    throw std::invalid_argument("Invalid grid AO threshold");
  for (const auto& shell : ao.basis()) extent2_.push_back(extent2(shell, options.ao_screening));
}

Matrix GridEvaluator::orbitals(const Matrix& points, const Matrix& coefficients,
                               size_t* active) const {
  if (coefficients.rows() != ao_.basis().nbf())
    throw std::invalid_argument("Invalid grid coefficient dimensions");
  std::vector<Index> indices;
  indices.reserve(coefficients.rows());
  const Matrix values = evaluate(ao_, points, &extent2_, &indices);
  if (active) *active = indices.size();
  if (values.cols() == coefficients.rows()) return values * coefficients;
  Matrix local(values.cols(), coefficients.cols());
  for (Index i = 0; i < values.cols(); ++i) local.row(i) = coefficients.row(indices[i]);
  return values * local;
}

}  // namespace tscf
