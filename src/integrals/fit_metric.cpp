// Rank-revealing Coulomb metric decomposition in the selected auxiliary space.
#include "tscf/ri.hpp"
#include "common/linalg.hpp"

#include <Eigen/Eigenvalues>
#include <stdexcept>

namespace tscf {

namespace {

// Release eigensolver storage before checking the retained Coulomb metric.
Matrix metric_columns(const Matrix& v, double cutoff, FitMetric& info) {
  if (!v.rows() || v.rows() != v.cols() || !v.allFinite() ||
      !v.isApprox(v.transpose(), 1e-12) || !(cutoff > 0 && cutoff < 1))
    throw std::invalid_argument("Invalid RI metric or relative cutoff");
  Eigen::SelfAdjointEigenSolver<Matrix> solver(v);
  const auto& values = solver.eigenvalues();
  if (solver.info() != Eigen::Success || !values.allFinite() || values.maxCoeff() <= 0)
    throw std::runtime_error("RI metric eigensolve failed or empty rank");
  const double noise = std::numeric_limits<double>::epsilon() * v.rows();
  if (values.minCoeff() < -std::max(1e-12, noise) * values.maxCoeff())
    throw std::runtime_error("Indefinite RI metric");
  const auto rank = (values.array() > std::max(noise, cutoff) * values.maxCoeff()).count();
  if (!rank) throw std::runtime_error("Empty RI metric rank");
  info = {std::size_t(v.rows()), std::size_t(rank),
          values.maxCoeff() / values.tail(rank)[0], 0};
  return solver.eigenvectors().rightCols(rank) *
         values.tail(rank).array().rsqrt().matrix().asDiagonal();
}

}  // namespace

Matrix whiten_metric(const Matrix& v, double cutoff, FitMetric& info) {
  Matrix columns = metric_columns(v, cutoff, info);
  // The Coulomb metric retains relative eigenvalues down to 1e-12.
  detail::orthonormalize(columns, &v, nullptr, 1e-8, "RI Coulomb metric");
  return columns.transpose();
}

}  // namespace tscf
