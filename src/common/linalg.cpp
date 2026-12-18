// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Builds overlap square-root transforms and drops near-dependent AO directions.

#include "linalg.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace tscf::detail {

namespace {

// Compute M Q with compensated dot products only for suspect metrics.
// FMA recovers the low part of each product and TwoSum recovers the low
// part of each addition. Extended precision alone can lose significant
// digits when the retained metric spans twelve orders of magnitude.
Matrix accurate_product(const Matrix& metric, const Matrix& q) {
  Matrix result(metric.rows(), q.cols());
  for (Eigen::Index j = 0; j < q.cols(); ++j) {
    const Eigen::VectorXd column = q.col(j);
    for (Eigen::Index i = 0; i < metric.rows(); ++i) {
      double sum = 0, correction = 0;
      for (Eigen::Index k = 0; k < metric.cols(); ++k) {
        const double product = metric(i, k) * column[k];
        const double next = sum + product;
        const double part = next - sum;
        const double lost = (sum - (next - part)) + (product - part);
        correction += lost + std::fma(metric(i, k), column[k], -product);
        sum = next;
      }
      result(i, j) = sum + correction;
    }
  }
  return result;
}

// Evaluate Qᵀ M Q, using the Euclidean metric for PAOs.
Matrix retained_metric(const Matrix& q, const Matrix* metric, bool precise) {
  if (!metric) return q.transpose() * q;
  if (!precise) return q.transpose() * (*metric * q);
  const Matrix product = accurate_product(*metric, q);
  Matrix gram(q.cols(), q.cols());
  for (Eigen::Index j = 0; j < q.cols(); ++j)
    gram.col(j) = (q.transpose().cast<long double>() *
                   product.col(j).cast<long double>()).cast<double>();
  return gram;
}

// Return the maximum absolute entry of G - I without changing G.
double identity_error(const Matrix& gram) {
  if (!gram.allFinite()) return std::numeric_limits<double>::infinity();
  return (gram - Matrix::Identity(gram.rows(), gram.cols())).cwiseAbs().maxCoeff();
}

}  // namespace

bool orthonormalize(Matrix& q, const Matrix* metric, Matrix* companion,
                    double tolerance, const std::string& space, double* residual) {
  Matrix gram = retained_metric(q, metric, false);
  const double fast = identity_error(gram);
  if (residual) *residual = fast;
  if (fast <= tolerance) return false;
  if (metric) gram = retained_metric(q, metric, true);
  const double initial = identity_error(gram);
  if (residual) *residual = initial;
  if (initial <= tolerance) return false;

  // Preserve the failure context when a parallel domain solve unwinds.
  const auto failure = [&](const char* reason, double error) {
    std::ostringstream message;
    message << space << " orthogonality check failed (" << reason
            << ", retained rank " << q.cols() << "): max residual = " << error
            << ", initial residual = " << initial << ", tolerance = " << tolerance;
    return std::runtime_error(message.str());
  };
  if (!std::isfinite(initial)) throw failure("nonfinite metric", initial);
  Eigen::SelfAdjointEigenSolver<Matrix> solver(gram);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    throw failure("metric diagonalization failed", initial);
  const auto& values = solver.eigenvalues();
  if (values.minCoeff() <= std::numeric_limits<double>::epsilon() * q.cols() * values.maxCoeff())
    throw failure("rank-deficient retained metric", initial);
  const auto& u = solver.eigenvectors();
  gram.noalias() = u * values.array().rsqrt().matrix().asDiagonal() * u.transpose();
  q = q * gram;
  if (companion) *companion = *companion * gram;
  // Release the correction matrix before allocating the verification metric.
  gram.resize(0, 0);
  const double corrected = identity_error(retained_metric(q, metric, true));
  if (residual) *residual = corrected;
  if (corrected > tolerance || (companion && !companion->allFinite()))
    throw failure("after reorthogonalization", corrected);
  return true;
}

// Retain only eigenvalues at least as large as the largest eigenvalue divided
// by the target condition number. Scale the retained eigenvectors so that
// X.transpose() * S * X is the identity in the canonical basis.
std::tuple<Matrix, Matrix, size_t, double, double> gensqrtinv(
    const Matrix& S, bool symmetric,
    double max_condition_number) {
  Eigen::SelfAdjointEigenSolver<Matrix> eig_solver(S);
  if (eig_solver.info() != Eigen::Success || !eig_solver.eigenvalues().allFinite())
    throw std::runtime_error("Could not diagonalize the overlap matrix");
  auto U = eig_solver.eigenvectors();
  auto s = eig_solver.eigenvalues();
  auto s_max = s.maxCoeff();
  if (s_max <= 0.0) throw std::runtime_error("Overlap matrix has no positive eigenvalues");
  auto condition_number = std::min(
      s_max / std::max(s.minCoeff(), std::numeric_limits<double>::min()),
      1.0 / std::numeric_limits<double>::epsilon());
  const double threshold = s_max * std::max(1.0 / max_condition_number,
      std::numeric_limits<double>::epsilon() * S.rows());
  long n = s.rows();
  long n_cond = 0;
  for (long i = n - 1; i >= 0; --i) {
    if (s(i) >= threshold) {
      ++n_cond;
    } else
      i = 0;  // skip rest since eigenvalues are in ascending order
  }

  if (!n_cond) throw std::runtime_error("Empty retained AO overlap space");
  auto sigma = s.bottomRows(n_cond);
  auto result_condition_number = sigma.maxCoeff() / sigma.minCoeff();
  auto sigma_sqrt = sigma.array().sqrt().matrix().asDiagonal();
  auto sigma_invsqrt = sigma.array().sqrt().inverse().matrix().asDiagonal();

  // make canonical X/Xinv
  auto U_cond = U.block(0, n - n_cond, n, n_cond);
  Matrix X = U_cond * sigma_invsqrt;
  Matrix Xinv = U_cond * sigma_sqrt;
  // Rebuild the dual frame if the original eigenvector scaling changed.
  if (orthonormalize(X, &S, nullptr, 1e-10, "AO overlap")) Xinv = accurate_product(S, X);
  // convert to symmetric, if needed
  if (symmetric) {
    X = X * U_cond.transpose();
    Xinv = Xinv * U_cond.transpose();
  }
  return std::make_tuple(X, Xinv, size_t(n_cond), condition_number,
                         result_condition_number);
}

}  // namespace tscf::detail
