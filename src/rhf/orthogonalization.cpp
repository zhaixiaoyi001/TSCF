// Selects and verifies the molecular RHF overlap transform in the AO metric.
#include "common/linalg.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tscf::detail {
namespace {
using Method = OrthogonalizationMethod;
using Solver = Eigen::SelfAdjointEigenSolver<Matrix>;
using Eigen::Index;
constexpr double eps = std::numeric_limits<double>::epsilon();

// Reject invalid thresholds for direct API callers as well as CLI jobs.
void validate(const OrthogonalizationOptions& o) {
  if (!std::isfinite(o.diff_s_thresh) || (o.diff_s_thresh != -1 && o.diff_s_thresh <= 0) ||
      !std::isfinite(o.s_threshold) || o.s_threshold < 0 ||
      !std::isfinite(o.max_condition) || o.max_condition <= 1 ||
      !std::isfinite(o.cholesky_threshold) || o.cholesky_threshold <= 0 ||
      !std::isfinite(o.orthogonality_tol) || o.orthogonality_tol <= 0 ||
      o.method < Method::automatic || o.method > Method::partial_cholesky)
    throw std::invalid_argument("Invalid RHF orthogonalization options");
}

// Combine physical and numerical cutoffs for the spectrum being truncated.
double cutoff(const OrthogonalizationOptions& o, double largest, Index n) {
  return std::max({o.s_threshold, largest / o.max_condition, eps * n * largest});
}

// Pick the largest residual variance, breaking ties in favor of the least
// overlapping AO. Factor rows and returned indices stay in original AO order.
std::vector<Index> pivots(const Matrix& s, double threshold) {
  const Index n = s.rows();
  std::vector<Index> order(n), chosen;
  std::iota(order.begin(), order.end(), 0);
  const Eigen::VectorXd scores = s.cwiseAbs().rowwise().sum().array() - 1;
  std::stable_sort(order.begin(), order.end(),
                   [&](Index i, Index j) { return scores[i] < scores[j]; });
  Eigen::VectorXd diagonal = s.diagonal();
  Matrix l(n, n);
  for (Index k = 0; k < n; ++k) {
    const Index p = *std::max_element(order.begin(), order.end(),
        [&](Index i, Index j) { return diagonal[i] < diagonal[j]; });
    if (diagonal[p] <= threshold) break;
    chosen.push_back(p);
    l(p, k) = std::sqrt(diagonal[p]);
    diagonal[p] = 0;
    for (Index i : order) {
      if (diagonal[i] <= 0) continue;
      l(i, k) = (s(i, p) - l.row(i).head(k).dot(l.row(p).head(k))) / l(p, k);
      diagonal[i] -= l(i, k) * l(i, k);
      if (diagonal[i] < -eps * n * n)
        throw std::runtime_error("Indefinite AO overlap in partial Cholesky");
    }
  }
  if (chosen.empty()) throw std::runtime_error("Empty partial Cholesky AO space");
  return chosen;
}

// Scale retained eigenvectors and optionally rotate back to the AO frame.
// Partial Cholesky embeds the selected rows in a zero-filled full AO matrix.
Matrix transform(const Solver& solver, const Eigen::VectorXd& scale,
                 const std::vector<Index>& rows, OverlapConditioning& info) {
  const auto& values = solver.eigenvalues();
  const Index rank = (values.array() >= info.cutoff).count();
  if (!rank) throw std::runtime_error("Empty retained AO overlap space");
  info.dropped = scale.size() - rank;
  info.dropped_pivots = scale.size() - values.size();
  info.smallest_retained = values.tail(rank)[0];
  info.largest_rejected.reset();
  if (rank < values.size()) info.largest_rejected = values[values.size() - rank - 1];
  info.conditioned_number = values.maxCoeff() / info.smallest_retained;
  const auto u = solver.eigenvectors().rightCols(rank);
  const Eigen::VectorXd inverse = values.tail(rank).array().rsqrt();
  if (rows.empty()) {
    Matrix x = u * inverse.asDiagonal();
    if (info.selected == Method::symmetric) x = x * u.transpose();
    x.array().colwise() *= scale.array();
    return x;
  }
  // Scale directly into the final AO rows, avoiding a second rank-square frame.
  Matrix embedded = Matrix::Zero(scale.size(), rank);
  for (Index i = 0; i < u.rows(); ++i)
    embedded.row(rows[i]).array() = scale[rows[i]] * (u.row(i).array() * inverse.transpose().array());
  return embedded;
}

// Records the original spectrum and selects a safe method before truncation.
void classify(const Solver& solver, const OrthogonalizationOptions& o, OverlapConditioning& info) {
  const Index n = info.dimension;
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) {
    if (o.method != Method::automatic && o.method != Method::partial_cholesky)
      throw std::runtime_error("Could not diagonalize the AO overlap matrix");
    if (o.method == Method::automatic) info.fallback_reason = "overlap eigensolve failed";
    info.minimum = info.maximum = info.condition_number = std::numeric_limits<double>::quiet_NaN();
    info.selected = Method::partial_cholesky;
  } else {
    info.minimum = solver.eigenvalues().minCoeff();
    info.maximum = solver.eigenvalues().maxCoeff();
    info.condition_number = info.minimum > 0 ? info.maximum / info.minimum
                                            : std::numeric_limits<double>::infinity();
    info.cutoff = cutoff(o, info.maximum, n);
    const double zero = eps * n * info.maximum;
    if (info.minimum < -zero) throw std::runtime_error("Indefinite AO overlap matrix");
    if (o.method == Method::automatic) {
      info.selected = info.minimum < info.cutoff ? Method::canonical : Method::symmetric;
    }
    if (info.selected == Method::symmetric && info.minimum < info.cutoff)
      throw std::runtime_error("Symmetric orthogonalization requires all eigenvalues at or above the effective cutoff");
  }
}

// Keeps the normalized overlap and eigensolver local to the decomposition.
// On an Auto retry, reuse the original diagnostics and solve only the pivot block.
Matrix decompose(const Matrix& S, const Eigen::VectorXd& scale,
                 const OrthogonalizationOptions& o, OverlapConditioning& info) {
  const Index n = S.rows();
  Matrix normalized = scale.asDiagonal() * S * scale.asDiagonal();
  normalized.diagonal().setOnes();
  if (!normalized.allFinite() || !normalized.isApprox(normalized.transpose()))
    throw std::invalid_argument("Invalid normalized AO overlap matrix");

  Solver solver;
  std::vector<Index> rows;
  if (info.selected != Method::partial_cholesky) {
    solver.compute(normalized);
    classify(solver, o, info);
    if (info.selected != Method::partial_cholesky)
      return transform(solver, scale, rows, info);
  }

  rows = pivots(normalized, o.cholesky_threshold);
  const bool forced = o.method == Method::partial_cholesky;
  const bool all_pivots = static_cast<Index>(rows.size()) == n;
  // Auto already checked the full spectrum. For forced Cholesky with
  // discarded rows, only eigenvalues are needed for the same checks.
  if (forced && !all_pivots) {
    solver.compute(normalized, Eigen::EigenvaluesOnly);
    classify(solver, o, info);
  }
  solver.compute(normalized(rows, rows));
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    throw std::runtime_error("Could not diagonalize partial Cholesky AO overlap");
  // A permutation of all AOs has the original spectrum.
  if (forced && all_pivots) classify(solver, o, info);
  info.cutoff = cutoff(o, solver.eigenvalues().maxCoeff(), rows.size());
  return transform(solver, scale, rows, info);
}

}  // namespace

OverlapTransform conditioning_orthogonalizer(
    const Matrix& S, const OrthogonalizationOptions& o, Index occupied) {
  validate(o);
  const Index n = S.rows();
  if (!n || S.cols() != n || !S.allFinite() || S.diagonal().minCoeff() <= 0)
    throw std::invalid_argument("Invalid AO overlap matrix or nonpositive diagonal");
  const Eigen::VectorXd scale = S.diagonal().array().rsqrt();
  OverlapConditioning info{};
  info.dimension = n;
  info.requested = info.selected = o.method;
  Matrix x;
  for (;;) {
    x = decompose(S, scale, o, info);
    if (occupied > x.cols())
      throw std::invalid_argument("Orbital basis cannot accommodate " +
                                  std::to_string(occupied) + " occupied orbitals");
    try {
      info.reorthogonalized = orthonormalize(x, &S, nullptr, o.orthogonality_tol,
          std::string(orthogonalization_name(info.selected)) + " AO overlap", &info.residual);
      break;
    } catch (const std::runtime_error&) {
      if (o.method != Method::automatic || info.selected == Method::partial_cholesky) throw;
      info.selected = Method::partial_cholesky;
      info.fallback_reason = "AO orthogonality verification failed";
      x.resize(0, 0);
    }
  }
  info.diff_s_thresh = o.diff_s_thresh;
  return {std::move(x), info};
}

}  // namespace tscf::detail
