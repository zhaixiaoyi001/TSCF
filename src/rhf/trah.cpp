// Sliding DIIS diagnostics and matrix-free RHF trust-region steps.
#include "trah.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tscf::detail {
using Eigen::VectorXd;
using Eigen::MatrixXd;

std::string_view Trend::observe(ScfIteration& e, const RhfOptions& o) {
  logs.push_back(std::log10(std::max(e.gradient_norm, std::numeric_limits<double>::min())));
  const int n = o.auto_trah_ninter;
  if (logs.size() > static_cast<size_t>(std::max(10, n))) logs.pop_front();
  if (logs.size() < static_cast<size_t>(n)) return {};
  double xy = 0, xx = 0;
  for (int i = 0; i < n; ++i) {
    const double x = i - (n - 1) * 0.5;
    xy += x * logs[logs.size() - n + i];
    xx += x * x;
  }
  e.slope = xy / xx;
  e.improvement = std::pow(10., -*e.slope);
  slow = e.iteration >= o.auto_trah_iter && *e.improvement < o.auto_trah_tol ? slow + 1 : 0;
  if (e.iteration >= 15 && logs.size() >= 10) {
    const auto end = logs.end();
    int turns = 0;
    for (auto i = end - 6; i < end - 1; ++i)
      if ((*i - i[-1]) * (i[1] - *i) < 0) ++turns;
    oscillating = turns >= 3 && *e.improvement < 1.05 ? oscillating + 1 : 0;
    const double floor = *std::min_element(end - 10, end - 3);
    diverging = *e.slope > .05 && *std::min_element(end - 3, end) > floor + std::log10(3.)
                    ? diverging + 1 : 0;
  }
  if (diverging >= 2) return "divergence";
  if (oscillating >= 2) return "oscillation";
  if (slow >= 3) {
    // Both density checks can lag the other four checks after
    // orbital stationarity (ED11). Allow one more confirmation interval,
    // without suppressing divergence, oscillation or a persistent plateau.
    if (slow < 6 && e.changes && o.criteria && e.gradient_norm < o.criteria->tol_g) {
      auto remaining = *e.changes;
      remaining.rms_density = remaining.max_density = 0;
      if (meets_criteria(*o.criteria, remaining)) return {};
    }
    return "slow convergence";
  }
  return {};
}

Matrix orbital_gradient(const Matrix& f, Eigen::Index occupied) {
  return 4 * f.bottomLeftCorner(f.rows() - occupied, occupied);
}

Matrix orbital_action(const Matrix& f, const Matrix& c, const Matrix& x,
                      const std::function<Matrix(const Matrix&, const Matrix&)>& response) {
  const auto o = c.leftCols(x.cols());
  const auto v = c.rightCols(x.rows());
  const Matrix tangent = v * x;
  const Matrix half = tangent * o.transpose();
  const Matrix df = response(half + half.transpose(), tangent);
  return 4 * (f.bottomRightCorner(x.rows(), x.rows()) * x -
              x * f.topLeftCorner(x.cols(), x.cols()) + v.transpose() * (df * o));
}

Matrix rotate_frame(const Matrix& c, const Matrix& x, double& angle) {
  // Diagonalize xᵀx to evaluate the sine and cosine blocks without
  // dividing by tiny singular values. cos(t)-1 = -2 sin²(t/2).
  Eigen::SelfAdjointEigenSolver<Matrix> eig(x.transpose() * x);
  if (eig.info() != Eigen::Success) throw std::runtime_error("TRAH rotation failed");
  const auto& u = eig.eigenvectors();
  Matrix y = x * u;
  angle = std::sqrt(std::max(0., eig.eigenvalues().maxCoeff()));
  VectorXd a(x.cols()), b(x.cols());
  for (Eigen::Index i = 0; i < a.size(); ++i) {
    double t = std::sqrt(std::max(0., eig.eigenvalues()[i]));
    a[i] = t ? std::sin(t) / t : 1.;
    b[i] = t ? -2 * std::pow(std::sin(t / 2) / t, 2) : -.5;
  }
  // Apply the two rank-occupied updates without forming a virtual square block.
  const Matrix occupied = c.leftCols(x.cols()) * u;
  const Matrix tangent = c.rightCols(x.rows()) * y;
  Matrix r = c;
  const VectorXd cosine = eig.eigenvalues().cwiseProduct(b);
  r.leftCols(x.cols()).noalias() +=
      (occupied * cosine.asDiagonal() + tangent * a.asDiagonal()) * u.transpose();
  r.rightCols(x.rows()).noalias() +=
      (tangent * b.asDiagonal() - occupied * a.asDiagonal()) * y.transpose();
  return r;
}

Rotation davidson(const Matrix& gradient, const Matrix& diagonal, double radius,
                  const std::function<Matrix(const Matrix&)>& apply,
                  DavidsonSpace& space, double tolerance) {
  const auto n = gradient.size();
  if (!n) return {gradient, 0};
  Eigen::Map<const VectorXd> g(gradient.data(), n), d(diagonal.data(), n);
  const double target = std::max(1e-13, tolerance * g.norm());
  const int cap = std::min<Eigen::Index>(20, n);
  auto& v = space.basis;
  auto& hv = space.actions;
  auto& projected = space.projected;
  v.resize(n, cap);
  hv.resize(n, cap);
  projected.resize(cap, cap);
  // Start from the diagonal Newton step to avoid a response build for
  // directions dominated by large core-orbital gaps.
  VectorXd q = g.array() / d.array().abs().max(1e-4);
  VectorXd step = VectorXd::Zero(n);
  Eigen::Index lowest;
  d.minCoeff(&lowest);
  if (!q.norm()) q[lowest] = 1;
  double decrease = 0;
  int& k = space.size;
  for (int micro = 0; micro < 30; ++micro) {
    // A rejected trial only changed the radius. Solve the retained model
    // first and request another Hessian action only if its residual is large.
    if (micro || !k) {
      for (int pass = 0; pass < 2 && k; ++pass) {
        VectorXd projection = v.leftCols(k).transpose() * q;
        q.noalias() -= v.leftCols(k) * projection;
      }
      if (q.norm() < 1e-16) break;
      v.col(k) = q.normalized();
      const Matrix h = apply(Eigen::Map<const Matrix>(v.col(k).data(), gradient.rows(), gradient.cols()));
      if (!h.allFinite()) throw std::runtime_error("Nonfinite TRAH Hessian action");
      hv.col(k++) = Eigen::Map<const VectorXd>(h.data(), n);
      projected.col(k - 1).head(k).noalias() = v.leftCols(k).transpose() * hv.col(k - 1);
      if (k > 1)
        projected.row(k - 1).head(k - 1).noalias() = v.col(k - 1).transpose() * hv.leftCols(k - 1);
    }
    const auto basis = v.leftCols(k);
    const auto actions = hv.leftCols(k);
    const auto small = projected.topLeftCorner(k, k);
    Eigen::SelfAdjointEigenSolver<MatrixXd> eig(.5 * (small + small.transpose()));
    if (eig.info() != Eigen::Success) throw std::runtime_error("TRAH projected solve failed");
    const auto& w = eig.eigenvalues();
    const auto& u = eig.eigenvectors();
    const VectorXd p = u.transpose() * (basis.transpose() * g);
    // Eliminate the scalar row of [0, αgᵀ; αg, H]. The lowest root
    // -s satisfies s = -α² gᵀx, x = -(H+sI)⁻¹g. Increase the shift
    // (equivalently α) until the step fits the ball.
    constexpr double alpha_min = 1e-4;
    double lo = std::max(0., -w[0]);
    double hi = lo + p.norm() * (1 / radius + 1) + 1e-14 * std::max(1., lo);
    VectorXd z(k);
    for (int j = 0; j < 80; ++j) {
      const double s = (lo + hi) / 2;
      if (s == lo || s == hi) break;
      z = -p.array() / (w.array() + s);
      if (z.norm() > radius || s < -alpha_min * alpha_min * p.dot(z)) lo = s;
      else hi = s;
    }
    z = -p.array() / (w.array() + hi);
    // Hard case: the gradient is orthogonal to a negative lowest mode.
    if (w[0] < 0 && hi + w[0] < 1e-13 && z.norm() < radius)
      z[0] = -std::copysign(std::sqrt(std::max(0., radius * radius - z.tail(k - 1).squaredNorm())), p[0]);
    const VectorXd weights = u * z;
    step.noalias() = basis * weights;
    decrease = -p.dot(z) - .5 * w.dot(z.cwiseAbs2());
    VectorXd residual = g + actions * weights + hi * step;
    if (k == n) break;
    if (micro == 0 && k == 1 && std::abs(v(lowest, 0)) < .999999 && d[lowest] < 0) {
      q = VectorXd::Unit(n, lowest);
      continue;
    }
    if (residual.norm() <= target) break;
    q = residual.array() / (d.array() + hi).abs().max(1e-4);
    if (k == cap) {
      // Retain the step and two lowest Ritz directions with their images.
      MatrixXd keep(k, 3);
      keep << weights, u.leftCols(2);
      MatrixXd orth = keep.householderQr().householderQ() * MatrixXd::Identity(k, 3);
      v.leftCols(3) = (basis * orth).eval();
      hv.leftCols(3) = (actions * orth).eval();
      k = 3;
      projected.topLeftCorner(k, k).noalias() = v.leftCols(k).transpose() * hv.leftCols(k);
    }
  }
  return {Eigen::Map<const Matrix>(step.data(), gradient.rows(), gradient.cols()), decrease};
}
}  // namespace tscf::detail
