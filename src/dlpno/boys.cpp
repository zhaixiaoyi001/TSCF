// Foster–Boys localization by Jacobi sweeps and truncated Newton steps.
#include "boys.hpp"
#include "common/step.hpp"
#include "common/array_size.hpp"

#include <Eigen/Jacobi>
#include <Eigen/LU>
#include <cmath>
#include <sstream>

namespace tscf::detail {
using Eigen::Index;

std::size_t orbital_bytes(std::size_t aos, std::size_t active, LocOptimizer optimizer) {
  const auto ao = matrix_bytes(aos, aos);
  const auto base = checked_product(20, ao);
  if (optimizer == LocOptimizer::jacobi) return base;
  return std::max(base, checked_sum(checked_product(4, ao),
                                    checked_product(32, matrix_bytes(active, active))));
}

namespace {
// Returns the sum of squared centroids in the current occupied basis.
double objective(const Moments& moments) {
  double value = 0;
  for (const auto& m : moments) value += m.diagonal().squaredNorm();
  if (!std::isfinite(value)) throw std::runtime_error("Nonfinite Boys objective");
  return value;
}

// Maximizes the two-orbital contribution using the smallest equivalent angle.
// The rotated centroid difference is d cos(2θ) + b sin(2θ), with b = 2 rᵢⱼ.
// Its squared norm depends on cos(4θ) and sin(4θ).
double boys_angle(const Moments& moments, Index i, Index j) {
  double x = 0, y = 0;
  for (const auto& m : moments) {
    const double d = m(i, i) - m(j, j);
    const double b = m(i, j) + m(j, i);
    x += d * d - b * b;
    y += 2 * d * b;
  }
  if (x == 0 && y == 0) return 0;
  return 0.25 * std::atan2(y, x);
}

// Applies one plane rotation to the moments and the accumulated orbital transform.
void rotate(Moments& moments, Matrix& transform, Index i, Index j, double angle) {
  if (angle == 0) return;
  const Eigen::JacobiRotation<double> rotation(std::cos(angle), -std::sin(angle));
  transform.applyOnTheRight(i, j, rotation);
  for (auto& m : moments) {
    m.applyOnTheRight(i, j, rotation);
    m.applyOnTheLeft(i, j, rotation.transpose());
  }
}

// Accelerates a slowly decaying mode after ordinary sweeps have damped the
// faster modes. For successive angle vectors p and q with q ≈ ρp, the remaining
// geometric tail is ρq/(1-ρ). Fit its multiplier by least squares against p-q.
// Limit the step and accept only an increase in the actual centered objective.
double extrapolate(Moments& moments, Matrix& transform, const Matrix& angles,
                   double largest, double current) {
  double dot = 0, norm = 0;
  const Index n = angles.rows();
  for (Index i = 0; i < n; ++i)
    for (Index j = i + 1; j < n; ++j) {
      const double difference = angles(j, i) - angles(i, j);
      dot += angles(i, j) * difference;
      norm += difference * difference;
    }
  if (norm == 0 || dot <= norm || largest == 0) return 0;
  const double scale = std::min(dot / norm, 0.2 / largest);
  if (scale <= 1) return 0;
  Moments trial = moments;
  Matrix trial_transform = transform;
  for (Index i = 0; i < n; ++i)
    for (Index j = i + 1; j < n; ++j)
      rotate(trial, trial_transform, i, j, scale * angles(i, j));
  if (objective(trial) <= current) return 0;
  moments.swap(trial);
  transform.swap(trial_transform);
  return scale * largest;
}

// Inner product over the independent entries of skew matrices.
double dot(const Matrix& a, const Matrix& b) {
  return 0.5 * a.cwiseProduct(b).sum();
}

// Directional derivative of the gradient, taking symmetric moment changes.
Matrix derivative(const Moments& m, const Moments& dm) {
  const Index n = m[0].rows();
  Matrix result = Matrix::Zero(n, n);
  for (int k = 0; k < 3; ++k)
    for (Index i = 0; i < n; ++i)
      for (Index j = i + 1; j < n; ++j) {
        result(j, i) += 4 * ((m[k](i, i) - m[k](j, j)) * dm[k](i, j) +
                              (dm[k](i, i) - dm[k](j, j)) * m[k](i, j));
        result(i, j) = -result(j, i);
      }
  return result;
}

}  // namespace

Matrix boys_gradient(const Moments& m) {
  return 0.5 * derivative(m, m);
}

Matrix boys_hessian(const Moments& m, const Matrix& g, const Matrix& x) {
  Moments dm;
  for (int k = 0; k < 3; ++k) dm[k] = m[k] * x - x * m[k];
  // The commutator compensates for the moving orbital frame, giving the
  // symmetric Hessian in the tangent space of the current iterate.
  return derivative(m, dm) + 0.5 * (x * g - g * x);
}

namespace {

// Steihaug CG for (-H) x = g. Stop at the trust boundary on negative
// curvature. Floor the Jacobi preconditioner for nearly degenerate pairs.
Matrix direction(const Moments& m, const Matrix& g, double radius) {
  const Index n = g.rows();
  Matrix inv = Matrix::Zero(n, n);
  for (Index i = 0; i < n; ++i)
    for (Index j = i + 1; j < n; ++j) {
      double curvature = 0;
      for (const auto& r : m) {
        const double d = r(i, i) - r(j, j);
        curvature += 4 * (d * d - 4 * r(i, j) * r(i, j));
      }
      inv(i, j) = inv(j, i) = 1 / std::max(1e-5, std::abs(curvature));
    }
  Matrix x = Matrix::Zero(n, n), r = g, p = inv.cwiseProduct(r);
  double rz = dot(r, p);
  const double tolerance = 1e-6 * rz;
  for (int k = 0; k < 64 && rz > tolerance; ++k) {
    const Matrix ap = -boys_hessian(m, g, p);
    const double curvature = dot(p, ap);
    const double pp = dot(p, p), xp = dot(x, p);
    if (!(pp > 0)) break;
    const double boundary = (std::sqrt(xp * xp + pp * std::max(0., radius * radius -
                                                              dot(x, x))) - xp) / pp;
    if (curvature <= 0 || rz >= curvature * boundary) return x + boundary * p;
    const double alpha = rz / curvature;
    x += alpha * p;
    r -= alpha * ap;
    const Matrix z = inv.cwiseProduct(r);
    const double next = dot(r, z);
    p = z + (next / rz) * p;
    rz = next;
  }
  return x;
}

// Rebuilds symmetric moments from a fixed reference to limit roundoff drift.
Moments transformed(const Moments& original, const Matrix& u) {
  Moments out;
  for (int k = 0; k < 3; ++k) {
    out[k] = u.transpose() * original[k] * u;
    out[k] = (0.5 * (out[k] + out[k].transpose())).eval();
  }
  return out;
}

// Backtrack along a Cayley rotation. Accumulate differences of squares
// directly because a tiny improvement may be lost in the total objective.
double newton(Moments& m, Matrix& u, double& radius) {
  const Matrix g = boys_gradient(m);
  const Matrix x = direction(m, g, radius);
  const double slope = dot(g, x);
  if (!x.allFinite() || !(slope > 0)) return 0;
  const Matrix id = Matrix::Identity(u.rows(), u.cols());
  for (double scale = 1; scale >= 1. / 128; scale *= 0.5) {
    const Matrix q = (id - 0.5 * scale * x).partialPivLu().solve(id + 0.5 * scale * x);
    auto trial = transformed(m, q);
    double gain = 0;
    for (int k = 0; k < 3; ++k) {
      const auto a = trial[k].diagonal(), b = m[k].diagonal();
      gain += (a - b).dot(a + b);
    }
    if (std::isfinite(gain) && gain > 1e-4 * scale * slope) {
      m.swap(trial);
      u = u * q;
      radius = std::clamp(radius * (scale == 1 ? 1.5 : 0.5), 1e-4, 1.);
      return scale * x.cwiseAbs().maxCoeff();
    }
  }
  radius = std::max(1e-4, radius / 4);
  return 0;
}

}  // namespace

void optimize_boys(Moments m, const DlpnoOptions& options, DlpnoOrbitals& result,
                   const ProgressCallback& progress, std::size_t memory) {
  const Index n = m[0].rows();
  double offset = 0;
  for (auto& a : m) {
    const double center = a.trace() / n;
    a.diagonal().array() -= center;
    offset += n * center * center;
  }
  const Moments original = m;
  const Matrix initial = result.rotation;
  double previous = objective(m), radius = 0.3, gradient = 0, change = 0;
  Matrix angles;
  bool verify = false;
  constexpr int period = 12;
  for (int sweep = 0; sweep < options.loc_max_iter; ++sweep) {
    Step step(progress, "Boys step " + std::to_string(sweep + 1), memory);
    if (sweep && sweep % 16 == 0)
      m = transformed(original, initial.transpose() * result.rotation);
    const bool jacobi = options.optimizer == LocOptimizer::jacobi;
    const bool attempt = !verify && !jacobi && (sweep >= period ||
                         options.optimizer == LocOptimizer::trust_region);
    double largest = attempt ? newton(m, result.rotation, radius) : 0;
    const bool second = largest > 0;
    if (!second) {
      const bool legacy = jacobi || (options.optimizer == LocOptimizer::automatic && sweep < period);
      const bool trial = legacy && sweep % period == period - 1;
      const bool record = legacy && sweep % period == period - 2;
      if (record) angles.resize(n, n);
      for (Index i = 0; i < n; ++i)
        for (Index j = i + 1; j < n; ++j) {
          const double angle = boys_angle(m, i, j);
          if (record) angles(j, i) = angle;
          if (trial) angles(i, j) = angle;
          largest = std::max(largest, std::abs(angle));
          rotate(m, result.rotation, i, j, angle);
        }
      if (trial && largest > options.loc_tol)
        largest = std::max(largest, extrapolate(m, result.rotation, angles, largest, objective(m)));
    }
    const double current = objective(m);
    if (!std::isfinite(current + offset)) throw std::runtime_error("Nonfinite Boys centroid");
    gradient = boys_gradient(m).norm() / std::sqrt(2.);
    change = current - previous;
    result.sweeps.push_back({current + offset, largest});
    const auto elapsed = step.finish();
    if (progress) progress(BoysProgress{sweep + 1, second, current + offset, largest,
                                        gradient, change, elapsed});
    if (!second && largest <= options.loc_tol &&
        std::abs(change) <= options.loc_tol_rel * current) return;
    verify = second && (largest < 10 * options.loc_tol || gradient < options.loc_tol ||
                        sweep + 2 == options.loc_max_iter);
    previous = current;
  }
  std::ostringstream message;
  message << "Foster–Boys localization exceeded LocMaxIter, max angle = "
          << result.sweeps.back().max_angle << ", gradient = " << gradient
          << ", change = " << change;
  throw std::runtime_error(message.str());
}

}  // namespace tscf::detail
