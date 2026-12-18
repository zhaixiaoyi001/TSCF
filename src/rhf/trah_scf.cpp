// Trust-region macroiterations on the retained orthonormal RHF manifold.
#include "trah.hpp"
#include "fock.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace tscf::detail {
namespace {
// Rotate within each subspace only, preserving the accepted determinant.
void canonicalize(Matrix& c, const Matrix& f, Eigen::Index occupied, Eigen::VectorXd& energies) {
  energies.resize(c.cols());
  for (auto start : {Eigen::Index(0), occupied}) {
    const auto count = start ? c.cols() - occupied : occupied;
    if (!count) continue;
    Eigen::SelfAdjointEigenSolver<Matrix> eig(f.block(start, start, count, count));
    if (eig.info() != Eigen::Success) throw std::runtime_error("TRAH canonicalization failed");
    energies.segment(start, count) = eig.eigenvalues();
    c.middleCols(start, count) = (c.middleCols(start, count) * eig.eigenvectors()).eval();
  }
}
}  // namespace

RhfResult run_trah(const AoIntegrals& ao, const RhfOptions& options, RhfFock& builder,
                   const Matrix& X, Matrix frame, RhfResult result, ScfIteration entry,
                   const ProgressCallback& progress, double precision_limit, Matrix F) {
  const auto setup = std::chrono::steady_clock::now();
  const auto o = result.occupied, v = X.cols() - o;
  const Matrix& H = ao.core_hamiltonian();
  const Matrix& S = ao.overlap();
  const double eps = std::numeric_limits<double>::epsilon();
  int builds = entry.fock_builds;
  // Always evaluate acceptance and convergence with full physical precision.
  auto build = [&](const Matrix& d, const Matrix& occ) -> Matrix {
    ++builds;
    return H + builder.contribution(d, occ, eps, progress);
  };
  Matrix c = X * frame;
  frame.resize(0, 0);
  Matrix d = c.leftCols(o) * c.leftCols(o).transpose();
  if (!F.size()) F = build(d, c.leftCols(o));
  double energy = d.cwiseProduct(H + F).sum();
  Matrix f = c.transpose() * F * c;
  double radius = .3;
  if (!std::isfinite(energy) || !f.allFinite())
    throw std::runtime_error("Nonfinite initial TRAH state");
  const double previous = entry.energy;
  entry.energy = energy + ao.nuclear_repulsion();
  if (entry.iteration == 2) {
    const double delta = std::abs(entry.energy - previous);
    entry.relative_energy_change = delta / (energy ? std::abs(energy) : 1.);
    Matrix product = F * d * S;
    Matrix residual = product - product.transpose();
    if (X.cols() < S.rows()) residual = (X.transpose() * residual * X).eval();
    entry.normalized_commutator = residual.norm() / (X.cols() * X.cols());
    if (entry.changes) {
      entry.changes->energy = delta;
      entry.changes->diis_error = 2 * residual.cwiseAbs().maxCoeff();
      entry.changes->orbital_gradient = v ? orbital_gradient(f, o).cwiseAbs().maxCoeff() : 0;
    }
  }
  entry.elapsed_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - setup).count();
  entry.gradient_norm = orbital_gradient(f, o).norm();
  entry.trust_radius = radius;
  entry.fock_builds = builds;
  if (progress) progress(entry);
  DavidsonSpace space;
  while (result.iterations < options.max_iterations) {
    const auto start = std::chrono::steady_clock::now();
    ScfIteration event{};
    event.iteration = ++result.iterations;
    // Keep the diagonal gap preconditioner in the eigenbases of Foo and Fvv.
    if (!space.size) {
      canonicalize(c, f, o, result.orbital_energies);
      f = c.transpose() * F * c;
    }
    const Matrix g = orbital_gradient(f, o);
    Matrix diagonal(v, o);
    for (Eigen::Index i = 0; i < o; ++i)
      diagonal.col(i) = 4 * (f.diagonal().tail(v).array() - f(i, i));
    // Relax the inner solve away from stationarity and tighten it as the
    // orbital gradient falls. Keep screening fixed within each local model.
    const double norm = g.norm();
    const double tolerance = std::clamp(.1 * std::sqrt(norm), .01, .15);
    const double precision = std::max(eps, std::min({precision_limit, 1e-10,
                                                     norm * 1e-7 / (X.cols() * X.cols())}));
    // Differentiate both factors of the indefinite density response.
    auto action = [&](const Matrix& x) {
      return orbital_action(f, c, x, [&](const Matrix& delta, const Matrix& tangent) {
        ++builds;
        if (options.integrals.mode != ScfIntegralMode::ri_jk)
          return builder.contribution(delta, {}, precision, progress);
        return builder.contribution(delta, c.leftCols(o), eps, progress, &tangent);
      });
    };
    const auto step = davidson(g, diagonal, radius, action, space, tolerance);
    ScfChanges changes;
    Matrix trial = rotate_frame(c, step.x, changes.orbital_rotation);
    Matrix density = trial.leftCols(o) * trial.leftCols(o).transpose();
    Matrix physical = build(density, trial.leftCols(o));
    const double next = density.cwiseProduct(H + physical).sum();
    if (!std::isfinite(next) || !std::isfinite(step.decrease))
      throw std::runtime_error("Nonfinite TRAH trial");
    const double gain = energy - next;
    // Near stationarity the energy difference loses all significant digits.
    // Allow roundoff-sized changes, still requiring every convergence check.
    const double noise = 64 * eps * std::max(1., std::abs(energy));
    const double ratio = step.decrease <= noise && std::abs(gain) <= noise
                             ? 1. : gain / std::max(step.decrease, eps);
    event.rejected = ratio < .1;
    if (ratio < .25) radius = std::max(1e-8, radius * .5);
    else if (ratio > .75 && step.x.norm() > .8 * radius) radius = std::min(1., radius * 2);
    changes.energy = std::abs(gain);
    changes.rms_density = 2 * (density - d).norm() / d.rows();
    changes.max_density = 2 * (density - d).cwiseAbs().maxCoeff();
    if (!event.rejected) {
      space.size = 0;
      c.swap(trial);
      d.swap(density);
      F.swap(physical);
      energy = next;
      f = c.transpose() * F * c;
    }
    Matrix product = F * d * S;
    Matrix residual = product - product.transpose();
    if (X.cols() < S.rows()) residual = (X.transpose() * residual * X).eval();
    changes.diis_error = 2 * residual.cwiseAbs().maxCoeff();
    const Matrix gradient = orbital_gradient(f, o);
    changes.orbital_gradient = v ? gradient.cwiseAbs().maxCoeff() : 0;
    event.gradient_norm = gradient.norm();
    event.normalized_commutator = residual.norm() / (X.cols() * X.cols());
    event.relative_energy_change = changes.energy / (energy ? std::abs(energy) : 1.);
    event.energy = energy + ao.nuclear_repulsion();
    event.trust_radius = radius;
    event.fock_builds = builds;
    if (options.criteria) event.changes = changes;
    event.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (progress) progress(event);
    if (!event.rejected && (options.criteria ? meets_criteria(*options.criteria, changes)
        : event.relative_energy_change <= options.convergence &&
          event.normalized_commutator <= options.convergence)) {
      result.converged = true;
      break;
    }
  }
  canonicalize(c, f, o, result.orbital_energies);
  result.energy = energy + ao.nuclear_repulsion();
  result.coefficients = std::move(c);
  result.density = std::move(d);
  if (progress) progress(builder.timing());
  return result;
}
}  // namespace tscf::detail
