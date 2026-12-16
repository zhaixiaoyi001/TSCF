// Foster–Boys localization, occupied Fock transformation and PAO projection.
#include "orbitals.hpp"

#include "correlation/correlation_space.hpp"
#include "runtime/execution.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Jacobi>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace tscf {
namespace {

using Eigen::Index;
using Moments = std::array<Matrix, 3>;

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

// Updates the rotation and records complete cyclic sweeps. Subtract the common
// centroid so translating the molecule cannot relax the relative stopping test.
void localize(const AoIntegrals& ao, const Matrix& initial, const DlpnoOptions& options,
              DlpnoOrbitals& result) {
  auto moments = ao.position();
  const Index n = initial.cols();
  double offset = 0;
  for (auto& m : moments) {
    m = initial.transpose() * m * initial;
    const double center = m.trace() / n;
    m.diagonal().array() -= center;
    offset += n * center * center;
  }
  double previous = objective(moments);
  // Keep the last two angle vectors in opposite triangles. Leave enough
  // ordinary sweeps between trials for the slow mode to re-emerge.
  constexpr int period = 12;
  Matrix angles;
  for (int sweep = 0; sweep < options.loc_max_iter; ++sweep) {
    const bool trial = sweep % period == period - 1;
    const bool record = sweep % period == period - 2;
    if (record) angles.resize(n, n);
    double largest = 0;
    for (Index i = 0; i < n; ++i) {
      for (Index j = i + 1; j < n; ++j) {
        const double angle = boys_angle(moments, i, j);
        if (record) angles(j, i) = angle;
        if (trial) angles(i, j) = angle;
        largest = std::max(largest, std::abs(angle));
        rotate(moments, result.rotation, i, j, angle);
      }
    }
    double current = objective(moments);
    if (trial && largest > options.loc_tol) {
      const double step = extrapolate(moments, result.rotation, angles, largest, current);
      if (step > 0) {
        largest = step;
        current = objective(moments);
      }
    }
    if (!std::isfinite(current + offset))
      throw std::runtime_error("Nonfinite Boys centroid");
    result.sweeps.push_back({current + offset, largest});
    if (largest <= options.loc_tol &&
        std::abs(current - previous) <= options.loc_tol_rel * current)
      return;
    previous = current;
  }
  throw std::runtime_error("Foster–Boys localization exceeded LocMaxIter");
}

// Checks the RHF orbital layout used by both preparation and domain solves.
void check_reference(const AoIntegrals& ao, const RhfResult& ref) {
  const Index n = ao.overlap().rows(), rank = ref.coefficients.cols();
  if (!ref.converged || ao.molecule().multiplicity != 1 || ao.electron_count() % 2 ||
      ref.occupied != ao.electron_count() / 2 || ref.occupied < 0 || ref.occupied > rank ||
      rank > n || ref.coefficients.rows() != n || ref.orbital_energies.size() != rank ||
      !ref.coefficients.allFinite() || !ref.orbital_energies.allFinite())
    throw std::invalid_argument("DLPNO requires a matching converged RHF reference");
}

}  // namespace

Eigen::Index detail::validate_orbitals(const AoIntegrals& ao, const RhfResult& ref,
                                       const DlpnoOptions& options) {
  check_reference(ao, ref);
  for (double value : {options.loc_tol, options.loc_tol_rel, options.pao_overlap_thresh})
    if (!std::isfinite(value) || value <= 0)
      throw std::invalid_argument("DLPNO tolerances must be finite and positive");
  if (options.loc_max_iter < 1 || !std::isfinite(options.pao_norm_thresh) ||
      options.pao_norm_thresh < 0)
    throw std::invalid_argument("Invalid DLPNO iteration cap or PAO norm threshold");

  const Index frozen = options.frozen_core ? detail::count_frozen_core_orbitals(ao) : 0;
  const Index n = ref.occupied - frozen;
  if (n < 0) throw std::invalid_argument("Frozen core exceeds RHF occupation");
  if (options.initial_rotation) {
    const auto& u = *options.initial_rotation;
    if (u.rows() != n || u.cols() != n || !u.allFinite() ||
        !(u.transpose() * u).isIdentity(1e-10))
      throw std::invalid_argument("DLPNO requires an orthogonal active occupied rotation");
  }
  return frozen;
}

DlpnoOrbitals prepare_dlpno_orbitals(const AoIntegrals& ao, const RhfResult& ref,
                                     const DlpnoOptions& options) {
  const detail::ScopedThreads threads(ao.threads());
  DlpnoOrbitals result;
  result.pao_overlap_thresh = options.pao_overlap_thresh;
  result.frozen = detail::validate_orbitals(ao, ref, options);
  const Index n = ref.occupied - result.frozen;
  if (options.initial_rotation)
    result.rotation = *options.initial_rotation;
  else
    result.rotation = Matrix::Identity(n, n);
  const auto active = ref.coefficients.middleCols(result.frozen, n);
  if (options.localize && n > 1) localize(ao, active * result.rotation, options, result);
  result.occupied = active * result.rotation;
  const auto energies = ref.orbital_energies.segment(result.frozen, n);
  result.fock = result.rotation.transpose() * energies.asDiagonal() * result.rotation;

  // In the orthonormal RHF virtual basis Cᵥ, PAOs have coordinates Cᵥᵀ S.
  // Their Euclidean norms are the AO metric norms, even after RHF rank loss.
  const Index nv = ref.coefficients.cols() - ref.occupied;
  result.paos = ref.coefficients.rightCols(nv).transpose() * ao.overlap();
  const Eigen::RowVectorXd norms = result.paos.colwise().norm();
  if (!norms.allFinite() || !result.occupied.allFinite() || !result.fock.allFinite())
    throw std::runtime_error("Nonfinite DLPNO orbitals or Fock matrix");
  for (Index a = 0; a < norms.size(); ++a)
    if (norms[a] > options.pao_norm_thresh) result.pao_sources.push_back(a);

  // Compact each row independently in increasing AO order to avoid a second
  // full projection matrix and preserve deterministic source indices.
  const Index count = result.pao_sources.size();
  detail::parallel_ranges(nv, ao.threads(), [&](Index begin, Index end, int) {
    for (Index i = begin; i < end; ++i)
      for (Index p = 0; p < count; ++p) {
        const Index a = result.pao_sources[p];
        result.paos(i, p) = result.paos(i, a) / norms[a];
      }
  });
  result.paos.conservativeResize(nv, count);
  return result;
}

namespace detail {

// Orthogonalizes one selected PAO set, then diagonalizes its projected Fock
// matrix. The rectangular transform includes both normalization and rotation.
PaoDomain solve_domain(const RhfResult& ref, const DlpnoOrbitals& orbitals,
                       const std::vector<Index>& indices, bool build_ao) {
  const Index nv = orbitals.paos.rows(), size = indices.size();
  PaoDomain result;
  result.transform.resize(size, 0);
  result.coefficients.resize(ref.coefficients.rows(), 0);
  if (!size) return result;

  Matrix p(nv, size);
  std::vector<bool> used(orbitals.paos.cols());
  for (Index a = 0; a < size; ++a) {
    const Index index = indices[a];
    if (index < 0 || index >= orbitals.paos.cols() || used[index])
      throw std::invalid_argument("Invalid or repeated PAO domain index");
    used[index] = true;
    p.col(a) = orbitals.paos.col(index);
  }
  Eigen::SelfAdjointEigenSolver<Matrix> solver(p.transpose() * p);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    throw std::runtime_error("PAO overlap diagonalization failed");
  // A user cutoff below roundoff must not promote numerical null modes
  // (including the redundant occupied directions of a full PAO domain).
  const double noise = std::numeric_limits<double>::epsilon() * std::max(nv, size) *
                       solver.eigenvalues().maxCoeff();
  const double cutoff = std::max(orbitals.pao_overlap_thresh, noise);
  const Index rank = (solver.eigenvalues().array() >= cutoff).count();
  if (!rank) return result;
  const Matrix x = solver.eigenvectors().rightCols(rank) *
                   solver.eigenvalues().tail(rank).array().sqrt().inverse().matrix().asDiagonal();
  const Matrix q = p * x;
  solver.compute(q.transpose() * ref.orbital_energies.tail(nv).asDiagonal() * q);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    throw std::runtime_error("PAO Fock diagonalization failed");
  result.energies = solver.eigenvalues();
  result.transform = x * solver.eigenvectors();
  result.virtuals = q * solver.eigenvectors();
  if (build_ao) result.coefficients = ref.coefficients.rightCols(nv) * result.virtuals;
  if (!result.coefficients.allFinite() || !result.transform.allFinite())
    throw std::runtime_error("Nonfinite semicanonical PAO orbitals");
  return result;
}

}  // namespace detail

std::vector<PaoDomain> semicanonicalize_domains(
    const AoIntegrals& ao, const RhfResult& ref, const DlpnoOrbitals& orbitals,
    const std::vector<std::vector<Index>>& domains) {
  const detail::ScopedThreads threads(ao.threads());
  check_reference(ao, ref);
  if (orbitals.paos.rows() != ref.coefficients.cols() - ref.occupied ||
      !orbitals.paos.allFinite() || !std::isfinite(orbitals.pao_overlap_thresh) ||
      orbitals.pao_overlap_thresh <= 0)
    throw std::invalid_argument("Invalid DLPNO virtual space or PAO overlap threshold");

  std::vector<PaoDomain> results(domains.size());
  detail::parallel_ranges(domains.size(), ao.threads(), [&](size_t begin, size_t end, int) {
    for (size_t i = begin; i < end; ++i)
      results[i] = detail::solve_domain(ref, orbitals, domains[i], true);
  });
  return results;
}

}  // namespace tscf
