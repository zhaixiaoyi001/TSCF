// Foster–Boys localization, occupied Fock transformation and PAO projection.
#include "orbitals.hpp"

#include "correlation/correlation_space.hpp"
#include "runtime/execution.hpp"

#include "boys.hpp"
#include "common/linalg.hpp"
#include "common/step.hpp"
#include "rhf/rhf_memory.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tscf {
namespace {

using Eigen::Index;

// Checks the RHF orbital layout used by both preparation and domain solves.
void check_reference(const AoIntegrals& ao, const RhfResult& ref) {
  const Index n = ao.overlap().rows(), rank = ref.coefficients.cols();
  if (!ref.converged || ao.molecule().multiplicity != 1 || ao.electron_count() % 2 ||
      ref.occupied != ao.electron_count() / 2 || ref.occupied < 0 || ref.occupied > rank ||
      rank > n || ref.coefficients.rows() != n || ref.orbital_energies.size() != rank ||
      !ref.coefficients.allFinite() || !ref.orbital_energies.allFinite())
    throw std::invalid_argument("DLPNO requires a matching converged RHF reference");
}

// Selects the occupied subspace with the strongest total semicore character.
// Localized jobs put it last; unlocalized jobs label the supplied columns.
Index select_semicore(const AoIntegrals& ao, const Matrix& active, const DlpnoOptions& options,
                      DlpnoOrbitals& result) {
  const Index n = active.cols();
  if (!n) return 0;
  const auto character = detail::semicore_character(ao, active * result.rotation);
  if (!character.radial_dimensions) return 0;
  const Eigen::SelfAdjointEigenSolver<Matrix> solver(character.weights);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    throw std::runtime_error("Semicore occupied projection failed");
  // Missing or frozen directions can leave only small projected tails.
  constexpr double minimum_character = 0.1;
  const Index count = std::min(character.radial_dimensions,
      (solver.eigenvalues().array() >= minimum_character).count());
  result.semicore.resize(n);
  if (!count) return 0;
  if (options.localize && !options.select_semicore_columns) {
    if (count < n) result.rotation = (result.rotation * solver.eigenvectors()).eval();
    std::fill(result.semicore.end() - count, result.semicore.end(), true);
  } else {
    std::vector<Index> order(n);
    std::iota(order.begin(), order.end(), Index{0});
    std::stable_sort(order.begin(), order.end(), [&](Index i, Index j) {
      return character.weights(i, i) > character.weights(j, j);
    });
    for (Index i = 0; i < count; ++i) result.semicore[order[i]] = true;
    if (options.localize) {
      // Keep the starting order within each block. Rotating the entire
      // occupied space here would mix valence tails into the semicore.
      std::iota(order.begin(), order.end(), Index{0});
      std::stable_partition(order.begin(), order.end(), [&](Index i) { return !result.semicore[i]; });
      result.rotation = result.rotation(Eigen::placeholders::all, order).eval();
      std::fill(result.semicore.begin(), result.semicore.end(), false);
      std::fill(result.semicore.end() - count, result.semicore.end(), true);
    }
  }
  return count;
}

// Applies independent right rotations to the valence and semicore columns.
void localize_subspaces(detail::Moments moments, Index semicore, const DlpnoOptions& options,
                        DlpnoOrbitals& result, const ProgressCallback& progress, size_t memory) {
  const Index n = result.rotation.cols(), valence = n - semicore;
  if (!semicore || !valence) {
    detail::optimize_boys(std::move(moments), options, result, progress, memory);
    return;
  }
  for (const auto& [first, count] :
       {std::pair<Index, Index>{0, valence}, {valence, semicore}}) {
    if (count < 2) continue;
    detail::Moments block;
    for (size_t k = 0; k < block.size(); ++k)
      block[k] = moments[k].block(first, first, count, count);
    DlpnoOrbitals local;
    local.rotation = Matrix::Identity(count, count);
    detail::optimize_boys(std::move(block), options, local, progress, memory);
    auto columns = result.rotation.middleCols(first, count);
    columns = (columns * local.rotation).eval();
    result.sweeps.insert(result.sweeps.end(), local.sweeps.begin(), local.sweeps.end());
  }
}

}  // namespace

Eigen::Index detail::validate_orbitals(const AoIntegrals& ao, const RhfResult& ref,
                                       const DlpnoOptions& options) {
  check_reference(ao, ref);
  if (options.optimizer != LocOptimizer::automatic && options.optimizer != LocOptimizer::jacobi &&
      options.optimizer != LocOptimizer::trust_region)
    throw std::invalid_argument("Unknown Boys optimizer");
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
                                     const DlpnoOptions& options, const ProgressCallback& progress) {
  return detail::prepare_orbitals(ao, ref, options, progress, nullptr);
}

DlpnoOrbitals detail::prepare_orbitals(const AoIntegrals& ao, const RhfResult& ref,
                                       const DlpnoOptions& options, const ProgressCallback& progress,
                                       std::array<Matrix, 3>* position, bool semicore) {
  const detail::ScopedThreads threads(ao.threads());
  DlpnoOrbitals result;
  result.pao_overlap_thresh = options.pao_overlap_thresh;
  result.frozen = detail::validate_orbitals(ao, ref, options);
  const Index n = ref.occupied - result.frozen;
  if (options.initial_rotation)
    result.rotation = *options.initial_rotation;
  else
    result.rotation = Matrix::Identity(n, n);
  result.active_indices =
      detail::correlation_order(ao, ref, result.frozen, progress).segment(result.frozen, n);
  const auto active = ref.coefficients(Eigen::placeholders::all, result.active_indices);
  const auto retained = detail::rhf_reference_bytes(ao, ref);
  const auto saved = position ? checked_product(3, matrix_bytes(active.rows(), active.rows())) : 0;
  const auto memory = detail::checked_sum(checked_sum(retained, saved),
      detail::orbital_bytes(active.rows(), n, options.optimizer));
  const Index core = semicore ? select_semicore(ao, active, options, result) : 0;
  if (options.localize && n > 1) {
    detail::Step localization(progress, "Foster-Boys localization", memory);
    const Matrix initial = active * result.rotation;
    auto moments = ao.position();
    for (size_t k = 0; k < moments.size(); ++k) {
      Matrix projected = initial.transpose() * moments[k] * initial;
      if (position) (*position)[k] = std::move(moments[k]);
      moments[k] = std::move(projected);
    }
    localize_subspaces(std::move(moments), core, options, result, progress, memory);
    if (!(result.rotation.transpose() * result.rotation).isIdentity(1e-10))
      throw std::runtime_error("Boys occupied rotation orthogonality check failed");
    localization.finish(DlpnoStep::Boundary::localization);
  }
  const auto projection = detail::checked_sum(checked_sum(retained, saved),
      detail::checked_product(6, detail::matrix_bytes(active.rows(), active.rows())));
  detail::Step fock(progress, "Occupied Fock transformation", projection);
  result.occupied = active * result.rotation;
  const auto energies = ref.orbital_energies(result.active_indices);
  result.fock = result.rotation.transpose() * energies.asDiagonal() * result.rotation;

  fock.finish();
  detail::Step pao(progress, "PAO construction", projection);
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
  pao.finish();
  return result;
}

namespace detail {

void check_pao_orthogonality(Matrix& q, Matrix& x, Index first_pao) {
  try {
    orthonormalize(q, nullptr, &x, 1e-12, "PAO");
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(std::string(error.what()) + ", first PAO index " +
        std::to_string(first_pao) + ", domain size " + std::to_string(x.rows()) +
        ". Check PAOOverlapThresh.");
  }
}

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
  Matrix x = solver.eigenvectors().rightCols(rank) *
             solver.eigenvalues().tail(rank).array().sqrt().inverse().matrix().asDiagonal();
  Matrix q = p * x;
  check_pao_orthogonality(q, x, indices.front());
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
