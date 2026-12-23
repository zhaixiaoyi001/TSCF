// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Selects frozen cores by element and checks occupied MO character against
// atom-centered core subspaces before post-HF transformations.
#include "correlation_space.hpp"

#include <Eigen/Eigenvalues>
#include <libint2/basis.h>

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>

namespace tscf::detail {
using Eigen::Index;

Index atomic_core_size(int z) {
  // ORCA 6.1 Manual, Table 2.69, converted from electrons to spatial
  // orbitals. Retain the previous convention beyond the table (Nh-Og).
  static constexpr struct {
    int last;
    int count;
  } ranges[] = {{4, 0},   {12, 1},  {30, 5},  {38, 9},   {48, 14},
                {70, 18}, {80, 23}, {103, 34}, {112, 50}, {118, 55}};
  if (z > 0)
    for (const auto& range : ranges)
      if (z <= range.last) return range.count;
  throw std::invalid_argument("Invalid atomic number for frozen core: " + std::to_string(z));
}

namespace {

// Subtracts replaced electron pairs per center so a large ECP cannot reduce
// another atom's core count.
Index explicit_core(const AoIntegrals& ao, size_t atom) {
  return std::max<Index>(0, atomic_core_size(ao.molecule().atoms[atom].atomic_number) -
                                ao.ecp_core_electrons()[atom] / 2);
}

// Builds a core proxy from the lowest one-electron states in one atom's AO
// block. Remove near dependencies before diagonalizing. Return an empty
// matrix if this center cannot resolve its entire core.
Matrix core_proxy(const Matrix& overlap, const Matrix& h, Index count) {
  Eigen::SelfAdjointEigenSolver<Matrix> solver(overlap);
  if (solver.info() != Eigen::Success) throw std::runtime_error("Core overlap solve failed");
  const Index rank = (solver.eigenvalues().array() > 1e-8).count();
  if (rank < count) return {};
  const Matrix x = solver.eigenvectors().rightCols(rank) *
                   solver.eigenvalues().tail(rank).array().rsqrt().matrix().asDiagonal();
  solver.compute(x.transpose() * h * x);
  if (solver.info() != Eigen::Success) throw std::runtime_error("Core Hamiltonian solve failed");
  return x * solver.eigenvectors().leftCols(count);
}

}  // namespace

Index count_frozen_core_orbitals(const AoIntegrals& ao) {
  Index count = 0;
  for (size_t a = 0; a < ao.molecule().atoms.size(); ++a) count += explicit_core(ao, a);
  return count;
}

SemicoreCharacter semicore_character(const AoIntegrals& ao, const Matrix& occupied) {
  const auto& basis = ao.basis();
  const auto& atoms = ao.molecule().atoms;
  const auto centers = basis.shell2atom(atoms);
  std::vector<std::array<std::vector<Index>, 2>> rows(atoms.size());
  for (size_t s = 0; s < basis.size(); ++s) {
    const auto a = centers[s];
    if (atoms[a].atomic_number < 21 || atoms[a].atomic_number > 30) continue;
    size_t first = basis.shell2bf()[s];
    for (const auto& c : basis[s].contr) {
      if (c.l <= 1)
        for (size_t u = 0; u < c.size(); ++u) rows[a][c.l].push_back(first + u);
      first += c.size();
    }
  }
  SemicoreCharacter character;
  for (size_t a = 0; a < rows.size(); ++a) {
    const auto ecp = ao.ecp_core_electrons()[a];
    for (Index l = 0; l < 2; ++l) {
      // The lowest radial s and p blocks model the inner shells. The last
      // retained radial block represents 3s or 3p. Count only explicit shells.
      const Index shells = l == 0 ? (3 - (ecp >= 2) - (ecp >= 4) - (ecp >= 12))
                                  : (2 - (ecp >= 10) - (ecp >= 18));
      const Index width = 2 * l + 1, count = shells * width;
      const auto& r = rows[a][l];
      if (!count || Index(r.size()) < count) continue;
      const Matrix proxy = core_proxy(ao.overlap()(r, r), ao.core_hamiltonian()(r, r), count);
      if (!proxy.size()) continue;
      const Matrix projected =
          (proxy.rightCols(width).transpose() * ao.overlap()(r, Eigen::placeholders::all)) * occupied;
      if (!character.weights.size())
        character.weights = Matrix::Zero(occupied.cols(), occupied.cols());
      character.weights.noalias() += projected.transpose() * projected;
      character.radial_dimensions += width;
    }
  }
  return character;
}

Eigen::VectorX<Index> correlation_order(const AoIntegrals& ao, const RhfResult& ref,
                                        Index frozen, const ProgressCallback& progress) {
  Eigen::VectorX<Index> order(ref.coefficients.cols());
  std::iota(order.data(), order.data() + order.size(), Index{0});
  if (!frozen || frozen == ref.occupied) return order;
  const auto& basis = ao.basis();
  const auto centers = basis.shell2atom(ao.molecule().atoms);
  std::vector<std::vector<Index>> rows(ao.molecule().atoms.size());
  for (size_t s = 0; s < basis.size(); ++s)
    for (size_t u = 0; u < basis[s].size(); ++u)
      rows.at(centers[s]).push_back(basis.shell2bf()[s] + u);

  // Sum squared S-metric projections across centers to recognize symmetry
  // combinations of equivalent cores. These scores are indicators, not
  // probabilities, since different centers need not be mutually orthogonal.
  Eigen::RowVectorXd weight = Eigen::RowVectorXd::Zero(ref.occupied);
  for (size_t a = 0; a < rows.size(); ++a) {
    const auto count = explicit_core(ao, a);
    if (!count) continue;
    const auto& r = rows[a];
    if (Index(r.size()) < count) return order;
    const Matrix core = core_proxy(ao.overlap()(r, r), ao.core_hamiltonian()(r, r), count);
    if (!core.size()) return order;
    const Matrix projected = (core.transpose() * ao.overlap()(r, Eigen::placeholders::all)) *
                             ref.coefficients.leftCols(ref.occupied);
    weight += projected.colwise().squaredNorm();
  }

  // ORCA documents the swap principle but no numerical thresholds. Require
  // strong evidence on both sides and leave ambiguous mixtures untouched.
  std::vector<Index> misplaced, candidates;
  for (Index i = frozen; i-- > 0;)
    if (weight[i] < 0.2) misplaced.push_back(i);
  for (Index i = frozen; i < ref.occupied; ++i)
    if (weight[i] > 0.8) candidates.push_back(i);
  // Prefer the clearest assignments, breaking ties nearest the boundary.
  std::stable_sort(misplaced.begin(), misplaced.end(),
                   [&](Index i, Index j) { return weight[i] < weight[j]; });
  std::stable_sort(candidates.begin(), candidates.end(),
                   [&](Index i, Index j) { return weight[i] > weight[j]; });
  for (size_t k = 0; k < std::min(misplaced.size(), candidates.size()); ++k) {
    std::swap(order[misplaced[k]], order[candidates[k]]);
    if (progress) progress(FrozenCoreSwap{size_t(misplaced[k]), size_t(candidates[k])});
  }
  return order;
}

}  // namespace tscf::detail
