// Builds an RHF starting density by superposing spherical atomic SCF densities.

#include "basis_data.hpp"
#include "integral_kernels.hpp"
#include "integral_memory.hpp"

#include "common/array_size.hpp"
#include "common/linalg.hpp"

#include <Eigen/Eigenvalues>
#include <cassert>  // Required by libint2/diis.h.
#include <libint2/diis.h>
#include <libint2/solidharmonics.h>

#include <algorithm>
#include <array>
#include <tuple>
#include <unordered_set>

namespace tscf::detail {
namespace {

using Configuration = std::array<int, 4>;
constexpr unsigned diis_history = 5;

// Neutral spherical RHF ground states, expressed as electron totals for s, p,
// d, and f. See Lehtola, Phys. Rev. A 101, 012516 (2020), Table IV.
constexpr Configuration neutral_configurations[] = {
    { 0,  0,  0,  0}, { 1,  0,  0,  0}, { 2,  0,  0,  0}, { 3,  0,  0,  0},
    { 4,  0,  0,  0}, { 4,  1,  0,  0}, { 4,  2,  0,  0}, { 4,  3,  0,  0},
    { 4,  4,  0,  0}, { 4,  5,  0,  0}, { 4,  6,  0,  0}, { 5,  6,  0,  0},
    { 6,  6,  0,  0}, { 6,  7,  0,  0}, { 6,  8,  0,  0}, { 6,  9,  0,  0},
    { 6, 10,  0,  0}, { 6, 11,  0,  0}, { 6, 12,  0,  0}, { 7, 12,  0,  0},
    { 8, 12,  0,  0}, { 8, 13,  0,  0}, { 8, 12,  2,  0}, { 8, 12,  3,  0},
    { 8, 12,  4,  0}, { 6, 12,  7,  0}, { 6, 12,  8,  0}, { 6, 12,  9,  0},
    { 6, 12, 10,  0}, { 7, 12, 10,  0}, { 8, 12, 10,  0}, { 8, 13, 10,  0},
    { 8, 14, 10,  0}, { 8, 15, 10,  0}, { 8, 16, 10,  0}, { 8, 17, 10,  0},
    { 8, 18, 10,  0}, { 9, 18, 10,  0}, {10, 18, 10,  0}, {10, 19, 10,  0},
    {10, 18, 12,  0}, {10, 18, 13,  0}, { 8, 18, 16,  0}, { 8, 18, 17,  0},
    { 8, 18, 18,  0}, { 8, 18, 19,  0}, { 8, 18, 20,  0}, { 9, 18, 20,  0},
    {10, 18, 20,  0}, {10, 19, 20,  0}, {10, 20, 20,  0}, {10, 21, 20,  0},
    {10, 22, 20,  0}, {10, 23, 20,  0}, {10, 24, 20,  0}, {11, 24, 20,  0},
    {12, 24, 20,  0}, {12, 24, 21,  0}, {12, 24, 22,  0}, {12, 24, 21,  2},
    {12, 24, 20,  4}, {12, 24, 20,  5}, {12, 24, 20,  6}, {12, 24, 20,  7},
    {11, 24, 20,  9}, {10, 24, 20, 11}, {10, 24, 20, 12}, {10, 24, 20, 13},
    {10, 24, 20, 14}, {11, 24, 20, 14}, {12, 24, 20, 14}, {12, 25, 20, 14},
    {12, 24, 22, 14}, {12, 24, 23, 14}, {10, 24, 26, 14}, {10, 24, 27, 14},
    {10, 24, 28, 14}, {10, 24, 29, 14}, {10, 24, 30, 14}, {11, 24, 30, 14},
    {12, 24, 30, 14}, {12, 25, 30, 14}, {12, 26, 30, 14}, {12, 27, 30, 14},
    {12, 28, 30, 14}, {12, 29, 30, 14}, {12, 30, 30, 14}, {13, 30, 30, 14},
    {14, 30, 30, 14}, {14, 30, 31, 14}, {14, 30, 32, 14}, {14, 30, 30, 17},
    {14, 30, 30, 18}, {14, 30, 30, 19}, {13, 30, 30, 21}, {12, 30, 30, 23},
    {12, 30, 30, 24}, {12, 30, 30, 25}, {12, 30, 30, 26}, {12, 30, 30, 27},
    {12, 30, 30, 28}, {13, 30, 30, 28}, {14, 30, 30, 28}, {14, 30, 31, 28},
    {14, 30, 32, 28}, {14, 30, 33, 28}, {12, 30, 36, 28}, {12, 30, 37, 28},
    {12, 30, 38, 28}, {12, 30, 39, 28}, {12, 30, 40, 28}, {13, 30, 40, 28},
    {14, 30, 40, 28}, {14, 31, 40, 28}, {14, 32, 40, 28}, {14, 33, 40, 28},
    {14, 34, 40, 28}, {14, 35, 40, 28}, {14, 36, 40, 28},
};

struct CoreConfiguration {
  int electrons;
  Configuration by_l;
};

// Closed core electron totals for the standard scalar ECPs.
constexpr CoreConfiguration core_configurations[] = {
    { 0, { 0,  0,  0,  0}}, { 2, { 2,  0,  0,  0}}, {10, { 4,  6,  0,  0}},
    {18, { 6, 12,  0,  0}}, {28, { 6, 12, 10,  0}}, {36, { 8, 18, 10,  0}},
    {46, { 8, 18, 20,  0}}, {54, {10, 24, 20,  0}}, {60, { 8, 18, 20, 14}},
    {68, {10, 24, 20, 14}}, {78, {10, 24, 30, 14}}, {92, {10, 24, 30, 28}},
};

// Holds radial basis offsets, the overlap transform, and per-spin occupations
// for one angular momentum.
struct AngularBlock {
  std::vector<Eigen::Index> offsets;
  Matrix orthogonalizer;
  Eigen::VectorXd occupations;
};

// Returns the radial matrix by averaging each pair's angular diagonal.
Matrix radial_matrix(const Matrix& ao, const AngularBlock& block, int degen) {
  Matrix radial(block.offsets.size(), block.offsets.size());
  for (size_t i = 0; i < block.offsets.size(); ++i)
    for (size_t j = 0; j < block.offsets.size(); ++j)
      radial(i, j) = ao.block(block.offsets[i], block.offsets[j], degen, degen)
                         .trace() / degen;
  return radial;
}

// Diagonalizes one radial Fock block in its orthogonalized basis.
// Throws if the eigensolver fails.
Eigen::SelfAdjointEigenSolver<Matrix> radial_eigensystem(const Matrix& fock,
                                                        const AngularBlock& block,
                                                        int degen) {
  const auto& X = block.orthogonalizer;
  Eigen::SelfAdjointEigenSolver<Matrix> solver(
      X.transpose() * radial_matrix(fock, block, degen) * X);
  if (solver.info() != Eigen::Success)
    throw std::runtime_error("Could not diagonalize an atomic Fock block for SAD");
  return solver;
}

// Fills per-spin radial occupations for a neutral atom with its ECP core
// removed. Distributes partial occupations across
// degenerate angular components.
void set_occupations(std::vector<AngularBlock>& blocks, const Matrix& H,
                     int z, int ncore) {
  const auto core = std::find_if(std::begin(core_configurations),
                                 std::end(core_configurations),
      [ncore](const CoreConfiguration& c) { return c.electrons == ncore; });
  if (core != std::end(core_configurations)) {
    auto electrons = neutral_configurations[z];
    bool fits = true;
    for (size_t l = 0; l < electrons.size(); ++l) {
      electrons[l] -= core->by_l[l];
      const auto rank = l < blocks.size() ? blocks[l].occupations.size() : 0;
      const int capacity = 2 * (2 * static_cast<int>(l) + 1);
      fits &= electrons[l] >= 0 && electrons[l] <= capacity * rank;
    }
    if (fits) {
      for (size_t l = 0; l < std::min(electrons.size(), blocks.size()); ++l) {
        const int capacity = 2 * (2 * l + 1);
        auto& occ = blocks[l].occupations;
        const int full = electrons[l] / capacity;
        occ.head(full).setOnes();
        if (electrons[l] % capacity != 0)
          occ(full) = static_cast<double>(electrons[l] % capacity) / capacity;
      }
      return;
    }
  }

  // Unusual ECP cores or basis sets can lack the expected occupied subshells.
  // Pick occupations from the available atomic core orbitals and hold them fixed.
  std::vector<std::tuple<double, int, Eigen::Index>> levels;
  for (int l = 0; l < static_cast<int>(blocks.size()); ++l) {
    const auto& block = blocks[l];
    if (block.occupations.size() == 0) continue;
    const auto solver = radial_eigensystem(H, block, 2 * l + 1);
    for (Eigen::Index i = 0; i < block.occupations.size(); ++i)
      levels.emplace_back(solver.eigenvalues()(i), l, i);
  }
  std::sort(levels.begin(), levels.end());
  int remaining = z - ncore;
  for (const auto& [energy, l, i] : levels) {
    const int capacity = 2 * (2 * l + 1);
    const int filled = std::min(remaining, capacity);
    blocks[l].occupations(i) = static_cast<double>(filled) / capacity;
    remaining -= filled;
    if (remaining == 0) return;
  }
  throw std::invalid_argument("Atomic basis cannot accommodate SAD electrons for Z=" +
                              std::to_string(z));
}

// Constructs the per-spin density by repeating each radial density over its
// equivalent angular components in the spherical basis.
Matrix atomic_density(const Matrix& fock, const std::vector<AngularBlock>& blocks) {
  Matrix D = Matrix::Zero(fock.rows(), fock.cols());
  for (int l = 0; l < static_cast<int>(blocks.size()); ++l) {
    const auto& block = blocks[l];
    if (block.occupations.isZero(0.0)) continue;
    const int degen = 2 * l + 1;
    const auto solver = radial_eigensystem(fock, block, degen);
    const Matrix C = block.orthogonalizer * solver.eigenvectors();
    const Matrix radial = C * block.occupations.asDiagonal() * C.transpose();
    for (size_t i = 0; i < block.offsets.size(); ++i)
      for (size_t j = 0; j < block.offsets.size(); ++j)
        D.block(block.offsets[i], block.offsets[j], degen, degen)
            .diagonal().setConstant(radial(i, j));
  }
  return D;
}

// Solves spherical SCF for an origin-centered atom, with a nullable ECP.
// Returns the lowest-energy iterate if the atomic iteration limit is reached.
Matrix solve_atom(const BasisSet& basis, int z, int ncore,
                  const libecpint::ECP* potential, int threads,
                  const ProgressCallback& progress) {
  const auto [pairs, pair_data] = compute_shellpairs(basis, threads);
  const Matrix S = compute_overlap(basis, pairs, threads);
  const int nelectron = z - ncore;
  Matrix H = compute_kinetic(basis, pairs, threads);
  H += compute_nuclear(basis, pairs, {{double(nelectron), {0, 0, 0}}}, threads);
  if (potential) {
    auto centered = *potential;
    centered.atom_id = 0;
    centered.setPos(0, 0, 0);
    libecpint::ECPBasis ecp;
    ecp.addECP(centered, 0);
    H += compute_ecp_integrals(basis, ecp);
  }

  std::vector<AngularBlock> blocks(basis.max_l() + 1);
  for (size_t s = 0; s < basis.size(); ++s)
    blocks[basis[s].contr.front().l].offsets.push_back(basis.shell2bf()[s]);
  for (int l = 0; l < static_cast<int>(blocks.size()); ++l) {
    auto& block = blocks[l];
    if (block.offsets.empty()) continue;
    block.orthogonalizer = std::get<0>(gensqrtinv(radial_matrix(S, block, 2 * l + 1)));
    block.occupations = Eigen::VectorXd::Zero(block.orthogonalizer.cols());
  }
  set_occupations(blocks, H, z, ncore);
  Matrix D = atomic_density(H, blocks);
  if (nelectron == 1) return D;

  const Matrix K = compute_schwarz(basis, threads);
  libint2::DIIS<Matrix> diis(2, diis_history);
  Matrix best_density = D;
  double best_energy = std::numeric_limits<double>::infinity();
  constexpr int max_iterations = 64;
  for (int i = 0; i < max_iterations; ++i) {
    Matrix F = H + compute_2body_fock(basis, D, pairs, pair_data, 1e-11, K, threads);
    const Matrix FDS = F * D * S;
    Matrix error = FDS - FDS.transpose();
    if (error.norm() < 1e-8) return D;

    const double energy = D.cwiseProduct(H + F).sum();
    if (energy < best_energy) {
      best_energy = energy;
      best_density = D;
    }
    diis.extrapolate(F, error);
    D = atomic_density(F, blocks);
  }
  if (progress) progress(SadAtomicNonconvergence{z, max_iterations});
  return best_density;
}

// Returns the spherical density transformed to the
// original shell representations.
Matrix expand_cartesian(const Matrix& D, const BasisSet& spherical,
                        const std::vector<Shell>& original) {
  Eigen::Index nbf = 0;
  for (const auto& shell : original) nbf += shell.size();
  if (nbf == spherical.nbf()) return D;

  Matrix transform = Matrix::Zero(nbf, spherical.nbf());
  Eigen::Index row = 0;
  for (size_t s = 0; s < original.size(); ++s) {
    const auto ncart = original[s].size();
    const auto npure = spherical[s].size();
    const auto col = spherical.shell2bf()[s];
    if (ncart == npure) {
      transform.block(row, col, ncart, npure).setIdentity();
    } else {
      using libint2::solidharmonics::SolidHarmonicsCoefficients;
      const auto& coeff = SolidHarmonicsCoefficients<double>::instance(
          spherical[s].contr.front().l);
      for (size_t m = 0; m < npure; ++m)
        for (size_t i = 0; i < coeff.nnz(m); ++i)
          transform(row + coeff.row_idx(m)[i], col + m) = coeff.row_values(m)[i];
    }
    row += ncart;
  }
  return transform * D * transform.transpose();
}

}  // namespace

std::size_t sad_workspace_bytes(const AoIntegrals& integrals) {
  const auto& atoms = integrals.molecule().atoms;
  const auto& basis = integrals.basis();
  const auto threads = integrals.threads();
  const auto atom_shells = basis.atom2shell(atoms);
  std::unordered_set<int> counted_elements;
  std::size_t saved_densities = 0;
  std::size_t atom_peak = 0;
  for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
    if (!counted_elements.insert(atoms[atom].atomic_number).second) continue;
    const auto& shells = atom_shells[atom];
    std::size_t functions = 0;
    std::size_t primitives = 0;
    std::size_t primitive_pairs = 0;
    for (const auto index : shells) {
      const auto& shell = basis[index];
      functions = checked_sum(functions, shell.size());
      primitives = checked_sum(primitives, shell.nprim());
      primitive_pairs = checked_sum(primitive_pairs, checked_product(primitives, shell.nprim()));
    }
    const auto square = matrix_bytes(functions, functions);
    // The original AO count also bounds the spherical atomic SCF dimension.
    const auto atomic_scf =
        checked_product(6 + 2 * diis_history + std::max(threads + 1, 4), square);
    const auto screening = shell_screening_bytes(shells.size(), primitive_pairs);
    const auto expansion = checked_product(4, square);
    const auto atom_workspace = std::max(checked_sum(atomic_scf, screening), expansion);
    atom_peak = std::max(atom_peak, checked_sum(saved_densities, atom_workspace));
    saved_densities = checked_sum(saved_densities, square);
  }
  return checked_sum(matrix_bytes(basis.nbf(), basis.nbf()), std::max(atom_peak, saved_densities));
}

Matrix compute_sad_guess(const std::vector<Atom>& atoms, const BasisSet& obs,
                         const MolecularEcp& ecp, int threads, const ProgressCallback& progress) {
  const auto atom_shells = obs.atom2shell(atoms);
  std::vector<const libecpint::ECP*> potentials(atoms.size(), nullptr);
  for (int i = 0; i < ecp.potentials.getN(); ++i)
    potentials[ecp.potentials.getAtom(i)] = &ecp.potentials.getECP(i);

  // The basis loader assigns the same shells and ECP to each atom of an element.
  std::unordered_map<int, Matrix> atomic_densities;
  Matrix guess = Matrix::Zero(obs.nbf(), obs.nbf());
  for (size_t a = 0; a < atoms.size(); ++a) {
    const int z = atoms[a].atomic_number;
    const auto& shells = atom_shells[a];
    auto density = atomic_densities.find(z);
    if (density == atomic_densities.end()) {
      std::vector<Shell> original;
      original.reserve(shells.size());
      for (const auto s : shells) original.push_back(obs[s]);
      auto spherical_shells = original;
      for (auto& shell : spherical_shells) {
        shell.move({0, 0, 0});
        if (shell.contr.front().l > 1) shell.contr.front().pure = true;
      }
      const BasisSet spherical(std::move(spherical_shells));
      const Matrix D = solve_atom(spherical, z, ecp.core_electrons[a], potentials[a],
                                  threads, progress);
      density = atomic_densities.emplace(z, expand_cartesian(D, spherical, original)).first;
    }

    // Shells for an atom are contiguous and in the original basis order.
    const auto first = obs.shell2bf()[shells.front()];
    const auto size = density->second.rows();
    guess.block(first, first, size, size) = density->second;
  }
  return guess;
}

}  // namespace tscf::detail
