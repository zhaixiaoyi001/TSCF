// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Writes canonical RHF and natural MP2 orbitals in Molden's AO conventions.

#include "tscf/orbitals.hpp"

#include "common/array_size.hpp"
#include "integrals/integral_memory.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"

#include <Eigen/Eigenvalues>
#include <libint2/engine.h>
#include <libint2/lcao/molden.h>
#include <libint2/solidharmonics.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace tscf {
namespace {

constexpr int cartesian = 1, spherical = 2, mixed = cartesian | spherical;
using Representations = std::array<int, 5>;

// Finds the angular momenta for which Molden needs mixed shells converted.
Representations molden_representations(const libint2::BasisSet& basis) {
  Representations representations{};
  for (const auto& shell : basis) {
    const auto& contraction = shell.contr.front();
    if (contraction.l >= 2 && contraction.l <= 4)
      representations[contraction.l] |= contraction.pure ? spherical : cartesian;
  }
  return representations;
}

// Estimates coefficient copies, occupations, energies, and the AO maps owned
// during HF export, including expanded coefficients for mixed representations.
std::size_t hf_molden_workspace_bytes(const AoIntegrals& integrals, std::size_t orbitals,
                                       const Representations& representations) {
  using detail::array_bytes;
  using detail::checked_product;
  using detail::checked_sum;
  const auto& basis = integrals.basis();
  const bool expand = std::find(representations.begin(), representations.end(), mixed) !=
                      representations.end();
  std::size_t rows = basis.nbf();
  if (expand) {
    for (const auto& shell : basis) {
      const auto& contraction = shell.contr.front();
      if (contraction.l <= 4 && representations[contraction.l] == mixed)
        rows = checked_sum(rows, contraction.cartesian_size() - contraction.size());
    }
  }
  const auto coefficients = detail::matrix_bytes(rows, orbitals);
  const auto vectors = array_bytes<double>(checked_product(3, orbitals));
  const auto indices = array_bytes<long>(checked_sum(rows, checked_product(2, basis.size())));
  const auto atom_map = array_bytes<std::vector<long>>(integrals.molecule().atoms.size());
  auto bytes = checked_sum(checked_sum(coefficients, vectors), checked_sum(indices, atom_map));
  if (expand) bytes = checked_sum(bytes, checked_sum(coefficients, detail::orbital_shell_bytes(basis)));
  return bytes;
}

// Estimate the temporary output file before atomic rename. Allow a dense
// coefficient table, atom records, shell headers and primitive pairs.
std::size_t molden_disk_bytes(const AoIntegrals& ao, std::size_t columns,
                              const Representations& representations) {
  using namespace detail;
  std::size_t rows = 0;
  auto bytes = checked_sum(256, checked_product(128, ao.molecule().atoms.size()));
  for (const auto& shell : ao.basis()) {
    const auto& c = shell.contr.front();
    const bool expand = c.l <= 4 && representations[c.l] == mixed;
    rows = checked_sum(rows, expand ? c.cartesian_size() : c.size());
    bytes = checked_sum(bytes, checked_sum(32, checked_product(48, shell.alpha.size())));
  }
  return checked_sum(bytes, checked_product(columns, checked_sum(96, checked_product(26, rows))));
}

// Writes the geometry, basis, optional ECP core counts, and molecular orbitals.
void write_molden_orbitals(std::ostream& output,
                           const libint2::molden::Export& exporter,
                           const std::vector<int>& core_electrons) {
  exporter.write_prologue(output);
  exporter.write_atoms(output);
  exporter.write_basis(output);
  if (std::any_of(core_electrons.begin(), core_electrons.end(),
                  [](int count) { return count != 0; })) {
    output << "[core]\n";
    for (size_t i = 0; i < core_electrons.size(); ++i) {
      if (core_electrons[i] != 0)
        output << i + 1 << " : " << core_electrons[i] << '\n';
    }
  }
  exporter.write_lcao(output);
}

// Writes and closes a temporary file beside the destination before renaming it
// into place. Removes the temporary file if any step fails.
void write_atomic_molden(const std::string& filename,
                         const libint2::molden::Export& exporter,
                         const std::vector<int>& core_electrons) {
  std::string temporary_path = filename + ".XXXXXX";
  const int fd = mkstemp(temporary_path.data());
  if (fd == -1)
    throw std::system_error(errno, std::generic_category(),
                            "Could not create a temporary file for " + filename);

  try {
    if (close(fd) == -1)
      throw std::system_error(errno, std::generic_category(),
                              "Could not close the temporary file for " + filename);
    std::ofstream output(temporary_path);
    if (!output)
      throw std::runtime_error("Could not open the temporary file for " + filename);
    write_molden_orbitals(output, exporter, core_electrons);
    output.close();
    if (!output)
      throw std::runtime_error("Could not write " + filename);
    if (std::rename(temporary_path.c_str(), filename.c_str()) != 0)
      throw std::system_error(errno, std::generic_category(),
                              "Could not replace " + filename);
  } catch (...) {
    std::remove(temporary_path.c_str());
    throw;
  }
}

// Exports coefficients in the prepared AO order with one occupation per column.
// An empty energy vector leaves orbital energies at the Molden export default.
void write_molden(const std::string& filename, const AoIntegrals& integrals,
                  const Matrix& coefficients, const Eigen::VectorXd& occupations,
                  const Eigen::VectorXd& energies = {}, const ProgressCallback& progress = {},
                  std::size_t retained_bytes = 0) {
  const auto& basis = integrals.basis();
  const auto representations = molden_representations(basis);
  if (progress) progress(MemoryEstimate{MemoryStage::hf_molden, retained_bytes,
      hf_molden_workspace_bytes(integrals, coefficients.cols(), representations),
      molden_disk_bytes(integrals, coefficients.cols(), representations)});
  if (std::find(representations.begin(), representations.end(), mixed) == representations.end()) {
    const libint2::molden::Export exporter(integrals.molecule().atoms, basis, coefficients,
                                            occupations, energies);
    write_atomic_molden(filename, exporter, integrals.ecp_core_electrons());
    return;
  }

  // Molden uses one angular representation per angular momentum. Expand pure
  // shells to Cartesian form only for angular momenta
  // with mixed representations.
  auto shells = basis.shells();
  for (auto& shell : shells) {
    auto& contraction = shell.contr.front();
    if (contraction.l <= 4 && representations[contraction.l] == mixed) contraction.pure = false;
  }
  Matrix expanded(libint2::nbf(shells), coefficients.cols());
  libint2::Engine overlap(libint2::Operator::overlap, basis.max_nprim(), basis.max_l(), 0);
  overlap.set_precision(0.0);
  const auto& first_ao = basis.shell2bf();
  const auto diagonal = integrals.overlap().diagonal();
  Eigen::Index row = 0;
  for (size_t s = 0; s < shells.size(); ++s) {
    const auto source = coefficients.middleRows(first_ao[s], basis[s].size());
    const auto shell_size = shells[s].size();
    auto target = expanded.middleRows(row, shell_size);
    if (target.rows() == source.rows()) {
      target = source;
      target.array().colwise() *= diagonal.segment(first_ao[s], shell_size).array().sqrt();
    } else {
      using libint2::solidharmonics::SolidHarmonicsCoefficients;
      const auto& transform = SolidHarmonicsCoefficients<double>::instance(shells[s].contr.front().l);
      // Expand the MO in Libint's Cartesian AOs, then convert to unit-norm Molden AOs.
      target.setZero();
      for (Eigen::Index m = 0; m < source.rows(); ++m)
        for (size_t i = 0; i < transform.nnz(m); ++i)
          target.row(transform.row_idx(m)[i]) += transform.row_values(m)[i] * source.row(m);
      const auto* buf = overlap.compute(shells[s], shells[s])[0];
      const Eigen::Map<const Matrix> self_overlap(buf, shell_size, shell_size);
      target.array().colwise() *= self_overlap.diagonal().array().sqrt();
    }
    row += shell_size;
  }

  const libint2::molden::Export exporter(integrals.molecule().atoms, shells, expanded,
                                          occupations, energies);
  write_atomic_molden(filename, exporter, integrals.ecp_core_electrons());
}

}  // namespace

void write_hf_molden(const std::string& filename, const AoIntegrals& integrals,
                     const RhfResult& reference) {
  write_hf_molden(filename, integrals, reference, ProgressCallback{});
}

void write_hf_molden(const std::string& filename, const AoIntegrals& integrals,
                     const RhfResult& reference, const ProgressCallback& progress,
                     std::size_t extra_retained_bytes) {
  const auto n_mo = reference.coefficients.cols();
  if (!reference.converged || reference.coefficients.rows() != integrals.overlap().rows() ||
      reference.orbital_energies.size() != n_mo || reference.occupied < 1 ||
      reference.occupied > n_mo)
    throw std::invalid_argument("HF Molden export requires a matching RHF reference");
  Eigen::VectorXd occupations = Eigen::VectorXd::Zero(n_mo);
  occupations.head(reference.occupied).setConstant(2.0);
  const auto retained = progress ? detail::checked_sum(extra_retained_bytes,
      detail::rhf_reference_bytes(integrals, reference)) : 0;
  write_molden(filename, integrals, reference.coefficients, occupations, reference.orbital_energies,
               progress, retained);
}

void write_mp2_natural_molden(const std::string& filename,
                              const AoIntegrals& integrals,
                              const RhfResult& reference, const Mp2Result& mp2,
                              const ProgressCallback& progress) {
  const Matrix& C = reference.coefficients;
  const auto n_frozen = mp2.frozen;
  const Matrix& density_mo = mp2.density;
  if (!reference.converged || mp2.skip_reason != Mp2SkipReason::none ||
      C.rows() != integrals.overlap().rows() || n_frozen < 0 || n_frozen >= C.cols() ||
      density_mo.rows() != C.cols() - n_frozen || density_mo.cols() != density_mo.rows())
    throw std::invalid_argument("MP2 Molden export requires a matching active-space density");
  if (!density_mo.allFinite())
    throw std::runtime_error("MP2 density contains non-finite values");

  const detail::ScopedThreads scope(integrals.threads());
  const Eigen::Index n_active = density_mo.rows();
  if (progress) {
    using namespace detail;
    const auto representations = molden_representations(integrals.basis());
    const auto retained = checked_sum(rhf_reference_bytes(integrals, reference),
        checked_sum(array_bytes<double>(density_mo.size()),
                    array_bytes<Eigen::Index>(mp2.mo_order.size())));
    // Density eigensolver, unsorted and sorted coefficients and exporter.
    const auto workspace = checked_sum(checked_product(4, matrix_bytes(n_active, n_active)),
        checked_sum(checked_product(2, matrix_bytes(C.rows(), C.cols())),
                    hf_molden_workspace_bytes(integrals, C.cols(), representations)));
    progress(MemoryEstimate{MemoryStage::mp2_molden, retained, workspace,
                            molden_disk_bytes(integrals, C.cols(), representations)});
  }
  Eigen::SelfAdjointEigenSolver<Matrix> solver(density_mo);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    throw std::runtime_error("Could not diagonalize the MP2 density");

  Matrix natural_coefficients(C.rows(), C.cols());
  if (mp2.mo_order.size() != C.cols())
    throw std::invalid_argument("Missing MP2 density orbital order");
  std::vector<bool> seen(C.cols());
  for (const auto i : mp2.mo_order) {
    if (i < 0 || i >= C.cols() || seen[i])
      throw std::invalid_argument("Invalid MP2 density orbital order");
    seen[i] = true;
  }
  natural_coefficients.leftCols(n_frozen) = C(Eigen::placeholders::all, mp2.mo_order.head(n_frozen));
  natural_coefficients.rightCols(n_active).noalias() =
      C(Eigen::placeholders::all, mp2.mo_order.tail(n_active)) * solver.eigenvectors();
  if (!natural_coefficients.allFinite())
    throw std::runtime_error("MP2 natural orbitals contain non-finite coefficients");

  Eigen::VectorXd occupations(C.cols());
  occupations.head(n_frozen).setConstant(2.0);
  occupations.tail(n_active) = solver.eigenvalues();

  // Sort occupations and coefficient columns together, preserving ties.
  std::vector<Eigen::Index> order(C.cols());
  std::iota(order.begin(), order.end(), Eigen::Index{0});
  std::stable_sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b) {
    return occupations(a) > occupations(b);
  });

  Matrix sorted_coefficients(C.rows(), C.cols());
  Eigen::VectorXd sorted_occupations(C.cols());
  for (Eigen::Index i = 0; i < C.cols(); ++i) {
    sorted_coefficients.col(i) = natural_coefficients.col(order[i]);
    sorted_occupations(i) = occupations(order[i]);
  }

  // The default Molden orbital energy is zero. Only occupations have meaning
  // for the eigenvectors of the MP2 density.
  write_molden(filename, integrals, sorted_coefficients, sorted_occupations);
}

}  // namespace tscf
