/*
 *  Original file: hartree-fock++.cc
 *  Copyright (C) 2004-2026 Edward F. Valeev
 *
 *  This file is part of Libint library.
 *
 *  Libint library is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Libint library is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 *
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with Libint library.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include "tscf/orbitals.hpp"

#include "execution.hpp"

#include <Eigen/Eigenvalues>
#include <libint2/lcao/molden.h>

#include <algorithm>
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

}  // namespace

void write_hf_molden(const std::string& filename, const AoIntegrals& integrals,
                     const RhfResult& reference) {
  const auto n_mo = reference.coefficients.cols();
  if (!reference.converged || reference.coefficients.rows() != integrals.overlap().rows() ||
      reference.orbital_energies.size() != n_mo || reference.occupied < 1 ||
      reference.occupied > n_mo)
    throw std::invalid_argument("HF Molden export requires a matching RHF reference");
  Eigen::VectorXd occupations = Eigen::VectorXd::Zero(n_mo);
  occupations.head(reference.occupied).setConstant(2.0);
  const libint2::molden::Export exporter(integrals.molecule().atoms, integrals.basis(),
                                         reference.coefficients, occupations,
                                         reference.orbital_energies);
  write_atomic_molden(filename, exporter, integrals.ecp_core_electrons());
}

void write_mp2_natural_molden(const std::string& filename,
                              const AoIntegrals& integrals,
                              const RhfResult& reference, const Mp2Result& mp2) {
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
  Eigen::SelfAdjointEigenSolver<Matrix> solver(density_mo);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
    throw std::runtime_error("Could not diagonalize the MP2 density");

  Matrix natural_coefficients(C.rows(), C.cols());
  natural_coefficients.leftCols(n_frozen) = C.leftCols(n_frozen);
  natural_coefficients.rightCols(n_active).noalias() =
      C.rightCols(n_active) * solver.eigenvectors();
  if (!natural_coefficients.allFinite())
    throw std::runtime_error("MP2 natural orbitals contain non-finite coefficients");

  Eigen::VectorXd occupations(C.cols());
  occupations.head(n_frozen).setConstant(2.0);
  occupations.tail(n_active) = solver.eigenvalues();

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
  const libint2::molden::Export exporter(integrals.molecule().atoms, integrals.basis(),
                                         sorted_coefficients,
                                         sorted_occupations);
  write_atomic_molden(filename, exporter, integrals.ecp_core_electrons());
}

}  // namespace tscf
