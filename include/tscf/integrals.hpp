#pragma once

#include "tscf/molecule.hpp"
#include "tscf/progress.hpp"

#include <Eigen/Core>

#include <iosfwd>
#include <limits>
#include <memory>

namespace libint2 {
class BasisSet;
}

namespace tscf {

// Row-major to match Libint's integral buffers.
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

class AoIntegrals {
 public:
  AoIntegrals(Molecule molecule, BasisOptions basis, int threads = 1,
              const ProgressCallback& progress = {});
  AoIntegrals(Molecule molecule, BasisOptions basis, int threads, std::ostream* log);
  ~AoIntegrals();
  AoIntegrals(AoIntegrals&&) noexcept;
  AoIntegrals& operator=(AoIntegrals&&) noexcept;

  const Molecule& molecule() const;
  // Returns "mixed" when the basis was specified per element.
  const std::string& basis_name() const;
  // Throws if this element is absent from the molecule.
  const std::string& basis_name(int atomic_number) const;
  const libint2::BasisSet& basis() const;
  const std::vector<int>& ecp_core_electrons() const;
  int electron_count() const;
  double nuclear_repulsion() const;
  int threads() const;

  const Matrix& overlap() const;
  const Matrix& core_hamiltonian() const;
  const Matrix& schwarz_bounds() const;
  Matrix sad_guess(const ProgressCallback& progress = {}) const;
  Matrix sad_guess(std::ostream* log) const;

  // Builds 2J - K for a per-spin AO density, or for its change in an SCF step.
  Matrix rhf_fock_contribution(
      const Matrix& density,
      double precision = std::numeric_limits<double>::epsilon(),
      const ProgressCallback& progress = {}) const;
  Matrix rhf_fock_contribution(const Matrix& density, double precision,
                                std::ostream* log) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Returns (ia|jb), with b spanning the indicated virtual columns of C_virt.
// Storage index: (i * nvirt + a) * (nocc * width) + j * width + b.
std::vector<double> transform_ovov(const AoIntegrals& integrals,
                                   const Matrix& C_occ, const Matrix& C_virt);
std::vector<double> transform_ovov(const AoIntegrals& integrals,
                                   const Matrix& C_occ, const Matrix& C_virt,
                                   Eigen::Index first_virtual, Eigen::Index width);

}  // namespace tscf
