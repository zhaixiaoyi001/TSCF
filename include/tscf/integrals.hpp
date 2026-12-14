// Prepared AO integral data, RHF integral operations, and the
// MP2 OVOV transform.
#pragma once

#include "tscf/molecule.hpp"
#include "tscf/progress.hpp"

#include <Eigen/Core>

#include <array>
#include <iosfwd>
#include <limits>
#include <memory>

namespace libint2 {
class BasisSet;
}

namespace tscf {

// Row-major to match Libint's integral buffers.
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Nonempty atom entries override element assignments and the global name.
// Atom indices follow the input geometry, including repeated elements.
struct AuxiliaryBasisOptions {
  std::string name;
  std::vector<ElementBasis> element_bases;
  std::vector<std::string> atom_bases;
};

// SCF fitting uses a /J or /JK basis according to the selected mode.
struct ScfIntegralOptions {
  ScfIntegralMode mode = ScfIntegralMode::four_center;
  AuxiliaryBasisOptions auxiliary;
  double metric_cutoff = 1e-12;
};

// Returns canonical SCF fitting names in atom order. Throws for missing,
// unused or incompatible assignments.
std::vector<std::string> resolve_scf_auxiliary_basis(const Molecule& molecule,
                                                     const ScfIntegralOptions& options);

// Controls correlation integrals independently of the RHF reference.
struct CorrelationIntegralOptions {
  bool ri = false;
  AuxiliaryBasisOptions auxiliary;
  double metric_cutoff = 1e-12;
};

// Resolves and validates registered /C names in atom order. Returns an empty
// list for conventional integrals and rejects incompatible configuration.
std::vector<std::string> resolve_auxiliary_basis(const Molecule& molecule,
                                                 const CorrelationIntegralOptions& options);

// Owns the molecule, basis, and reusable AO integral data for a calculation.
// Accessor references remain valid while the corresponding data is owned.
class AoIntegrals {
 public:
  // Prepares the molecule and basis, then builds the one-electron matrices
  // and shell screening data. Requires a supported thread count. Throws for
  // invalid molecular input or unavailable basis or ECP data.
  AoIntegrals(Molecule molecule, BasisOptions basis, int threads = 1,
              const ProgressCallback& progress = {});
  // Prepares the same AO data and writes progress to `log` when non-null.
  AoIntegrals(Molecule molecule, BasisOptions basis, int threads, std::ostream* log);
  // Releases the prepared basis, integral matrices, and shell-pair data.
  ~AoIntegrals();
  // Transfers ownership of the prepared AO data from another instance.
  AoIntegrals(AoIntegrals&&) noexcept;
  // Releases the current data and takes ownership of the source data.
  AoIntegrals& operator=(AoIntegrals&&) noexcept;

  // Returns the molecular geometry, charge, and multiplicity
  // used for preparation.
  const Molecule& molecule() const;
  // Returns the global basis name, or "mixed" for per-element assignments.
  const std::string& basis_name() const;
  // Returns the basis name assigned to the given element. Throws
  // std::invalid_argument if the element is absent from the molecule.
  const std::string& basis_name(int atomic_number) const;
  // Returns the prepared orbital shells in AO order.
  const libint2::BasisSet& basis() const;
  // Returns the number of electrons replaced by an ECP for each input atom.
  const std::vector<int>& ecp_core_electrons() const;
  // Returns the number of explicitly treated electrons after charge and ECPs.
  int electron_count() const;
  // Returns the repulsion of the ECP-adjusted nuclear charges in hartree.
  double nuclear_repulsion() const;
  // Returns the requested thread count for operations using this AO data.
  int threads() const;
  // Estimates bytes of basis, matrices, and screening data still owned after
  // preparation. Excludes allocator overhead and integral engine workspaces.
  std::size_t retained_memory_bytes() const;

  // Returns the AO overlap matrix.
  const Matrix& overlap() const;
  // Computes AO position integrals (x, y, z) in bohr about the coordinate
  // origin, without the electronic charge factor. The caller owns the matrices.
  std::array<Matrix, 3> position() const;
  // Returns the AO kinetic, nuclear attraction, and ECP contributions
  // as one matrix.
  const Matrix& core_hamiltonian() const;
  // Returns the Coulomb Schwarz bounds indexed by pairs of shell indices.
  const Matrix& schwarz_bounds() const;
  // Returns a per-spin AO starting density from superposed atomic densities.
  Matrix sad_guess(const ProgressCallback& progress = {}) const;
  // Builds the same SAD density and writes progress to `log` when non-null.
  Matrix sad_guess(std::ostream* log) const;

  // Builds 2J - K for a per-spin AO density, or for its change in an SCF step.
  // Requires a finite density matching the AO basis and
  // finite positive precision.
  Matrix rhf_fock_contribution(
      const Matrix& density,
      double precision = std::numeric_limits<double>::epsilon(),
      const ProgressCallback& progress = {}) const;
  // Builds the same Fock contribution and writes progress to
  // `log` when non-null.
  Matrix rhf_fock_contribution(const Matrix& density, double precision,
                                std::ostream* log) const;

  // Returns the screened four-center exchange contribution -K alone, with
  // the same density and precision requirements. Workers must be positive.
  Matrix rhf_exchange_contribution(const Matrix& density, double precision, int workers,
                                   const ProgressCallback& progress = {}) const;

 private:
  // Shares input checks and screening between full and exchange-only builds.
  Matrix direct_fock(const Matrix& density, double precision, int workers, bool exchange_only,
                     const ProgressCallback& progress) const;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Returns all (ia|jb) integrals for the occupied and
// virtual coefficient columns.
// Uses the batched overload's layout with the full virtual range.
std::vector<double> transform_ovov(const AoIntegrals& integrals,
                                   const Matrix& C_occ, const Matrix& C_virt);

// Returns (ia|jb) with the last virtual index restricted to `width` columns
// starting at `first_virtual`. Both coefficient matrices must have finite
// entries and one row per AO. Throws std::invalid_argument for invalid inputs.
// For batch-local `b`, the index is
// (i * nvirt + a) * (nocc * width) + j * width + b.
std::vector<double> transform_ovov(const AoIntegrals& integrals,
                                   const Matrix& C_occ, const Matrix& C_virt,
                                   Eigen::Index first_virtual, Eigen::Index width);

}  // namespace tscf
