// Internal molecular preparation, basis and ECP loading, and
// atomic density interfaces.
#pragma once

#include "tscf/integrals.hpp"

#include <libecpint/ecp.hpp>
#include <libint2/basis.h>

#include <array>
#include <utility>

namespace tscf::detail {

using libint2::Atom;
using libint2::BasisSet;
using libint2::Shell;

// Loads the resolved SCF or correlation fitting shells in atom order, checking
// every selected shell against the configured RI kernel limit.
BasisSet load_auxiliary(const Molecule& mol, const std::vector<std::string>& names,
                        const ProgressCallback& progress);

// Owns the potentials and the number of replaced core electrons per atom.
struct MolecularEcp {
  libecpint::ECPBasis potentials;
  std::vector<int> core_electrons;
};

// Owns the orbital shells, ECPs, and resolved basis assignments.
struct MolecularBasis {
  libint2::BasisSet orbitals;
  MolecularEcp ecp;
  std::vector<std::string> element_names;  // Indexed by atomic number.
};

// Prepared geometry and basis with the effective charges used
// in AO calculations.
struct MolecularSystem {
  Molecule molecule;
  std::string basis_name;
  MolecularBasis basis;
  std::vector<std::pair<double, std::array<double, 3>>> point_charges;
  int electron_count;
  double nuclear_repulsion;
};

// Validates and takes ownership of the geometry, loads its basis, and derives
// the explicit electron count and ECP-adjusted nuclear repulsion.
MolecularSystem prepare_molecule(Molecule molecule, const BasisOptions& basis);

// Resolves orbital and ECP data for the supplied atoms in molecular AO order.
// Throws for invalid assignments or unreadable or malformed basis or ECP data.
MolecularBasis load_molecular_basis(const BasisOptions& basis,
                                    const std::vector<libint2::Atom>& atoms);

// Returns the ECP operator matrix in the orbital basis's AO order.
Matrix compute_ecp_integrals(const libint2::BasisSet& basis,
                             const libecpint::ECPBasis& potentials);

// Assembles a per-spin AO density from spherical atomic SCF
// solutions. The atoms,
// basis, and ECP data must describe the same prepared molecule.
Matrix compute_sad_guess(const std::vector<libint2::Atom>& atoms,
                         const libint2::BasisSet& basis, const MolecularEcp& ecp,
                         int threads, const ProgressCallback& progress);

}  // namespace tscf::detail
