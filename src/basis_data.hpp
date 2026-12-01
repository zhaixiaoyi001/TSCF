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

struct MolecularEcp {
  libecpint::ECPBasis potentials;
  std::vector<int> core_electrons;
};

struct MolecularBasis {
  libint2::BasisSet orbitals;
  MolecularEcp ecp;
  std::vector<std::string> element_names;  // Indexed by atomic number.
};

struct MolecularSystem {
  Molecule molecule;
  std::string basis_name;
  MolecularBasis basis;
  std::vector<std::pair<double, std::array<double, 3>>> point_charges;
  int electron_count;
  double nuclear_repulsion;
};

MolecularSystem prepare_molecule(Molecule molecule, const BasisOptions& basis);
MolecularBasis load_molecular_basis(const BasisOptions& basis,
                                    const std::vector<libint2::Atom>& atoms);
Matrix compute_ecp_integrals(const libint2::BasisSet& basis,
                             const libecpint::ECPBasis& potentials);
Matrix compute_sad_guess(const std::vector<libint2::Atom>& atoms,
                         const libint2::BasisSet& basis, const MolecularEcp& ecp,
                         int threads, const ProgressCallback& progress);

}  // namespace tscf::detail
