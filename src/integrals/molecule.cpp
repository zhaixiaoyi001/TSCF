// Resolves element symbols and prepares validated molecular data
// for AO calculations.

#include "basis_data.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace tscf {

int atomic_number(std::string_view symbol) {
  for (const auto& element : libint2::chemistry::get_element_info()) {
    const std::string_view name = element.symbol;
    if (name.size() == symbol.size() &&
        std::equal(name.begin(), name.end(), symbol.begin(),
                   [](unsigned char a, unsigned char b) {
                     return std::tolower(a) == std::tolower(b);
                   }))
      return element.Z;
  }
  return 0;
}

namespace detail {

MolecularSystem prepare_molecule(Molecule molecule, const BasisOptions& options) {
  const auto& atoms = molecule.atoms;
  if (atoms.empty()) throw std::invalid_argument("Molecule must contain at least one atom");
  if (molecule.multiplicity < 1)
    throw std::invalid_argument("Multiplicity must be a positive integer");
  const int elements = libint2::chemistry::get_element_info().size();
  for (const auto& atom : atoms) {
    if (atom.atomic_number < 1 || atom.atomic_number > elements)
      throw std::invalid_argument("Invalid atomic number: " + std::to_string(atom.atomic_number));
    if (!std::isfinite(atom.x) || !std::isfinite(atom.y) || !std::isfinite(atom.z))
      throw std::invalid_argument("Atomic coordinates must be finite");
  }

  auto basis = load_molecular_basis(options, atoms);
  // Check only the selected atoms before constructing any Libint2 engines.
  constexpr int limit = std::min({LIBINT2_MAX_AM_overlap, LIBINT2_MAX_AM_kinetic,
                                  LIBINT2_MAX_AM_elecpot, LIBINT2_MAX_AM_eri});
  if (basis.orbitals.max_l() > limit)
    throw std::runtime_error("Orbital basis requires l=" +
                             std::to_string(basis.orbitals.max_l()) +
                             ", Libint2 build limit " + std::to_string(limit));
  // The same ECP-adjusted charges determine the explicit electron count,
  // electron-nuclear attraction, and nuclear repulsion.
  auto charges = libint2::make_point_charges(atoms);
  auto electrons = -static_cast<std::int64_t>(molecule.charge);
  for (size_t i = 0; i < atoms.size(); ++i) {
    const int effective_charge = atoms[i].atomic_number - basis.ecp.core_electrons[i];
    charges[i].first = effective_charge;
    electrons += effective_charge;
  }
  if (electrons <= 0 || electrons > std::numeric_limits<int>::max())
    throw std::invalid_argument("Invalid electron count: " + std::to_string(electrons));
  const auto paired_electrons = electrons - (molecule.multiplicity - 1);
  if (paired_electrons < 0 || paired_electrons % 2 != 0)
    throw std::invalid_argument("Electron count " + std::to_string(electrons) +
        " is inconsistent with multiplicity " + std::to_string(molecule.multiplicity));

  double repulsion = 0.0;
  for (size_t i = 0; i < atoms.size(); ++i) {
    for (size_t j = i + 1; j < atoms.size(); ++j) {
      const double dx = atoms[i].x - atoms[j].x;
      const double dy = atoms[i].y - atoms[j].y;
      const double dz = atoms[i].z - atoms[j].z;
      const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (distance == 0.0 || !std::isfinite(distance))
        throw std::invalid_argument("Invalid distance between atoms " +
                                    std::to_string(i + 1) + " and " + std::to_string(j + 1));
      repulsion += charges[i].first * charges[j].first / distance;
    }
  }
  return {std::move(molecule), options.element_bases.empty() ? options.name : "mixed",
          std::move(basis), std::move(charges),
          static_cast<int>(electrons), repulsion};
}

}  // namespace detail
}  // namespace tscf
