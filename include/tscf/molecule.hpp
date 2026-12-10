// Molecular geometry, orbital basis and ECP selection, and element lookup.
#pragma once

#include <libint2/atom.h>

#include <string>
#include <string_view>
#include <vector>

namespace tscf {

// Describes the geometry and electronic state before basis preparation.
struct Molecule {
  std::vector<libint2::Atom> atoms;  // Cartesian coordinates in bohr
  int charge = 0;
  int multiplicity = 1;
};

// Selects an explicit ECP file for an element.
struct EcpOverride {
  std::string element;
  std::string filename;
};

// Associates an element symbol with an orbital basis name.
struct ElementBasis {
  std::string element;
  std::string name;
};

// Selects a single basis name or per-element assignments, with
// optional ECP overrides.
struct BasisOptions {
  std::string name;
  std::vector<EcpOverride> ecp_overrides;
  std::vector<ElementBasis> element_bases;
};

// Looks up an element symbol case-insensitively and returns zero for
// an unknown symbol.
int atomic_number(std::string_view symbol);

}  // namespace tscf
