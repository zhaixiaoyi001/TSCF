#pragma once

#include <libint2/atom.h>

#include <string>
#include <string_view>
#include <vector>

namespace tscf {

struct Molecule {
  std::vector<libint2::Atom> atoms;  // Cartesian coordinates in bohr
  int charge = 0;
  int multiplicity = 1;
};

struct EcpOverride {
  std::string element;
  std::string filename;
};

struct BasisOptions {
  std::string name;
  std::vector<EcpOverride> ecp_overrides;
};

// Returns zero for an unrecognized symbol.
int atomic_number(std::string_view symbol);

}  // namespace tscf
