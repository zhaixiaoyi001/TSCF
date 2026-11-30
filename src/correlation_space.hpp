#pragma once

#include "tscf/integrals.hpp"

namespace tscf::detail {

Eigen::Index count_frozen_core_orbitals(const std::vector<libint2::Atom>& atoms,
                                       const std::string& basisname,
                                       const std::vector<int>& core_electrons);

}  // namespace tscf::detail
