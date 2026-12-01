#pragma once

#include "tscf/integrals.hpp"

namespace tscf::detail {

Eigen::Index count_frozen_core_orbitals(const AoIntegrals& integrals);

}  // namespace tscf::detail
