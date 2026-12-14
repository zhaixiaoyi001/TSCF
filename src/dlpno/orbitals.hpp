// Orbital preflight shared by preparation and full-domain workspace planning.
#pragma once

#include "tscf/dlpno.hpp"

namespace tscf::detail {

// Checks the RHF layout and orbital controls and returns the frozen count.
// Does not construct position integrals or allocate orbital spaces.
Eigen::Index validate_orbitals(const AoIntegrals& ao, const RhfResult& ref,
                               const DlpnoOptions& options);

}  // namespace tscf::detail
