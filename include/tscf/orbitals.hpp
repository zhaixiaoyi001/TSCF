#pragma once

#include "tscf/mp2.hpp"

namespace tscf {

void write_hf_molden(const std::string& filename, const AoIntegrals& integrals,
                     const RhfResult& reference);
void write_mp2_natural_molden(const std::string& filename,
                              const AoIntegrals& integrals,
                              const RhfResult& reference, const Mp2Result& mp2);

}  // namespace tscf
