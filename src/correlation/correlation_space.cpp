// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Counts frozen spatial core orbitals using the selected basis family and ECPs.

#include "correlation_space.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace tscf::detail {
namespace {

// Identifies Pople basis families that use the G2 filled
// d-shell core convention.
bool uses_g2_core(std::string_view basis_name) {
  std::string basis_family;
  for (const unsigned char ch : basis_name) {
    if (ch != '+') basis_family += static_cast<char>(std::tolower(ch));
  }
  return basis_family.rfind("6-31g", 0) == 0 ||
         basis_family.rfind("6-311g", 0) == 0 ||
         basis_family.rfind("mc-311g", 0) == 0;
}

}  // namespace

Eigen::Index count_frozen_core_orbitals(const AoIntegrals& integrals) {
  struct CoreRange {
    int last_atomic_number;
    int default_count;
    int g2_count;
  };
  // Gaussian FC counts. K/Ca and Rb/Sr retain their outer core s and p shells.
  // Extend the G2 filled d-shell rule to In-I for Libint2's Pople basis sets.
  static constexpr CoreRange core_ranges[] = {
      {2, 0, 0},    // H-He
      {10, 1, 1},   // Li-Ne
      {20, 5, 5},   // Na-Ca
      {30, 9, 9},   // Sc-Zn
      {36, 9, 14},  // Ga-Kr
      {38, 14, 14}, // Rb-Sr
      {48, 18, 18}, // Y-Cd
      {53, 18, 23}, // In-I
      // PySCF's chemcore_atm convention for Xe and heavier elements.
      {70, 18, 18},   // Xe-Yb
      {80, 23, 23},   // Lu-Hg
      {103, 34, 34},  // Tl-Lr
      {112, 50, 50},  // Rf-Cn
      {118, 55, 55},  // Nh-Og
  };

  const auto& atoms = integrals.molecule().atoms;
  const auto& core_electrons = integrals.ecp_core_electrons();
  Eigen::Index count = 0;
  for (size_t i = 0; i < atoms.size(); ++i) {
    const auto z = atoms[i].atomic_number;
    const auto range = std::find_if(
        std::begin(core_ranges), std::end(core_ranges), [z](const CoreRange& core) {
          return z <= core.last_atomic_number;
        });
    if (z < 1 || range == std::end(core_ranges))
      throw std::invalid_argument("Invalid atomic number for frozen core: " +
                                  std::to_string(z));
    const bool freeze_g2 = range->default_count != range->g2_count &&
                           uses_g2_core(integrals.basis_name(z));
    const auto all_electron_count = freeze_g2 ? range->g2_count : range->default_count;
    // ECP electrons have already been removed from the explicit occupied space.
    count += std::max(0, all_electron_count - core_electrons[i] / 2);
  }
  return count;
}

}  // namespace tscf::detail
