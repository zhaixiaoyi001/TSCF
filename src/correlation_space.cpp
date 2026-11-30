/*
 *  Original file: hartree-fock++.cc
 *  Modified by Xiaoyi Zhai, code for MP2 energy calculation was added.
 *  Copyright (C) 2004-2026 Edward F. Valeev
 *
 *  This file is part of Libint library.
 *
 *  Libint library is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Libint library is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 *
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with Libint library.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include "correlation_space.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace tscf::detail {

Eigen::Index count_frozen_core_orbitals(const std::vector<libint2::Atom>& atoms,
                               const std::string& basisname,
                               const std::vector<int>& core_electrons) {
  std::string basis_family;
  for (const unsigned char ch : basisname) {
    if (ch != '+') basis_family += static_cast<char>(std::tolower(ch));
  }
  const bool freeze_g2 = basis_family.rfind("6-31g", 0) == 0 ||
                         basis_family.rfind("6-311g", 0) == 0 ||
                         basis_family.rfind("mc-311g", 0) == 0;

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
    const auto all_electron_count = freeze_g2 ? range->g2_count : range->default_count;
    count += std::max(0, all_electron_count - core_electrons[i] / 2);
  }
  return count;
}

}  // namespace tscf::detail
