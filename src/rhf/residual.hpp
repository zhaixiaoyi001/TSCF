// Retained-space RHF residuals for densities built from occupied orbitals.
#pragma once

#include "tscf/integrals.hpp"

namespace tscf::detail {

// Returns Xᵀ(FDS − SDF)X for D = Cocc Coccᵀ, Cocc = X Uocc and XᵀSX = I.
// The first Cocc.cols() columns of orbitals are Uocc. Writes Xᵀ F Cocc
// to f_occ for the orbital gradient. The initial SAD needs a separate path.
Matrix occupied_residual(const Matrix& F, const Matrix& X, const Matrix& c_occ,
                         const Matrix& orbitals, Matrix& f_occ);

}  // namespace tscf::detail
