// Overlap conditioning and square-root transforms for the SCF solvers.
#pragma once

#include "tscf/integrals.hpp"

#include <tuple>

namespace tscf::detail {

// Returns the inverse square root, matching square root, retained rank, and
// original and retained condition numbers of a symmetric overlap matrix.
// The canonical form maps retained directions to AO rows. The symmetric form
// uses AO indices on both axes. Throws if the eigensolve fails.
std::tuple<Matrix, Matrix, size_t, double, double> gensqrtinv(
    const Matrix& S, bool symmetric = false, double max_condition_number = 1e8);
// Returns the canonical transforms and retained condition number for `S`.
// Reports the original condition number and the number of dropped directions.
std::tuple<Matrix, Matrix, double> conditioning_orthogonalizer(
    const Matrix& S, double max_condition_number, const ProgressCallback& progress);

}  // namespace tscf::detail
