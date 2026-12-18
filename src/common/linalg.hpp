// Overlap conditioning and square-root transforms for the SCF solvers.
#pragma once

#include "tscf/rhf.hpp"

#include <string>
#include <tuple>

namespace tscf::detail {

// Checks nonempty columns in the supplied metric (null means Euclidean).
// Applies one symmetric correction if needed, including to an optional
// companion transform with the same column count. Returns true if corrected.
// Throws with the space name and residual on rank loss or failed verification.
bool orthonormalize(Matrix& q, const Matrix* metric, Matrix* companion,
                    double tolerance, const std::string& space,
                    double* residual = nullptr);

// Returns the inverse square root, matching square root, retained rank, and
// original and retained condition numbers of a symmetric overlap matrix.
// The canonical form maps retained directions to AO rows. The symmetric form
// uses AO indices on both axes. Throws if the eigensolve fails.
std::tuple<Matrix, Matrix, size_t, double, double> gensqrtinv(
    const Matrix& S, bool symmetric = false, double max_condition_number = 1e8);

// The verified transform and the spectrum used to control molecular screening.
struct OverlapTransform {
  Matrix x;
  OverlapConditioning info;
};

// Requires at least occupied retained columns before attempting a correction.
// Reports the selected method and verified metric residual. Throws on
// invalid options, indefinite overlap, rank loss to zero or failed checks.
OverlapTransform conditioning_orthogonalizer(
    const Matrix& S, const OrthogonalizationOptions& options, Eigen::Index occupied = 0);

}  // namespace tscf::detail
