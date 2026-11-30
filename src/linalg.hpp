#pragma once

#include "tscf/integrals.hpp"

#include <tuple>

namespace tscf::detail {

std::tuple<Matrix, Matrix, size_t, double, double> gensqrtinv(
    const Matrix& S, bool symmetric = false, double max_condition_number = 1e8);
std::tuple<Matrix, Matrix, double> conditioning_orthogonalizer(
    const Matrix& S, double max_condition_number, const ProgressCallback& progress);

}  // namespace tscf::detail
