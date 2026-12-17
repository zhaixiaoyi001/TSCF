// Matrix-free Foster–Boys optimization in the active occupied space.
#pragma once

#include "tscf/dlpno.hpp"
#include <array>

namespace tscf::detail {

using Moments = std::array<Matrix, 3>;

// Estimates peak orbital preparation workspace including the trust-region solve.
std::size_t orbital_bytes(std::size_t aos, std::size_t active, LocOptimizer optimizer);

// Returns the skew gradient for independent lower-triangle rotation angles.
Matrix boys_gradient(const Moments& moments);

// Applies the exponential-coordinate Hessian at zero to a skew direction.
Matrix boys_hessian(const Moments& moments, const Matrix& gradient, const Matrix& direction);

// Maximizes the sum of squared centers, accumulating right rotations in
// result.rotation. Moments must already include the initial rotation.
void optimize_boys(Moments moments, const DlpnoOptions& options, DlpnoOrbitals& result,
                   const ProgressCallback& progress, std::size_t memory);

}  // namespace tscf::detail
