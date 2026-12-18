// Numerical checks shared by local correlation solvers.
#pragma once

#include "tscf/integrals.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace tscf::detail {

// Rejects negative PNO/TNO occupations beyond eigensolver roundoff. A
// projected TNO density can be tiny relative to its source pair densities,
// so include the supplied pre-projection scale in the error bound.
inline void check_occupations(const Eigen::VectorXd& values, const char* space,
                              double source_scale = 0) {
  const double scale = std::max(source_scale, values.cwiseAbs().maxCoeff());
  const double tolerance = 32 * std::numeric_limits<double>::epsilon() * values.size() * scale;
  if (!values.allFinite() || !std::isfinite(scale) || values.minCoeff() < -tolerance) {
    std::ostringstream message;
    message << space << " density spectrum invalid, minimum occupation = "
            << values.minCoeff() << ", roundoff tolerance = " << tolerance;
    throw std::runtime_error(message.str());
  }
}

// Bound the extrapolation relative to the current Jacobi displacement.
// Allow generous acceleration and a roundoff floor for converged components.
// The caller restores the Jacobi trial and clears history on rejection.
inline bool safe_diis_step(const Eigen::VectorXd& trial, const Eigen::VectorXd& base,
                           double jacobi_norm) {
  const double change = (trial - base).norm();
  const double floor = 64 * std::numeric_limits<double>::epsilon() * base.norm();
  return std::isfinite(change) && std::isfinite(jacobi_norm) && std::isfinite(floor) &&
         change <= 100 * jacobi_norm + floor;
}

}  // namespace tscf::detail
