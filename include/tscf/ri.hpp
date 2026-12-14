// Metric decomposition shared by SCF and correlation density fitting.
#pragma once

#include "tscf/integrals.hpp"

namespace tscf {

// Returns the rectangular inverse square root in retained eigenvector rows.
// Rejects nonfinite, asymmetric, indefinite and numerically empty metrics.
Matrix whiten_metric(const Matrix& metric, double relative_cutoff, FitMetric& info);

}  // namespace tscf
