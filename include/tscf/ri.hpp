// Metric decomposition shared by SCF and correlation density fitting.
#pragma once

#include "tscf/integrals.hpp"

namespace tscf {

// Returns a rectangular whitening factor W in the retained eigenspace.
// Throws if W metric Wᵀ cannot be restored to identity within 1e-8.
// Rejects nonfinite, asymmetric, indefinite and numerically empty metrics.
Matrix whiten_metric(const Matrix& metric, double relative_cutoff, FitMetric& info);

}  // namespace tscf
