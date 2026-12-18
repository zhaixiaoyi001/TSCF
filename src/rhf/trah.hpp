// Internal RHF trust-region solver and DIIS trend monitor.
#pragma once
#include "tscf/rhf.hpp"
#include <deque>

namespace tscf::detail {
struct Trend {
  std::deque<double> logs;
  int slow = 0, oscillating = 0, diverging = 0;
  // Records one determinant gradient, fills the fit and returns a confirmed trigger.
  std::string_view observe(ScfIteration& event, const RhfOptions& options);
};

struct Rotation {
  Matrix x;  // Virtual rows and occupied columns.
  double decrease = 0;
};
// Retain only while the MO frame, gradient and Hessian are unchanged.
// Reset size on acceptance, keeping storage for the next macroiteration.
struct DavidsonSpace {
  Eigen::MatrixXd basis, actions, projected;
  int size = 0;
};
// Minimizes the local model with a scaled augmented Hessian. The callback
// applies the orbital Hessian to one rotation in the same MO frame.
// Stop at a residual of tolerance times the gradient norm or the numerical
// floor. A nonempty space must belong to the same model with a changed radius.
Rotation davidson(const Matrix& gradient, const Matrix& diagonal, double radius,
                  const std::function<Matrix(const Matrix&)>& apply,
                  DavidsonSpace& space, double tolerance);
// Applies exp([0,-xᵀ; x,0]) to the frame and reports the largest rotation angle.
Matrix rotate_frame(const Matrix& c, const Matrix& x, double& angle);
// Returns 4 F_vo from the physical MO Fock matrix.
Matrix orbital_gradient(const Matrix& f, Eigen::Index occupied);
// Differentiates 4 F_vo. The callback contracts the symmetric density
// derivative and can use the supplied occupied orbital tangent for exchange.
Matrix orbital_action(const Matrix& f, const Matrix& c, const Matrix& x,
                      const std::function<Matrix(const Matrix&, const Matrix&)>& response);

class RhfFock;
// Checks all six absolute diagnostics, throwing on nonfinite values.
bool meets_criteria(const ScfCriteria& criteria, const ScfChanges& changes);
// Continues from a determinant in the X frame. Optional F must be the full
// RI-JK Fock for this determinant. precision_limit caps direct response
// screening. Returns the last accepted state with block-canonical orbitals.
RhfResult run_trah(const AoIntegrals& ao, const RhfOptions& options, RhfFock& builder,
                   const Matrix& X, Matrix frame, RhfResult result, ScfIteration entry,
                   const ProgressCallback& progress, double precision_limit, Matrix F = {});
}  // namespace tscf::detail
