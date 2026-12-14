// Atom-centered quadrature and contracted Gaussian evaluation in AO order.
#pragma once

#include "tscf/integrals.hpp"

namespace tscf {

struct GridBlock {
  Matrix points;  // Cartesian rows in bohr.
  Eigen::VectorXd weights;  // Partitioned volume elements in bohr³.
};

// Evaluates the prepared AO basis at finite Cartesian point rows. Throws on
// invalid coordinates. The returned matrix has one column per AO.
Matrix evaluate_aos(const AoIntegrals& ao, const Matrix& points);

// Visits bounded point blocks concurrently. The callback receives a worker
// index for private accumulators and borrows its block only for this call.
// Uses 60×18×36 points per atom or 80×28×56 for fine quadrature.
void visit_grid(const Molecule& mol, bool fine, int workers, std::size_t block_size,
                const std::function<void(int, const GridBlock&)>& visit);

}  // namespace tscf
