// Atom-centered quadrature and contracted Gaussian evaluation in AO order.
#pragma once

#include "tscf/integrals.hpp"

namespace tscf {

enum class RadialGrid { TreutlerAhlrichs, MuraKnowles };
enum class GridPruning { None, Robust, Treutler };
enum class GridPartition { Becke, BeckeTreutler, Stratmann };

struct GridOptions {
  RadialGrid radial = RadialGrid::TreutlerAhlrichs;
  GridPruning pruning = GridPruning::Robust;
  GridPartition partition = GridPartition::BeckeTreutler;
  std::size_t radial_points = 60, angular_points = 302, block_size = 512;
  double ao_screening = 1e-10;  // Absolute AO bound. Zero disables screening.
};

// Returns the quadrature selected by the CLI FineGrid flag.
GridOptions grid_options(bool fine);

struct GridStatistics {
  std::size_t points = 0, blocks = 0;
  double generation_seconds = 0, partition_worker_seconds = 0;
};

struct GridBlock {
  Matrix points;  // Cartesian rows in bohr.
  Eigen::VectorXd weights;  // Partitioned volume elements in bohr³.
};

// Evaluates the prepared AO basis at finite Cartesian point rows. Throws on
// invalid coordinates. The returned matrix has one column per AO.
Matrix evaluate_aos(const AoIntegrals& ao, const Matrix& points);

// Precomputes conservative shell extents for repeated block evaluation.
// The basis must outlive the evaluator and remain unchanged.
class GridEvaluator {
 public:
  // Rejects negative or nonfinite screening tolerances.
  GridEvaluator(const AoIntegrals& ao, const GridOptions& options);

  // Returns screened AO values times coefficients (one row per AO).
  // Reports the number of retained AO columns if active is supplied.
  Matrix orbitals(const Matrix& points, const Matrix& coefficients,
                  std::size_t* active = nullptr) const;

 private:
  const AoIntegrals& ao_;
  std::vector<double> extent2_;
};

// Visits bounded point blocks concurrently. The callback receives a worker
// index for private accumulators and borrows its block only for this call.
// Throws on invalid geometry, unsupported quadrature or callback failure.
GridStatistics visit_grid(const Molecule& mol, const GridOptions& options, int workers,
                          const std::function<void(int, const GridBlock&)>& visit);

// Uses the CLI presets with a caller-supplied maximum block size.
void visit_grid(const Molecule& mol, bool fine, int workers, std::size_t block_size,
                const std::function<void(int, const GridBlock&)>& visit);

}  // namespace tscf
