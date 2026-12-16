// Internal grid planning and traversal with caller-owned workspace limits.
#pragma once
#include "tscf/grid.hpp"

namespace tscf::detail {

struct GridPlan {
  GridOptions options;
  int workers;
  size_t templates, bytes;
};

// Fits the grid and caller's fixed, per-worker and per-worker-point payload
// into budget. Throws when the requested team and the smallest tile cannot fit.
GridPlan plan_grid(const Molecule& mol, GridOptions options, int workers, size_t budget,
                   size_t fixed, size_t per_worker, size_t per_point);

// Executes a validated plan. Blocks may be visited concurrently.
GridStatistics traverse_grid(const Molecule& mol, const GridPlan& plan,
                             const std::function<void(int, const GridBlock&)>& visit);

}  // namespace tscf::detail
