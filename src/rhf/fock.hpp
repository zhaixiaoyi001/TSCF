// One molecular RHF calculation's direct or fitted Fock builder.
#pragma once

#include "common/scratch.hpp"
#include "tscf/rhf.hpp"

namespace tscf::detail {
class RiIntegrals;

class RhfFock {
 public:
  // Borrows the AO data and reserves base_bytes for the outer solver. Builds
  // any fitting cache once. Throws on invalid input, budget or scratch failure.
  RhfFock(const AoIntegrals& ao, const RhfOptions& options, std::size_t base_bytes,
          const ProgressCallback& progress);
  // Releases the cache, including any private scratch volumes.
  ~RhfFock();
  // Returns 2J - K. RI-JK requires the full density and matching occupied
  // columns or square-root weighted SAD factors. Empty columns use the full
  // density contraction. For a response, pass the orbital derivative as
  // tangent and D = tangent occupiedᵀ + occupied tangentᵀ. Other modes also accept density increments.
  Matrix contribution(const Matrix& density, const Matrix& occupied, double precision,
                      const ProgressCallback& progress, const Matrix* tangent = nullptr);
  // Returns positive J and K separately for fitted builds. Same density and
  // orbital conventions as contribution(). Precision controls direct exchange.
  std::pair<Matrix, Matrix> fitted_terms(const Matrix& density, const Matrix& occupied,
                                         double precision, const ProgressCallback& progress,
                                         const Matrix* tangent = nullptr);
  // Returns cumulative build and I/O counters.
  ScfFockTiming timing() const;

 private:
  // Reuses the same packed row layout in RAM and on disk. Invokes work
  // with the first row index and a borrowed row block in increasing order.
  template<class Work> void visit(Work work);

  struct Workspace {
    Eigen::VectorXd coulomb;
    Matrix factor, transformed, exchange, derivative;
  };
  const AoIntegrals& ao_;
  ScfIntegralMode mode_;
  ScfFitPlan plan_{};
  std::size_t rows_ = 0, pairs_ = 0;
  std::unique_ptr<RiIntegrals> fit_;
  std::unique_ptr<ScratchDirectory> directory_;
  std::unique_ptr<ScratchVolumes> files_;
  std::vector<ScratchBlock> blocks_;
  Matrix cache_;
  // Stacked L_P Cocc blocks, keyed by the exact occupied frame. Allocated
  // only for RI-JK responses when the full cache fits the solver budget.
  bool cache_response_ = false;
  Matrix response_frame_, half_transforms_;
  std::vector<Workspace> work_;
  double seconds_ = 0;
};

}  // namespace tscf::detail
