// Internal local CCSD pair graph, static integral store and residual evaluator.
// The graph and store borrow one immutable, rebuilt MP2 solution per solve.
#pragma once

#include "pairs.hpp"
#include "tscf/correlation_integrals.hpp"
#include "common/scratch.hpp"
#include "integrals/ao2mo.hpp"

#include <map>
#include <mutex>

namespace tscf::detail {

using Pair = CcPairSpace;
using Eigen::Index;
using Vector = Eigen::VectorXd;

struct PairGraph {
  const std::vector<Pair>& pairs;
  std::vector<size_t> slots;
  std::vector<std::map<size_t, Matrix>> overlaps;

  // Builds the reverse index. Overlaps are populated after memory preflight.
  explicit PairGraph(const DlpnoMp2Result& mp2);
  // Returns a retained pair or null for a screened edge.
  const Pair* find(Index i, Index j) const;
  // Requires an edge already known to exist from the common-neighbor list.
  const Pair& get(Index i, Index j) const { return *find(i, j); }
  // Returns the map from q coordinates to p, without assuming invertibility.
  const Matrix& overlap(const Pair& p, const Pair& q) const {
    return overlaps[p.id].at(q.id);
  }
};

// Each factor row is a flattened square of local occupied and PNO indices.
// Cross contains adjacent J,K column blocks for both occupied orientations.
struct LocalBlock {
  Matrix factors, cross;
  std::vector<ScratchBlock> locations;
  Index rows = 0, cols = 0;
};

class LocalStore {
 public:
  // Plans storage, initializes graph overlaps, and builds static blocks.
  // The graph, reference and AO data must remain alive until iteration ends.
  // Include any orbital data held for a later triples calculation in the peak.
  LocalStore(const AoIntegrals& ao, const RhfResult& ref, const DlpnoCcsdOptions& options,
             PairGraph& graph, DlpnoCcsdResult& result, const ProgressCallback& progress,
             size_t retained_bytes = 0, CorrelationIntegrals* shared = nullptr);
  // Returns the retained factor rows or loads them into a worker's buffer.
  const Matrix& factors(const Pair& p, Matrix& buffer) const;
  // Borrows exact mixed-domain J,K terms for a strong target.
  const Matrix& cross(const Pair& p) const { return blocks_[p.id].cross; }
  // Returns a symmetric AO product for the untransformed four-center leg.
  Matrix bra(const Pair& p, Index row) const;
  // True for a symmetric (whitened) factorization.
  bool ri() const { return !source_; }
  // Copies final cumulative scratch counters after all workers join.
  void report(DlpnoCcsdTiming& timing) const;

 private:
  std::vector<LocalBlock> blocks_;
  std::vector<Matrix> coefficients_;
  std::unique_ptr<AoPairSource> source_;
  std::unique_ptr<ScratchDirectory> directory_;
  std::unique_ptr<ScratchVolumes> volumes_;
  mutable std::mutex io_;
};

struct LocalResidual {
  std::vector<Vector> singles;
  std::vector<Matrix> doubles;  // Empty matrices for fixed weak pairs.
};

// Evaluates the unpreconditioned projected equations at the supplied state.
// All input pairs and singles must be in graph order and diagonal order.
LocalResidual cc_residual(const PairGraph& graph, const LocalStore& store,
                          const DlpnoCcsdResult& state, int workers);

}  // namespace tscf::detail
