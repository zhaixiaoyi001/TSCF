// Internal local CCSD pair graph, static integral store and residual evaluator.
// The graph and store borrow one immutable, rebuilt MP2 solution per solve.
#pragma once

#include "pairs.hpp"
#include "tscf/correlation_integrals.hpp"
#include "common/array_size.hpp"
#include "common/scratch.hpp"
#include "common/step.hpp"
#include "integrals/ao2mo.hpp"

#include <map>

namespace tscf::detail {

using Pair = CcPairSpace;
using Eigen::Index;
using Vector = Eigen::VectorXd;
class MetricCache;

struct PairGraph {
  const std::vector<Pair>& pairs;
  std::vector<size_t> slots;
  std::vector<std::map<size_t, Matrix>> overlaps;
  std::vector<Pair> singles_frames;
  std::vector<std::map<Index, Matrix>> single_overlaps;
  DlpnoWeakPairMode weak_mode;
  bool pair_singles_fock = false;
  bool diagonal_pair_dressing = false;

  // Builds the reverse index. Overlaps are populated after memory preflight.
  explicit PairGraph(const DlpnoMp2Result& mp2, DlpnoWeakPairMode weak = DlpnoWeakPairMode::coupled);
  // Resolves a doubles or singles frame ID.
  const Pair& frame(size_t id) const {
    return id < pairs.size() ? pairs[id] : singles_frames[id - pairs.size()];
  }
  // Returns the total number of frames, including inactive weak pairs.
  size_t frame_count() const { return pairs.size() + singles_frames.size(); }
  // Returns true if the frame belongs to the CCSD equations.
  bool active(const Pair& p) const { return weak_mode != DlpnoWeakPairMode::energy_only || !p.weak; }
  // Weak double amplitudes participate only in the coupled mode.
  bool use_doubles(const Pair& p) const { return weak_mode == DlpnoWeakPairMode::coupled || !p.weak; }
  // Provides the residual and denominators' T1 frame.
  const Pair& singles(Index i) const { return singles_frames.empty() ? get(i, i) : singles_frames[i]; }
  // Returns the map from the singles basis of orbital i to p.
  const Matrix& single_overlap(const Pair& p, Index i) const {
    return singles_frames.empty() ? overlap(p, get(i, i)) : single_overlaps[p.id].at(i);
  }
  // Returns a retained pair or null for a screened edge.
  const Pair* find(Index i, Index j) const;
  // Requires a known edge. An occupied neighbor alone need not have a frame.
  const Pair& get(Index i, Index j) const { return *find(i, j); }
  // Returns the map from q coordinates to p, without assuming invertibility.
  const Matrix& overlap(const Pair& p, const Pair& q) const {
    return overlaps[p.id].at(q.id);
  }
};

// Returns the offset of (i,i) for a packed m-by-m upper triangle.
inline Eigen::Index upper_start(Eigen::Index i, Eigen::Index m) {
  return i * m - i * (i - 1) / 2;
}

// Four-center rows pack the upper triangle in row order. Compact RI rows
// keep the two occupied endpoints, the OV rectangle and the VV triangle.
// Cross contains adjacent J,K column blocks for both occupied orientations.
struct LocalBlock {
  Matrix factors, cross, singles_linear;
  std::vector<ScratchBlock> locations;
  Index rows = 0, cols = 0;
  bool compact = false;
};

class LocalStore {
 public:
  // Plans storage, initializes graph overlaps, and builds static blocks.
  // Tests may disable projection batching or cap tiles to exercise fallback paths.
  // The graph, reference and AO data must remain alive until iteration ends.
  // Include any orbital data held for a later triples calculation in the peak.
  LocalStore(const AoIntegrals& ao, const RhfResult& ref, const DlpnoCcsdOptions& options,
             PairGraph& graph, DlpnoCcsdResult& result, const ProgressCallback& progress,
             size_t retained_bytes = 0, CorrelationIntegrals* shared = nullptr,
             MetricCache* metrics = nullptr, bool batch_projection = true, Index tile_limit = 0);
  // Visits consecutive rows in global order. The caller reuses buffer
  // across all pairs on one worker. Pointers expire after the callback.
  template<class Visit>
  void rows(const Pair& p, std::vector<double>& buffer, Visit visit,
            double* read_seconds = nullptr) const {
    const auto& b = blocks_[p.id];
    if (b.factors.size()) return visit(0, b.rows, b.factors.data());
    size_t location = 0, offset = 0;
    for (Index first = 0; first < b.rows; first += block_rows_) {
      const auto count = std::min(block_rows_, b.rows - first);
      const size_t elements = checked_product(count, b.cols);
      if (buffer.capacity() < elements) std::vector<double>().swap(buffer);
      buffer.resize(elements);
      const auto start = read_seconds ? steady_seconds() : 0.0;
      read(b, location, offset, buffer);
      if (read_seconds) *read_seconds += steady_seconds() - start;
      visit(first, count, buffer.data());
    }
  }
  // Borrows exact mixed-domain J,K terms for a strong target.
  const Matrix& cross(const Pair& p) const { return blocks_[p.id].cross; }
  // Borrows the linear two-electron R1 operator in neighbor order, if built.
  const Matrix& singles_linear(const Pair& p) const { return blocks_[p.id].singles_linear; }
  // Writes a symmetric AO product for the untransformed four-center leg.
  void bra(const Pair& p, Index row, Matrix& left) const;
  // True for a symmetric (whitened) factorization.
  bool ri() const { return !source_; }
  // True when dressing must expand the reduced RI layout for this pair.
  bool compact(const Pair& p) const { return blocks_[p.id].compact; }
  // Maps a residual task to its pair, starting with expensive contractions.
  size_t scheduled_pair(size_t task) const { return schedule_[task]; }
  // Returns the number of scheduled, active frames.
  size_t tasks() const { return schedule_.size(); }
  // Returns the amplitude phase footprint before releasing any AO cache.
  size_t iteration_bytes() const { return iteration_bytes_; }
  // Uses freed transformation workspace to load complete spilled pairs once.
  // Call before the first iteration, after releasing any unused AO payload.
  size_t cache_factors(size_t spare, DlpnoCcsdTiming& timing);
  // Copies final cumulative scratch counters after all workers join.
  void report(DlpnoCcsdTiming& timing) const;

 private:
  std::vector<LocalBlock> blocks_;
  std::vector<size_t> schedule_;
  std::vector<Matrix> coefficients_;
  std::unique_ptr<AoPairSource> source_;
  std::unique_ptr<ScratchDirectory> directory_;
  std::unique_ptr<ScratchVolumes> volumes_;
  Index block_rows_ = 0;
  size_t iteration_bytes_ = 0;
  // Advances a byte cursor across split volumes, even within a single row.
  void read(const LocalBlock& block, size_t& location, size_t& offset,
            std::vector<double>& buffer) const;
};

struct LocalResidual {
  std::vector<Vector> singles;
  std::vector<Matrix> doubles;  // Empty matrices for fixed weak pairs.
};

// Evaluates the unpreconditioned projected equations at the supplied state.
// All input pairs and singles must be in graph order and diagonal order.
LocalResidual cc_residual(const PairGraph& graph, const LocalStore& store,
                          const DlpnoCcsdResult& state, int workers,
                          DlpnoCcProfile* profile = nullptr);

}  // namespace tscf::detail
