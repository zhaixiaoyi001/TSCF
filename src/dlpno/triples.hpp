// Shared data for local triples passes. Cubes use row-major a × (b,c)
// storage. A sorted occupied key fixes the order of the three virtual axes.
#pragma once

#include "cc.hpp"
#include "overlaps.hpp"
#include "domains.hpp"
#include "tscf/correlation_integrals.hpp"

#include "runtime/execution.hpp"

#include <array>
#include <atomic>

namespace tscf::detail {

// Claim individual triples dynamically. The callback owns its indexed output
// and may accumulate diagnostics in the slot for its worker. Reductions stay
// in occupied order on the caller, independent of the actual schedule.
template<class Work>
void parallel_triples(size_t count, int workers, Work&& work) {
  std::atomic<size_t> next{0};
  parallel_do(std::min<size_t>(count, workers), [&](int id, int) {
    for (;;) {
      const auto index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= count) break;
      work(index, id);
    }
  });
}

using TripleKey = std::array<Index, 3>;

struct Triple {
  TripleKey key;
  Indices neighbors, fit;
  Indices paos;  // Global PAO indices in the order used by the rotation.
  Matrix rotation;  // Domain PAOs to TNOs for cached RI projections.
  Matrix coefficients;  // TNOs in retained RHF virtual coordinates.
  Vector energies;
  double occupied_sum = 0, energy = 0;
  bool weak = false;
};

struct TripleBlock {
  bool amplitude = false;
  Matrix data;
  std::vector<ScratchBlock> locations;
};

// Owns separate static and dynamic streams. The planning thread reserves all ranges
// before workers start, and a block has only one writer per pass.
class TripleStore {
 public:
  // Creates a private scratch directory only when disk_bytes is nonzero.
  TripleStore(const DlpnoCcsdOptions& options, size_t disk_bytes, bool spill_t = true);
  // Reserves a split disk block or defers RAM allocation to the first write.
  void reserve(TripleBlock& block, size_t bytes, bool amplitude = false);
  // True when the Jacobi generations have disk backing.
  bool disk_amplitudes() const { return bool(dynamic_); }
  // Replaces the block contents, consuming a temporary matrix.
  void put(TripleBlock& block, Matrix data);
  // Borrows the resident block or loads the specified shape into buffer.
  const Matrix& get(const TripleBlock& block, Matrix& buffer, Index rows, Index cols);
  // Adds actual volume and transfer counters to the stage totals.
  void report(DlpnoTriplesTiming& timing) const;

 private:
  ScratchLayout layout_, generations_;
  size_t chunk_;
  std::unique_ptr<ScratchDirectory> directory_;
  std::unique_ptr<ScratchVolumes> volumes_, dynamic_;
  std::atomic<size_t> hits_{0}, misses_{0};
};

// A surviving occupied substitution and its virtual-axis permutation.
struct TripleNeighbor {
  size_t index;
  TripleKey order;
  double fock;
};

// Retained only for the coupled solve. The last two blocks alternate roles.
struct TripleState {
  TripleBlock w, v, amplitudes[2];
  std::vector<TripleNeighbor> accesses;  // Populated only for disk T3.
};

struct TriplesPlan {
  int workers;
  size_t eri_bytes, ri_rows, tile, bytes, disk_bytes, persistent, hot_bytes;
  bool spill_t, reuse;
  size_t iteration_bytes = 0;  // Excludes transient transformation panels.
};

// Returns the packed integral size for a tile of a given triple.
size_t integral_bytes(size_t rank, size_t neighbors, size_t width);

// Bounds the peak payload using actual TNO ranks. Tries smaller four-center tiles
// at fixed concurrency before switching storage. Requires at least one triple.
TriplesPlan plan_triples(const AoIntegrals& ao, const DlpnoCcsdOptions& options,
                         const std::vector<Triple>& triples, size_t base, CorrelationIntegrals& fit,
                         bool coupled);

// Evaluates the closed-shell spin sum over all ordered virtual indices for
// one sorted occupied triple. V includes the disconnected terms.
double triple_energy(const TripleKey& key, const Matrix& t, const Matrix& v);

// Reusable per-worker packed PAO and half-transformed panels. The plan
// bounds both vectors by the largest domain and the auxiliary row tile.
struct RiPanels {
  size_t rows = 1;
  std::vector<double> packed, half;
};

// Returns (ia|jm,jb,bd) from symmetric three-center rows and a rectangular
// metric factor. The caller owns the scratch panels and sets a positive tile size.
Matrix project_ri(const Triple& p, const std::vector<OrbitalBlock>& cache,
                  const Matrix& whitening, RiPanels& panels);

// Forms the local connected and full numerators and the T0 energy. When
// state is supplied, saves both numerators and the starting amplitudes.
void build_triple(Triple& p, const PairGraph& graph, const DlpnoCcsdResult& cc,
                  const Matrix& occupied, const Matrix& virtuals, const AoPairSource* source,
                  const std::vector<OrbitalBlock>& cache, const Matrix& whitening,
                  TriplesProfile& profile, RiPanels& panels, Index tile, TripleStore& store,
                  bool reuse, TripleState* state);

// Marks the leading absolute contributions through 90% as strong. Input
// must be lexicographic. An all-zero list remains entirely strong.
void classify_triples(std::vector<Triple>& triples, DlpnoTriplesSpace& space);

// Evaluates one raw Jacobi equation using the matching generation of t and
// the other blocks in the sorted triple list. Missing neighbors contribute zero.
Matrix triple_residual(size_t z, const Matrix& fock, const std::vector<Triple>& triples,
                       const std::vector<TripleState>& state, TripleStore& store, int current,
                       const Matrix& t, double cutoff,
                       const LocalOverlaps& overlaps = LocalOverlaps(0));

// Iterates from generation zero and records diagnostics at the last evaluated
// amplitudes. Requires nonempty, sorted triples and their matching states.
void iterate_triples(const std::vector<Triple>& triples, std::vector<TripleState>& state,
                     TripleStore& store, int workers, const DlpnoCcsdTOptions& options,
                     DlpnoCcsdTResult& result, const ProgressCallback& progress,
                     size_t memory = 0, size_t disk = 0, size_t overlap_budget = 0);

}  // namespace tscf::detail
