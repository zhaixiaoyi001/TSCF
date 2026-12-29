// Domain-aware correlation integrals. Conventional jobs retain no fitting
// data. RI jobs own the auxiliary shells and one active metric factorization.
#pragma once

#include "tscf/ri.hpp"

namespace tscf {

struct DlpnoMp2Options;
namespace detail { class RiIntegrals; }

class CorrelationIntegrals {
 public:
  // Borrows AO data for this object's lifetime. Reports resolved atom
  // assignments synchronously. Throws for invalid or unavailable bases.
  CorrelationIntegrals(const AoIntegrals& ao, const CorrelationIntegralOptions& options,
                       const ProgressCallback& progress = {});
  // Releases all fitting data.
  ~CorrelationIntegrals();

  // Builds the full Coulomb metric and packed AO three-center cache for a
  // local RI job. Requires a full domain. Throws if the budget is insufficient.
  void cache_ao(int workers, std::size_t available, DlpnoTiming& timing);
  // Uses the local storage policy and scratch root. May stream packed rows.
  void cache_ao(int workers, std::size_t available, DlpnoTiming& timing,
                const DlpnoMp2Options& options, bool triples,
                const ProgressCallback& progress = {}, std::size_t retained = 0);
  // Drops optional hot blocks or migrates resident rows under Auto.
  // For a migration, report the live footprint (including the current cache).
  bool shrink_ao(const ProgressCallback& progress = {}, std::size_t live_bytes = 0);
  // Assigns surplus workspace to the packed row cache, returning bytes added.
  std::size_t grow_ao(std::size_t surplus);
  // Returns the exact footprint after one automatic RAM-to-disk migration.
  // This is a read-only estimate; other states return the current footprint.
  std::size_t migrated_ao_cache_bytes() const;
  // Returns the footprint after all legal shrink_ao steps, without I/O.
  // Disk-backed rows need at least one row in their read cache.
  std::size_t minimum_ao_cache_bytes() const;
  // Reports cumulative packed-row traffic and current residency.
  DlpnoStorageStats ao_stats() const;
  // Discards a completed atom during the final projection.
  void release_atom(Eigen::Index atom);
  // Returns individually releasable in-memory payload for one atom.
  std::size_t atom_bytes(Eigen::Index atom) const;
  // Releases packed AO rows after projection, retaining the full metric.
  void release_ao();
  // Returns current dense cache storage, excluding the active local factor.
  std::size_t cache_bytes() const;
  // Transfers the local whitening matrix in selected shell order. Throws
  // before factor(). A subsequent factors() call requires a new factor().
  Matrix take_factor();
  // Selects distinct zero-based fitting atoms in increasing order, or all
  // atoms for an empty list. Returns the domain dimension (zero if non-RI).
  std::size_t select(const std::vector<Eigen::Index>& atoms = {});
  // Returns the number of selected fitting shells, or zero without RI.
  std::size_t shell_count() const;
  // Computes the selected two-center Coulomb block in shell order.
  Matrix metric(int workers) const;
  // Computes raw three-center integrals with occupied-major (i,a) columns.
  Matrix three_center(const Matrix& occupied, const Matrix& virtuals, int workers) const;
  // Factors the selected metric on demand. Reuses it until the domain changes.
  FitMetric factor(int workers, const ProgressCallback& progress = {});
  // Returns whitened three-center factors after factor(), in three_center order.
  Matrix factors(const Matrix& occupied, const Matrix& virtuals, int workers) const;
  // Applies the current domain's whitening to raw three-center rows in
  // selected shell order. Supports concurrent reads of the same factor.
  Matrix whiten(const Eigen::Ref<const Matrix>& raw) const;
  // Returns the same layout as transform_ovov. RI uses at most width virtuals
  // per factor block, or reuses caller-owned full factors if supplied.
  std::vector<double> ovov(const Matrix& occupied, const Matrix& virtuals,
                           Eigen::Index first, Eigen::Index width, int workers,
                           const Matrix* cached = nullptr) const;
  // Returns only requested (ia|jb) blocks in a shared virtual domain.
  // Pairs index occupied columns and use zero-based indices. An RI domain
  // must already be factored. Workers share one ket transform per distinct j.
  // A positive tile width bounds temporary storage along the virtual axis.
  // cache_bytes permits extra storage for four-center integrals or RI factor tiles.
  using Pair = std::pair<Eigen::Index, Eigen::Index>;
  std::vector<Matrix> pair_blocks(const Matrix& occupied, const Matrix& virtuals,
                                  const std::vector<Pair>& pairs, int workers,
                                  Eigen::Index tile_width = 0,
                                  std::size_t cache_bytes = 0) const;
  // Estimates metric and per-worker transformation payload, excluding MO factors.
  std::size_t fit_bytes(int workers) const;

 private:
  const AoIntegrals& ao_;
  std::unique_ptr<detail::RiIntegrals> fit_;
};

}  // namespace tscf
