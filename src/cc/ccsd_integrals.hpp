// Active-space integral blocks and storage-aware entry points
// for closed-shell CCSD.
#pragma once

#include "common/scratch.hpp"
#include "tscf/ccsd.hpp"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace tscf::detail {

// Sets the target I/O block size and the maximum size of a volume in bytes.
struct CcsdStorageLimits {
  std::size_t block_bytes = scratch_io_block_bytes;
  std::size_t volume_bytes = scratch_volume_bytes;
};

// Locates a half-open range of virtual-pair rows in the
// packed (VV|VV) triangle.
struct VirtualIntegralBlock {
  std::size_t begin;
  std::size_t end;
  ScratchBlock location;
};

// Locates a half-open MO-pair column range in the half transform.
struct HalfTransformBlock {
  std::size_t begin;
  std::size_t end;
  ScratchBlock location;
};

// Amplitude iteration memory before integral storage and the requested team
// limit. The serial estimate already includes one worker's scratch space.
// With more than one worker the additional per-worker estimate is positive.
struct CcsdIterationWorkspace {
  std::size_t serial_bytes;
  std::size_t extra_worker_bytes;
  int max_workers;
};

// Owns buffer dimensions and scratch layouts for both transform passes.
struct CcsdIntegralStorage {
  bool disk_half;
  bool disk_virtuals;
  std::size_t ao_panel_rows;
  std::size_t peak_disk_bytes = 0;
  std::size_t max_half_block_bytes = 0;
  std::size_t max_virtual_block_bytes = 0;
  std::size_t peak_workspace_bytes = 0;
  double planning_seconds = 0.0;
  ScratchLayout half_layout;
  ScratchLayout virtual_layout;
  std::vector<HalfTransformBlock> half_blocks;
  std::vector<VirtualIntegralBlock> virtual_blocks;
  int iteration_workers = 1;
  std::size_t eri_bytes = 0;

  // Returns the bytes occupied by the plan's block and volume vectors.
  std::size_t metadata_bytes() const;
};

// Spatial MO pairs are grouped as OO, OV, VV. Pairs within OO and VV
// are triangular, and the VV-by-VV block is triangular in pair space.
// The object owns all integral storage, including its
// optional scratch directory.
class CcsdIntegrals {
 public:
  // Allocates zero-initialized integral storage entirely in memory.
  CcsdIntegrals(std::size_t occupied, std::size_t virtuals);
  // Takes ownership of the virtual block layout and scratch directory. A valid
  // scratch directory is required when `disk_virtuals` is true.
  CcsdIntegrals(std::size_t occupied, std::size_t virtuals,
                std::vector<VirtualIntegralBlock> virtual_blocks,
                std::unique_ptr<ScratchDirectory> scratch, bool disk_virtuals);

  // Returns (pq|rs) for active MO indices when at least one index is occupied.
  double mixed(std::size_t p, std::size_t q, std::size_t r, std::size_t s) const {
    auto first = pair_index(p, q);
    auto second = pair_index(r, s);
    if (first > second) std::swap(first, second);
    return mixed_values_[mixed_offsets_[first] + second - first];
  }
  // Returns (i a|b c) using an occupied index i and zero-based virtual
  // indices a, b, and c. An OV pair precedes every VV pair in storage.
  double ovvv(std::size_t i, std::size_t a, std::size_t b, std::size_t c) const {
    const auto first = occupied_virtual_pair(i, a);
    if (b > c) std::swap(b, c);
    const auto second = virtual_pair(b, c);
    return mixed_values_[mixed_offsets_[first] + second - first];
  }
  // Copies the symmetry-unique part of a full MO-pair row into memory.
  // A VV row requires in-memory virtual storage.
  void set_pair_row(std::size_t pair, const double* values);
  // Writes a full packed virtual block to disk from `values`. Requires an
  // enabled disk store and a block from its layout.
  void write_virtual_block(const VirtualIntegralBlock& block, const double* values);
  // Returns a view of the packed block in memory or fills and returns `buffer`
  // for disk storage. Disk reads require a buffer of at least
  // virtual_read_buffer_size() doubles. The in-memory view is valid until
  // the virtual storage is released or destroyed.
  const double* read_virtual_block(const VirtualIntegralBlock& block, double* buffer);
  // Returns the block layout used to traverse the virtual-pair triangle.
  const auto& virtual_blocks() const { return virtual_blocks_; }
  // Returns the largest disk block in doubles, or zero for in-memory storage.
  std::size_t virtual_read_buffer_size() const;
  // Returns cumulative virtual-block I/O statistics, or zeros for RAM storage.
  ScratchIo virtual_io() const;
  // Borrows the owned scratch directory if one was needed.
  const ScratchDirectory* scratch_directory() const { return scratch_.get(); }
  // Removes scratch after the half transform if virtual blocks are in memory.
  void release_half_transform_directory();
  // Frees virtual-pair storage and remaining scratch,
  // retaining mixed integrals.
  void release_virtual_storage();
  // Returns the bytes owned by the mixed values and their row offsets.
  std::size_t mixed_storage_bytes() const;

 private:
  // Maps a pair of active indices to its OO, OV, or VV slot.
  std::size_t pair_index(std::size_t p, std::size_t q) const {
    if (p > q) std::swap(p, q);
    if (q < occupied_) return q * (q + 1) / 2 + p;
    if (p < occupied_) return occupied_virtual_pair(p, q - occupied_);
    return virtual_pair(p - occupied_, q - occupied_);
  }

  // Maps an occupied index and a zero-based virtual index to an OV slot.
  std::size_t occupied_virtual_pair(std::size_t i, std::size_t a) const {
    return occupied_ * (occupied_ + 1) / 2 + i * virtuals_ + a;
  }

  // Maps zero-based virtual indices b <= c to their packed VV slot.
  std::size_t virtual_pair(std::size_t b, std::size_t c) const {
    return mixed_offsets_.size() - 1 + c * (c + 1) / 2 + b;
  }

  std::size_t occupied_;
  std::size_t virtuals_;
  std::vector<std::size_t> mixed_offsets_;
  std::vector<double> mixed_values_;
  std::vector<VirtualIntegralBlock> virtual_blocks_;
  std::vector<double> virtual_values_;
  std::unique_ptr<ScratchDirectory> scratch_;
  std::unique_ptr<ScratchVolumes> virtual_files_;
};

// Plans integral and solver storage for occupied-first active orbitals.
// Reserves iteration workers before choosing the integral layout.
// Throws when the working set or a required scratch row cannot fit.
CcsdIntegralStorage plan_ccsd_integrals(const AoIntegrals& integrals, std::size_t active,
                                       std::size_t occupied, std::size_t memory,
                                       CcsdIterationWorkspace iteration, std::size_t triples_workspace,
                                       CcsdStorageLimits limits, bool estimate_memory);

// Transforms occupied-first active coefficients using their matching plan.
// Spills eligible blocks to scratch as planned and throws for I/O failures.
CcsdIntegrals make_ccsd_integrals(const AoIntegrals& integrals, const Matrix& coefficients,
                                  std::size_t occupied, const CcsdOptions& options,
                                  CcsdIntegralStorage storage, const ProgressCallback& progress);

// Runs the CCSD driver with explicit block and volume limits.
CcsdResult run_ccsd_with_storage(const AoIntegrals& integrals, const RhfResult& reference,
                                 const CcsdOptions& options, const ProgressCallback& progress,
                                 CcsdStorageLimits limits);
// Runs the CCSD(T) driver with explicit block and volume limits.
CcsdTResult run_ccsd_t_with_storage(const AoIntegrals& integrals, const RhfResult& reference,
                                    const CcsdOptions& options, const ProgressCallback& progress,
                                    CcsdStorageLimits limits);

// Overwrites the trial singles and doubles with one CCSD fixed-point update.
// The Fock matrix, integrals, and current amplitudes share the active MO order.
// The update can read virtual integral blocks from disk and run independent
// contractions on up to `threads` workers.
void ccsd_update_amplitudes(const Matrix& fock, const Matrix& t1, const Matrix& t2,
                            CcsdIntegrals& integrals, Matrix& next_t1, Matrix& next_t2,
                            int threads = 1);

}  // namespace tscf::detail
