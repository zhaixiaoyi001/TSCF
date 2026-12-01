#pragma once

#include "ccsd_scratch.hpp"
#include "tscf/ccsd.hpp"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace tscf::detail {

struct CcsdStorageLimits {
  std::size_t block_bytes = ccsd_io_block_bytes;
  std::size_t volume_bytes = ccsd_volume_bytes;
};

struct VirtualIntegralBlock {
  std::size_t begin;
  std::size_t end;
  ScratchBlock location;
};

// Spatial MO pairs are grouped as OO, OV, VV. Pairs within OO and VV
// are triangular, and the VV-by-VV block is triangular in pair space.
class CcsdIntegrals {
 public:
  CcsdIntegrals(std::size_t occupied, std::size_t virtuals);
  CcsdIntegrals(std::size_t occupied, std::size_t virtuals,
                std::vector<VirtualIntegralBlock> virtual_blocks,
                std::unique_ptr<ScratchDirectory> scratch, bool disk_virtuals);

  double mixed(std::size_t p, std::size_t q, std::size_t r, std::size_t s) const {
    auto first = pair_index(p, q);
    auto second = pair_index(r, s);
    if (first > second) std::swap(first, second);
    return mixed_values_[mixed_offsets_[first] + second - first];
  }
  void set_pair_row(std::size_t pair, const double* values);
  void write_virtual_block(const VirtualIntegralBlock& block, const double* values);
  const double* read_virtual_block(const VirtualIntegralBlock& block, double* buffer);
  const auto& virtual_blocks() const { return virtual_blocks_; }
  std::size_t virtual_read_buffer_size() const;
  ScratchIo virtual_io() const;
  const ScratchDirectory* scratch_directory() const { return scratch_.get(); }
  void release_half_transform_directory();
  void release_virtual_storage();

 private:
  std::size_t pair_index(std::size_t p, std::size_t q) const {
    if (p > q) std::swap(p, q);
    if (q < occupied_) return q * (q + 1) / 2 + p;
    if (p < occupied_) return occupied_ * (occupied_ + 1) / 2 + p * virtuals_ + q - occupied_;
    q -= occupied_;
    return mixed_offsets_.size() - 1 + q * (q + 1) / 2 + p - occupied_;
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

CcsdIntegrals make_ccsd_integrals(const AoIntegrals& integrals, const Matrix& coefficients,
                                  std::size_t occupied, const CcsdOptions& options,
                                  std::size_t iteration_workspace, std::size_t triples_workspace,
                                  CcsdStorageLimits limits, const ProgressCallback& progress);

CcsdResult run_ccsd_with_storage(const AoIntegrals& integrals, const RhfResult& reference,
                                 const CcsdOptions& options, const ProgressCallback& progress,
                                 CcsdStorageLimits limits);
CcsdTResult run_ccsd_t_with_storage(const AoIntegrals& integrals, const RhfResult& reference,
                                    const CcsdOptions& options, const ProgressCallback& progress,
                                    CcsdStorageLimits limits);

void ccsd_update_amplitudes(const Matrix& fock, const Matrix& t1, const Matrix& t2,
                            CcsdIntegrals& integrals, Matrix& next_t1, Matrix& next_t2);

}  // namespace tscf::detail
