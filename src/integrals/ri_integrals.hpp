// Shared Coulomb metric and shell contractions for SCF and correlation RI.
#pragma once

#include "tscf/integrals.hpp"
#include <libint2/basis.h>
#include <utility>
#include "packed_rows.hpp"

namespace tscf::detail {

// Owns an auxiliary basis and a single selected fitting domain. The AO data
// must outlive this object. Selecting another domain drops its metric factor.
class RiIntegrals {
 public:
  // Loads canonical per-atom assignments and selects the full domain.
  RiIntegrals(const AoIntegrals& ao, const std::vector<std::string>& names, double cutoff,
              const ProgressCallback& progress);
  // Selects increasing zero-based atom indices (empty means all), returning
  // the number of fitting functions. Throws for invalid indices.
  std::size_t select(const std::vector<Eigen::Index>& atoms = {});
  // Counts selected shells.
  std::size_t shell_count() const { return shells.size(); }
  // Returns the selected (untruncated) metric dimension.
  std::size_t dimension() const { return offsets.back(); }
  // Returns cumulative row boundaries in the currently selected domain.
  const auto& shell_offsets() const { return offsets; }
  // Estimates auxiliary shell and index payload.
  std::size_t shell_bytes() const { return basis_bytes; }
  // Estimates peak correlation metric and transformation workspace.
  std::size_t fit_bytes(int workers) const;
  // Returns the dense two-center Coulomb matrix in selected shell order.
  Matrix metric(int workers) const;
  // Computes and caches the rectangular metric factor, reporting new solves.
  FitMetric factor(int workers, const ProgressCallback& progress);
  // Borrows the factor until a domain change. Empty before factor().
  const Matrix& inverse_root() const { return whitening; }
  // Contracts raw fitting integrals into occupied-major orbital pairs.
  Matrix three_center(const Matrix& occ, const Matrix& virt, int workers) const;
  // Returns raw (P|ij) for [first, first+width) in i*(i+1)/2+j order, i >= j.
  Matrix packed(std::size_t first, std::size_t width, int workers) const;

  // The local correlation driver owns cache construction and release.
  Matrix full_metric, packed_ao;
  bool detailed_profile = false;
  std::unique_ptr<PackedRows> packed_rows;
  // Generates only selected local auxiliary rows, even within a shell.
  Matrix packed_range(std::size_t first, std::size_t width, int workers,
                      std::size_t begin, std::size_t count) const;
  // Lists global auxiliary rows for the selected shells in contraction order.
  std::vector<Eigen::Index> rows() const;
  // Removes the local factor without changing the selected shells.
  Matrix take_factor() { return std::exchange(whitening, Matrix{}); }

 private:
  const AoIntegrals& ao_;
  libint2::BasisSet basis;
  double cutoff;
  std::size_t basis_bytes;
  std::vector<std::vector<long>> atom_shells;
  std::vector<Eigen::Index> shells, offsets;
  Matrix whitening;
  FitMetric info{};
};

}  // namespace tscf::detail
