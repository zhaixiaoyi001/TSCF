// Unique occupied pairs in a common orthonormal virtual coordinate system.
#pragma once

#include "tscf/dlpno.hpp"
#include "common/array_size.hpp"

namespace tscf::detail {

struct PnoPair {
  Eigen::Index i, j;
  Matrix coefficients;  // Common virtual rows, semicanonical PNO columns.
  Matrix integrals, denominators, initial;
  Eigen::VectorXd occupations;  // Full spectrum in descending order.
  CcSinglesSpace singles;
  std::optional<CcPairSpace> semicanonical_cc;
  double before = 0, after = 0;
  std::vector<Eigen::Index> paos, fitting_atoms;  // Only for CC reconstruction.
  bool weak = false, fixed = false;  // Fixed weak pairs still couple to neighbors.
  bool screened = false;  // Keep the integral frame only.
  Eigen::Index offset = 0;  // First element in packed row-major amplitudes.
};

// Returns the unique slot for either orientation of an active occupied pair.
inline std::size_t pair_slot(Eigen::Index i, Eigen::Index j) {
  return triangular_size(std::max(i, j)) + std::min(i, j);
}

// Returns the spin-adapted pair density. Set repeated to normalize a CC
// diagonal pair once. Standalone MP2 uses both orientations for every pair.
Matrix pair_density(const Matrix& t, bool repeated);

// Contracts one ordered pair's integrals with its spin-adapted amplitudes.
double pair_energy(const Matrix& k, const Eigen::Ref<const Matrix>& t);

// Computes one ordered semicanonical energy without constructing PNOs.
double semicanonical_energy(const Matrix& k, const Eigen::VectorXd& energies,
                            double occupied_sum, double threshold);

// Builds one pair from a square (ia|jb) block in the supplied virtual
// eigenbasis. Requires i <= j and the sum of the two diagonal occupied terms.
PnoPair build_pno_pair(Eigen::Index i, Eigen::Index j, const Matrix& k,
                       const Eigen::VectorXd& energies, double occupied_sum,
                       const DlpnoMp2Options& options);

// Rebuilds the CC space from the converged amplitudes in p.initial. Returns
// the projected pair with semicanonical virtual energies in the new basis.
// Optionally transfers the occupation spectrum in decreasing order.
CcPairSpace rebuild_cc(const PnoPair& p, double occupied_sum, const DlpnoMp2Options& options,
                       Eigen::VectorXd* occupations = nullptr);

// Converts a semicanonical MP2 pair into a CC input in common virtual coordinates.
CcPairSpace cc_pair_space(PnoPair p, const Matrix& virtuals, double occupied_sum);

// Projects a neighbor's matrix into target columns, transposing the amplitudes
// for a reversed occupied pair. Both coefficient sets share orthonormal rows.
Matrix project_pair(const Matrix& target, const Matrix& source,
                    const Eigen::Ref<const Matrix>& amplitudes, bool reverse);

class LocalOverlaps;

// Caches the nonzero couplings of nonfixed targets within the supplied budget.
void cache_pair_overlaps(LocalOverlaps& overlaps, const std::vector<PnoPair>& pairs,
                         const Matrix& fock);

// Packs and consumes initial amplitudes, then updates the result and projection
// timing. Missing neighbors contribute zero. Successful CC preparation
// returns the converged amplitudes in each pair's initial field.
void iterate_pairs(std::vector<PnoPair>& pairs, const Matrix& fock, int threads,
                   const DlpnoMp2Options& options, const ProgressCallback& progress,
                   DlpnoMp2Result& result, DlpnoTiming& timing, size_t memory, size_t disk,
                   const LocalOverlaps& overlaps);

}  // namespace tscf::detail
