// Shell-pair integral generation and AO-to-MO contractions shared by
// MP2 and CCSD.
#pragma once

#include "tscf/integrals.hpp"

#include <cstddef>
#include <vector>

namespace libint2 {
class Engine;
}

namespace tscf::detail {

// Estimates the larger of ket and bra transform storage, including the
// output batch but excluding the input coefficients and integral engines.
std::size_t ovov_workspace_bytes(const AoIntegrals& integrals, std::size_t occupied,
                                 std::size_t virtuals, std::size_t width, int workers = 0);

// A pair of basis function indices.
struct AoPair {
  std::size_t first;
  std::size_t second;
};

// A shell pair, its span in the AO-pair list, and its Schwarz bound.
struct AoShellPair {
  std::size_t first;
  std::size_t second;
  std::size_t begin;
  std::size_t count;
  double bound;
};

// Dimensions of the pair lists and the largest single-shell-pair AO block.
struct AoPairCounts {
  std::size_t shell_pairs;
  std::size_t ao_pairs;
  std::size_t max_shell_pairs;
};

// Computes pair counts from the basis without allocating any pair lists.
AoPairCounts ao_pair_counts(const libint2::BasisSet& basis);

// Returns the bytes for one packed eightfold-symmetric ERI cache, or zero
// when it would exceed the spare workspace or the per-source size limit.
std::size_t eri_cache_bytes(std::size_t ao, std::size_t spare);

// Generates the lower triangle of a symmetric ket matrix for each unique
// AO pair in the bra shell pair. Borrows the caller's prepared AO basis.
class AoPairSource {
 public:
  // Builds pair lists and borrows the basis. `integrals` must
  // outlive this source.
  explicit AoPairSource(const AoIntegrals& integrals);

  // Builds the optional read-only cache before concurrent use. Returns
  // the number of Libint calls. Zero budget keeps direct generation.
  std::size_t cache_quartets(std::size_t budget, int workers);

  // Releases cached integrals after the last projection, retaining AO indices.
  void release_cache() { std::vector<double>().swap(cache_); }

  // Returns the bra shell pairs in AO-pair storage order.
  const auto& shell_pairs() const { return shell_pairs_; }
  // Returns the unique bra AO pairs, grouped by shell pair.
  const auto& ao_pairs() const { return ao_pairs_; }
  // Returns the packed lower AO triangle by occupied-major ket columns.
  // Evaluates screened shell quartets once per virtual batch.
  Matrix half_transform(const Matrix& occupied, const Eigen::Ref<const Matrix>& virtuals,
                        int workers) const;
  // Creates a Coulomb engine for one worker's shell-quartet evaluations.
  libint2::Engine make_engine() const;
  // Builds the ket matrices for `bra` with a worker-local engine. Returns
  // an empty vector if every shell quartet is screened out by its bound.
  std::vector<Matrix> ket_matrices(const AoShellPair& bra, libint2::Engine& engine) const;

 private:
  const libint2::BasisSet& basis_;
  std::vector<std::size_t> shell2bf_;
  std::vector<AoShellPair> shell_pairs_;
  std::vector<AoShellPair> ket_pairs_;
  std::vector<AoPair> ao_pairs_;
  std::vector<double> cache_;
};

// Estimates worker-private (i,AO|jb) accumulators and final OVOV storage
// for the fused transform, excluding coefficients and integral engines.
std::size_t fused_workspace_bytes(const AoIntegrals& ao, std::size_t occupied,
                                  std::size_t virtuals, std::size_t width);

// Contracts each bra AO pair immediately into occupied rows. Requires
// validated coefficients and a nonempty virtual batch within their range.
std::vector<double> fused_ovov(const AoPairSource& source, const Matrix& occupied,
                               const Matrix& virtuals, Eigen::Index first,
                               Eigen::Index width, int workers);

// Transforms a validated virtual batch using up to cache_bytes extra storage.
std::vector<double> ovov_batch(const AoIntegrals& integrals, const Matrix& occupied,
                               const Matrix& virtuals, Eigen::Index first, Eigen::Index width,
                               std::size_t cache_bytes);

// Contracts the lower triangle of a symmetric AO integral matrix with two
// coefficient matrices. Returns left MO rows and right MO columns.
Matrix transform_ao_pair(const Matrix& integrals, const Matrix& left_coefficients,
                         const Eigen::Ref<const Matrix>& right_coefficients);

}  // namespace tscf::detail
