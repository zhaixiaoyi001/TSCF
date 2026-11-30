#pragma once

#include "integral_kernels.hpp"

#include <cstddef>
#include <vector>

namespace tscf::detail {

struct AoPair {
  std::size_t first;
  std::size_t second;
};

struct AoShellPair {
  std::size_t first;
  std::size_t second;
  std::size_t begin;
  std::size_t count;
  double bound;
};

// Generates symmetric AO matrices for the ket, with one matrix per
// unique AO function pair in a bra shell pair.
class AoPairSource {
 public:
  explicit AoPairSource(const AoIntegrals& integrals);

  const auto& shell_pairs() const { return shell_pairs_; }
  const auto& ao_pairs() const { return ao_pairs_; }
  std::size_t max_shell_pairs() const { return max_shell_pairs_; }
  libint2::Engine make_engine() const;
  std::vector<Matrix> ket_matrices(const AoShellPair& bra, libint2::Engine& engine) const;

 private:
  const BasisSet& basis_;
  std::vector<std::size_t> shell2bf_;
  std::vector<AoShellPair> shell_pairs_;
  std::vector<AoShellPair> ket_pairs_;
  std::vector<AoPair> ao_pairs_;
  std::size_t max_shell_pairs_ = 0;
};

Matrix transform_ao_pair(const Matrix& integrals, const Matrix& left_coefficients,
                         const Eigen::Ref<const Matrix>& right_coefficients);

}  // namespace tscf::detail
