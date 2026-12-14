/*
 *  By Xiaoyi Zhai, code for ao2mo integral transformation.
 */

// Produces screened AO pair matrices and transforms the MP2 (ia|jb) blocks.

#include "ao2mo.hpp"

#include "common/array_size.hpp"
#include "runtime/execution.hpp"

#include <libint2.hpp>

#if !LIBINT2_CONSTEXPR_STATICS
#include <libint2/statics_definition.h>
#endif

#include <algorithm>
#include <stdexcept>

namespace tscf::detail {
namespace {

constexpr double schwarz_threshold = 1e-12;

}  // namespace

AoPairCounts ao_pair_counts(const libint2::BasisSet& basis) {
  std::size_t largest = 0;
  std::size_t second_largest = 0;
  for (const auto& shell : basis) {
    const auto size = shell.size();
    if (size >= largest) {
      second_largest = largest;
      largest = size;
    } else {
      second_largest = std::max(second_largest, size);
    }
  }
  // A diagonal shell pair is triangular. A pair of distinct shells is full.
  return {triangular_size(basis.size()), triangular_size(basis.nbf()),
          std::max(triangular_size(largest), checked_product(largest, second_largest))};
}

AoPairSource::AoPairSource(const AoIntegrals& integrals)
    : basis_(integrals.basis()), shell2bf_(basis_.shell2bf()) {
  const auto& schwarz = integrals.schwarz_bounds();
  shell_pairs_.reserve(triangular_size(basis_.size()));
  ao_pairs_.reserve(triangular_size(basis_.nbf()));
  for (std::size_t first = 0; first < basis_.size(); ++first) {
    for (std::size_t second = 0; second <= first; ++second) {
      const auto begin = ao_pairs_.size();
      for (std::size_t f1 = 0; f1 < basis_[first].size(); ++f1) {
        const auto count2 = first == second ? f1 + 1 : basis_[second].size();
        for (std::size_t f2 = 0; f2 < count2; ++f2)
          ao_pairs_.push_back({shell2bf_[first] + f1, shell2bf_[second] + f2});
      }
      const auto count = ao_pairs_.size() - begin;
      shell_pairs_.push_back({first, second, begin, count, schwarz(first, second)});
    }
  }
  // Keep bra rows in AO order and sort ket pairs so screening selects a prefix.
  ket_pairs_ = shell_pairs_;
  std::sort(ket_pairs_.begin(), ket_pairs_.end(),
            [](const AoShellPair& a, const AoShellPair& b) { return a.bound > b.bound; });
}

libint2::Engine AoPairSource::make_engine() const {
  return libint2::Engine(libint2::Operator::coulomb, basis_.max_nprim(), basis_.max_l(), 0);
}

std::vector<Matrix> AoPairSource::ket_matrices(const AoShellPair& bra,
                                              libint2::Engine& engine) const {
  const auto ket_end = std::partition_point(
      ket_pairs_.cbegin(), ket_pairs_.cend(), [&bra](const AoShellPair& ket) {
        return bra.bound * ket.bound >= schwarz_threshold;
      });
  if (ket_end == ket_pairs_.cbegin()) return {};

  const auto n_ao = basis_.nbf();
  const auto n1 = basis_[bra.first].size();
  const auto n2 = basis_[bra.second].size();
  std::vector<Matrix> matrices;
  matrices.reserve(bra.count);
  for (std::size_t pair = 0; pair < bra.count; ++pair)
    matrices.emplace_back(Matrix::Zero(n_ao, n_ao));

  const auto& buffers = engine.results();
  for (auto ket = ket_pairs_.cbegin(); ket != ket_end; ++ket) {
    const auto n3 = basis_[ket->first].size();
    const auto n4 = basis_[ket->second].size();
    const auto bf3 = shell2bf_[ket->first];
    const auto bf4 = shell2bf_[ket->second];

    engine.compute2<libint2::Operator::coulomb, libint2::BraKet::xx_xx, 0>(
        basis_[bra.first], basis_[bra.second], basis_[ket->first], basis_[ket->second]);
    const auto* values = buffers[0];
    if (values == nullptr) continue;

    std::size_t f12 = 0;
    for (std::size_t f1 = 0; f1 < n1; ++f1) {
      const auto n2_lower = bra.first == bra.second ? f1 + 1 : n2;
      for (std::size_t f2 = 0; f2 < n2_lower; ++f2, ++f12) {
        const auto* block = values + (f1 * n2 + f2) * n3 * n4;
        for (std::size_t f3 = 0; f3 < n3; ++f3) {
          const auto n4_lower = ket->first == ket->second ? f3 + 1 : n4;
          std::copy_n(block + f3 * n4, n4_lower, &matrices[f12](bf3 + f3, bf4));
        }
      }
    }
  }
  return matrices;
}

std::size_t ovov_workspace_bytes(const AoIntegrals& integrals, std::size_t occupied,
                                 std::size_t virtuals, std::size_t width, int workers) {
  const auto& basis = integrals.basis();
  const auto pairs = ao_pair_counts(basis);
  const std::size_t ao = basis.nbf();
  const std::size_t threads = workers ? workers : integrals.threads();
  const auto ao_square = matrix_bytes(ao, ao);
  const auto batch_pairs = checked_product(occupied, width);
  const auto metadata = checked_sum(array_bytes<AoPair>(pairs.ao_pairs), checked_sum(
      array_bytes<AoShellPair>(checked_product(2, pairs.shell_pairs)),
      array_bytes<std::size_t>(basis.size())));
  const auto half = matrix_bytes(pairs.ao_pairs, batch_pairs);
  const auto ket_worker = checked_sum(checked_product(pairs.max_shell_pairs, ao_square),
      checked_sum(matrix_bytes(ao, std::min(occupied, width)),
                  array_bytes<double>(batch_pairs)));
  const auto ket = checked_sum(half,
      checked_product(std::min(threads, pairs.shell_pairs), ket_worker));
  const auto bra_worker = checked_sum(ao_square,
      checked_sum(matrix_bytes(ao, std::min(occupied, virtuals)), matrix_bytes(occupied, virtuals)));
  const auto output = matrix_bytes(checked_product(occupied, virtuals), batch_pairs);
  const auto bra = checked_sum(checked_sum(half, output),
      checked_product(std::min(threads, batch_pairs), bra_worker));
  return checked_sum(metadata, std::max(ket, bra));
}

Matrix AoPairSource::half_transform(const Matrix& occupied,
                                    const Eigen::Ref<const Matrix>& virtuals, int workers) const {
  Matrix half = Matrix::Zero(ao_pairs_.size(), checked_product(occupied.cols(), virtuals.cols()));
  parallel_do(workers, [&](int id, int team) {
    if (static_cast<size_t>(id) >= shell_pairs_.size()) return;
    auto engine = make_engine();
    for (size_t s = id; s < shell_pairs_.size(); s += team) {
      const auto& bra = shell_pairs_[s];
      const auto blocks = ket_matrices(bra, engine);
      for (size_t b = 0; b < blocks.size(); ++b)
        Eigen::Map<Matrix>(half.row(bra.begin + b).data(), occupied.cols(), virtuals.cols()) =
            transform_ao_pair(blocks[b], occupied, virtuals);
    }
  });
  return half;
}

// Contract the symmetric AO matrix with the smaller coefficient matrix first.
Matrix transform_ao_pair(const Matrix& integrals, const Matrix& left_coefficients,
                         const Eigen::Ref<const Matrix>& right_coefficients) {
  const auto symmetric = integrals.selfadjointView<Eigen::Lower>();
  if (left_coefficients.cols() <= right_coefficients.cols()) {
    const Matrix left = symmetric * left_coefficients;
    return left.transpose() * right_coefficients;
  }
  const Matrix right = symmetric * right_coefficients;
  return left_coefficients.transpose() * right;
}

}  // namespace tscf::detail

namespace tscf {

std::vector<double> transform_ovov(const AoIntegrals& integrals, const Matrix& C_occ,
                                   const Matrix& C_virt) {
  return transform_ovov(integrals, C_occ, C_virt, 0, C_virt.cols());
}

std::vector<double> transform_ovov(const AoIntegrals& integrals, const Matrix& C_occ,
                                   const Matrix& C_virt, Eigen::Index first_virtual,
                                   Eigen::Index width) {
  const auto n_ao = integrals.overlap().rows();
  if (C_occ.rows() != n_ao || C_virt.rows() != n_ao ||
      !C_occ.allFinite() || !C_virt.allFinite())
    throw std::invalid_argument("AO-to-MO coefficients must be finite and match the AO basis");
  if (first_virtual < 0 || first_virtual > C_virt.cols() ||
      width < 0 || width > C_virt.cols() - first_virtual)
    throw std::invalid_argument("AO-to-MO virtual batch is outside the orbital space");

  const auto ov = detail::checked_product(C_occ.cols(), C_virt.cols());
  const auto o_batch = detail::checked_product(C_occ.cols(), width);
  if (ov == 0 || o_batch == 0) return {};
  const auto threads = integrals.threads();
  const detail::ScopedThreads scope(threads);
  const detail::AoPairSource source(integrals);
  const auto& pairs = source.ao_pairs();
  const auto half_mo = source.half_transform(C_occ, C_virt.middleCols(first_virtual, width), threads);

  // Reassemble the AO bra triangle for each (jb) and transform it to all (ia).
  std::vector<double> mo_ints(detail::checked_product(ov, o_batch));
  detail::parallel_do(threads, [&](int id, int team) {
    if (static_cast<std::size_t>(id) >= o_batch) return;
    Matrix ao_pair(n_ao, n_ao);
    for (std::size_t jb = id; jb < o_batch; jb += team) {
      for (std::size_t pair = 0; pair < pairs.size(); ++pair)
        ao_pair(pairs[pair].first, pairs[pair].second) = half_mo(pair, jb);
      const auto transformed = detail::transform_ao_pair(ao_pair, C_occ, C_virt);
      for (std::size_t ia = 0; ia < ov; ++ia)
        mo_ints[ia * o_batch + jb] = transformed.data()[ia];
    }
  });
  return mo_ints;
}

}  // namespace tscf
