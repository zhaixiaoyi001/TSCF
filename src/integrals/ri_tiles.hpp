// Reuse of RI metric scratch and occupied-virtual factors across virtual tiles.
#pragma once

#include "common/array_size.hpp"
#include "tscf/correlation_integrals.hpp"

#include <algorithm>

namespace tscf::detail {

// Four square arrays are temporary during metric diagonalization. The
// rectangular whitening matrix is charged separately for its full lifetime.
inline size_t metric_scratch_bytes(size_t q) {
  return checked_product(4, matrix_bytes(q, q));
}

// Borrows one factored domain and its coefficients. Visit right tiles in
// increasing order without changing the domain. A single isolated visit
// may start anywhere, including an unaligned last virtual batch.
class RiTiles {
 public:
  using Index = Eigen::Index;

  // The normal workspace covers two whitened tiles and one raw tile.
  // Optional storage pins the farthest tiles, which are reused most often.
  RiTiles(const CorrelationIntegrals& provider, const Matrix& occ, const Matrix& virt,
          int workers, Index width, size_t spare = 0, size_t rank = 0)
      : provider_(provider), occ_(occ), virt_(virt), workers_(workers), width_(width) {
    if (!spare || !rank) return;
    const size_t tiles = 1 + (virt.cols() - 1) / width;
    if (tiles <= 2) return;
    const auto bytes = checked_sum(sizeof(Matrix), matrix_bytes(rank, checked_product(occ.cols(), width)));
    tail_.resize(std::min(tiles - 2, spare / bytes));
  }

  // Calls consume(first, count, left, right) for the diagonal and all
  // following tiles, and for earlier tiles when a full OVOV slab is needed.
  template<class Consume>
  void visit(Index b, bool full, Consume consume) {
    const Index v = virt_.cols(), nb = std::min(width_, v - b);
    if (!right_.size()) right_ = provider_.factors(occ_, virt_.middleCols(b, nb), workers_);
    if (full) {
      for (Index u = 0; u < b; u += width_) {
        const Index nu = std::min(width_, b - u);
        consume(u, nu, provider_.factors(occ_, virt_.middleCols(u, nu), workers_), right_);
      }
    }
    consume(b, nb, right_, right_);
    if (b + nb == v) return;
    // Visit the adjacent tile last so it becomes the next right factor
    // without keeping an extra tile live during the rest of the sweep.
    const Index last = b + (v - 1 - b) / width_ * width_;
    for (Index u = last; u > b; u -= width_) {
      const Index nu = std::min(width_, v - u);
      const size_t slot = (last - u) / width_;
      Matrix extra;
      auto& left = slot < tail_.size() ? tail_[slot] : extra;
      if (!left.size()) left = provider_.factors(occ_, virt_.middleCols(u, nu), workers_);
      consume(u, nu, left, right_);
      if (u == b + width_) right_ = std::move(left);
    }
  }

  // Returns all (ia|jb) for the next b tile in occupied-major order.
  std::vector<double> ovov(Index b) {
    const Index n = occ_.cols(), v = virt_.cols(), nb = std::min(width_, v - b);
    std::vector<double> out(checked_product(n * v, n * nb));
    Eigen::Map<Matrix> k(out.data(), n * v, n * nb);
    visit(b, true, [&](Index a, Index count, const Matrix& left, const Matrix& right) {
      for (Index i = 0; i < n; ++i)
        k.middleRows(i * v + a, count).noalias() =
            left.middleCols(i * count, count).transpose() * right;
    });
    return out;
  }

 private:
  const CorrelationIntegrals& provider_;
  const Matrix& occ_;
  const Matrix& virt_;
  int workers_;
  Index width_;
  Matrix right_;
  std::vector<Matrix> tail_;
};

}  // namespace tscf::detail
