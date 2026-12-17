// Bounded overlaps between fixed local orbital spaces during amplitude sweeps.
#pragma once

#include "common/array_size.hpp"
#include "tscf/integrals.hpp"

#include <algorithm>
#include <map>

namespace tscf::detail {

// Populate serially before the first sweep. Parallel readers use their own
// scratch for missing edges and reverse orientations.
class LocalOverlaps {
 public:
  // Limit optional storage even when the caller supplies an unlimited budget.
  explicit LocalOverlaps(size_t spare) : limit_(std::min<size_t>(spare, 64 * 1024 * 1024)) {}

  // Retains one orientation of an edge if the matrix and map node fit.
  void add(size_t i, size_t j, const Matrix& a, const Matrix& b) {
    const auto cost = checked_sum(128, matrix_bytes(a.cols(), b.cols()));
    if (cost > limit_ - used_) return;
    const auto key = std::minmax(i, j);
    if (edges_.count(key)) return;
    if (i <= j) edges_.emplace(key, a.transpose() * b);
    else edges_.emplace(key, b.transpose() * a);
    used_ += cost;
  }

  // Returns aᵀb for the same coefficient sets used at insertion. The returned
  // reference borrows either the cache or the caller's temporary matrix.
  const Matrix& get(size_t i, size_t j, const Matrix& a, const Matrix& b, Matrix& tmp) const {
    const auto it = edges_.find(std::minmax(i, j));
    if (it == edges_.end()) tmp.noalias() = a.transpose() * b;
    else if (i <= j) return it->second;
    else tmp = it->second.transpose();
    return tmp;
  }

  // Returns the charged payload including node allowances.
  size_t bytes() const { return used_; }

 private:
  size_t limit_, used_ = 0;
  std::map<std::pair<size_t, size_t>, Matrix> edges_;
};

}  // namespace tscf::detail
