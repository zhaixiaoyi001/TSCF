// Dynamic scheduling for independent tasks of unequal cost. The caller
// retains control of worker-private scratch storage and reduction order.
#pragma once

#include "execution.hpp"

#include <atomic>

namespace tscf::detail {

// Calls work(worker, next) once per worker. Call next() on that worker until
// it returns an index >= count. Each smaller index is issued exactly once.
// parallel_do handles nested calls, backend limits and worker exceptions.
template<class Work>
void parallel_queue(std::size_t count, int threads, Work&& work) {
  if (!count) return;
  std::atomic<std::size_t> cursor{0};
  parallel_do(std::min<std::size_t>(count, threads), [&](int worker, int team) {
    std::size_t local = 0;
    work(worker, [&] {
      // Only index allocation is shared. Results are consumed after the join.
      return team == 1 ? local++ : cursor.fetch_add(1, std::memory_order_relaxed);
    });
  });
}

// Calls work(index, worker) for each index in [0, count) in unspecified order.
// Write disjoint outputs by index and perform ordered reductions on the caller.
template<class Work>
void parallel_dynamic(std::size_t count, int threads, Work&& work) {
  parallel_queue(count, threads, [&](int worker, auto next) {
    for (auto i = next(); i < count; i = next()) work(i, worker);
  });
}

}  // namespace tscf::detail
