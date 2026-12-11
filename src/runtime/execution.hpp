// Initializes calculation libraries and controls per-calculation parallelism.
#pragma once

#include <omp.h>

#ifndef _OPENMP
#error "TSCF requires OpenMP"
#endif

#include <algorithm>
#include <cstddef>
#include <exception>
#include <vector>

namespace tscf::detail {

// Initializes Libint once across all calculations in the process.
void initialize_libint();
// Throws std::invalid_argument for a thread count outside [1, 65536].
void validate_threads(int threads);

#ifdef TSCF_EXTERNAL_LAPACK
// Prepares the CLI's external math library before the address-space limit.
// Requires the launcher to configure OpenMP for `threads`. Warms the calling
// thread and, for correlation, the workers that also call BLAS. Throws if
// the startup thread setting or OpenBLAS variant is incompatible.
void initialize_math_backend(int threads, bool correlation);
#endif

// Controls Eigen and its math backend within the current OpenMP task.
class ScopedThreads {
 public:
  // Sets the task's thread limit, allowing a team only outside parallel regions.
  explicit ScopedThreads(int threads) noexcept;
  // Restores the previous OpenMP and backend settings on the calling thread.
  ~ScopedThreads() noexcept;
  // Keeps responsibility for restoring the setting with the original guard.
  ScopedThreads(const ScopedThreads&) = delete;
  // Prevents reassignment of the saved task setting.
  ScopedThreads& operator=(const ScopedThreads&) = delete;

 private:
  int previous_;
#ifdef TSCF_USE_MKL
  int previous_mkl_;
#elif defined(TSCF_USE_AOCL)
  int previous_active_levels_;
#endif
};

// Calls `work(worker_index, team_size)` once per actual worker. The callable
// must support concurrent invocation. Work and any Eigen products it calls
// run serially within each worker. An existing OpenMP region uses one worker
// directly. Rethrows a worker exception on the caller after the team joins.
template <typename Work>
void parallel_do(int threads, Work&& work) {
  if (threads == 1 || omp_get_level() != 0) {
    const ScopedThreads serial(1);
    work(0, 1);
    return;
  }

  std::vector<std::exception_ptr> errors(threads);
#pragma omp parallel num_threads(threads)
  {
    const ScopedThreads serial(1);
    const int index = omp_get_thread_num();
    try {
      work(index, omp_get_num_threads());
    } catch (...) {
      errors[index] = std::current_exception();
    }
  }
  for (const auto& error : errors)
    if (error) std::rethrow_exception(error);
}

// Visits [0, count) in disjoint contiguous ranges, calling
// work(begin, end, worker_index) once per worker. A single range at the top
// level can use the caller's Eigen thread setting without launching a team.
template <typename Work>
void parallel_ranges(std::size_t count, int threads, Work&& work) {
  if (count == 0) return;
  const auto workers = static_cast<int>(std::min<std::size_t>(count, threads));
  if (workers == 1 && omp_get_level() == 0) {
    work(0, count, 0);
    return;
  }
  parallel_do(workers, [&](int index, int team) {
    const std::size_t width = count / team, remainder = count % team;
    const auto worker = static_cast<std::size_t>(index);
    const auto begin = worker * width + std::min(worker, remainder);
    work(begin, begin + width + (worker < remainder), index);
  });
}

}  // namespace tscf::detail
