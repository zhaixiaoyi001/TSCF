// Libint initialization and OpenMP helpers for per-calculation parallelism.
#pragma once

#include <omp.h>

#ifndef _OPENMP
#error "TSCF requires OpenMP"
#endif

#include <exception>
#include <vector>

namespace tscf::detail {

// Initializes Libint once across all calculations in the process.
void initialize_libint();
// Throws std::invalid_argument for a thread count outside [1, 65536].
void validate_threads(int threads);

// Eigen also uses the current OpenMP task's thread setting.
class ScopedThreads {
 public:
  // Sets the requested thread count for subsequent regions of the current task.
  explicit ScopedThreads(int threads) : previous_(omp_get_max_threads()) {
    omp_set_num_threads(threads);
  }
  // Restores the current task's previous thread setting.
  ~ScopedThreads() { omp_set_num_threads(previous_); }
  // Keeps responsibility for restoring the setting with the original guard.
  ScopedThreads(const ScopedThreads&) = delete;
  // Prevents reassignment of the saved task setting.
  ScopedThreads& operator=(const ScopedThreads&) = delete;

 private:
  int previous_;
};

// Calls `work(worker_index, team_size)` once per actual worker. The callable
// must support concurrent invocation when more than one thread is requested.
// Rethrows a worker exception on the caller after all workers finish.
template <typename Work>
void parallel_do(int threads, Work&& work) {
  if (threads == 1) {
    work(0, 1);
    return;
  }

  std::vector<std::exception_ptr> errors(threads);
#pragma omp parallel num_threads(threads)
  {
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

}  // namespace tscf::detail
