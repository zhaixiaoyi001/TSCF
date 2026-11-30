#pragma once

#include <omp.h>

#ifndef _OPENMP
#error "TSCF requires OpenMP"
#endif

#include <exception>
#include <vector>

namespace tscf::detail {

void initialize_libint();
void validate_threads(int threads);

// Eigen also uses the current OpenMP task's thread setting.
class ScopedThreads {
 public:
  explicit ScopedThreads(int threads) : previous_(omp_get_max_threads()) {
    omp_set_num_threads(threads);
  }
  ~ScopedThreads() { omp_set_num_threads(previous_); }
  ScopedThreads(const ScopedThreads&) = delete;
  ScopedThreads& operator=(const ScopedThreads&) = delete;

 private:
  int previous_;
};

// Forward worker exceptions to the calling thread after all workers finish.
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
