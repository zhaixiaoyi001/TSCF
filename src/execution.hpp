#pragma once

#include <exception>

#ifdef _OPENMP
#include <omp.h>
#else
#include <thread>
#endif

#include <vector>

namespace tscf::detail {

void initialize_libint();
void validate_threads(int threads);

// Eigen also uses the current OpenMP task's thread setting.
class ScopedThreads {
 public:
#ifdef _OPENMP
  explicit ScopedThreads(int threads) : previous_(omp_get_max_threads()) {
    omp_set_num_threads(threads);
  }
  ~ScopedThreads() { omp_set_num_threads(previous_); }
#else
  explicit ScopedThreads(int) {}
#endif
  ScopedThreads(const ScopedThreads&) = delete;
  ScopedThreads& operator=(const ScopedThreads&) = delete;

 private:
#ifdef _OPENMP
  int previous_;
#endif
};

// Forward worker exceptions to the calling thread after all workers finish.
template <typename Work>
void parallel_do(int threads, Work&& work) {
  if (threads == 1) {
    work(0, 1);
    return;
  }

  std::vector<std::exception_ptr> errors(threads);
  const auto execute = [&](int index, int team_size) {
    try {
      work(index, team_size);
    } catch (...) {
      errors[index] = std::current_exception();
    }
  };
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
  execute(omp_get_thread_num(), omp_get_num_threads());
#else
  std::vector<std::thread> workers;
  workers.reserve(threads - 1);
  try {
    for (int index = 0; index < threads - 1; ++index)
      workers.emplace_back(execute, index, threads);
    execute(threads - 1, threads);
  } catch (...) {
    for (auto& worker : workers) worker.join();
    throw;
  }
  for (auto& worker : workers) worker.join();
#endif
  for (const auto& error : errors)
    if (error) std::rethrow_exception(error);
}

}  // namespace tscf::detail
