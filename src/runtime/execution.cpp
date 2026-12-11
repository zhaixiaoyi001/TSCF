// Initializes Libint and the optional math backend and scopes thread settings
// for calculations.

#include "execution.hpp"

#include <libint2/initialize.h>

#if defined(TSCF_USE_LAPACK)
#include <cblas.h>
#elif defined(TSCF_USE_MKL)
#include <mkl.h>
#elif defined(TSCF_USE_AOCL)
#include <blis.h>
#endif

#include <mutex>
#include <stdexcept>

namespace tscf::detail {

void initialize_libint() {
  static std::once_flag initialized;
  std::call_once(initialized, [] { libint2::initialize(); });
}

void validate_threads(int threads) {
  if (threads < 1 || threads > 65536)
    throw std::invalid_argument("Thread count must be an integer from 1 to 65536");
}

#ifdef TSCF_EXTERNAL_LAPACK
void initialize_math_backend(int threads, bool correlation) {
  if (omp_get_max_threads() != threads)
    throw std::runtime_error("The calculation process did not initialize OpenMP with %np");
#ifdef TSCF_USE_LAPACK
  if (openblas_get_parallel() != OPENBLAS_OPENMP)
    throw std::runtime_error("TSCF requires the OpenMP variant of OpenBLAS");
  if (openblas_get_num_threads() > threads)
    throw std::runtime_error("The calculation process did not initialize OpenMP OpenBLAS with %np");
#endif

  // Exercise the library on each thread that may call it. OpenBLAS in
  // particular can retry its lazy scratch allocation if RLIMIT_AS denies it.
  parallel_do(correlation ? threads : 1, [](int, int) {
    constexpr double one = 1.0;
    double result = 0.0;
    cblas_dsymv(CblasColMajor, CblasLower, 1, 1.0, &one, 1, &one, 1, 0.0, &result, 1);
  });
}
#endif

ScopedThreads::ScopedThreads(int threads) noexcept : previous_(omp_get_max_threads()) {
  const bool nested = omp_get_level() != 0;
  const int limit = nested ? 1 : threads;
  omp_set_num_threads(limit);
#if defined(TSCF_USE_MKL)
  previous_mkl_ = mkl_set_num_threads_local(limit);
#elif defined(TSCF_USE_AOCL)
  // Also serialize library regions with an explicit num_threads clause.
  previous_active_levels_ = omp_get_max_active_levels();
  if (nested)
    omp_set_max_active_levels(std::min(previous_active_levels_, omp_get_active_level()));
#endif
}

ScopedThreads::~ScopedThreads() noexcept {
#if defined(TSCF_USE_MKL)
  mkl_set_num_threads_local(previous_mkl_);
#elif defined(TSCF_USE_AOCL)
  omp_set_max_active_levels(previous_active_levels_);
#endif
  omp_set_num_threads(previous_);
}

}  // namespace tscf::detail
