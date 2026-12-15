// Starts the LAPACK-enabled CLI with its thread settings in place before
// the worker loads the math backend and applies the job's memory limit.

#include "input_file.hpp"

#include <cerrno>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace {

#ifdef TSCF_USE_MKL
// Diagnoses a missing oneAPI shell environment before the worker loads MKL.
void check_oneapi_environment() {
  for (const auto* name : {"MKLROOT", "LD_LIBRARY_PATH"}) {
    const char* value = std::getenv(name);
    if (!value || !*value)
      throw std::runtime_error("Load the Intel oneAPI environment with source <oneAPI>/setvars.sh "
                               "before running the oneMKL build of TSCF");
  }
}
#endif

// Reads the two leading job records. The worker handles usage and input
// diagnostics, using a single startup thread when the header is invalid.
int startup_threads(int argc, char* argv[]) {
  if (argc == 2) {
    try {
      tscf::cli::Input input(argv[1]);
      tscf::cli::Method method;
      std::string basis, auxiliary;
      tscf::cli::JobHeader header;
      tscf::cli::read_method_and_basis(input, method, basis, auxiliary, header);
      return tscf::cli::read_threads(input);
    } catch (const std::exception&) {
      return 1;
    }
  }
  return 1;
}

// Sets or clears an environment variable for the worker process. Throws if
// the environment could not be updated.
void set_worker_environment(const char* name, const char* value) {
  const int status = value ? setenv(name, value, 1) : unsetenv(name);
  if (status != 0)
    throw std::system_error(errno, std::generic_category(),
                            std::string("Could not configure ") + name);
}

// Makes %np authoritative for the CLI, including backend-specific settings
// that would otherwise take precedence over the OpenMP thread count.
void configure_worker_threads(int threads) {
  const auto count = std::to_string(threads);
  set_worker_environment("OMP_NUM_THREADS", count.c_str());
#if defined(TSCF_USE_LAPACK)
  // Use the task-local OpenMP setting for OpenBLAS worker regions.
  set_worker_environment("OMP_ADAPTIVE", "0");
#elif defined(TSCF_USE_MKL)
  set_worker_environment("MKL_NUM_THREADS", count.c_str());
  set_worker_environment("MKL_DOMAIN_NUM_THREADS", nullptr);
#elif defined(TSCF_USE_AOCL)
  set_worker_environment("OMP_MAX_ACTIVE_LEVELS", "1");
  set_worker_environment("OMP_NESTED", nullptr);
  for (const auto* name : {"BLIS_NUM_THREADS", "BLIS_NT", "BLIS_JC_NT", "BLIS_PC_NT",
                           "BLIS_IC_NT", "BLIS_JR_NT", "BLIS_IR_NT"})
    set_worker_environment(name, nullptr);
#endif
}

}  // namespace

// Replaces the launcher with the calculation executable. Resolves the worker
// beside the build executable or in the installed libexec directory.
int main(int argc, char* argv[]) {
  try {
#ifdef TSCF_USE_MKL
    check_oneapi_environment();
#endif
    configure_worker_threads(startup_threads(argc, argv));
    const auto directory = std::filesystem::read_symlink("/proc/self/exe").parent_path();
    auto worker = directory / "tscf_worker";
    if (!std::filesystem::exists(worker))
      worker = directory / TSCF_WORKER_INSTALL_DIR / "tscf_worker";
    execv(worker.c_str(), argv);
    throw std::system_error(errno, std::generic_category(), "Could not start " + worker.string());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
