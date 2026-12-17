// Run a DLPNO input through orbital preparation or replay active dipoles.
// Each file contains three contiguous square row-major double matrices.
#include "dlpno/boys.hpp"
#include "cli/input.hpp"
#include "cli/memory_limit.hpp"
#include "common/progress_report.hpp"

#include <omp.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

using namespace tscf;

// Use the same SCF and orbital options as the CLI. One job per process
// because read_job applies the input's hard address-space limit.
int prepare(const char* path) {
  auto job = cli::read_job(path);
  const auto progress = detail::stream_progress(&std::cout, job.debug);
  const AoIntegrals ao(std::move(job.molecule), std::move(job.basis), job.threads, progress);
  job.rhf.memory_bytes = cli::working_memory_budget(job.memory_limit);
  const auto hf = run_rhf(ao, job.rhf, progress);
  if (!hf.converged) throw std::runtime_error("RHF did not converge");
  std::cout << "RHF energy = " << hf.energy << '\n';
  prepare_dlpno_orbitals(ao, hf, job.local.ccsd.mp2.orbitals, progress);
  return 0;
}

// Runs both optimizers on identical moments, with an optional long Jacobi
// reference. Keep going on nonconvergence so all inputs have diagnostics.
int main(int argc, char** argv) {
  std::cout << std::setprecision(14);
  if (argc == 2 && std::filesystem::path(argv[1]).extension() == ".inp") {
    try {
      return prepare(argv[1]);
    } catch (const std::exception& e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
  omp_set_num_threads(1);
  bool failed = false;
  const bool extended = argc > 1 && std::string_view(argv[1]) == "--long";
  const int first = extended ? 2 : 1;
  for (int i = first; i < argc; ++i) {
    std::ifstream input(argv[i], std::ios::binary | std::ios::ate);
    const auto bytes = input.tellg();
    if (bytes <= 0) return 2;
    const auto n = Eigen::Index(std::sqrt(double(bytes) / (3 * sizeof(double))));
    if (bytes != std::streamoff(3 * n * n * sizeof(double))) return 2;
    input.seekg(0);
    detail::Moments moments;
    for (auto& m : moments) {
      m.resize(n, n);
      input.read(reinterpret_cast<char*>(m.data()), n * n * sizeof(double));
      if (!input || !m.allFinite() || !m.isApprox(m.transpose(), 1e-9)) return 2;
    }
    for (auto mode : {LocOptimizer::jacobi, LocOptimizer::automatic}) {
      DlpnoOptions o;
      o.optimizer = mode;
      if (extended && mode == LocOptimizer::jacobi) o.loc_max_iter = 4096;
      DlpnoOrbitals result;
      result.rotation = Matrix::Identity(n, n);
      BoysProgress last{};
      const auto start = omp_get_wtime();
      bool ok = true;
      try {
        detail::optimize_boys(moments, o, result, [&](const ProgressEvent& event) {
          if (const auto* step = std::get_if<BoysProgress>(&event)) last = *step;
        }, 0);
      } catch (const std::runtime_error& e) {
        ok = false;
        if (mode == LocOptimizer::automatic) failed = true;
        std::cerr << argv[i] << " " << e.what() << '\n';
      }
      const double seconds = omp_get_wtime() - start;
      if (!(result.rotation.transpose() * result.rotation).isIdentity(1e-10)) return 3;
      std::cout << argv[i] << (mode == LocOptimizer::automatic ? " Auto " : " Jacobi ")
                << ok << " " << last.sweep << " " << last.objective << " " << last.max_angle
                << " " << last.gradient << " " << seconds << std::endl;
    }
  }
  return failed || argc <= first;
}
