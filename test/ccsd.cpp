// Numerical and storage regressions for CCSD, CCSD(T), and shared RHF
// and MP2 paths.

#include "tscf/ccsd.hpp"
#include "tscf/mp2.hpp"
#include "tscf/orbitals.hpp"

#include "cc/ccsd_integrals.hpp"
#include "cc/ccsd_triples.hpp"
#include "common/array_size.hpp"
#include "common/scratch.hpp"
#include "correlation/correlation_space.hpp"
#include "runtime/dynamic.hpp"
#include "integrals/ao2mo.hpp"

#include <libint2/atom.h>
#ifdef TSCF_USE_MKL
#include <mkl_service.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace {

namespace fs = std::filesystem;
using tscf::Matrix;
using tscf::detail::triangular_size;

// Fails the test with the supplied diagnostic when a condition is false.
void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

// Checks an absolute tolerance and prints both values if the comparison fails.
void near(double actual, double expected, double tolerance, std::string_view label) {
  if (!(std::abs(actual - expected) <= tolerance)) {
    std::cerr.precision(16);
    std::cerr << label << ": expected " << expected << ", got " << actual << '\n';
    throw std::runtime_error(std::string(label));
  }
}

// Checks the requested limit, worker-local settings, and direct execution
// within an existing team even when OpenMP allows nested teams.
void thread_limits() {
  using tscf::detail::parallel_do;
  using tscf::detail::ScopedThreads;
  const int caller_threads = omp_get_max_threads();
  const int caller_levels = omp_get_max_active_levels();
#ifdef TSCF_USE_MKL
  const int caller_mkl_threads = mkl_set_num_threads_local(2);
#endif
  omp_set_max_active_levels(4);
  {
    const ScopedThreads scope(4);
    require(omp_get_max_threads() == 4, "top-level thread limit");
#ifdef TSCF_USE_MKL
    require(mkl_domain_get_max_threads(MKL_DOMAIN_BLAS) == 4, "top-level oneMKL thread limit");
#endif
    parallel_do(4, [](int, int team) {
      const int level = omp_get_level();
      require(team <= 4 && level == 1, "top-level worker team");
      require(omp_get_max_threads() == 1, "worker-local thread limit");
#ifdef TSCF_USE_MKL
      require(mkl_domain_get_max_threads(MKL_DOMAIN_BLAS) == 1, "worker-local oneMKL thread limit");
#endif
      parallel_do(4, [level](int index, int inner_team) {
        require(index == 0 && inner_team == 1 && omp_get_level() == level,
                "worker must execute nested work directly");
      });
    });
    require(omp_get_max_threads() == 4, "team restores top-level thread limit");
#ifdef TSCF_USE_MKL
    require(mkl_domain_get_max_threads(MKL_DOMAIN_BLAS) == 4, "team restores top-level oneMKL limit");
#endif
  }
#ifdef TSCF_USE_MKL
  const int restored_mkl_threads = mkl_set_num_threads_local(caller_mkl_threads);
  require(restored_mkl_threads == 2, "scope restores the caller's oneMKL setting");
#endif
  bool serial = false;
#pragma omp parallel num_threads(2)
  {
#pragma omp single
    {
      const auto previous = omp_get_max_threads();
      const auto level = omp_get_level();
      parallel_do(4, [&](int index, int team) {
        if (index == 0) serial = team == 1 && omp_get_level() == level &&
                                 omp_get_max_threads() == 1;
      });
      serial = serial && omp_get_max_threads() == previous;
    }
  }
  omp_set_max_active_levels(caller_levels);
  require(serial && omp_get_max_threads() == caller_threads,
          "existing OpenMP team runs work directly and restores its limit");
}

// Checks for an exception whose diagnostic contains the expected substring.
template <typename Work>
void fails_with(Work work, std::string_view expected) {
  try {
    work();
  } catch (const std::exception& error) {
    if (std::string_view(error.what()).find(expected) != std::string_view::npos) return;
    throw;
  }
  throw std::runtime_error("Expected failure: " + std::string(expected));
}

// Checks dynamic dispatch for empty, undersubscribed and uneven queues,
// nested execution, and exceptions raised inside a worker.
void dynamic_tasks() {
  using tscf::detail::parallel_dynamic;
  for (size_t count : {0, 1, 3, 131}) {
    std::vector<std::atomic<int>> visits(count);
    for (auto& value : visits) value.store(0);
    parallel_dynamic(count, 4, [&](size_t index, int worker) {
      require(worker >= 0 && worker < 4, "dynamic worker index");
      ++visits.at(index);
      if (omp_get_level() == 0) return;  // A single task runs on the caller.
      int nested = 0;
      parallel_dynamic(3, 4, [&](size_t, int id) {
        require(id == 0 && omp_get_max_threads() == 1, "nested dynamic worker");
        ++nested;
      });
      require(nested == 3, "nested dynamic queue length");
    });
    for (const auto& value : visits) require(value == 1, "dynamic task visited exactly once");
  }
  fails_with([] {
    parallel_dynamic(17, 4, [](size_t i, int) {
      if (i == 5) throw std::runtime_error("dynamic task failure");
    });
  }, "dynamic task failure");
}

// Checks that a reported duration is finite and nonnegative.
bool valid_wall_time(double seconds) {
  return std::isfinite(seconds) && seconds >= 0.0;
}

// Creates an atom from Cartesian fixture coordinates in angstrom.
libint2::Atom atom(int z, double x, double y, double length) {
  constexpr double bohr = libint2::constants::codata_2018::bohr_to_angstrom;
  return {z, x / bohr, y / bohr, length / bohr};
}

// Compares a noncanonical CCSD update and triples contraction against PySCF
// for a small deterministic tensor fixture.
void amplitude_update() {
  constexpr int o = 2, v = 3, n = o + v;
  std::vector<std::pair<int, int>> pairs;
  for (int i = 0; i < o; ++i)
    for (int j = 0; j <= i; ++j) pairs.emplace_back(i, j);
  for (int i = 0; i < o; ++i)
    for (int a = o; a < n; ++a) pairs.emplace_back(i, a);
  for (int a = o; a < n; ++a)
    for (int b = o; b <= a; ++b) pairs.emplace_back(a, b);
  // Gives an unordered orbital pair a fixture index independent
  // of storage order.
  auto pair_index = [](std::pair<int, int> pair) {
    return triangular_size(std::max(pair.first, pair.second)) + std::min(pair.first, pair.second);
  };
  tscf::detail::CcsdIntegrals integrals(o, v);
  std::vector<double> row(pairs.size());
  for (std::size_t p = 0; p < pairs.size(); ++p) {
    for (std::size_t q = 0; q < pairs.size(); ++q) {
      const int x = std::min(pair_index(pairs[p]), pair_index(pairs[q])) + 1;
      const int y = std::max(pair_index(pairs[p]), pair_index(pairs[q])) + 1;
      row[q] = ((17 * x + 31 * y + 7 * x * y) % 97 - 48) * .002;
    }
    integrals.set_pair_row(p, row.data());
  }

  Matrix fock(n, n), t1(o, v), t2(o * v, o * v);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) fock(i, j) = ((i + 1) * (j + 1) % 11 - 5) * .007;
  fock.diagonal() << -1.1, -.6, .2, .45, .9;
  for (int i = 0; i < o * v; ++i) {
    t1.data()[i] = (5 * (i + 1) % 13 - 6) * .011;
    for (int j = 0; j < o * v; ++j) {
      const int x = std::min(i, j) + 1;
      const int y = std::max(i, j) + 1;
      t2(i, j) = ((11 * x + 3 * y + 2 * x * y) % 31 - 15) * .004;
    }
  }
  Matrix next_t1, next_t2;
  tscf::detail::ccsd_update_amplitudes(fock, t1, t2, integrals, next_t1, next_t2);

  // PySCF 2.15.1 rccsd.update_amps, with the same noncanonical Fock matrix.
  const std::array<double, 6> singles{
      .02490306989538461, -.02118926213935484, -.003559959614000004,
      -.02206368471, -.02274505004571428, -.03414495766666666};
  const std::array<double, 21> doubles{
      .03817555548820308,
      -.03761801571879719, .03309125324758967,
      .00970387348596, .01451422993537127, .006508205526481999,
      -.03397467188314286, -.007806892675378724, .009102361859472856, .06318344998788501,
      -.01486237220494468, -.02044365869906153, .01310596645716197,
      .008237734008149181, .009883587421398101,
      .03420252806514715, .02090267225990557, .01031128970520914,
      .04506622772101739, .03146457169112157, .0001623199705093326};
  std::size_t element = 0;
  for (int i = 0; i < o * v; ++i) {
    near(next_t1.data()[i], singles[i], 1e-13, "PySCF singles update");
    for (int j = 0; j <= i; ++j) {
      near(next_t2(i, j), doubles[element++], 1e-13, "PySCF doubles update");
      near(next_t2(j, i), next_t2(i, j), 0, "coupled doubles symmetry");
    }
  }
  for (int threads : {2, 4}) {
    Matrix threaded_t1, threaded_t2;
    tscf::detail::ccsd_update_amplitudes(fock, t1, t2, integrals, threaded_t1, threaded_t2,
                                        threads);
    near((threaded_t1 - next_t1).cwiseAbs().maxCoeff(), 0, 1e-13, "threaded PySCF singles");
    near((threaded_t2 - next_t2).cwiseAbs().maxCoeff(), 0, 1e-13, "threaded PySCF doubles");
  }

  // PySCF 2.15.1 ccsd_t_slow.kernel, including the occupied–virtual Fock term.
  const double triples = tscf::detail::ccsd_triples_energy(fock, t1, t2, integrals, 1, {});
  near(triples, -.0031514506406567209, 1e-14, "PySCF triples contraction");
  near(tscf::detail::ccsd_triples_energy(fock, t1, t2, integrals, 2, {}), triples, 1e-15,
       "single-thread and two-thread triples contraction");
  auto invalid_fock = fock;
  invalid_fock(0, 0) = -std::numeric_limits<double>::max();
  fails_with([&] { tscf::detail::ccsd_triples_energy(invalid_fock, t1, t2, integrals, 1, {}); },
             "finite, nonzero triples denominators");
}

// Checks convergence and the correlation and total CCSD energies in hartree.
void check_energy(const tscf::RhfResult& hf, const tscf::CcsdResult& cc,
                  double total, double correlation, std::string_view label) {
  require(hf.converged && cc.converged, "RHF and CCSD must converge");
  near(hf.energy + cc.energy, total, 1e-7, label);
  near(cc.energy, correlation, 1e-7, label);
}

// Checks that the triples correction is present and verifies it and
// the total energy.
void check_triples(const tscf::RhfResult& hf, const tscf::CcsdTResult& cc,
                   double triples, double total, std::string_view label) {
  require(hf.converged && cc.triples_energy.has_value(), "RHF and CCSD must converge");
  near(*cc.triples_energy, triples, 1e-8, label);
  near(hf.energy + cc.ccsd_energy + *cc.triples_energy, total, 1e-7, label);
}

// Verifies MP2 progress ordering, batch-dependent memory, optional density
// timing, and batch-independent energy.
void mp2_timing(const tscf::AoIntegrals& integrals, const tscf::RhfResult& rhf) {
  const auto retained = integrals.retained_memory_bytes() + sizeof(double) *
      (rhf.coefficients.size() + rhf.orbital_energies.size() + rhf.density.size());
  // Runs one batch configuration and returns the energy and workspace size.
  auto timed_mp2 = [&](const tscf::Mp2Options& options, bool expect_multiple_batches) {
    std::size_t workspace = 0;
    bool planned = false;
    std::optional<tscf::Mp2Timing> timing;
    const auto result = tscf::run_mp2(integrals, rhf, options,
        [&](const tscf::ProgressEvent& event) {
          if (const auto* memory = std::get_if<tscf::MemoryEstimate>(&event)) {
            require(!workspace && !planned && memory->stage == tscf::MemoryStage::mp2 &&
                    memory->retained_bytes == retained, "MP2 includes the live AO and RHF storage");
            workspace = memory->workspace_bytes;
          } else if (const auto* plan = std::get_if<tscf::Mp2BatchPlan>(&event)) {
            require(workspace > 0 && !planned && !timing, "MP2 memory precedes the batch plan");
            require((plan->width < plan->virtual_orbitals) == expect_multiple_batches,
                    "MP2 test must exercise the expected batch count");
            planned = true;
          } else if (const auto* times = std::get_if<tscf::Mp2Timing>(&event)) {
            require(planned && !timing, "one MP2 timing event after the batch plan");
            timing = *times;
          }
        });
    require(timing && valid_wall_time(timing->ao_to_mo_seconds) &&
            valid_wall_time(timing->energy_seconds) && valid_wall_time(timing->elapsed_seconds),
            "MP2 phase and total times must be finite and nonnegative");
    require(timing->density_seconds.has_value() == options.compute_density &&
            valid_wall_time(timing->density_seconds.value_or(0.0)), "optional MP2 density timing");
    require(timing->elapsed_seconds >= timing->ao_to_mo_seconds + timing->energy_seconds +
            timing->density_seconds.value_or(0.0), "MP2 total time covers all stages");
    return std::make_pair(result.energy, workspace);
  };

  const auto single_batch = timed_mp2({}, false);
  tscf::Mp2Options batched_options;
  batched_options.compute_density = true;
  const auto single_with_density = timed_mp2(batched_options, false);
  // Drop the optional ERI cache before forcing the virtual batch to shrink.
  const auto eri = tscf::detail::eri_cache_bytes(integrals.overlap().rows(), SIZE_MAX);
  batched_options.memory_bytes = single_with_density.second - eri;
  const auto direct = timed_mp2(batched_options, false);
  near(direct.first, single_batch.first, 1e-12, "cached and direct MP2 energy");
  // Force batching even when the fused bra contraction fits more columns.
  const auto full = tscf::detail::ovov_workspace_bytes(integrals, 1, 3, 3);
  const auto fused = tscf::detail::fused_workspace_bytes(integrals, 1, 3, 3);
  batched_options.memory_bytes -= full - std::min(full, fused) + 1;
  const auto batched = timed_mp2(batched_options, true);
  require(batched.second < single_with_density.second && single_batch.second < single_with_density.second,
          "MP2 workspace reflects batch width and optional density arrays");
  near(batched.first, single_batch.first, 1e-12, "timed MP2 energy across batch sizes");
  const tscf::AoIntegrals four(integrals.molecule(), {"6-31g"}, 4);
  fails_with([&] { tscf::run_mp2(four, rhf, batched_options); }, "requested threads 4");
  near(tscf::run_mp2(four, rhf).energy, single_batch.first, 1e-12, "four-worker MP2");
}

// Checks the gradient by finite differences and the step by the AO overlap
// angle for HeH+, which has one occupied and one virtual spatial orbital.
void orbital_diagnostics() {
  const tscf::AoIntegrals ion({{atom(2, 0, 0, 0), atom(1, 0, 0, .8)}, 1}, {"sto-3g"});
  tscf::RhfOptions options;
  options.criteria.emplace();
  options.max_iterations = 1;
  const auto first = tscf::run_rhf(ion, options);
  options.max_iterations = 2;
  tscf::ScfChanges changes;
  // The second physical Fock matrix uses the first step's orbitals.
  const auto second = tscf::run_rhf(ion, options, [&](const tscf::ProgressEvent& event) {
    if (const auto* step = std::get_if<tscf::ScfIteration>(&event))
      changes = step->changes.value();
  });
  const auto occupied = first.coefficients.col(0);
  const auto virt = first.coefficients.col(1);
  // Rotate the occupied orbital by a known angle and rebuild the RHF energy.
  const auto energy = [&](double x) {
    const Eigen::VectorXd rotated = std::cos(x) * occupied + std::sin(x) * virt;
    const Matrix density = rotated * rotated.transpose();
    const Matrix h_plus_f = 2 * ion.core_hamiltonian() + ion.rhf_fock_contribution(density);
    return density.cwiseProduct(h_plus_f).sum();
  };
  constexpr double step = 1e-5;
  const double gradient = std::abs(energy(step) - energy(-step)) / (2 * step);
  const double cosine = std::abs(occupied.dot(ion.overlap() * second.coefficients.col(0)));
  require(gradient > 1e-4 && cosine < 0.999999, "nontrivial HeH+ orbital step");
  near(changes.orbital_gradient, gradient, 1e-8, "RHF orbital derivative");
  near(changes.orbital_rotation, std::acos(cosine), 1e-11, "RHF rotation in radians");
}

// Compares small molecules with reference energies and
// exercises iteration limits,
// empty correlation spaces, and the ECP-adjusted orbital counts.
void molecular_cases() {
  orbital_diagnostics();
  const tscf::AoIntegrals hydrogen({{atom(1, 0, 0, 0), atom(1, 0, 0, .74)}}, {"sto-3g"});
  const auto h2_rhf = tscf::run_rhf(hydrogen);
  const auto h2_ccsd = tscf::run_ccsd(hydrogen, h2_rhf);
  check_energy(h2_rhf, h2_ccsd, -1.1372838344926, -.0205245270974, "H2 PySCF CCSD");
  near(h2_rhf.energy + h2_ccsd.energy, -1.1372838344883, 1e-7, "H2 PySCF FCI");
  tscf::CcsdOptions one_iteration;
  one_iteration.max_iterations = 1;
  int iterations_reported = 0;
  std::optional<double> iteration_seconds;
  bool total_reported = false;
  const auto incomplete = tscf::run_ccsd(hydrogen, h2_rhf, one_iteration,
      [&](const tscf::ProgressEvent& event) {
        if (std::holds_alternative<tscf::CcsdIteration>(event)) {
          require(!iteration_seconds, "CCSD iteration precedes its stage total");
          ++iterations_reported;
        } else if (const auto* iterations = std::get_if<tscf::CcsdIterationsTiming>(&event)) {
          require(iterations_reported == 1 && !iteration_seconds &&
                  valid_wall_time(iterations->elapsed_seconds), "CCSD iteration stage timing");
          iteration_seconds = iterations->elapsed_seconds;
        } else if (const auto* total = std::get_if<tscf::CcsdTiming>(&event)) {
          require(iteration_seconds && !total_reported && !total->with_triples &&
                  valid_wall_time(total->elapsed_seconds) && total->elapsed_seconds >= *iteration_seconds,
                  "CCSD total time follows the iteration stage timing");
          total_reported = true;
        }
      });
  require(!incomplete.converged && incomplete.iterations == 1 && incomplete.t2.allFinite(),
          "one iteration returns finite unconverged amplitudes");
  require(total_reported, "unconverged CCSD reports total time");
  auto bad_reference = h2_rhf;
  bad_reference.converged = false;
  fails_with([&] { tscf::run_ccsd(hydrogen, bad_reference); }, "converged RHF");
  fails_with([&] { tscf::run_ccsd_t(hydrogen, bad_reference); }, "converged RHF");

  const tscf::AoIntegrals extended_hydrogen(hydrogen.molecule(), {"6-31g"});
  const auto extended_h2_rhf = tscf::run_rhf(extended_hydrogen);
  mp2_timing(extended_hydrogen, extended_h2_rhf);
  bool skipped_triples_total_reported = false;
  const auto extended_h2 = tscf::run_ccsd_t(extended_hydrogen, extended_h2_rhf, {},
      [&](const tscf::ProgressEvent& event) {
        require(!std::holds_alternative<tscf::CcsdTriplesStarted>(event) &&
                !std::holds_alternative<tscf::CcsdTriplesCompleted>(event),
                "skipped triples have no progress events");
        if (const auto* total = std::get_if<tscf::CcsdTiming>(&event)) {
          require(!skipped_triples_total_reported && total->with_triples &&
                  valid_wall_time(total->elapsed_seconds), "CCSD(T) total time with skipped triples");
          skipped_triples_total_reported = true;
        }
      });
  require(extended_h2.occupied == 1 && extended_h2.virtuals == 3 &&
          extended_h2.triples_energy == 0.0, "two electrons give zero triples correction");
  require(skipped_triples_total_reported, "CCSD(T) reports total time with skipped triples");
  check_triples(extended_h2_rhf, extended_h2, 0.0, -1.151672544960219, "H2 PySCF CCSD(T)");

  const tscf::AoIntegrals hydrogen_fluoride({{atom(1, 0, 0, 0), atom(9, 0, 0, .917)}},
                                            {"sto-3g"});
  const auto fluoride = tscf::run_ccsd_t(hydrogen_fluoride, tscf::run_rhf(hydrogen_fluoride));
  require(fluoride.occupied == 4 && fluoride.virtuals == 1 && fluoride.triples_energy == 0.0,
          "one spatial virtual orbital gives zero triples correction");

  const tscf::AoIntegrals helium({{atom(2, 0, 0, 0)}}, {"sto-3g"});
  tscf::RhfOptions no_virtuals;
  no_virtuals.criteria.emplace();
  require(tscf::run_rhf(helium, no_virtuals).converged, "no orbital rotation for a full space");
  const auto he_rhf = tscf::run_rhf(helium);
  int empty_estimates = 0;
  // The empty virtual space only reports its retained reference.
  const auto empty_progress = [&](const tscf::ProgressEvent& event) {
    const auto* memory = std::get_if<tscf::MemoryEstimate>(&event);
    const auto stage = empty_estimates == 0 ? tscf::MemoryStage::mp2 : tscf::MemoryStage::ccsd;
    require(memory && memory->stage == stage && memory->retained_bytes > 0 &&
            memory->workspace_bytes == 0, "empty virtual space uses only the live reference");
    ++empty_estimates;
  };
  const auto he_mp2 = tscf::run_mp2(helium, he_rhf, {}, empty_progress);
  require(he_mp2.skip_reason == tscf::Mp2SkipReason::no_virtual, "empty virtual space skips MP2");
  const auto he = tscf::run_ccsd(helium, he_rhf, {}, empty_progress);
  require(he.converged && he.virtuals == 0 && he.energy == 0 && he.iterations == 0,
          "empty virtual space");
  const auto he_triples = tscf::run_ccsd_t(helium, he_rhf, {}, empty_progress);
  require(he_triples.virtuals == 0 && he_triples.ccsd_energy == 0 &&
          he_triples.triples_energy == 0.0 && he_triples.iterations == 0,
          "empty virtual space gives zero triples correction");
  require(empty_estimates == 3, "one reference-only memory estimate per skipped correlation run");
  const tscf::AoIntegrals li_ion({{atom(3, 0, 0, 0)}, 1}, {"sto-3g"});
  const auto li = tscf::run_ccsd(li_ion, tscf::run_rhf(li_ion));
  require(li.converged && li.frozen == 0 && li.occupied == 1, "Li+ retains its 1s pair");
  const tscf::AoIntegrals boron({{atom(5, 0, 0, 0)}, 3}, {"sto-3g"});
  const auto b_rhf = tscf::run_rhf(boron);
  const auto b = tscf::run_ccsd(boron, b_rhf);
  require(b.converged && b.frozen == 1 && b.occupied == 0 && b.energy == 0,
          "empty active occupied space");
  require(tscf::run_ccsd_t(boron, b_rhf).triples_energy == 0.0,
          "empty active occupied space gives zero triples correction");

  const tscf::AoIntegrals hi({{atom(1, 0, 0, 0), atom(53, 0, 0, 1.61)}}, {"lanl2dz"});
  const auto hi_rhf = tscf::run_rhf(hi);
  const auto hi_ccsd = tscf::run_ccsd(hi, hi_rhf);
  require(hi.ecp_core_electrons().at(1) == 46 && hi_ccsd.frozen == 0 && hi_ccsd.occupied == 4,
          "HI ECP frozen-core count");
  check_energy(hi_rhf, hi_ccsd, -11.762213418305, -.036129307627, "HI PySCF CCSD");
  const auto hi_triples = tscf::run_ccsd_t(hi, hi_rhf);
  require(hi_triples.frozen == 0 && hi_triples.occupied == 4, "HI ECP CCSD(T) orbital counts");
  check_triples(hi_rhf, hi_triples, -.000154015441759, -11.762367433745773, "HI PySCF CCSD(T)");
}

// Checks per-element basis and ECP selection and explicit ECP precedence.
void mixed_basis(const fs::path& test_directory) {
  const tscf::Molecule hi{{atom(1, 0, 0, 0), atom(53, 0, 0, 1.61)}};
  const tscf::BasisOptions options{"", {}, {{"H", "cc-pVDZ"}, {"i", "cc-pVDZ-PP"}}};
  const tscf::AoIntegrals integrals(hi, options);
  require(integrals.basis_name() == "mixed" && integrals.basis_name(1) == "cc-pVDZ" &&
          integrals.basis_name(53) == "cc-pVDZ-PP", "mixed basis names");
  fails_with([&] { integrals.basis_name(35); }, "No basis assigned");
  require(integrals.overlap().rows() == 28 && integrals.electron_count() == 26 &&
          integrals.ecp_core_electrons() == std::vector<int>{0, 28}, "mixed HI AO basis and ECP");
  const auto rhf = tscf::run_rhf(integrals);
  const auto triples = tscf::run_ccsd_t(integrals, rhf);
  require(triples.frozen == 4 && triples.occupied == 9, "mixed HI frozen and active orbitals");
  check_triples(rhf, triples, -.002381651218176, -295.37583200212214, "mixed HI PySCF CCSD(T)");

  const tscf::Molecule ibr{{atom(53, 0, 0, 0), atom(35, 0, 0, 2.47)}};
  const tscf::BasisOptions ibr_options{"", {}, {{"I", "cc-pvdz-pp"}, {"Br", "6-311G"}}};
  const tscf::AoIntegrals ibr_integrals(ibr, ibr_options);
  require(ibr_integrals.ecp_core_electrons() == std::vector<int>{28, 0},
          "ECP comes only from the basis selected for each element");
  require(tscf::detail::count_frozen_core_orbitals(ibr_integrals) == 13,
          "I ECP leaves four pairs and Br contributes nine regardless of basis");

  const auto override_path = test_directory / "iodine.ecp";
  // A minimal potential with a different core count to exercise override precedence.
  std::ofstream(override_path) << "ecp,i,46,0\n1\n2,1.0,-1.0\n";
  auto override_options = options;
  override_options.ecp_overrides.push_back({"I", override_path.string()});
  const tscf::AoIntegrals overridden(hi, override_options);
  require(overridden.ecp_core_electrons() == std::vector<int>{0, 46} &&
          overridden.electron_count() == 8, "explicit ECP overrides the selected basis ECP");
}

// Compares closed-shell group 12 atoms with PySCF 2.15.1 RHF/MP2 using
// def2-SVP, its matching ECPs and frozen=elements.chemcore(mol).
void metal_cores() {
  struct Reference {
    int z, ecp, frozen;
    double correlation;
  };
  for (const auto& ref : {Reference{30, 0, 5, -.3500528144368943},
                          Reference{48, 28, 0, -.3636207254620696},
                          Reference{80, 60, 0, -.3724488427310190}}) {
    const tscf::AoIntegrals ao({{atom(ref.z, 0, 0, 0)}}, {"def2-svp"});
    const auto hf = tscf::run_rhf(ao, {100, 1e-11});
    const auto mp2 = tscf::run_mp2(ao, hf);
    require(ao.ecp_core_electrons()[0] == ref.ecp && mp2.frozen == ref.frozen,
            "group 12 ECP and core size");
    near(mp2.energy, ref.correlation, 1e-7, "group 12 MP2 correlation");
  }
}

// Tests ORCA table boundaries and the recovery of an occupied core orbital
// misplaced among valence orbitals, including the mapping used for export.
void core_ordering(const fs::path& directory) {
  using tscf::detail::atomic_core_size;
  for (int z = 21; z <= 30; ++z) require(atomic_core_size(z) == 5, "3d core");
  for (int z = 39; z <= 48; ++z) require(atomic_core_size(z) == 14, "4d core");
  for (int z = 71; z <= 80; ++z) require(atomic_core_size(z) == 23, "5d core");
  require(atomic_core_size(4) == 0 && atomic_core_size(11) == 1 &&
          atomic_core_size(12) == 1 && atomic_core_size(13) == 5 &&
          atomic_core_size(37) == 9 && atomic_core_size(38) == 9, "s-block cores");
  const tscf::AoIntegrals water({{atom(8, 0, 0, 0), atom(1, .76, .58, 0),
                                  atom(1, -.76, .58, 0)}}, {"sto-3g"});
  const auto ref = tscf::run_rhf(water);
  auto crossed = ref;
  crossed.coefficients.col(0).swap(crossed.coefficients.col(3));
  std::swap(crossed.orbital_energies[0], crossed.orbital_energies[3]);
  tscf::Mp2Options options;
  options.compute_density = true;
  const auto expected = tscf::run_mp2(water, ref, options);
  const tscf::AoIntegrals parallel_water(water.molecule(), {"sto-3g"}, 4);
  const auto parallel = tscf::run_mp2(parallel_water, ref, options);
  require(parallel.density.isApprox(expected.density, 1e-12), "parallel MP2 density");
  int swaps = 0;
  const auto corrected = tscf::run_mp2(water, crossed, options,
      [&](const tscf::ProgressEvent& event) {
        if (const auto* swap = std::get_if<tscf::FrozenCoreSwap>(&event)) {
          require(swap->released == 0 && swap->frozen == 3, "reported core exchange");
          ++swaps;
        }
      });
  require(swaps == 1 && corrected.mo_order[0] == 3 && corrected.mo_order[3] == 0,
          "freeze oxygen 1s in the crossed reference");
  near(corrected.energy, expected.energy, 1e-12, "corrected MP2 energy");
  require(corrected.density.isApprox(expected.density, 1e-12), "corrected MP2 density");
  const auto original = directory / "original.molden", reordered = directory / "corrected.molden";
  tscf::write_mp2_natural_molden(original, water, ref, expected);
  tscf::write_mp2_natural_molden(reordered, water, crossed, corrected);
  std::ifstream first(original), second(reordered);
  using Reader = std::istreambuf_iterator<char>;
  require(first && second && std::equal(Reader(first), Reader(), Reader(second), Reader()),
          "corrected natural orbital export");
  const auto cc = tscf::run_ccsd_t(water, ref);
  const auto recovered = tscf::run_ccsd_t(water, crossed);
  near(recovered.ccsd_energy, cc.ccsd_energy, 1e-11, "corrected CCSD");
  near(recovered.triples_energy.value(), cc.triples_energy.value(), 1e-11, "corrected triples");
  options.frozen_core = false;
  const auto full = tscf::run_mp2(water, crossed, options);
  require(full.frozen == 0 && full.mo_order[0] == 0 && full.mo_order[3] == 3,
          "full correlation preserves occupied order");

  // Equal mixtures on either side of the boundary should not cause a swap.
  Eigen::Matrix2d mix;
  mix << 1, 1, -1, 1;
  crossed.coefficients.leftCols(2) = ref.coefficients.leftCols(2) * (mix / std::sqrt(2.0));
  crossed.coefficients.col(3) = ref.coefficients.col(3);
  require(tscf::detail::correlation_order(water, crossed, 1)[0] == 0,
          "ambiguous character preserves energy order");
}

// Compares every packed OO, OV and VV block with a direct dense transform.
// The virtual space crosses a projection tile and ends with a partial tile.
void check_pair_projection(const tscf::AoIntegrals& ao, const Matrix& coefficients) {
  constexpr std::size_t occupied = 4, active = 23;
  const Matrix c = coefficients.middleCols(1, active);
  const auto reference = tscf::detail::ovov_batch(ao, c, c, 0, active, 0);
  auto plan = tscf::detail::plan_ccsd_integrals(ao, active, occupied, 64 * 1024 * 1024,
                                              {0, 0, 1}, 0, {}, true);
  auto integrals = tscf::detail::make_ccsd_integrals(ao, c, occupied, {}, std::move(plan), {});
  require(integrals.virtual_blocks().size() == 1 && !integrals.virtual_read_buffer_size(),
          "single resident VV triangle");
  const auto* vv = integrals.read_virtual_block(integrals.virtual_blocks().front(), nullptr);
  for (std::size_t i = 0; i < active; ++i)
    for (std::size_t j = 0; j <= i; ++j)
      for (std::size_t k = 0; k <= i; ++k)
        for (std::size_t l = 0; l <= (k == i ? j : k); ++l) {
          const auto expected = reference[((i * active + j) * active + k) * active + l];
          if (j < occupied || l < occupied) {
            near(integrals.mixed(i, j, k, l), expected, 1e-11, "mixed MO pair");
          } else {
            const auto p = triangular_size(i - occupied) + j - occupied;
            const auto q = triangular_size(k - occupied) + l - occupied;
            near(vv[triangular_size(p) + q], expected, 1e-11, "VV pair triangle");
          }
        }
}

// Checks the last iterate of capped water RHF, then compares in-memory and
// disk-backed CCSD and checks scratch ownership, I/O accounting, and cleanup.
void water_storage(const fs::path& test_directory) {
  const tscf::AoIntegrals water({{atom(8, 0, -.07579, 0), atom(1, .86681, .60144, 0),
                                  atom(1, -.86681, .60144, 0)}}, {"aug-cc-pvdz"});
  {
    tscf::RhfOptions one_iteration;
    one_iteration.max_iterations = 1;
    const auto capped = tscf::run_rhf(water, one_iteration);
    require(!capped.converged && capped.iterations == 1 && capped.occupied == 5,
            "capped RHF returns the first iterate");
    const Matrix& coefficients = capped.coefficients;
    const Matrix& overlap = water.overlap();
    require(coefficients.rows() == overlap.rows() && coefficients.cols() == 41 &&
            capped.orbital_energies.size() == coefficients.cols() &&
            capped.orbital_energies.allFinite(), "capped RHF returns all orbitals and energies");
    const Matrix identity = Matrix::Identity(coefficients.cols(), coefficients.cols());
    near((coefficients.transpose() * overlap * coefficients - identity).norm(),
         0.0, 1e-10, "capped RHF orbitals are orthonormal");
    const auto occupied = coefficients.leftCols(capped.occupied);
    near((capped.density - occupied * occupied.transpose()).norm(),
         0.0, 1e-12, "capped RHF density matches its occupied orbitals");
  }
  const auto rhf = tscf::run_rhf(water);
  check_pair_projection(water, rhf.coefficients);
  tscf::CcsdOptions options;
  options.scratch_directory = test_directory / "water-scratch";
  const auto frozen = tscf::run_ccsd(water, rhf, options);
  check_energy(rhf, frozen, -76.2428966252335, -.2395425667941, "water frozen-core CCSD");
  require(frozen.frozen == 1 && frozen.occupied == 4 && frozen.virtuals == 36,
          "water orbital counts");
  require(!fs::exists(options.scratch_directory), "in-memory test must not make a scratch directory");
  auto full_options = options;
  full_options.frozen_core = false;
  const auto full = tscf::run_ccsd(water, rhf, full_options);
  check_energy(rhf, full, -76.2449541580013, -.2416000995619, "water full CCSD");

  auto invalid = options;
  invalid.memory_bytes = 64;
  fails_with([&] { tscf::run_ccsd(water, rhf, invalid); }, "memory budget");

  options.memory_bytes = 5 * 1024 * 1024;
  const tscf::detail::CcsdStorageLimits small_volumes{64 * 1024, 256 * 1024};
  const auto virtual_bytes = triangular_size(triangular_size(frozen.virtuals)) * sizeof(double);
  std::mutex mutex;
  std::condition_variable ready;
  int planned = 0;
  // Waits for both jobs to allocate scratch before either starts transforming.
  // Checks one complete packed virtual scan per iteration and matching energy.
  auto disk_job = [&] {
    int samples = 0;
    const auto result = tscf::detail::run_ccsd_with_storage(water, rhf, options,
        [&](const tscf::ProgressEvent& event) {
          if (const auto* plan = std::get_if<tscf::CcsdIntegralPlan>(&event)) {
            require(plan->half_transform_volumes > 1 && plan->virtual_volumes > 1,
                    "test must exercise multi-volume disk paths");
            require(plan->half_transform_block_bytes <= small_volumes.block_bytes &&
                    plan->virtual_block_bytes <= small_volumes.block_bytes,
                    "I/O blocks must respect the selected size");
            std::unique_lock<std::mutex> lock(mutex);
            if (++planned == 2) {
              require(std::distance(fs::directory_iterator(options.scratch_directory),
                                    fs::directory_iterator{}) == 2,
                      "concurrent jobs need private scratch directories");
              ready.notify_all();
            } else {
              require(ready.wait_for(lock, std::chrono::seconds(10), [&] { return planned == 2; }),
                      "both scratch jobs must start");
            }
          } else if (const auto* iteration = std::get_if<tscf::CcsdIteration>(&event)) {
            require(iteration->bytes_read == virtual_bytes, "one packed virtual scan per iteration");
            ++samples;
          }
        }, small_volumes);
    require(result.converged && samples == result.iterations, "disk CCSD must converge");
    near(result.energy, frozen.energy, 1e-10, "disk and memory correlation energy");
  };
  auto first = std::async(std::launch::async, disk_job);
  disk_job();
  first.get();
  require(fs::is_empty(options.scratch_directory), "successful jobs must clean their scratch files");

  for (int threads : {2, 4}) {
    const tscf::AoIntegrals threaded_water(water.molecule(), {"aug-cc-pvdz"}, threads);
    const auto active = frozen.occupied + frozen.virtuals;
    const auto roomy = tscf::detail::plan_ccsd_integrals(threaded_water, active, frozen.occupied,
        options.memory_bytes, {3 * 1024 * 1024, 64 * 1024, threads}, 0, small_volumes, true);
    require(roomy.iteration_workers == threads && roomy.disk_virtuals &&
            roomy.peak_workspace_bytes <= options.memory_bytes,
            "disk CCSD retains the requested iteration team");
    fails_with([&] {
      tscf::detail::plan_ccsd_integrals(threaded_water, active, frozen.occupied,
          options.memory_bytes, {3 * 1024 * 1024, options.memory_bytes, threads},
          0, small_volumes, true);
    }, "requested threads " + std::to_string(threads));
    int scans = 0;
    const auto threaded = tscf::detail::run_ccsd_with_storage(threaded_water, rhf, options,
        [&](const tscf::ProgressEvent& event) {
          if (const auto* plan = std::get_if<tscf::CcsdIntegralPlan>(&event))
            require(plan->half_transform_volumes > 1 && plan->virtual_volumes > 1,
                    "threaded CCSD uses multi-volume storage");
          if (const auto* iteration = std::get_if<tscf::CcsdIteration>(&event)) {
            require(iteration->bytes_read == virtual_bytes, "threaded CCSD scans once per iteration");
            ++scans;
          }
        }, small_volumes);
    require(threaded.converged && scans == threaded.iterations, "threaded disk CCSD converges");
    near(threaded.energy, frozen.energy, 1e-9, "threaded disk CCSD energy");
    near((threaded.t1 - frozen.t1).cwiseAbs().maxCoeff(), 0, 1e-10, "threaded disk CCSD singles");
    near((threaded.t2 - frozen.t2).cwiseAbs().maxCoeff(), 0, 1e-10, "threaded disk CCSD doubles");
    require(fs::is_empty(options.scratch_directory), "threaded disk CCSD cleans its scratch files");
  }

  // Truncate the remaining virtual volumes after the transform to force
  // a short read.
  fails_with([&] {
    tscf::detail::run_ccsd_with_storage(water, rhf, options,
        [&](const tscf::ProgressEvent& event) {
          if (!std::holds_alternative<tscf::CcsdIntegralProgress>(event)) return;
          const auto job = fs::directory_iterator(options.scratch_directory)->path();
          for (const auto& file : fs::directory_iterator(job)) {
            require(file.path().filename().string().rfind("vvvv-", 0) == 0,
                    "half-transform volumes must be reclaimed");
            fs::resize_file(file.path(), 0);
          }
        }, small_volumes);
  }, "reading scratch path");
  require(fs::is_empty(options.scratch_directory), "failed jobs must clean their scratch files");

  // Occupy the first half-transform filename with a directory to force
  // an open failure.
  fails_with([&] {
    tscf::detail::run_ccsd_with_storage(water, rhf, options,
        [&](const tscf::ProgressEvent& event) {
          if (!std::holds_alternative<tscf::CcsdIntegralPlan>(event)) return;
          const auto job = fs::directory_iterator(options.scratch_directory)->path();
          fs::create_directory(job / "half-0.bin");
        }, small_volumes);
  }, "opening for write scratch path");
  require(fs::is_empty(options.scratch_directory), "write failures must clean scratch paths");

  options.scratch_directory = test_directory / "not-a-directory";
  std::ofstream(options.scratch_directory) << "regular file\n";
  fails_with([&] {
    tscf::detail::run_ccsd_with_storage(water, rhf, options, {}, small_volumes);
  }, "preparing scratch directory");
}

// Checks water CCSD(T) energies, skipped triples on nonconvergence, orbital
// rotation invariance, two-thread execution, and scratch
// release before triples.
void water_triples(const fs::path& test_directory) {
  const tscf::AoIntegrals water({{atom(8, 0, -.07579, 0), atom(1, .86681, .60144, 0),
                                  atom(1, -.86681, .60144, 0)}}, {"aug-cc-pvdz"});
  const auto rhf = tscf::run_rhf(water);
  tscf::CcsdOptions options;
  options.scratch_directory = test_directory / "triples-scratch";
  std::optional<tscf::MemoryEstimate> ram_ccsd_memory, ram_triples_memory;
  const auto frozen = tscf::run_ccsd_t(water, rhf, options,
      [&](const tscf::ProgressEvent& event) {
        if (const auto* memory = std::get_if<tscf::MemoryEstimate>(&event)) {
          if (memory->stage == tscf::MemoryStage::ccsd) ram_ccsd_memory = *memory;
          if (memory->stage == tscf::MemoryStage::triples) ram_triples_memory = *memory;
        }
      });
  check_triples(rhf, frozen, -.006424476847020, -76.249321102091713,
                "water frozen-core PySCF CCSD(T)");
  require(frozen.frozen == 1 && frozen.occupied == 4 && frozen.virtuals == 36,
          "water frozen-core CCSD(T) orbital counts");
  const std::size_t active = frozen.occupied + frozen.virtuals;
  const auto virtual_pairs = triangular_size(frozen.virtuals);
  const auto mixed_pairs = triangular_size(active) - virtual_pairs;
  const auto ov = frozen.occupied * frozen.virtuals;
  const auto retained = water.retained_memory_bytes() + sizeof(double) *
      (rhf.coefficients.size() + rhf.orbital_energies.size() + rhf.density.size());
  const auto mixed_bytes = (mixed_pairs + 1) * sizeof(std::size_t) +
      (triangular_size(mixed_pairs) + mixed_pairs * virtual_pairs) * sizeof(double);
  const auto triples_retained = retained + mixed_bytes + sizeof(double) *
      (rhf.coefficients.rows() * active + active * active + ov + ov * ov);
  require(ram_ccsd_memory && ram_ccsd_memory->retained_bytes == retained &&
          ram_triples_memory && ram_triples_memory->retained_bytes == triples_retained,
          "(T) retains mixed integrals, active orbitals, Fock and amplitudes");

  auto full_options = options;
  full_options.frozen_core = false;
  const auto full = tscf::run_ccsd_t(water, rhf, full_options);
  check_triples(rhf, full, -.006453854903863, -76.251408012916428,
                "water full PySCF CCSD(T)");
  require(full.frozen == 0 && full.occupied == 5 && full.virtuals == 36,
          "water full CCSD(T) orbital counts");
  require(!fs::exists(options.scratch_directory), "in-memory triples must not create scratch");

  auto incomplete_options = options;
  incomplete_options.max_iterations = 1;
  const auto incomplete = tscf::run_ccsd_t(water, rhf, incomplete_options,
      [](const tscf::ProgressEvent& event) {
        require(!std::holds_alternative<tscf::CcsdTriplesStarted>(event) &&
                !std::holds_alternative<tscf::CcsdTriplesCompleted>(event),
                "triples require converged CCSD");
      });
  require(!incomplete.triples_energy && incomplete.iterations == 1 &&
          std::isfinite(incomplete.ccsd_energy), "unconverged CCSD(T) result");

  // Rotations within occupied and virtual spaces preserve the corresponding
  // projectors while exercising the driver's semicanonicalization.
  auto rotated = rhf;
  Matrix rotation(2, 2);
  rotation << .8, .6, -.6, .8;
  rotated.coefficients.middleCols(frozen.frozen, 2) *= rotation;
  rotated.coefficients.rightCols(2) *= rotation;
  const tscf::AoIntegrals threaded_water(water.molecule(), {"aug-cc-pvdz"}, 2);
  int triples_threads = 0;
  const auto threaded = tscf::run_ccsd_t(threaded_water, rotated, options,
      [&](const tscf::ProgressEvent& event) {
        if (const auto* start = std::get_if<tscf::CcsdTriplesStarted>(&event))
          triples_threads = start->threads;
      });
  require(threaded.triples_energy && triples_threads == 2, "two-thread triples run must complete");
  near(threaded.ccsd_energy, frozen.ccsd_energy, 1e-10, "CCSD after active orbital rotation");
  near(*threaded.triples_energy, *frozen.triples_energy, 1e-10,
       "triples after active orbital rotation and two-thread run");

  auto invalid = options;
  invalid.memory_bytes = 64;
  fails_with([&] { tscf::run_ccsd_t(water, rhf, invalid); }, "memory budget");

  options.memory_bytes = 5 * 1024 * 1024;
  const tscf::detail::CcsdStorageLimits small_volumes{64 * 1024, 256 * 1024};
  int transforms = 0, starts = 0;
  std::optional<double> iteration_seconds, triples_seconds;
  bool disk_ccsd_reported = false, disk_triples_reported = false;
  bool total_reported = false;
  const auto disk = tscf::detail::run_ccsd_t_with_storage(water, rhf, options,
      [&](const tscf::ProgressEvent& event) {
        if (const auto* memory = std::get_if<tscf::MemoryEstimate>(&event)) {
          if (memory->stage == tscf::MemoryStage::ccsd) {
            require(!disk_ccsd_reported && transforms == 0 &&
                    memory->retained_bytes == retained &&
                    memory->peak_disk_bytes > 0 && !ram_ccsd_memory->peak_disk_bytes &&
                    memory->workspace_bytes < ram_ccsd_memory->workspace_bytes,
                    "CCSD reports the reduced workspace for its selected disk layout");
            disk_ccsd_reported = true;
          } else if (memory->stage == tscf::MemoryStage::triples) {
            require(starts == 1 && !disk_triples_reported &&
                    memory->retained_bytes == triples_retained &&
                    !memory->peak_disk_bytes &&
                    memory->workspace_bytes == ram_triples_memory->workspace_bytes,
                    "(T) holds the same data after releasing RAM or disk virtual integrals");
            disk_triples_reported = true;
          }
        } else if (const auto* plan = std::get_if<tscf::CcsdIntegralPlan>(&event)) {
          require(disk_ccsd_reported, "CCSD reports memory before transforming");
          require(plan->half_transform_volumes > 1 && plan->virtual_volumes > 1,
                  "triples test must exercise multi-volume CCSD storage");
          ++transforms;
        } else if (const auto* iterations = std::get_if<tscf::CcsdIterationsTiming>(&event)) {
          require(transforms == 1 && !iteration_seconds && valid_wall_time(iterations->elapsed_seconds),
                  "CCSD iteration stage timing follows integral transformation");
          iteration_seconds = iterations->elapsed_seconds;
        } else if (std::holds_alternative<tscf::CcsdTriplesStarted>(event)) {
          require(iteration_seconds && starts == 0, "triples follow the CCSD iteration stage");
          require(fs::is_empty(options.scratch_directory), "release CCSD scratch before triples");
          ++starts;
        } else if (const auto* triples = std::get_if<tscf::CcsdTriplesCompleted>(&event)) {
          require(starts == 1 && disk_triples_reported && !triples_seconds &&
                  valid_wall_time(triples->elapsed_seconds),
                  "triples timing follows the start event");
          triples_seconds = triples->elapsed_seconds;
        } else if (const auto* total = std::get_if<tscf::CcsdTiming>(&event)) {
          require(iteration_seconds && triples_seconds && !total_reported && total->with_triples &&
                  valid_wall_time(total->elapsed_seconds) &&
                  total->elapsed_seconds >= *iteration_seconds + *triples_seconds,
                  "CCSD(T) total time covers the iterations and triples stages");
          total_reported = true;
        }
      }, small_volumes);
  require(disk.triples_energy && total_reported,
          "disk CCSD(T) must complete with one integral transform");
  near(disk.ccsd_energy, frozen.ccsd_energy, 1e-10, "disk and memory CCSD in triples run");
  near(*disk.triples_energy, *frozen.triples_energy, 1e-10, "disk and memory triples correction");
}

// Exercises a sparse write beyond the signed 32-bit offset range and verifies
// volume rollover and insufficient-space handling.
void scratch_offsets(const fs::path& path) {
  namespace detail = tscf::detail;
  const detail::ScratchDirectory scratch(path, 0);
  detail::ScratchLayout layout(detail::scratch_volume_bytes);
  const std::size_t gib = std::size_t{1} << 30;
  layout.append(3 * gib);
  const auto large_offset = layout.append(sizeof(double));
  const auto next_volume = layout.append(gib);
  require(large_offset.offset == 3 * gib && next_volume.volume == 1 && next_volume.offset == 0,
          "64-bit offsets and file boundary");
  detail::ScratchVolumes volumes(scratch, "offset");
  const double expected = 1.25;
  volumes.write(large_offset, 0, &expected, 1);
  double actual = 0.0;
  volumes.read(large_offset, &actual);
  near(actual, expected, 0, "read back the sparse volume after the 32-bit boundary");
  volumes.release(large_offset.volume);
  fails_with([&] {
    const detail::ScratchDirectory unavailable(path, std::numeric_limits<std::size_t>::max());
  }, "requires");
}

}  // namespace

// Runs the suite in a private temporary directory and reports
// a failing assertion.
int main() {
  try {
    const tscf::detail::ScratchDirectory suite(fs::temp_directory_path(), 0);
    thread_limits();
    dynamic_tasks();
    amplitude_update();
    molecular_cases();
    mixed_basis(suite.path());
    metal_cores();
    core_ordering(suite.path());
    scratch_offsets(suite.path());
    water_storage(suite.path());
    water_triples(suite.path());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
