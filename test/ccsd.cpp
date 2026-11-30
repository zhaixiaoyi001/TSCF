#include "tscf/ccsd.hpp"

#include "array_size.hpp"
#include "ccsd_integrals.hpp"
#include "ccsd_scratch.hpp"

#include <libint2/atom.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <fstream>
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

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void near(double actual, double expected, double tolerance, std::string_view label) {
  if (!(std::abs(actual - expected) <= tolerance)) {
    std::cerr.precision(16);
    std::cerr << label << ": expected " << expected << ", got " << actual << '\n';
    throw std::runtime_error(std::string(label));
  }
}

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

libint2::Atom atom(int z, double x, double y, double length) {
  constexpr double bohr = libint2::constants::codata_2018::bohr_to_angstrom;
  return {z, x / bohr, y / bohr, length / bohr};
}

void amplitude_update() {
  constexpr int o = 2, v = 3, n = o + v;
  std::vector<std::pair<int, int>> pairs;
  for (int i = 0; i < o; ++i)
    for (int j = 0; j <= i; ++j) pairs.emplace_back(i, j);
  for (int i = 0; i < o; ++i)
    for (int a = o; a < n; ++a) pairs.emplace_back(i, a);
  for (int a = o; a < n; ++a)
    for (int b = o; b <= a; ++b) pairs.emplace_back(a, b);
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
}

void check_energy(const tscf::RhfResult& hf, const tscf::CcsdResult& cc,
                  double total, double correlation, std::string_view label) {
  require(hf.converged && cc.converged, "RHF and CCSD must converge");
  near(hf.energy + cc.energy, total, 1e-7, label);
  near(cc.energy, correlation, 1e-7, label);
}

void molecular_cases() {
  const tscf::AoIntegrals hydrogen({{atom(1, 0, 0, 0), atom(1, 0, 0, .74)}}, {"sto-3g"});
  const auto h2_rhf = tscf::run_rhf(hydrogen);
  const auto h2_ccsd = tscf::run_ccsd(hydrogen, h2_rhf);
  check_energy(h2_rhf, h2_ccsd, -1.1372838344926, -.0205245270974, "H2 PySCF CCSD");
  near(h2_rhf.energy + h2_ccsd.energy, -1.1372838344883, 1e-7, "H2 PySCF FCI");
  tscf::CcsdOptions one_iteration;
  one_iteration.max_iterations = 1;
  const auto incomplete = tscf::run_ccsd(hydrogen, h2_rhf, one_iteration);
  require(!incomplete.converged && incomplete.iterations == 1 && incomplete.t2.allFinite(),
          "one iteration returns finite unconverged amplitudes");
  auto bad_reference = h2_rhf;
  bad_reference.converged = false;
  fails_with([&] { tscf::run_ccsd(hydrogen, bad_reference); }, "converged RHF");

  const tscf::AoIntegrals helium({{atom(2, 0, 0, 0)}}, {"sto-3g"});
  const auto he = tscf::run_ccsd(helium, tscf::run_rhf(helium));
  require(he.converged && he.virtuals == 0 && he.energy == 0 && he.iterations == 0,
          "empty virtual space");
  const tscf::AoIntegrals li_ion({{atom(3, 0, 0, 0)}, 1}, {"sto-3g"});
  const auto li = tscf::run_ccsd(li_ion, tscf::run_rhf(li_ion));
  require(li.converged && li.frozen == 1 && li.occupied == 0 && li.energy == 0,
          "empty active occupied space");

  const tscf::AoIntegrals hi({{atom(1, 0, 0, 0), atom(53, 0, 0, 1.61)}}, {"lanl2dz"});
  const auto hi_rhf = tscf::run_rhf(hi);
  const auto hi_ccsd = tscf::run_ccsd(hi, hi_rhf);
  require(hi.ecp_core_electrons().at(1) == 46 && hi_ccsd.frozen == 0 && hi_ccsd.occupied == 4,
          "HI ECP frozen-core count");
  check_energy(hi_rhf, hi_ccsd, -11.762213418305, -.036129307627, "HI PySCF CCSD");
}

void water_storage(const fs::path& test_directory) {
  const tscf::AoIntegrals water({{atom(8, 0, -.07579, 0), atom(1, .86681, .60144, 0),
                                  atom(1, -.86681, .60144, 0)}}, {"aug-cc-pvdz"});
  const auto rhf = tscf::run_rhf(water);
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

void scratch_offsets(const fs::path& path) {
  namespace detail = tscf::detail;
  const detail::ScratchDirectory scratch(path, 0);
  detail::ScratchLayout layout(detail::ccsd_volume_bytes);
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

int main() {
  try {
    const tscf::detail::ScratchDirectory suite(fs::temp_directory_path(), 0);
    amplitude_update();
    molecular_cases();
    scratch_offsets(suite.path());
    water_storage(suite.path());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
