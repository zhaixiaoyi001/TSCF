/*
 *  Original file: hartree-fock++.cc
 *  Modified by Xiaoyi Zhai, code for MP2 energy calculation was added.
 *  Copyright (C) 2004-2026 Edward F. Valeev
 *
 *  This file is part of Libint library.
 *
 *  Libint library is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Libint library is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 *
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with Libint library.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include "input.hpp"
#include "memory_limit.hpp"
#include "report.hpp"
#include "tscf/orbitals.hpp"

#include <exception>
#include <iostream>
#include <new>
#include <string>
#include <string_view>
#include <utility>

namespace {

int run_job(tscf::cli::Job job, const tscf::cli::Report& report,
            const tscf::cli::Report& errors) {
  report.resources(job.threads, job.memory_limit);
  const auto progress = report.progress_callback();
  const tscf::AoIntegrals integrals(std::move(job.molecule), std::move(job.basis),
                                   job.threads, progress);
  report.molecule(integrals);
  const auto hf = tscf::run_rhf(integrals, {}, progress);
  if (!hf.converged) {
    errors.rhf_not_converged(hf.iterations);
    return 1;
  }
  report.rhf_result(hf);

  tscf::Mp2Result mp2;
  if (job.method == tscf::cli::Method::mp2) {
    job.mp2.memory_bytes = tscf::cli::correlation_memory_budget(job.memory_limit);
    mp2 = tscf::run_mp2(integrals, hf, job.mp2, progress);
    report.mp2_result(hf, mp2, job.mp2.frozen_core);
  } else if (job.method == tscf::cli::Method::ccsd) {
    job.ccsd.memory_bytes = tscf::cli::correlation_memory_budget(job.memory_limit);
    const auto ccsd = tscf::run_ccsd(integrals, hf, job.ccsd, progress);
    if (!ccsd.converged) {
      errors.ccsd_not_converged(ccsd.iterations);
      return 1;
    }
    report.ccsd_result(hf, ccsd, job.ccsd.frozen_core);
  }

  constexpr auto hf_filename = "hf.molden";
  tscf::write_hf_molden(hf_filename, integrals, hf);
  report.hf_orbitals_written(hf_filename);
  if (job.mp2.compute_density) {
    if (mp2.skip_reason != tscf::Mp2SkipReason::none) {
      errors.mp2_natural_orbitals_skipped(mp2.skip_reason);
      return 1;
    }
    constexpr auto mp2_filename = "mp2-no.molden";
    tscf::write_mp2_natural_molden(mp2_filename, integrals, hf, mp2);
    report.mp2_natural_orbitals_written(mp2_filename);
  }
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  const tscf::cli::Report report(std::cout);
  const tscf::cli::Report errors(std::cerr);
  if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
    report.usage(argv[0]);
    return 0;
  }
  if (argc != 2) {
    errors.usage(argv[0]);
    return 1;
  }

  try {
    return run_job(tscf::cli::read_job(argv[1]), report, errors);
  } catch (const std::bad_alloc&) {
    errors.memory_error();
  } catch (const std::exception& error) {
    errors.error(error.what());
  } catch (const std::string& error) {
    errors.error(error);
  } catch (const char* error) {
    errors.error(error);
  } catch (...) {
    errors.unknown_error();
  }
  return 1;
}
