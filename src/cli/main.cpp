// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// CLI entry point for a single-point calculation. Reads one job, runs RHF
// and any requested correlation method, and exports orbitals on success.

#include "input.hpp"
#include "memory_limit.hpp"
#include "report.hpp"

#include "common/array_size.hpp"
#include "tscf/orbitals.hpp"

#include <chrono>
#include <exception>
#include <iostream>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace {

// Consumes a parsed job with its process limit already applied. Reports
// progress and writes Molden output in the working directory. Returns 1 for
// nonconvergence or unavailable requested orbitals. Lets exceptions propagate.
int run_job(tscf::cli::Job job, const tscf::cli::Report& report,
            const tscf::cli::Report& errors) {
  report.resources(job.threads, job.memory_limit);
  const auto progress = report.progress_callback(job.debug);
  // Adds the AO count once the basis size is known.
  const tscf::ProgressCallback ao_progress = [&](const tscf::ProgressEvent& event) {
    if (const auto* started = std::get_if<tscf::ShellPairsStarted>(&event))
      report.basis_functions(started->basis_functions);
    progress(event);
  };
  const tscf::AoIntegrals integrals(std::move(job.molecule), std::move(job.basis),
                                   job.threads, ao_progress);
  report.molecule(integrals);
  report.input_file(job.input_text);
  report.rhf_started(job.rhf, job.scf_preset);
  if (job.rhf.integrals.mode != tscf::ScfIntegralMode::four_center)
    job.rhf.memory_bytes = tscf::cli::working_memory_budget(job.memory_limit);
  const auto hf = tscf::run_rhf(integrals, job.rhf, progress);
  if (!hf.converged) {
    errors.rhf_not_converged(hf.iterations);
    return 1;
  }
  report.rhf_result(hf);

  tscf::Mp2Result mp2;
  const bool local = job.method == tscf::cli::Method::dlpno_mp2 ||
                     job.method == tscf::cli::Method::ri_dlpno_mp2;
  if (local || job.method == tscf::cli::Method::mp2 || job.method == tscf::cli::Method::ri_mp2) {
    job.mp2.memory_bytes = tscf::cli::working_memory_budget(job.memory_limit);
    report.mp2_started(job.mp2.integrals.ri, local);
    if (local) {
      job.local.ccsd.mp2.memory_bytes = job.mp2.memory_bytes;
      const auto result = tscf::run_dlpno_mp2(integrals, hf, job.local.ccsd.mp2, progress);
      if (!result.converged) {
        errors.error("DLPNO-MP2 did not converge after " + std::to_string(result.iterations) +
                     " iterations");
        return 1;
      }
      mp2.energy = result.corrected_energy.value();
      mp2.frozen = result.frozen;
      mp2.occupied = hf.occupied - result.frozen;
    } else {
      mp2 = tscf::run_mp2(integrals, hf, job.mp2, progress);
    }
    report.mp2_result(hf, mp2, job.mp2.frozen_core);
  } else if (job.local.ccsd.mp2.prepare_cc) {
    job.local.ccsd.mp2.memory_bytes = tscf::cli::working_memory_budget(job.memory_limit);
    report.local_cc_started(job.local, job.local_triples);
    tscf::DlpnoCcsdTResult local_result;
    if (job.local_triples)
      local_result = tscf::run_dlpno_ccsd_t(integrals, hf, job.local, progress);
    else
      local_result.ccsd = tscf::run_dlpno_ccsd(integrals, hf, job.local.ccsd, progress);
    const auto& result = local_result.ccsd;
    if (!result.converged) {
      const bool cc = result.mp2.converged;
      errors.error(std::string(cc ? "DLPNO-CCSD" : "DLPNO-MP2") + " did not converge after " +
                   std::to_string(cc ? result.iterations : result.mp2.iterations) + " iterations");
      return 1;
    }
    if (job.local_triples && !local_result.converged) {
      errors.error("DLPNO-CCSD(T) did not converge after " +
                   std::to_string(local_result.iterations) + " iterations");
      return 1;
    }
    report.local_cc_result(hf, local_result, job.local_triples, job.local.mode);
  } else if (job.method == tscf::cli::Method::ccsd) {
    job.ccsd.memory_bytes = tscf::cli::working_memory_budget(job.memory_limit);
    report.ccsd_started(job.ccsd, false);
    const auto ccsd = tscf::run_ccsd(integrals, hf, job.ccsd, progress);
    if (!ccsd.converged) {
      errors.ccsd_not_converged(ccsd.iterations);
      return 1;
    }
    report.ccsd_result(hf, ccsd, job.ccsd.frozen_core);
  } else if (job.method == tscf::cli::Method::ccsd_t) {
    job.ccsd.memory_bytes = tscf::cli::working_memory_budget(job.memory_limit);
    report.ccsd_started(job.ccsd, true);
    const auto ccsd_t = tscf::run_ccsd_t(integrals, hf, job.ccsd, progress);
    if (!ccsd_t.triples_energy) {
      errors.ccsd_not_converged(ccsd_t.iterations);
      return 1;
    }
    report.ccsd_t_result(hf, ccsd_t, job.ccsd.frozen_core);
  }

  constexpr auto hf_filename = "hf.molden";
  tscf::write_hf_molden(hf_filename, integrals, hf, progress,
                      tscf::detail::array_bytes<double>(mp2.density.size()));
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

// Handles help or runs one input file, translating job exceptions to CLI errors
// and reporting elapsed wall time for every attempted calculation.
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

  const auto start = std::chrono::steady_clock::now();
  int status = 1;
  try {
    status = run_job(tscf::cli::read_job(argv[1]), report, errors);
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
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  (status == 0 ? report : errors).job_wall_time(elapsed.count());
  return status;
}
