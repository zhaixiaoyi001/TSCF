#pragma once

#include "tscf/ccsd.hpp"
#include "tscf/mp2.hpp"

#include <iosfwd>
#include <string_view>

namespace tscf::cli {

class Report {
 public:
  explicit Report(std::ostream& output) : output_(output) {}

  ProgressCallback progress_callback() const;

  void usage(std::string_view program) const;
  void resources(int threads, std::size_t memory_limit, std::size_t basis_functions) const;
  void molecule(const AoIntegrals& integrals) const;
  void input_file(std::string_view text) const;
  void rhf_started(const RhfOptions& options) const;
  void mp2_started() const;
  void ccsd_started(const CcsdOptions& options, bool with_triples) const;
  void rhf_result(const RhfResult& result) const;
  void mp2_result(const RhfResult& hf, const Mp2Result& mp2, bool frozen_core) const;
  void ccsd_result(const RhfResult& hf, const CcsdResult& ccsd, bool frozen_core) const;
  void ccsd_t_result(const RhfResult& hf, const CcsdTResult& ccsd_t, bool frozen_core) const;
  void hf_orbitals_written(std::string_view filename) const;
  void mp2_natural_orbitals_written(std::string_view filename) const;
  void job_wall_time(double seconds) const;

  void rhf_not_converged(int iterations) const;
  void ccsd_not_converged(int iterations) const;
  void mp2_natural_orbitals_skipped(Mp2SkipReason reason) const;
  void memory_error() const;
  void unknown_error() const;
  void error(std::string_view message) const;

 private:
  std::ostream& output_;
};

}  // namespace tscf::cli
