#pragma once

#include "tscf/ccsd.hpp"
#include "tscf/mp2.hpp"

#include <filesystem>
#include <string>

namespace tscf::cli {

enum class Method { rhf, mp2, ccsd, ccsd_t };

struct Job {
  Method method;
  Molecule molecule;
  BasisOptions basis;
  int threads;
  std::size_t memory_limit;
  Mp2Options mp2;
  CcsdOptions ccsd;
  std::string input_text;
};

Job read_job(const std::filesystem::path& filename);

}  // namespace tscf::cli
