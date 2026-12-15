// Parsed single-point job options and the CLI input-file entry point.
#pragma once

#include "input_file.hpp"
#include "tscf/ccsd.hpp"
#include "tscf/mp2.hpp"
#include "tscf/dlpno.hpp"

#include <filesystem>
#include <string>

namespace tscf::cli {

// Owns the parsed molecule, settings, and input text used in the job report.
struct Job {
  Method method;
  Molecule molecule;
  BasisOptions basis;
  bool debug = false;
  int threads;
  std::size_t memory_limit;
  RhfOptions rhf;
  std::string scf_preset;
  Mp2Options mp2;
  DlpnoCcsdTOptions local;
  bool local_triples = false;
  CcsdOptions ccsd;
  std::string input_text;
};

// Reads a .inp file and applies its process-wide %mem limit before parsing the
// remaining sections. Throws for input, file, or address-space limit errors.
Job read_job(const std::filesystem::path& filename);

}  // namespace tscf::cli
