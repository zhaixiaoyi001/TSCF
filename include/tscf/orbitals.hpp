// Molden export for RHF canonical orbitals and MP2 natural orbitals.
#pragma once

#include "tscf/mp2.hpp"

namespace tscf {

// Writes the RHF orbitals from a matching, converged reference. Replaces the
// destination after the write succeeds. Throws for invalid input
// or I/O failure.
void write_hf_molden(const std::string& filename, const AoIntegrals& integrals,
                     const RhfResult& reference);
// Performs the same export with an optional memory progress event. Include
// any other live calculation data in `extra_retained_bytes`.
void write_hf_molden(const std::string& filename, const AoIntegrals& integrals,
                     const RhfResult& reference, const ProgressCallback& progress,
                     std::size_t extra_retained_bytes = 0);

// Writes natural orbitals from a completed MP2 calculation with a density and
// its matching converged RHF reference. Replaces the destination after a
// successful write. Throws for invalid input, diagonalization, or I/O failure.
void write_mp2_natural_molden(const std::string& filename,
                              const AoIntegrals& integrals,
                              const RhfResult& reference, const Mp2Result& mp2,
                              const ProgressCallback& progress = {});

}  // namespace tscf
