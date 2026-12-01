#pragma once

#include "tscf/ccsd.hpp"

namespace tscf::detail {

class CcsdIntegrals;

std::size_t semicanonical_workspace_bytes(std::size_t ao, std::size_t active);
void semicanonicalize(Matrix& coefficients, Matrix& fock, Eigen::Index occupied);

std::size_t triples_workspace_bytes(std::size_t occupied, std::size_t virtuals, int threads);
double ccsd_triples_energy(const Matrix& fock, const Matrix& t1, const Matrix& t2,
                           const CcsdIntegrals& integrals, int threads,
                           const ProgressCallback& progress);

}  // namespace tscf::detail
