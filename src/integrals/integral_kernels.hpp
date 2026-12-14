// Libint kernels for AO matrices, shell screening, and direct RHF Fock builds.
#pragma once

#include "tscf/integrals.hpp"

#include <libint2.hpp>

#if !LIBINT2_CONSTEXPR_STATICS
#include <libint2/statics_definition.h>
#endif

#include <tuple>
#include <unordered_map>

namespace tscf::detail {

using libint2::BasisSet;
using libint2::BraKet;
using libint2::Operator;
using libint2::ScreeningMethod;
using libint2::Shell;
using PointCharges = libint2::operator_traits<Operator::nuclear>::oper_params_type;

using shellpair_list_t = std::unordered_map<size_t, std::vector<size_t>>;
using shellpair_data_t = std::vector<std::vector<std::unique_ptr<const libint2::ShellPair>>>;

// Builds sorted lists of significant shell partners and matching Libint
// preprocessing data. Each list covers the lower triangle for that shell.
std::tuple<shellpair_list_t, shellpair_data_t> compute_shellpairs(
    const BasisSet& basis, int threads, const ProgressCallback& progress = {});
// Returns the AO overlap matrix using the prepared shell partners.
Matrix compute_overlap(const BasisSet& basis, const shellpair_list_t& pairs, int threads);
// Returns the Cartesian first moments for the prepared shell partners.
std::array<Matrix, 3> compute_position(const BasisSet& basis, const shellpair_list_t& pairs,
                                       int threads);
// Returns the AO kinetic-energy matrix using the prepared shell partners.
Matrix compute_kinetic(const BasisSet& basis, const shellpair_list_t& pairs, int threads);
// Returns the AO attraction matrix for the specified point charges.
Matrix compute_nuclear(const BasisSet& basis, const shellpair_list_t& pairs,
                       const PointCharges& charges, int threads);
// Returns Coulomb Schwarz bounds indexed by the two shell indices.
Matrix compute_schwarz(const BasisSet& basis, int threads, const ProgressCallback& progress = {});
// Returns delta-operator Schwarz bounds for pairs drawn from two bases.
// An empty `second_basis` reuses `basis`. Selects the Frobenius norm with
// `use_2norm` and the largest absolute element otherwise, before
// the square root.
Matrix compute_do_ints(const BasisSet& basis, const BasisSet& second_basis,
                       bool use_2norm, int threads);
// Returns the two-center Coulomb matrix in the supplied AO basis.
Matrix compute_2body_2index_ints(const BasisSet& basis, int threads);
// Contracts screened AO Coulomb integrals with a per-spin density or density
// increment. The shell partners, preprocessing data, and bounds must match
// the basis. Returns symmetric 2J - K, or -K for exchange_only.
Matrix compute_2body_fock(const BasisSet& basis, const Matrix& density,
                          const shellpair_list_t& pairs, const shellpair_data_t& pair_data,
                          double precision, const Matrix& schwarz, int threads,
                          const ProgressCallback& progress = {}, bool exchange_only = false);

}  // namespace tscf::detail
