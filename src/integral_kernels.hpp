#pragma once

#include "tscf/integrals.hpp"
#include "execution.hpp"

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

std::tuple<shellpair_list_t, shellpair_data_t> compute_shellpairs(
    const BasisSet& basis, int threads, const ProgressCallback& progress = {});
Matrix compute_overlap(const BasisSet& basis, const shellpair_list_t& pairs, int threads);
Matrix compute_kinetic(const BasisSet& basis, const shellpair_list_t& pairs, int threads);
Matrix compute_nuclear(const BasisSet& basis, const shellpair_list_t& pairs,
                       const PointCharges& charges, int threads);
Matrix compute_schwarz(const BasisSet& basis, int threads, const ProgressCallback& progress = {});
Matrix compute_do_ints(const BasisSet& basis, const BasisSet& second_basis,
                       bool use_2norm, int threads);
Matrix compute_2body_2index_ints(const BasisSet& basis, int threads);
Matrix compute_2body_fock(const BasisSet& basis, const Matrix& density,
                          const shellpair_list_t& pairs, const shellpair_data_t& pair_data,
                          double precision, const Matrix& schwarz, int threads,
                          const ProgressCallback& progress = {});

}  // namespace tscf::detail
