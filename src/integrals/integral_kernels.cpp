// SPDX-License-Identifier: GPL-3.0-only
// Original Libint2 example: Copyright (C) 2004-2026 Edward F. Valeev

// Evaluates Libint AO matrices and screening bounds and contracts the
// RHF Fock term.

#include "integral_kernels.hpp"

#include "runtime/execution.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace tscf::detail {

namespace {

constexpr auto max_engine_precision = std::numeric_limits<double>::epsilon() / 1e10;
constexpr auto screening_method = ScreeningMethod::SchwarzInf;

// Computes one AO matrix per operator component over the supplied shell pairs.
// Omitted pairs remain zero. `oparams` configures the Libint operator.
template <Operator obtype, typename OperatorParams>
std::array<Matrix, libint2::operator_traits<obtype>::nopers> compute_1body_ints(
    const BasisSet& obs, const shellpair_list_t& shellpairs,
    int threads, OperatorParams oparams) {
  const auto n = obs.nbf();
  const auto nshells = obs.size();
  typedef std::array<Matrix, libint2::operator_traits<obtype>::nopers>
      result_type;
  const unsigned int nopers = libint2::operator_traits<obtype>::nopers;
  result_type result;
  for (auto& r : result) r = Matrix::Zero(n, n);

  // construct the 1-body integrals engine
  std::vector<libint2::Engine> engines(threads);
  engines[0] = libint2::Engine(obtype, obs.max_nprim(), obs.max_l(), 0);
  // pass operator params to the engine, e.g.
  // nuclear attraction ints engine needs to know where the charges sit ...
  // the nuclei are charges in this case; in QM/MM there will also be classical
  // charges
  engines[0].set_params(oparams);
  for (int i = 1; i < threads; ++i) {
    engines[i] = engines[0];
  }

  auto shell2bf = obs.shell2bf();

  // Handles one worker's shell pairs and writes their disjoint matrix blocks.
  auto compute = [&](int thread_id, int team_size) {
    const auto& buf = engines[thread_id].results();

    // loop over unique shell pairs, {s1,s2} such that s1 >= s2
    // this is due to the permutational symmetry of the real integrals over
    // Hermitian operators: (1|2) = (2|1)
    for (decltype(obs.size()) s1 = 0; s1 < nshells; ++s1) {
      auto bf1 = shell2bf[s1];  // first basis function in this shell
      auto n1 = obs[s1].size();

      auto s1_offset = s1 * (s1 + 1) / 2;
      for (auto s2 : shellpairs.at(s1)) {
        auto s12 = s1_offset + s2;
        if (s12 % team_size != thread_id) continue;

        auto bf2 = shell2bf[s2];
        auto n2 = obs[s2].size();

        auto n12 = n1 * n2;

        // compute shell pair; return is the pointer to the buffer
        engines[thread_id].compute(obs[s1], obs[s2]);

        for (unsigned int op = 0; op != nopers; ++op) {
          // "map" buffer to a const Eigen Matrix, and copy it to the
          // corresponding blocks of the result
          if (!buf[op]) continue;
          Eigen::Map<const Matrix> buf_mat(buf[op], n1, n2);
          result[op].block(bf1, bf2, n1, n2) = buf_mat;
          if (s1 != s2)  // if s1 >= s2, copy {s1,s2} to the corresponding
                         // {s2,s1} block, note the transpose!
            result[op].block(bf2, bf1, n2, n1) = buf_mat.transpose();
        }
      }
    }
  };  // compute lambda

  parallel_do(threads, compute);

  return result;
}

// Evaluates shell-pair self integrals without screening to obtain bounds for
// `Kernel`. Uses one triangle when both shells come from the same basis object.
template <libint2::Operator Kernel>
Matrix compute_schwarz_ints(
    const BasisSet& bs1, const BasisSet& _bs2, bool use_2norm,
    typename libint2::operator_traits<Kernel>::oper_params_type params,
    int threads, const ProgressCallback& progress) {
  const BasisSet& bs2 = (_bs2.empty() ? bs1 : _bs2);
  const auto nsh1 = bs1.size();
  const auto nsh2 = bs2.size();
  const auto bs1_equiv_bs2 = (&bs1 == &bs2);

  Matrix K = Matrix::Zero(nsh1, nsh2);

  // construct the 2-electron repulsion integrals engine
  using libint2::Engine;
  std::vector<Engine> engines(threads);

  // Primitive screening could underestimate the bounds used by later screening.
  auto epsilon = 0.;
  engines[0] = Engine(Kernel, std::max(bs1.max_nprim(), bs2.max_nprim()),
                      std::max(bs1.max_l(), bs2.max_l()), 0, epsilon, params);
  for (int i = 1; i < threads; ++i) {
    engines[i] = engines[0];
  }

  if (progress) progress(SchwarzBoundsStarted{static_cast<int>(Kernel)});

  libint2::Timers<1> timer;
  timer.set_now_overhead(25);
  timer.start(0);

  // Evaluates disjoint shell-pair bounds with this worker's engine.
  auto compute = [&](int thread_id, int team_size) {
    const auto& buf = engines[thread_id].results();

    // loop over permutationally-unique set of shells
    for (auto s1 = 0l, s12 = 0l; s1 != nsh1; ++s1) {
      auto n1 = bs1[s1].size();  // number of basis functions in this shell

      auto s2_max = bs1_equiv_bs2 ? s1 : nsh2 - 1;
      for (auto s2 = 0; s2 <= s2_max; ++s2, ++s12) {
        if (s12 % team_size != thread_id) continue;

        auto n2 = bs2[s2].size();
        auto n12 = n1 * n2;

        engines[thread_id].compute2<Kernel, BraKet::xx_xx, 0>(bs1[s1], bs2[s2],
                                                              bs1[s1], bs2[s2]);
        assert(buf[0] != nullptr &&
               "to compute Schwarz ints turn off primitive screening");

        // to apply Schwarz inequality to individual integrals must use the
        // "diagonal" elements to apply it to sets of functions (e.g. shells)
        // use the whole shell-set of ints here
        Eigen::Map<const Matrix> buf_mat(buf[0], n12, n12);
        auto norm2 =
            use_2norm ? buf_mat.norm() : buf_mat.lpNorm<Eigen::Infinity>();
        K(s1, s2) = std::sqrt(norm2);
        if (bs1_equiv_bs2) K(s2, s1) = K(s1, s2);
      }
    }
  };  // thread lambda

  parallel_do(threads, compute);

  timer.stop(0);
  if (progress) progress(SchwarzBoundsCompleted{timer.read(0)});

  return K;
}

// Returns the largest absolute AO entry per shell block for density screening.
Matrix compute_shellblock_norm(const BasisSet& obs, const Matrix& A) {
  const auto nsh = obs.size();
  Matrix Ash(nsh, nsh);

  auto shell2bf = obs.shell2bf();
  for (size_t s1 = 0; s1 != nsh; ++s1) {
    const auto& s1_first = shell2bf[s1];
    const auto& s1_size = obs[s1].size();
    for (size_t s2 = 0; s2 != nsh; ++s2) {
      const auto& s2_first = shell2bf[s2];
      const auto& s2_size = obs[s2].size();

      Ash(s1, s2) = A.block(s1_first, s2_first, s1_size, s2_size)
                        .lpNorm<Eigen::Infinity>();
    }
  }

  return Ash;
}

}  // namespace

Matrix compute_overlap(const BasisSet& basis, const shellpair_list_t& pairs, int threads) {
  using Traits = libint2::operator_traits<Operator::overlap>;
  return compute_1body_ints<Operator::overlap>(basis, pairs, threads, Traits::default_params())[0];
}

std::array<Matrix, 3> compute_position(const BasisSet& basis, const shellpair_list_t& pairs,
                                       int threads) {
  // Libint returns overlap followed by the three first moments.
  auto moments = compute_1body_ints<Operator::emultipole1>(
      basis, pairs, threads, std::array<double, 3>{});
  return {std::move(moments[1]), std::move(moments[2]), std::move(moments[3])};
}

Matrix compute_kinetic(const BasisSet& basis, const shellpair_list_t& pairs, int threads) {
  using Traits = libint2::operator_traits<Operator::kinetic>;
  return compute_1body_ints<Operator::kinetic>(basis, pairs, threads, Traits::default_params())[0];
}

Matrix compute_nuclear(const BasisSet& basis, const shellpair_list_t& pairs,
                       const PointCharges& charges, int threads) {
  return compute_1body_ints<Operator::nuclear>(basis, pairs, threads, charges)[0];
}

Matrix compute_schwarz(const BasisSet& basis, int threads, const ProgressCallback& progress) {
  using Traits = libint2::operator_traits<Operator::coulomb>;
  return compute_schwarz_ints<Operator::coulomb>(basis, BasisSet(), false,
                                                Traits::default_params(), threads, progress);
}

Matrix compute_do_ints(const BasisSet& bs1, const BasisSet& bs2,
                       bool use_2norm, int threads) {
  using Traits = libint2::operator_traits<Operator::delta>;
  return compute_schwarz_ints<Operator::delta>(bs1, bs2, use_2norm,
                                              Traits::default_params(), threads, {});
}

std::tuple<shellpair_list_t, shellpair_data_t> compute_shellpairs(
    const BasisSet& basis, int threads, const ProgressCallback& progress) {
  const auto nshells = basis.size();
  constexpr double threshold = 1e-12;
  const auto ln_max_engine_precision = std::log(max_engine_precision);
  std::vector<std::vector<size_t>> rows(nshells);
  shellpair_data_t data(nshells);
  if (progress) progress(ShellPairsStarted{static_cast<std::size_t>(basis.nbf())});
  libint2::Timers<1> timer;
  timer.start(0);

  // A higher angular momentum than in the preceding molecule can grow
  // Libint's shared Boys table. Complete that initialization on the caller
  // before workers acquire private engines, as in the RI integral kernels.
  const libint2::Engine prototype(Operator::coulomb, basis.max_nprim(), basis.max_l(), 0);
  // Screen each shell row independently and generate aligned Libint pair data.
  parallel_do(threads, [&](int thread_id, int team_size) {
    libint2::Engine overlap(Operator::overlap, basis.max_nprim(), basis.max_l(), 0);
    overlap.set_precision(0.0);
    auto coulomb = prototype;
    coulomb.set_precision(0.0);
    // Returns the Coulomb Schwarz factor for the two selected primitives.
    const auto schwarz_factor = [&](const Shell& s1, size_t p1, const Shell& s2,
                                    size_t p2) {
      const auto ps1 = s1.extract_primitive(p1, false);
      const auto ps2 = s2.extract_primitive(p2, false);
      const auto n12 = ps1.size() * ps2.size();
      const auto* values = coulomb.compute(ps1, ps2, ps1, ps2)[0];
      if (!values) return 0.0;
      return std::sqrt(Eigen::Map<const Matrix>(values, n12, n12).lpNorm<Eigen::Infinity>());
    };
    for (size_t i = thread_id; i < nshells; i += team_size) {
      const auto& first = basis[i];
      for (size_t j = 0; j <= i; ++j) {
        const auto& second = basis[j];
        if (first.O != second.O) {
          const auto* values = overlap.compute(first, second)[0];
          if (values == nullptr ||
              Eigen::Map<const Matrix>(values, first.size(), second.size()).norm() < threshold)
            continue;
        }
        rows[i].push_back(j);
        data[i].push_back(std::make_unique<libint2::ShellPair>(
            first, second, ln_max_engine_precision, screening_method, schwarz_factor));
      }
    }
  });

  shellpair_list_t pairs;
  pairs.reserve(nshells);
  size_t count = 0;
  for (size_t i = 0; i < nshells; ++i) {
    count += rows[i].size();
    pairs.emplace(i, std::move(rows[i]));
  }
  timer.stop(0);
  if (progress)
    progress(ShellPairsCompleted{count, nshells * (nshells + 1) / 2, timer.read(0)});
  return {std::move(pairs), std::move(data)};
}

Matrix compute_2body_fock(const BasisSet& obs, const Matrix& D,
                          const shellpair_list_t& shellpairs,
                          const shellpair_data_t& shellpair_data,
                          double precision, const Matrix& Schwarz,
                          int threads, const ProgressCallback& progress, bool exchange_only) {
  const auto n = obs.nbf();
  const auto nshells = obs.size();
  const auto do_schwarz_screen = Schwarz.cols() != 0 && Schwarz.rows() != 0;
  Matrix D_shblk_norm =
      compute_shellblock_norm(obs, D);  // matrix of infty-norms of shell blocks

  const double max_density = D_shblk_norm.maxCoeff();
  if (max_density == 0.0) return Matrix::Zero(n, n);
  const double fock_precision = precision;
  const double needed_engine_precision = fock_precision / max_density;
  if (needed_engine_precision <= max_engine_precision)
    throw std::invalid_argument("Fock precision exceeds the precomputed shell-pair precision");
  std::vector<Matrix> G(threads, Matrix::Zero(n, n));

  // construct the 2-electron repulsion integrals engine pool
  using libint2::Engine;
  std::vector<Engine> engines(threads);
  engines[0] = Engine(Operator::coulomb, obs.max_nprim(), obs.max_l(), 0);
  engines[0].set(screening_method);
  engines[0].set_precision(
      needed_engine_precision);  // N.B. precision will be adjusted for each
                                 // shellset
  if (progress) progress(FockPrecision{precision, engines[0].precision()});
  for (int i = 1; i < threads; ++i) {
    engines[i] = engines[0];
  }
  std::atomic<size_t> num_ints_computed{0};

  auto shell2bf = obs.shell2bf();

  // Contracts each worker's quartets into a private Fock contribution to
  // avoid races when permutationally related quartets touch the same block.
  auto lambda = [&](int thread_id, int team_size) {
    auto& engine = engines[thread_id];
    auto& g = G[thread_id];
    const auto& buf = engine.results();

    // loop over permutationally-unique set of shells
    size_t offset = thread_id, computed = 0;
    for (auto s1 = 0l; s1 != nshells; ++s1) {
      auto bf1_first = shell2bf[s1];  // first basis function in this shell
      auto n1 = obs[s1].size();       // number of basis functions in this shell

      const auto& partners = shellpairs.at(s1);
      for (size_t pair = 0; pair < partners.size(); ++pair) {
        const auto s2 = partners[pair];
        auto bf2_first = shell2bf[s2];
        auto n2 = obs[s2].size();
        const auto* sp12 = shellpair_data[s1][pair].get();

        // Exchange couples only cross-pairs. Within-pair densities matter
        // solely for the two Coulomb updates in a conventional build.
        const auto Dnorm12 = do_schwarz_screen && !exchange_only ? D_shblk_norm(s1, s2) : 0.;

        for (auto s3 = 0; s3 <= s1; ++s3) {
          // Carry the cyclic quartet assignment across rows, skipping
          // other workers' entries without changing summation order.
          const auto& row = shellpairs.at(s3);
          const auto length = s1 == s3 ? pair + 1 : row.size();
          auto k = offset;
          if (k >= length) {
            offset -= length;
            continue;
          }
          auto bf3_first = shell2bf[s3];
          auto n3 = obs[s3].size();
          const auto Dnorm123 =
              do_schwarz_screen
                  ? std::max(D_shblk_norm(s1, s3),
                             std::max(D_shblk_norm(s2, s3), Dnorm12))
                  : 0.;
          for (; k < length; k += team_size) {
            const auto s4 = row[k];
            const auto* sp34 = shellpair_data[s3][k].get();

            const auto Dnorm1234 =
                do_schwarz_screen
                    ? std::max(
                          D_shblk_norm(s1, s4),
                          std::max(D_shblk_norm(s2, s4),
                                   std::max(exchange_only ? 0. : D_shblk_norm(s3, s4), Dnorm123)))
                    : 0.;

            if (do_schwarz_screen &&
                Dnorm1234 * Schwarz(s1, s2) * Schwarz(s3, s4) < fock_precision)
              continue;

            auto bf4_first = shell2bf[s4];
            auto n4 = obs[s4].size();

            // compute the permutational degeneracy (i.e. # of equivalents) of
            // the given shell set
            auto s12_deg = (s1 == s2) ? 1 : 2;
            auto s34_deg = (s3 == s4) ? 1 : 2;
            auto s12_34_deg = (s1 == s3) ? (s2 == s4 ? 1 : 2) : 2;
            auto s1234_deg = s12_deg * s34_deg * s12_34_deg;

            // vary precision for each shellset to guarantee precision of the
            // contribution to the Fock matrix
            engine.set_precision(Dnorm1234 != 0. ? fock_precision / Dnorm1234
                                                 : needed_engine_precision);
            engine.compute2<Operator::coulomb, BraKet::xx_xx, 0>(
                obs[s1], obs[s2], obs[s3], obs[s4], sp12, sp34);
            const auto* buf_1234 = buf[0];
            if (buf_1234 == nullptr)
              continue;  // if all integrals screened out, skip to next quartet

            if (progress) computed += n1 * n2 * n3 * n4;

            // 1) each shell set of integrals contributes up to 6 shell sets of
            // the Fock matrix:
            //    F(a,b) += (ab|cd) * D(c,d)
            //    F(c,d) += (ab|cd) * D(a,b)
            //    F(b,d) -= 1/4 * (ab|cd) * D(a,c)
            //    F(b,c) -= 1/4 * (ab|cd) * D(a,d)
            //    F(a,c) -= 1/4 * (ab|cd) * D(b,d)
            //    F(a,d) -= 1/4 * (ab|cd) * D(b,c)
            // 2) each permutationally-unique integral (shell set) must be
            // scaled by its degeneracy,
            //    i.e. the number of the integrals/sets equivalent to it
            // 3) the end result must be symmetrized
            for (auto f1 = 0, f1234 = 0; f1 != n1; ++f1) {
              const auto bf1 = f1 + bf1_first;
              for (auto f2 = 0; f2 != n2; ++f2) {
                const auto bf2 = f2 + bf2_first;
                for (auto f3 = 0; f3 != n3; ++f3) {
                  const auto bf3 = f3 + bf3_first;
                  for (auto f4 = 0; f4 != n4; ++f4, ++f1234) {
                    const auto bf4 = f4 + bf4_first;

                    const auto value = buf_1234[f1234];

                    const auto value_scal_by_deg = value * s1234_deg;

                    if (!exchange_only) {
                      g(bf1, bf2) += D(bf3, bf4) * value_scal_by_deg;
                      g(bf3, bf4) += D(bf1, bf2) * value_scal_by_deg;
                    }
                    g(bf1, bf3) -= 0.25 * D(bf2, bf4) * value_scal_by_deg;
                    g(bf2, bf4) -= 0.25 * D(bf1, bf3) * value_scal_by_deg;
                    g(bf1, bf4) -= 0.25 * D(bf2, bf3) * value_scal_by_deg;
                    g(bf2, bf3) -= 0.25 * D(bf1, bf4) * value_scal_by_deg;
                  }
                }
              }
            }
          }
          offset = k - length;
        }
      }
    }
    if (progress) num_ints_computed.fetch_add(computed, std::memory_order_relaxed);
  };

  parallel_do(threads, lambda);

  // accumulate contributions from all threads
  for (int i = 1; i < threads; ++i) {
    G[0] += G[i];
  }

  Matrix GG = 0.5 * (G[0] + G[0].transpose());

  if (progress) progress(FockIntegralCount{num_ints_computed.load()});

  // symmetrize the result and return
  return GG;
}

Matrix compute_2body_2index_ints(const BasisSet& bs, int threads) {
  const auto n = bs.nbf();
  const auto nshells = bs.size();
  Matrix result = Matrix::Zero(n, n);

  // build engines for each thread
  using libint2::Engine;
  std::vector<Engine> engines(threads);
  engines[0] =
      Engine(libint2::Operator::coulomb, bs.max_nprim(), bs.max_l(), 0);
  engines[0].set(BraKet::xs_xs);
  engines[0].set(ScreeningMethod::Conservative);
  for (int i = 1; i < threads; ++i) {
    engines[i] = engines[0];
  }

  auto shell2bf = bs.shell2bf();

  // Computes one worker's two-center blocks and their transposes.
  auto compute = [&](int thread_id, int team_size) {
    auto& engine = engines[thread_id];
    const auto& buf = engine.results();

    // loop over unique shell pairs, {s1,s2} such that s1 >= s2
    // this is due to the permutational symmetry of the real integrals over
    // Hermitian operators: (1|2) = (2|1)
    for (auto s1 = 0l, s12 = 0l; s1 != nshells; ++s1) {
      auto bf1 = shell2bf[s1];  // first basis function in this shell
      auto n1 = bs[s1].size();

      for (auto s2 = 0; s2 <= s1; ++s2, ++s12) {
        if (s12 % team_size != thread_id) continue;

        auto bf2 = shell2bf[s2];
        auto n2 = bs[s2].size();

        // compute shell pair; return is the pointer to the buffer
        engine.compute(bs[s1], bs[s2]);
        if (buf[0] == nullptr)
          continue;  // if all integrals screened out, skip to next shell set

        // "map" buffer to a const Eigen Matrix, and copy it to the
        // corresponding blocks of the result
        Eigen::Map<const Matrix> buf_mat(buf[0], n1, n2);
        result.block(bf1, bf2, n1, n2) = buf_mat;
        if (s1 != s2)  // if s1 >= s2, copy {s1,s2} to the corresponding {s2,s1}
                       // block, note the transpose!
          result.block(bf2, bf1, n2, n1) = buf_mat.transpose();
      }
    }
  };  // compute lambda

  parallel_do(threads, compute);

  return result;
}

}  // namespace tscf::detail
