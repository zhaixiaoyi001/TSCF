/*
 *  By Xiaoyi Zhai, code for ao2mo integral transformation.
 */

#include "tscf/integrals.hpp"

#include "array_size.hpp"
#include "integral_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tscf {
namespace {

using detail::BasisSet;
using detail::BraKet;
using detail::Operator;

constexpr double schwarz_threshold = 1e-12;

struct ShellPair {
    size_t first;
    size_t second;
    double bound;
};

size_t lower_triangle_row(size_t row) {
    return row * (row + 1) / 2;
}

// Contract the symmetric AO matrix with the smaller coefficient matrix first.
Matrix transform_ao_pair(const Matrix& integrals, const Matrix& C_occ,
                         const Eigen::Ref<const Matrix>& C_virt) {
    const auto symmetric = integrals.selfadjointView<Eigen::Lower>();
    if (C_occ.cols() <= C_virt.cols()) {
        const Matrix left = symmetric * C_occ;
        return left.transpose() * C_virt;
    }
    const Matrix right = symmetric * C_virt;
    return C_occ.transpose() * right;
}

std::vector<double> ao2mo_incore(const BasisSet& obs,
                                const Matrix& C_occ,
                                const Matrix& C_virt,
                                const Eigen::Ref<const Matrix>& C_virt_batch,
                                const Matrix& schwarz_bounds, int threads) {
    const size_t n_ao = obs.nbf();
    const size_t ov = detail::checked_product(C_occ.cols(), C_virt.cols());
    const size_t o_batch = detail::checked_product(C_occ.cols(), C_virt_batch.cols());
    if (ov == 0 || o_batch == 0) return {};

    const auto shell2bf = obs.shell2bf();
    std::vector<ShellPair> shell_pairs;
    shell_pairs.reserve(lower_triangle_row(obs.size()));
    for (size_t s1 = 0; s1 < obs.size(); ++s1) {
        for (size_t s2 = 0; s2 <= s1; ++s2) {
            const double bound = schwarz_bounds(s1, s2);
            shell_pairs.push_back({s1, s2, bound});
        }
    }
    auto ket_pairs = shell_pairs;
    std::sort(ket_pairs.begin(), ket_pairs.end(),
              [](const ShellPair& a, const ShellPair& b) { return a.bound > b.bound; });

    // (mu, nu | j, b) is symmetric in mu and nu. Store only mu >= nu,
    // with the row-major (j, b) block contiguous for each AO pair.
    std::vector<double> half_mo(detail::checked_product(lower_triangle_row(n_ao), o_batch));
    auto transform_ket = [&](int thread_id, int team_size) {
        if (static_cast<size_t>(thread_id) >= shell_pairs.size()) return;
        libint2::Engine engine(Operator::coulomb, obs.max_nprim(), obs.max_l(), 0);
        const auto& buf = engine.results();

        for (size_t pair = thread_id; pair < shell_pairs.size(); pair += team_size) {
            const auto& bra = shell_pairs[pair];
            // Each AO integral in this quartet is bounded by the two shell-pair bounds.
            const auto ket_end = std::partition_point(
                ket_pairs.cbegin(), ket_pairs.cend(), [&bra](const ShellPair& ket) {
                    return bra.bound * ket.bound >= schwarz_threshold;
                });
            if (ket_end == ket_pairs.cbegin()) continue;

            const auto s1 = bra.first;
            const auto s2 = bra.second;
            const auto n1 = obs[s1].size();
            const auto n2 = obs[s2].size();
            const auto bf1 = shell2bf[s1];
            const auto bf2 = shell2bf[s2];
            const auto n12 = s1 == s2 ? lower_triangle_row(n1) : n1 * n2;
            std::vector<Matrix> ao_integrals(n12, Matrix::Zero(n_ao, n_ao));

            // (mu, nu | lambda, sigma) is also symmetric in lambda and sigma.
            // Compute only s3 >= s4 and fill the lower triangle of each matrix.
            for (auto ket = ket_pairs.cbegin(); ket != ket_end; ++ket) {
                const auto s3 = ket->first;
                const auto s4 = ket->second;
                const auto n3 = obs[s3].size();
                const auto n4 = obs[s4].size();
                const auto bf3 = shell2bf[s3];
                const auto bf4 = shell2bf[s4];

                engine.compute2<Operator::coulomb, BraKet::xx_xx, 0>(
                    obs[s1], obs[s2], obs[s3], obs[s4]);
                const auto* values = buf[0];
                if (values == nullptr) continue;

                size_t f12 = 0;
                for (size_t f1 = 0; f1 < n1; ++f1) {
                    const auto n2_lower = s1 == s2 ? f1 + 1 : n2;
                    for (size_t f2 = 0; f2 < n2_lower; ++f2, ++f12) {
                        const auto* block = values + (f1 * n2 + f2) * n3 * n4;
                        auto& eri = ao_integrals[f12];
                        for (size_t f3 = 0; f3 < n3; ++f3) {
                            const auto n4_lower = s3 == s4 ? f3 + 1 : n4;
                            std::copy_n(block + f3 * n4, n4_lower,
                                        &eri(bf3 + f3, bf4));
                        }
                    }
                }
            }

            size_t f12 = 0;
            for (size_t f1 = 0; f1 < n1; ++f1) {
                const auto row = lower_triangle_row(bf1 + f1);
                const auto n2_lower = s1 == s2 ? f1 + 1 : n2;
                for (size_t f2 = 0; f2 < n2_lower; ++f2, ++f12) {
                    const auto transformed =
                        transform_ao_pair(ao_integrals[f12], C_occ, C_virt_batch);
                    const auto offset = (row + bf2 + f2) * o_batch;
                    std::copy_n(transformed.data(), o_batch, half_mo.data() + offset);
                }
            }
        }
    };
    detail::parallel_do(threads, transform_ket);

    std::vector<double> mo_ints(detail::checked_product(ov, o_batch));
    auto transform_bra = [&](int thread_id, int team_size) {
        if (static_cast<size_t>(thread_id) >= o_batch) return;
        Matrix ao_pair(n_ao, n_ao);
        for (size_t jb = thread_id; jb < o_batch; jb += team_size) {
            size_t offset = jb;
            for (size_t mu = 0; mu < n_ao; ++mu) {
                for (size_t nu = 0; nu <= mu; ++nu, offset += o_batch) {
                    ao_pair(mu, nu) = half_mo[offset];
                }
            }

            const auto transformed = transform_ao_pair(ao_pair, C_occ, C_virt);
            for (size_t ia = 0; ia < ov; ++ia) {
                mo_ints[ia * o_batch + jb] = transformed.data()[ia];
            }
        }
    };
    detail::parallel_do(threads, transform_bra);

    return mo_ints;
}

}  // namespace

std::vector<double> transform_ovov(const AoIntegrals& integrals, const Matrix& C_occ,
                                   const Matrix& C_virt) {
    return transform_ovov(integrals, C_occ, C_virt, 0, C_virt.cols());
}

std::vector<double> transform_ovov(const AoIntegrals& integrals, const Matrix& C_occ,
                                   const Matrix& C_virt, Eigen::Index first_virtual,
                                   Eigen::Index width) {
    const auto n_ao = integrals.overlap().rows();
    if (C_occ.rows() != n_ao || C_virt.rows() != n_ao ||
        !C_occ.allFinite() || !C_virt.allFinite())
        throw std::invalid_argument("AO-to-MO coefficients must be finite and match the AO basis");
    if (first_virtual < 0 || first_virtual > C_virt.cols() ||
        width < 0 || width > C_virt.cols() - first_virtual)
        throw std::invalid_argument("AO-to-MO virtual batch is outside the orbital space");
    const detail::ScopedThreads scope(integrals.threads());
    return ao2mo_incore(integrals.basis(), C_occ, C_virt,
                        C_virt.middleCols(first_virtual, width),
                        integrals.schwarz_bounds(), integrals.threads());
}

}  // namespace tscf
