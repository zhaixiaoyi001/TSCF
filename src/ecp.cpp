// Evaluates scalar ECP integrals in libecpint and converts them to the
// prepared AO basis.

#include "basis_data.hpp"

#include <libecpint/ecpint.hpp>
#include <libint2/cgshell_ordering.h>
#include <libint2/solidharmonics.h>

namespace tscf::detail {

Matrix compute_ecp_integrals(const BasisSet& obs,
                             const libecpint::ECPBasis& potentials) {
  libecpint::ECPIntegral engine(obs.max_l(), potentials.getMaxL());
  std::vector<libecpint::GaussianShell> shells;
  shells.reserve(obs.size());
  for (const auto& shell : obs) {
    const auto& contraction = shell.contr.front();
    auto& converted = shells.emplace_back(shell.O, contraction.l);
    // Both libraries use coefficients that include primitive normalization.
    for (size_t p = 0; p < shell.nprim(); ++p)
      converted.addPrim(shell.alpha[p], contraction.coeff[p]);
  }

  // Libecpint lists Cartesian functions in descending x, then descending y.
  std::vector<std::vector<int>> cartesian_indices(obs.max_l() + 1);
  for (int l = 0; l <= obs.max_l(); ++l) {
    for (int x = l; x >= 0; --x) {
      for (int y = l - x; y >= 0; --y)
        cartesian_indices[l].push_back(libint2::INT_CARTINDEX(l, x, y));
    }
  }

  const auto shell2bf = obs.shell2bf();
  Matrix result(obs.nbf(), obs.nbf());
  libecpint::TwoIndex<double> integrals;
  for (size_t i = 0; i < shells.size(); ++i) {
    const auto& row = obs[i].contr.front();
    const auto& row_index = cartesian_indices[row.l];
    for (size_t j = 0; j <= i; ++j) {
      const auto& col = obs[j].contr.front();
      const auto& col_index = cartesian_indices[col.l];
      Matrix cartesian = Matrix::Zero(row_index.size(), col_index.size());
      for (int k = 0; k < potentials.getN(); ++k) {
        engine.compute_shell_pair(potentials.getECP(k), shells[i], shells[j],
                                  integrals);
        for (size_t a = 0; a < row_index.size(); ++a)
          for (size_t b = 0; b < col_index.size(); ++b)
            cartesian(row_index[a], col_index[b]) += integrals(a, b);
      }

      // Match each shell's molecular AO representation before
      // placing the block.
      Matrix block(row.size(), col.size());
      if (row.pure && col.pure)
        libint2::solidharmonics::tform(row.l, col.l, cartesian.data(), block.data());
      else if (row.pure)
        libint2::solidharmonics::tform_rows(row.l, col.size(), cartesian.data(),
                                         block.data());
      else if (col.pure)
        libint2::solidharmonics::tform_cols(row.size(), col.l, cartesian.data(),
                                         block.data());
      else
        block.swap(cartesian);

      auto lower = result.block(shell2bf[i], shell2bf[j], row.size(), col.size());
      if (i == j) {
        lower = 0.5 * (block + block.transpose());
      } else {
        lower = block;
        result.block(shell2bf[j], shell2bf[i], col.size(), row.size()) =
            block.transpose();
      }
    }
  }
  return result;
}

}  // namespace tscf::detail
