// Gauss–Legendre radial and angular quadrature with Becke partitioning.
#include "tscf/grid.hpp"
#include "runtime/execution.hpp"
#include "common/array_size.hpp"

#include <libint2/basis.h>
#include <libint2/cgshell_ordering.h>
#include <libint2/solidharmonics.h>
#include <cmath>

namespace tscf {
namespace {

constexpr double pi = 3.14159265358979323846;
using Eigen::Index;

struct Node { double x, weight; };

// Finds Legendre roots by Newton iteration using the three-term recurrence.
std::vector<Node> legendre(int n) {
  std::vector<Node> nodes(n);
  for (int i = 0; i < n / 2; ++i) {
    double x = std::cos(pi * (i + 0.75) / (n + 0.5));
    for (int iter = 0; ; ++iter) {
      if (iter == 32) throw std::runtime_error("Grid root did not converge");
      double p = x, q = 1;
      for (int k = 2; k <= n; ++k) {
        const double next = ((2 * k - 1) * x * p - (k - 1) * q) / k;
        q = p;
        p = next;
      }
      const double derivative = n * (q - x * p) / (1 - x * x);
      const double delta = p / derivative;
      if (std::abs(delta) < 1e-15) {
        const double w = 2 / ((1 - x * x) * derivative * derivative);
        nodes[i] = {-x, w};
        nodes[n - 1 - i] = {x, w};
        break;
      }
      x -= delta;
    }
  }
  return nodes;
}

// Forms normalized fuzzy-cell weights with three Becke smoothing steps.
// Complementary pair factors share the same distance difference.
double partition(Index center, const Eigen::VectorXd& distances, const Matrix& inverse,
                 Eigen::VectorXd& product) {
  product.setOnes();
  for (Index i = 0; i < distances.size(); ++i)
    for (Index j = 0; j < i; ++j) {
      double x = (distances[i] - distances[j]) * inverse(i, j);
      for (int k = 0; k < 3; ++k) x *= 1.5 - 0.5 * x * x;
      product[i] *= 0.5 * (1 - x);
      product[j] *= 0.5 * (1 + x);
    }
  return product[center] / product.sum();
}

}  // namespace

void visit_grid(const Molecule& mol, bool fine, int workers, size_t block_size,
                const std::function<void(int, const GridBlock&)>& visit) {
  detail::validate_threads(workers);
  if (!block_size || mol.atoms.empty() || !visit) throw std::invalid_argument("Invalid grid");
  const auto radial = legendre(fine ? 80 : 60), polar = legendre(fine ? 28 : 18);
  const size_t azimuth = 2 * polar.size(), sphere = azimuth * polar.size();
  const size_t per_atom = radial.size() * sphere, n = mol.atoms.size();
  Matrix centers(n, 3), inverse(n, n);
  for (size_t i = 0; i < n; ++i) {
    const auto& a = mol.atoms[i];
    centers.row(i) << a.x, a.y, a.z;
    for (size_t j = 0; j < i; ++j) {
      const double r = (centers.row(i) - centers.row(j)).norm();
      if (!(r > 0)) throw std::invalid_argument("Invalid grid centers");
      inverse(i, j) = 1 / r;
    }
  }
  const size_t points = detail::checked_product(n, per_atom);
  detail::parallel_ranges(1 + (points - 1) / block_size, workers, [&](auto first, auto end, int id) {
    Eigen::VectorXd distances(n), product(n);
    GridBlock b;
    for (auto block = first; block < end; ++block) {
      const auto count = std::min(block_size, points - block * block_size);
      b.points.resize(count, 3);
      b.weights.resize(count);
      for (size_t k = 0; k < count; ++k) {
        const auto p = block * block_size + k, i = p / per_atom;
        const auto [x, wx] = radial[(p % per_atom) / sphere];
        const auto [z, wz] = polar[(p % sphere) / azimuth];
        // r = (1+x)/(1-x), dr/dx = 2/(1-x)².
        const double r = (1 + x) / (1 - x), xy = r * std::sqrt(1 - z * z);
        const double phi = (2 * pi / azimuth) * (p % azimuth);
        b.points.row(k) << xy * std::cos(phi), xy * std::sin(phi), r * z;
        b.points.row(k) += centers.row(i);
        distances = (centers.rowwise() - b.points.row(k)).rowwise().norm();
        b.weights[k] = partition(i, distances, inverse, product) *
                       wx * wz * (2 * pi / azimuth) * r * r * 2 / ((1 - x) * (1 - x));
      }
      visit(id, b);
    }
  });
}

Matrix evaluate_aos(const AoIntegrals& ao, const Matrix& points) {
  if (points.cols() != 3 || !points.allFinite()) throw std::invalid_argument("Invalid AO grid");
  const auto& basis = ao.basis();
  Matrix values(points.rows(), basis.nbf());
  Index first = 0;
  for (const auto& shell : basis) {
    const auto& c = shell.contr.front();
    const Index cart = c.cartesian_size();
    Matrix polynomial(points.rows(), cart);
    const Matrix delta = points.rowwise() - Eigen::Map<const Eigen::RowVector3d>(shell.O.data());
    const Eigen::ArrayXd r2 = delta.rowwise().squaredNorm();
    Eigen::ArrayXd radial = Eigen::ArrayXd::Zero(points.rows());
    // Shell coefficients already incorporate primitive normalization.
    for (size_t p = 0; p < shell.nprim(); ++p)
      radial += c.coeff[p] * (-shell.alpha[p] * r2).exp();
    for (int x = 0; x <= c.l; ++x)
      for (int y = 0; y <= c.l - x; ++y) {
        auto col = polynomial.col(libint2::INT_CARTINDEX(c.l, x, y));
        col = radial.matrix();
        for (int k = 0; k < c.l; ++k)
          col.array() *= delta.col(k < x ? 0 : k < x + y ? 1 : 2).array();
      }
    if (c.pure) {
      Matrix pure(points.rows(), c.size());
      libint2::solidharmonics::tform_cols(points.rows(), c.l, polynomial.data(), pure.data());
      values.middleCols(first, c.size()) = pure;
    } else {
      values.middleCols(first, cart) = polynomial;
    }
    first += c.size();
  }
  return values;
}

}  // namespace tscf
