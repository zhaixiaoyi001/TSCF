// Pairwise molecular partition factors shared by all quadrature rules.
#pragma once
#include "grid_scales.hpp"
#include "tscf/grid.hpp"
#include <algorithm>
#include <cmath>

namespace tscf::detail {

class Partition {
 public:
  // Precomputes inverse separations, nearest neighbors and radius corrections.
  // Rejects coincident or nonfinite centers.
  Partition(const Molecule& mol, GridPartition rule)
      : rule_(rule), centers_(mol.atoms.size(), 3), inverse_(centers_.rows(), centers_.rows()),
        correction_(Matrix::Zero(inverse_.rows(), inverse_.cols())),
        inner_(Eigen::VectorXd::Constant(centers_.rows(), INFINITY)) {
    for (size_t i = 0; i < mol.atoms.size(); ++i) {
      const auto& a = mol.atoms[i];
      centers_.row(i) << a.x, a.y, a.z;
      if (!centers_.row(i).allFinite()) throw std::invalid_argument("Invalid grid center");
      for (size_t j = 0; j < i; ++j) {
        const double r = (centers_.row(i) - centers_.row(j)).norm();
        if (!(r > 0 && std::isfinite(r))) throw std::invalid_argument("Invalid grid separation");
        inverse_(i, j) = inverse_(j, i) = 1 / r;
        const double radius = (1 - cutoff) * r / 2;
        inner_[i] = std::min(inner_[i], radius);
        inner_[j] = std::min(inner_[j], radius);
        if (rule == GridPartition::BeckeTreutler) {
          const double ratio = std::sqrt(bragg_radius[a.atomic_number] /
                                         bragg_radius[mol.atoms[j].atomic_number]);
          correction_(i, j) = std::clamp(0.25 * (1 / ratio - ratio), -0.5, 0.5);
        }
      }
    }
  }

  // Normalizes the host cell product at a Cartesian point in bohr. Both
  // scratch vectors are local to the calling worker.
  double weight(Eigen::Index host, const Eigen::RowVector3d& point,
                Eigen::VectorXd& distance, Eigen::VectorXd& product) const {
    if (centers_.rows() == 1) return 1;
    distance = (centers_.rowwise() - point).rowwise().norm();
    if (rule_ == GridPartition::Stratmann) {
      // Triangle inequality guarantees saturation inside the nearest
      // neighbor sphere. A single saturated competitor eliminates the host.
      if (distance[host] <= inner_[host]) return 1;
      for (Eigen::Index j = 0; j < distance.size(); ++j)
        if (j != host && (distance[host] - distance[j]) * inverse_(host, j) >= cutoff)
          return 0;
    }
    // Large symmetric systems can have thousands of factors near 1/2.
    // In that regime normalize log products by the largest cell first.
    const bool logarithmic = distance.size() > 512;
    product.setConstant(distance.size(), logarithmic ? 0. : 1.);
    for (Eigen::Index i = 1; i < distance.size(); ++i)
      for (Eigen::Index j = 0; j < i; ++j) {
        double x = std::clamp((distance[i] - distance[j]) * inverse_(i, j), -1., 1.);
        if (rule_ == GridPartition::Stratmann) {
          if (x >= cutoff) x = 1;
          else if (x <= -cutoff) x = -1;
          else {
            x /= cutoff;
            const double y = x * x;
            x *= (35 + y * (-35 + y * (21 - 5 * y))) / 16;
          }
        } else {
          x += correction_(i, j) * (1 - x * x);
          for (int k = 0; k < 3; ++k) x *= 1.5 - 0.5 * x * x;
        }
        x = std::clamp(x, -1., 1.);
        if (logarithmic) {
          product[i] += x == 1 ? -INFINITY : std::log(0.5 * (1 - x));
          product[j] += x == -1 ? -INFINITY : std::log(0.5 * (1 + x));
        } else {
          product[i] *= 0.5 * (1 - x);
          product[j] *= 0.5 * (1 + x);
        }
      }
    if (logarithmic) {
      const double max_log = product.maxCoeff();
      for (auto& value : product) value = std::exp(value - max_log);
    }
    const double total = product.sum();
    if (!(total > 0)) throw std::runtime_error("Grid partition underflow");
    return product[host] / total;
  }

 private:
  static constexpr double cutoff = 0.64;
  GridPartition rule_;
  Matrix centers_, inverse_, correction_;
  Eigen::VectorXd inner_;
};

}  // namespace tscf::detail
