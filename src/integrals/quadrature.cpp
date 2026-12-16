// IntegratorXX atomic templates, spatial batches and molecular grid traversal.
#include "common/workspace.hpp"
#include "quadrature.hpp"
#include "partition.hpp"
#include "common/array_size.hpp"
#include "runtime/execution.hpp"

#include <integratorxx/generators/spherical_factory.hpp>
#include <integratorxx/batch/spherical_micro_batcher.hpp>
#include <climits>
#include <map>
#include <numeric>

namespace tscf {
namespace detail {
namespace {
namespace ix = IntegratorXX;
using Batches = ix::SphericalMicroBatcher<std::vector<std::array<double, 3>>, std::vector<double>>;

// Generates the same radial regions for planning and execution. Use the
// heavy-element plateau beyond the last tabulated PySCF scale.
ix::PrunedSphericalGridSpecification specification(int z, const GridOptions& o) {
  const auto pruning = o.pruning == GridPruning::None ? ix::PruningScheme::Unpruned :
      o.pruning == GridPruning::Robust ? ix::PruningScheme::Robust : ix::PruningScheme::Treutler;
  constexpr auto angular = ix::AngularQuad::LebedevLaikov;
  if (o.radial == RadialGrid::MuraKnowles) {
    const bool diffuse = z == 3 || z == 4 || z == 11 || z == 12 || z == 19 || z == 20;
    ix::MuraKnowlesRadialTraits traits(o.radial_points, diffuse ? 7. : 5.2);
    return ix::create_pruned_spec(pruning,
        {ix::RadialQuad::MuraKnowles, traits, angular, o.angular_points});
  }
  ix::TreutlerAhlrichsRadialTraits traits(o.radial_points,
      size_t(z) < std::size(treutler_scale) ? treutler_scale[z] : 1.5);
  return ix::create_pruned_spec(pruning,
      {ix::RadialQuad::TreutlerAhlrichs, traits, angular, o.angular_points});
}

// Groups atoms by element. A traversal fixes all other template parameters.
std::map<int, std::vector<size_t>> elements(const Molecule& mol) {
  std::map<int, std::vector<size_t>> groups;
  for (size_t i = 0; i < mol.atoms.size(); ++i) {
    const int z = mol.atoms[i].atomic_number;
    if (z < 1 || size_t(z) >= std::size(bragg_radius))
      throw std::invalid_argument("Invalid grid element");
    groups[z].push_back(i);
  }
  return groups;
}
}  // namespace

GridPlan plan_grid(const Molecule& mol, GridOptions o, int workers, size_t budget,
                   size_t fixed, size_t per_worker, size_t per_point) {
  validate_threads(workers);
  using Rules = ix::quadrature_traits<ix::LebedevLaikov<double>>;
  // Pruned rules need three nonempty regions. The upstream cuts are
  // floor(n/4)+1 (or floor(n/3)+1) and floor(n/2)+1.
  if (!o.block_size || mol.atoms.empty() || !o.radial_points ||
      (o.pruning != GridPruning::None && o.radial_points < 4) ||
      o.radial_points > INT_MAX || o.angular_points > INT_MAX ||
      (o.radial != RadialGrid::TreutlerAhlrichs && o.radial != RadialGrid::MuraKnowles) ||
      (o.pruning != GridPruning::None && o.pruning != GridPruning::Robust &&
       o.pruning != GridPruning::Treutler) ||
      (o.partition != GridPartition::Becke && o.partition != GridPartition::BeckeTreutler &&
       o.partition != GridPartition::Stratmann) ||
      Rules::algebraic_order_by_npts(o.angular_points) < 0 ||
      !(o.ao_screening >= 0 && std::isfinite(o.ao_screening)))
    throw std::invalid_argument("Invalid grid options");
  const auto groups = elements(mol);
  const auto spec = specification(groups.begin()->first, o);
  size_t points = 0, angular = 0;
  for (const auto& region : spec.pruning_regions) {
    points = checked_sum(points, checked_product(region.idx_en - region.idx_st, region.angular_size));
    angular = std::max(angular, region.angular_size);
  }
  if (points > INT_MAX) throw std::length_error("Atomic grid too large");
  const size_t n = mol.atoms.size();
  checked_product(n, points);  // Also bounds the total block count.
  fixed = checked_sum(fixed, checked_sum(checked_product(n, 128),
                                         checked_product(2, matrix_bytes(n, n))));
  per_worker = checked_sum(per_worker, matrix_bytes(n, 2));
  per_point = checked_sum(per_point, 4 * sizeof(double));
  o.block_size = std::min(o.block_size, points);
  size_t cache = groups.size();
  // Budget six doubles per retained point (xyz, weight, allocation slack
  // and batch offsets), plus two transient xyz/weight buffers for generation.
  // Tiny requested tiles subdivide spatial batches without refining boxes.
  const auto bytes = [&] {
    const auto shared = cache ? matrix_bytes(points, 8 + 6 * cache)
                              : checked_sum(matrix_bytes(o.radial_points, 4),
                                            matrix_bytes(angular, 8));
    const auto local = checked_sum(per_worker, checked_product(o.block_size, per_point));
    return checked_sum(fixed, checked_sum(shared, checked_product(workers, local)));
  };
  while (bytes() > budget && cache > 0) --cache;
  while (bytes() > budget && o.block_size > 1) o.block_size /= 2;
  if (bytes() > budget)
    insufficient_memory("Grid", workers, budget, bytes(), "streaming", "grid tile and worker buffers");
  return {o, workers, cache, bytes()};
}

GridStatistics traverse_grid(const Molecule& mol, const GridPlan& plan,
                             const std::function<void(int, const GridBlock&)>& visit) {
  if (!visit) throw std::invalid_argument("Missing grid visitor");
  const auto& o = plan.options;
  const auto groups = elements(mol);
  const Partition partition(mol, o.partition);
  GridStatistics stats;
  std::vector<double> seconds(plan.workers);
  // Both traversal modes supply origin-centered point/weight pairs. Keep
  // translation, normalization and callback ownership identical.
  const auto submit = [&](int id, size_t host, size_t size, auto point_weight,
                          GridBlock& b, Eigen::VectorXd& distances, Eigen::VectorXd& products) {
    const auto tick = omp_get_wtime();
    const auto& atom = mol.atoms[host];
    b.points.resize(size, 3);
    b.weights.resize(size);
    for (size_t k = 0; k < size; ++k) {
      const auto [p, weight] = point_weight(k);
      b.points.row(k) << p[0] + atom.x, p[1] + atom.y, p[2] + atom.z;
      b.weights[k] = weight * partition.weight(host, b.points.row(k), distances, products);
    }
    seconds[id] += omp_get_wtime() - tick;
    visit(id, b);
  };

  auto next = groups.begin();
  // Below one template, stream each pruning region from the library's
  // one-dimensional and spherical rules. Only this product needs r².
  if (!plan.templates) {
    for (; next != groups.end(); ++next) {
      auto start = omp_get_wtime();
      const auto spec = specification(next->first, o);
      const auto radial = ix::RadialFactory::generate(spec.radial_quad, *spec.radial_traits);
      const auto& atoms = next->second;
      for (const auto& region : spec.pruning_regions) {
        const auto sphere = ix::S2Factory::generate(region.angular_quad, region.angular_size);
        stats.generation_seconds += omp_get_wtime() - start;
        const auto count = (region.idx_en - region.idx_st) * region.angular_size;
        const auto blocks = 1 + (count - 1) / o.block_size;
        stats.points += checked_product(atoms.size(), count);
        stats.blocks += checked_product(atoms.size(), blocks);
        parallel_do(plan.workers, [&](int id, int team) {
          Eigen::VectorXd distances, products;
          GridBlock b;
          for (size_t index = id; index < blocks * atoms.size(); index += team) {
            const auto offset = (index % blocks) * o.block_size;
            const auto product = [&](size_t k) {
              const auto i = region.idx_st + (offset + k) / region.angular_size;
              const auto j = (offset + k) % region.angular_size;
              const double r = radial->points()[i];
              auto point = sphere->points()[j];
              for (double& x : point) x *= r;
              return std::make_pair(point, radial->weights()[i] * sphere->weights()[j] * r * r);
            };
            submit(id, atoms[index / blocks], std::min(o.block_size, count - offset),
                   product, b, distances, products);
          }
        });
        start = omp_get_wtime();
      }
    }
  }
  while (next != groups.end()) {
    const double start = omp_get_wtime();
    std::map<int, Batches> cache;
    auto first = next;
    for (; next != groups.end() && cache.size() < plan.templates; ++next) {
      auto grid = ix::SphericalGridFactory::generate_grid(specification(next->first, o));
      cache.try_emplace(next->first, std::max<size_t>(128, o.block_size), grid);
    }
    stats.generation_seconds += omp_get_wtime() - start;
    for (auto group = first; group != next; ++group) {
      const auto& batches = cache.at(group->first);
      const auto& atoms = group->second;
      stats.points += checked_product(atoms.size(), batches.npts());
      for (auto it = batches.begin(); it != batches.end(); ++it)
        stats.blocks += atoms.size() * (1 + (std::get<0>(it.range()) - 1) / o.block_size);
      parallel_do(plan.workers, [&](int id, int team) {
        Eigen::VectorXd distances, products;
        GridBlock b;
        for (size_t index = id; index < batches.nbatches() * atoms.size(); index += team) {
          const auto host = atoms[index / batches.nbatches()];
          auto [count, points, end, weights, last] =
              (batches.begin() + int(index % batches.nbatches())).range();
          for (size_t offset = 0; offset < count; offset += o.block_size) {
            // The factory already includes r² and the full 4π solid angle.
            const auto sample = [points = points, weights = weights, offset](size_t k) {
              return std::make_pair(points[offset + k], weights[offset + k]);
            };
            submit(id, host, std::min(o.block_size, count - offset), sample, b, distances, products);
          }
        }
      });
    }
  }
  stats.partition_worker_seconds = std::accumulate(seconds.begin(), seconds.end(), 0.);
  return stats;
}
}  // namespace detail

GridOptions grid_options(bool fine) {
  GridOptions o;
  if (fine) {
    o.radial_points = 80;
    o.angular_points = 590;
  }
  return o;
}

GridStatistics visit_grid(const Molecule& mol, const GridOptions& options, int workers,
                          const std::function<void(int, const GridBlock&)>& visit) {
  return detail::traverse_grid(mol, detail::plan_grid(mol, options, workers,
      std::numeric_limits<size_t>::max(), 0, 0, 0), visit);
}

void visit_grid(const Molecule& mol, bool fine, int workers, size_t block_size,
                const std::function<void(int, const GridBlock&)>& visit) {
  auto o = grid_options(fine);
  o.block_size = block_size;
  visit_grid(mol, o, workers, visit);
}
}  // namespace tscf
