// Synchronous local triples Jacobi sweeps. Only the previous generation is
// visible to neighbors, including when the amplitudes are on disk.
#include "common/step.hpp"
#include "triples.hpp"
#include "runtime/execution.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <numeric>

namespace tscf::detail {

void classify_triples(std::vector<Triple>& triples, DlpnoTriplesSpace& space) {
  std::vector<size_t> order(triples.size());
  std::iota(order.begin(), order.end(), 0);
  // The input is lexicographic, so equal magnitudes retain index order.
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return std::abs(triples[a].energy) > std::abs(triples[b].energy);
  });
  double total = 0, running = 0;
  for (auto z : order) total += std::abs(triples[z].energy);
  for (auto z : order) {
    auto& p = triples[z];
    p.weak = running > 0.9 * total;
    running += std::abs(p.energy);
    if (p.weak)
      ++space.weak;
    else
      ++space.strong;
  }
}

namespace {

// Strong core/valence mixing can put eigenvalues of the preconditioned
// operator above two. If Jacobi stalls with growing residuals in a complete
// space, accelerate the same displacements by a Chebyshev recurrence. The
// two amplitude generations already contain the required previous iterate.
struct Acceleration {
  double center = 1, radius = 0, step = 1, momentum = 0;
  int degree = 0;

  // Bounds the three-axis operator by the extremal single-axis Rayleigh
  // quotients at the lowest virtual energy. Higher energies pull both bounds
  // toward one. Summing the three inequalities and restricting them to the
  // retained occupied tuples preserves the bounds.
  void start(const Matrix& fock, double lowest) {
    Matrix h = -fock;
    h.diagonal().array() += lowest;
    if (!h.allFinite() || h.diagonal().minCoeff() <= 0)
      throw std::runtime_error("Invalid local triples preconditioner diagonal");
    const Vector scale = h.diagonal().array().sqrt().inverse();
    Eigen::SelfAdjointEigenSolver<Matrix> solver(scale.asDiagonal() * h * scale.asDiagonal(),
                                                 Eigen::EigenvaluesOnly);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
      throw std::runtime_error("Invalid occupied Fock spectrum for local triples");
    const double low = solver.eigenvalues().minCoeff(), high = solver.eigenvalues().maxCoeff();
    // A numerically zero lower endpoint invalidates the Chebyshev bound.
    if (low <= std::numeric_limits<double>::epsilon() * h.rows() * high)
      throw std::runtime_error("Singular local triples preconditioned Fock spectrum");
    center = (low + high) / 2;
    radius = (high - low) / 2;
    step = 1 / center;
    degree = 1;
  }

  // Advances the normalized Chebyshev polynomial by one order.
  void advance() {
    const double denominator = center - radius * radius * step / (degree == 1 ? 2 : 4);
    if (!(denominator > 0) || !std::isfinite(denominator))
      throw std::runtime_error("Unsafe local triples Chebyshev recurrence");
    step = 1 / denominator;
    momentum = step * center - 1;
    ++degree;
  }
};

// Applies a rectangular overlap to one axis at a time. After the first
// contraction group the first two axes so the last GEMM sees contiguous rows.
Matrix project(const Matrix& overlap, const Matrix& t) {
  const Index r = overlap.rows(), s = overlap.cols();
  const Matrix first = overlap * t;
  Matrix second(r * r, s);
  for (Index a = 0; a < r; ++a)
    second.middleRows(a * r, r).noalias() =
        overlap * Eigen::Map<const Matrix>(first.row(a).data(), s, s);
  Matrix result(r, r * r);
  Eigen::Map<Matrix>(result.data(), r * r, r).noalias() = second * overlap.transpose();
  return result;
}

// Visits surviving substitutions in equation order. Stable sorting preserves
// virtual-axis orientation even when two occupied indices coincide.
template<class Visit>
void substitutions(const Triple& p, const Matrix& fock, double cutoff,
                   const std::vector<Triple>& triples, Visit visit) {
  for (int axis = 0; axis < 3; ++axis) {
    const auto i = p.key[axis];
    for (auto m : p.neighbors) {
      const double f = fock(i, m);
      if (m == i || f == 0 || std::abs(f) < cutoff) continue;
      auto key = p.key;
      key[axis] = m;
      TripleKey order{0, 1, 2};
      std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) { return key[a] < key[b]; });
      const TripleKey sorted{key[order[0]], key[order[1]], key[order[2]]};
      const auto q = std::lower_bound(triples.begin(), triples.end(), sorted,
                                      [](const Triple& x, TripleKey y) { return x.key < y; });
      if (q != triples.end() && q->key == sorted)
        visit(TripleNeighbor{size_t(q - triples.begin()), order, f});
    }
  }
}

// Projects one amplitude cube and restores the target axis order.
void subtract_neighbor(Matrix& residual, size_t z, const TripleNeighbor& edge,
                       const std::vector<Triple>& triples, const std::vector<TripleState>& state,
                       TripleStore& store, int current, const LocalOverlaps& overlaps) {
  const auto& p = triples[z];
  const auto& [index, order, f] = edge;
  const auto* q = &triples[index];
  const Index r = p.energies.size(), s = q->energies.size();
  Matrix buffer;
  const auto& t = store.get(state[index].amplitudes[current], buffer, s, s * s);
  Matrix tmp;
  const Matrix projected = project(overlaps.get(z, index, p.coefficients, q->coefficients, tmp), t);
  TripleKey stride{};
  stride[order[0]] = r * r;
  stride[order[1]] = r;
  stride[order[2]] = 1;
  for (Index a = 0; a < r; ++a)
    for (Index b = 0; b < r; ++b)
      for (Index c = 0; c < r; ++c)
        residual(a, b * r + c) -=
            f * projected.data()[a * stride[0] + b * stride[1] + c * stride[2]];
}

}  // namespace

Matrix triple_residual(size_t z, const Matrix& fock, const std::vector<Triple>& triples,
                       const std::vector<TripleState>& state, TripleStore& store, int current,
                       const Matrix& t, double cutoff, const LocalOverlaps& overlaps) {
  const auto& p = triples[z];
  const auto& e = p.energies;
  const Index r = e.size();
  Matrix buffer;
  Matrix residual = store.get(state[z].w, buffer, r, r * r);
  for (Index a = 0; a < r; ++a)
    for (Index b = 0; b < r; ++b)
      for (Index c = 0; c < r; ++c)
        residual(a, b * r + c) += (e[a] + e[b] + e[c] - p.occupied_sum) * t(a, b * r + c);
  const auto subtract = [&](const TripleNeighbor& edge) {
    subtract_neighbor(residual, z, edge, triples, state, store, current, overlaps);
  };
  if (state[z].indexed) {
    for (const auto& edge : state[z].accesses) subtract(edge);
  } else {
    substitutions(p, fock, cutoff, triples, subtract);
  }
  return residual;
}

std::vector<size_t> prepare_triple_storage(const std::vector<Triple>& triples,
    std::vector<TripleState>& state, const Matrix& fock, double cutoff, TripleStore& store,
    const TriplesPlan& plan, DlpnoTriplesTiming& timing) {
  const auto count = triples.size();
  std::vector<size_t> order(count), uses(count);
  std::iota(order.begin(), order.end(), 0);
  for (auto z : order) {
    auto& s = state[z];
    s.accesses.reserve(checked_product(3, triples[z].neighbors.size()));
    substitutions(triples[z], fock, cutoff, triples, [&](TripleNeighbor edge) {
      ++uses[edge.index];
      s.accesses.push_back(edge);
    });
    s.indexed = true;
  }
  // A static working set needs neither writeback nor a serial preload.
  // W/V have equal reuse. Only rank T3 by incoming substitution count.
  if (plan.spill_t)
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return uses[a] > uses[b]; });
  size_t spare = plan.hot_bytes;
  for (auto z : order) {
    auto& s = state[z];
    const size_t r = triples[z].energies.size();
    const auto bytes = matrix_bytes(r, checked_product(r, r));
    const bool hot = bytes <= spare / 2;
    if (hot) spare -= 2 * bytes;
    const bool keep_t = !plan.spill_t || hot;
    const bool keep_wv = !plan.disk_bytes || (!plan.spill_t && hot);
    if (keep_t) timing.amplitudes.resident += 2 * bytes;
    if (keep_wv) timing.numerators.resident += 2 * bytes;
    store.reserve(s.w, bytes, false, keep_wv);
    store.reserve(s.v, bytes, false, keep_wv);
    for (auto& block : s.amplitudes) store.reserve(block, bytes, true, keep_t);
  }
  if (!plan.spill_t) return {};
  // Group targets by their most reused neighbor. The sorted triples
  // remain the lookup table and the reduction order.
  std::vector<size_t> cluster(count, count);
  for (auto z : order)
    for (const auto& edge : state[z].accesses)
      if (cluster[z] == count || uses[edge.index] > uses[cluster[z]]) cluster[z] = edge.index;
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return cluster[a] < cluster[b]; });
  return order;
}

void iterate_triples(const std::vector<Triple>& triples, std::vector<TripleState>& state,
                     TripleStore& store, int workers, const DlpnoCcsdTOptions& o,
                     DlpnoCcsdTResult& result, const ProgressCallback& progress,
                     size_t memory, size_t disk, size_t overlap_budget, const std::vector<size_t>& order) {
  const auto& fock = result.ccsd.mp2.occupied_fock;
  const size_t count = triples.size();
  std::vector<double> energies(count), rms(count);
  std::vector<char> frozen(count), unchanged(count);
  LocalOverlaps overlaps(overlap_budget);
  if (overlap_budget && o.max_iterations > 1) {
    for (size_t z = 0; z < count; ++z) {
      const auto cache = [&](const TripleNeighbor& edge) {
        overlaps.add(z, edge.index, triples[z].coefficients, triples[edge.index].coefficients);
      };
      if (state[z].indexed) {
        for (const auto& edge : state[z].accesses) cache(edge);
      } else {
        substitutions(triples[z], fock, o.f_cut_t, triples, cache);
      }
    }
  }
  double previous = result.iteration_t0_energy;
  int current = 0;
  Acceleration acceleration;
  const bool complete = !o.f_cut_t && !o.t_cut_do && !o.t_cut_tno &&
                        result.ccsd.mp2.cc_pairs.size() == triangular_size(fock.rows());
  bool allow_freeze = o.t_cut_iter > 0;
  while (result.iterations < o.max_iterations) {
    detail::Step iteration(progress, "Local (T) iteration " +
                           std::to_string(result.iterations + 1), memory, disk);
    const double previous_rms = result.residual;
    const bool last = ++result.iterations == o.max_iterations;
    // Skipped blocks keep their current slot. Before accepting convergence or
    // returning diagnostics, re-evaluate every skipped equation against the
    // very same old amplitudes. Resume unrestricted sweeps if necessary.
    const auto sweep = [&](bool skipped) {
      parallel_dynamic(count, workers, [&](size_t task, int) {
        const size_t z = order.empty() ? task : order[task];
        const auto& p = triples[z];
        const auto& e = p.energies;
        const Index r = e.size();
        auto& s = state[z];
        if (skipped && !frozen[z]) return;
        // The first frozen sweep still needs the energy at the last update.
        // Later sweeps see the same amplitudes until the validation sweep.
        if (!skipped && frozen[z] && unchanged[z]) return;
        Matrix buffer;
        const auto& t = store.get(s.amplitudes[current], buffer, r, r * r);
        if (!skipped) {
          Matrix v;
          energies[z] = triple_energy(p.key, t, store.get(s.v, v, r, r * r));
        }
        if (!skipped && frozen[z]) {
          rms[z] = 0;
          unchanged[z] = true;
          return;
        }
        Matrix update = triple_residual(z, fock, triples, state, store, current, t, o.f_cut_t, overlaps);
        rms[z] = std::sqrt(update.squaredNorm() / update.size());
        if (!std::isfinite(rms[z])) throw std::runtime_error("Nonfinite local triples residual");
        if (last) return;
        for (Index a = 0; a < r; ++a)
          for (Index b = 0; b < r; ++b)
            for (Index c = 0; c < r; ++c)
              update(a, b * r + c) = t(a, b * r + c) - acceleration.step * update(a, b * r + c) /
                                                           (e[a] + e[b] + e[c] - p.occupied_sum);
        if (acceleration.momentum) {
          Matrix older;
          const auto& old = store.get(s.amplitudes[1 - current], older, r, r * r);
          update += acceleration.momentum * (t - old);
        }
        store.put(s.amplitudes[1 - current], std::move(update));
      });
    };
    sweep(false);
    result.residual = *std::max_element(rms.begin(), rms.end());
    if (allow_freeze && (last || result.residual < o.residual_convergence) &&
        std::find(frozen.begin(), frozen.end(), 1) != frozen.end()) {
      sweep(true);
      result.residual = *std::max_element(rms.begin(), rms.end());
      allow_freeze = false;
      std::fill(frozen.begin(), frozen.end(), 0);
    }
    result.iteration_energy = std::accumulate(energies.begin(), energies.end(), 0.0);
    const double change = result.iteration_energy - previous;
    if (!std::isfinite(change)) throw std::runtime_error("Nonfinite local triples energy change");
    // Include the update and extrapolation, including the terminal path.
    const auto report_iteration = [&] {
      const double seconds = iteration.finish();
      if (progress)
        progress(DlpnoTriplesIteration{result.iterations, result.iteration_energy, change,
                                       result.residual, seconds});
    };
    if (std::abs(change) < o.energy_convergence && result.residual < o.residual_convergence) {
      result.converged = true;
      report_iteration();
      return;
    }
    if (acceleration.degree) {
      acceleration.advance();
    } else if (complete && !allow_freeze && result.iterations > 1 &&
               result.residual > previous_rms) {
      acceleration.start(fock, triples.front().energies[0]);
    }
    if (allow_freeze) {
      for (size_t z = 0; z < count; ++z) {
        // Retarget the generation index only after all neighbor reads join.
        if (frozen[z]) std::swap(state[z].amplitudes[0], state[z].amplitudes[1]);
        frozen[z] = rms[z] < o.t_cut_iter;
      }
    }
    previous = result.iteration_energy;
    current = 1 - current;
    report_iteration();
  }
}

}  // namespace tscf::detail
