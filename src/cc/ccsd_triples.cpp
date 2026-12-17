// Rotates the active Fock blocks and evaluates (T) by unique virtual triplets.

#include "ccsd_triples.hpp"

#include "ccsd_integrals.hpp"

#include "common/array_size.hpp"
#include "runtime/dynamic.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tscf::detail {
namespace {

using Index = Eigen::Index;
using Clock = std::chrono::steady_clock;

constexpr std::array<std::array<int, 3>, 6> permutations{{
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};

// Chooses the virtual contraction tile width used by the kernel and
// its memory estimate.
std::size_t contraction_width(std::size_t occupied, std::size_t virtuals) {
  return std::min(virtuals, std::max<std::size_t>(occupied, 32));
}

// Reorders doubles into (c,d) rows and (j,k) columns for matrix contractions.
Matrix pack_doubles(const Matrix& t2, Index o, Index v) {
  Matrix packed(v * v, o * o);
  for (Index c = 0; c < v; ++c)
    for (Index d = 0; d < v; ++d)
      for (Index j = 0; j < o; ++j)
        for (Index k = 0; k < o; ++k)
          packed(c * v + d, j * o + k) = t2(j * v + d, k * v + c);
  return packed;
}

// Holds reusable integral, contraction, and numerator buffers for one worker.
struct TriplesWorkspace {
  // Sizes all buffers for `o` occupied and `v` virtual orbitals.
  TriplesWorkspace(Index o, Index v)
      : ovvv(o, v), ovoo(o * o, o), connected(o, o * o),
        numerator(o, o * o), contraction(o, o * o) {}

  Index ovoo_virtual = -1;
  Matrix ovvv;
  Matrix ovoo;
  Matrix connected;
  Matrix numerator;
  Matrix contraction;
};

// Adds one simultaneous occupied-virtual permutation to the connected
// amplitude and full numerator for the current virtual triplet.
void add_permutation(const Matrix& fock, const Matrix& t1, const Matrix& doubles,
                     const CcsdIntegrals& g, const std::array<Index, 3>& virtuals,
                     const std::array<int, 3>& permutation, TriplesWorkspace& work) {
  const Index o = t1.rows(), v = t1.cols(), oo = o * o;
  const Index a = virtuals[permutation[0]], b = virtuals[permutation[1]], c = virtuals[permutation[2]];
  for (Index i = 0; i < o; ++i) {
    for (Index d = 0; d < v; ++d)
      work.ovvv(i, d) = g.mixed(i, o + a, o + b, o + d);
    // Consecutive permutations share a. The OVVV slice depends on the
    // ordered pair (a,b), since a and b belong to different electron pairs.
    if (work.ovoo_virtual != a)
      for (Index j = 0; j < o; ++j)
        for (Index m = 0; m < o; ++m)
          work.ovoo(i * o + j, m) = g.mixed(i, o + a, j, m);
  }

  work.ovoo_virtual = a;

  // W(ijk) = sum_d (ia|bd)t(jd,kc) - sum_m (ia|jm)t(mb,kc).
  work.contraction.setZero();
  const Index width = contraction_width(o, v);
  for (Index first = 0; first < v; first += width) {
    const Index count = std::min(width, v - first);
    work.contraction.noalias() += work.ovvv.middleCols(first, count) *
                                  doubles.middleRows(c * v + first, count);
  }
  Eigen::Map<Matrix> contraction_ij_k(work.contraction.data(), oo, o);
  const Eigen::Map<const Matrix> doubles_bc(doubles.row(c * v + b).data(), o, o);
  contraction_ij_k.noalias() -= work.ovoo * doubles_bc;

  const std::array<Index, 3> strides{oo, o, 1};
  for (Index i = 0; i < o; ++i) {
    for (Index j = 0; j < o; ++j) {
      const double ovov = g.mixed(i, o + a, j, o + b);
      const double doubles_ab = doubles(b * v + a, i * o + j);
      for (Index k = 0; k < o; ++k) {
        const Index target = i * strides[permutation[0]] + j * strides[permutation[1]] +
                             k * strides[permutation[2]];
        const double w = contraction_ij_k(i * o + j, k);
        const double disconnected = ovov * t1(k, c) + doubles_ab * fock(o + c, k);
        work.connected.data()[target] += w;
        work.numerator.data()[target] += w + 0.5 * disconnected;
      }
    }
  }
}

// Returns the closed-shell spin sum for a virtual triplet. Both tensors
// already include all six simultaneous occupied-virtual permutations.
double triplet_energy(const Matrix& fock, const TriplesWorkspace& work,
                      Index a, Index b, Index c) {
  const Index o = work.connected.rows();
  // Reads the numerator with the last two occupied indices packed
  // as one column.
  const auto q = [&](Index i, Index j, Index k) { return work.numerator(i, j * o + k); };
  double energy = 0.0;
  for (Index i = 0; i < o; ++i) {
    const double gap_i = fock(i, i) - fock(o + a, o + a);
    for (Index j = 0; j < o; ++j) {
      const double gap_ij = gap_i + (fock(j, j) - fock(o + b, o + b));
      for (Index k = 0; k < o; ++k) {
        const double denominator = gap_ij + (fock(k, k) - fock(o + c, o + c));
        const double spin_sum = 4 * q(i, j, k) + q(j, k, i) + q(k, i, j) -
                                2 * (q(k, j, i) + q(i, k, j) + q(j, i, k));
        energy += work.connected(i, j * o + k) * spin_sum / denominator;
      }
    }
  }
  return (a == b || b == c) ? energy : 2 * energy;
}

}  // namespace

std::size_t semicanonical_workspace_bytes(std::size_t ao, std::size_t active) {
  // Include the live coefficients and Fock matrices, eigensolver copies, and rotations.
  return checked_product(sizeof(double), checked_sum(
      checked_product(2, checked_product(ao, active)),
      checked_product(8, checked_product(active, active))));
}

void semicanonicalize(Matrix& coefficients, Matrix& fock, Index occupied) {
  const Index virtuals = fock.rows() - occupied;
  const Eigen::SelfAdjointEigenSolver<Matrix> occ(fock.topLeftCorner(occupied, occupied));
  const Eigen::SelfAdjointEigenSolver<Matrix> vir(fock.bottomRightCorner(virtuals, virtuals));
  if (occ.info() != Eigen::Success || vir.info() != Eigen::Success)
    throw std::runtime_error("Could not diagonalize the active Fock blocks for CCSD(T)");

  const Matrix right_rotated = fock.topRightCorner(occupied, virtuals) * vir.eigenvectors();
  const Matrix ov = occ.eigenvectors().transpose() * right_rotated;
  coefficients.leftCols(occupied) *= occ.eigenvectors();
  coefficients.rightCols(virtuals) *= vir.eigenvectors();
  fock.setZero();
  fock.diagonal().head(occupied) = occ.eigenvalues();
  fock.diagonal().tail(virtuals) = vir.eigenvalues();
  fock.topRightCorner(occupied, virtuals) = ov;
  fock.bottomLeftCorner(virtuals, occupied) = ov.transpose();
}

namespace {

// Estimates the packed doubles, energy sums, and per-worker contraction
// buffers allocated by the triples kernel.
std::size_t triples_scratch_bytes(std::size_t o, std::size_t v, int threads) {
  const auto ov = checked_product(o, v);
  const auto oo = checked_product(o, o);
  const auto ooo = checked_product(oo, o);
  const auto width = contraction_width(o, v);
  const auto gemm_workspace = std::max(checked_product(checked_sum(o, oo), width),
                                      checked_sum(ooo, oo));
  const auto worker = checked_sum(checked_sum(checked_product(4, ooo), ov), gemm_workspace);
  const auto shared = checked_sum(checked_product(ov, ov), v);
  return array_bytes<double>(checked_sum(shared, checked_product(threads, worker)));
}

}  // namespace

std::size_t triples_workspace_bytes(std::size_t o, std::size_t v, int threads) {
  const auto ov = checked_product(o, v);
  const auto amplitudes = array_bytes<double>(checked_sum(ov, checked_product(ov, ov)));
  return checked_sum(triples_scratch_bytes(o, v, threads), amplitudes);
}

double ccsd_triples_energy(const Matrix& fock, const Matrix& t1, const Matrix& t2,
                           const CcsdIntegrals& g, int threads, const ProgressCallback& progress,
                           std::size_t retained_bytes) {
  const Index o = t1.rows(), v = t1.cols();
  const auto occupied = fock.diagonal().head(o);
  const auto virtuals = fock.diagonal().tail(v);
  if (!(virtuals.minCoeff() > occupied.maxCoeff()) ||
      !std::isfinite(3 * (virtuals.maxCoeff() - occupied.minCoeff())))
    throw std::runtime_error("CCSD(T) requires finite, nonzero triples denominators");

  const auto start = Clock::now();
  if (progress) {
    progress(CcsdTriplesStarted{threads});
    const auto inputs = checked_sum(g.mixed_storage_bytes(),
        array_bytes<double>(checked_sum(fock.size(), checked_sum(t1.size(), t2.size()))));
    progress(MemoryEstimate{MemoryStage::triples, checked_sum(retained_bytes, inputs),
                            triples_scratch_bytes(o, v, threads)});
  }
  const Matrix doubles = pack_doubles(t2, o, v);
  std::vector<double> energies(v, 0.0);
  // Assign the outer virtual index to workers and accumulate in fixed index
  // order afterward. Keep the contractions inside each worker serial.
  parallel_queue(v - 1, threads, [&](int, auto next) {
    TriplesWorkspace work(o, v);
    for (Index task = next(); task < v - 1; task = next()) {
      const Index a = v - 1 - task;
      for (Index b = 0; b <= a; ++b) {
        for (Index c = 0; c <= b; ++c) {
          if (a == c) continue;  // Three electrons cannot occupy a single spatial virtual orbital.
          work.connected.setZero();
          work.numerator.setZero();
          for (const auto& permutation : permutations)
            add_permutation(fock, t1, doubles, g, {a, b, c}, permutation, work);
          energies[a] += triplet_energy(fock, work, a, b, c);
        }
      }
    }
  });

  const double energy = std::accumulate(energies.begin(), energies.end(), 0.0);
  if (!std::isfinite(energy)) throw std::runtime_error("CCSD(T) produced a non-finite correction");
  if (progress) progress(CcsdTriplesCompleted{
      std::chrono::duration<double>(Clock::now() - start).count()});
  return energy;
}

}  // namespace tscf::detail
