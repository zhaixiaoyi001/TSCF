// Builds natural orbitals and semicanonical starting data for one MP2 pair.
#include "pairs.hpp"
#include "stability.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <stdexcept>

namespace tscf::detail {
namespace {

// Forms the signed Jacobi denominators, rejecting closed or inverted gaps.
Matrix denominators(double sum, const Eigen::VectorXd& e, double threshold) {
  Matrix d = (sum - e.array()).matrix().replicate(1, e.size());
  d.rowwise() -= e.transpose();
  if (!d.allFinite() || d.maxCoeff() >= -threshold)
    throw std::runtime_error("Unsafe PNO-MP2 denominator");
  return d;
}

// Diagonalizes a symmetric pair density or projected virtual Fock block.
void diagonalize(Eigen::SelfAdjointEigenSolver<Matrix>& solver, const Matrix& a) {
  if (!a.allFinite()) throw std::runtime_error("Nonfinite PNO matrix");
  solver.compute(a);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite() ||
      !solver.eigenvectors().allFinite())
    throw std::runtime_error("PNO eigensolve failed");
}

}  // namespace

Matrix pair_density(const Matrix& t, bool repeated) {
  const Matrix b = 2 * t - t.transpose();
  Matrix density = b * t.transpose() + b.transpose() * t;
  if (repeated) density *= 0.5;
  return density;
}

double pair_energy(const Matrix& k, const Eigen::Ref<const Matrix>& t) {
  return (k.array() * (2 * t.array() - t.transpose().array())).sum();
}

namespace {

// Constructs either the starting MP2 space or the post-iteration CC space
// from the supplied amplitudes in orthonormal semicanonical coordinates.
PnoPair truncate_pair(const Matrix& t, Eigen::Index i, Eigen::Index j, const Matrix& k,
                       const Eigen::VectorXd& energies, double occupied_sum,
                       const DlpnoMp2Options& options) {
  PnoPair p;
  p.i = i;
  p.j = j;
  Eigen::SelfAdjointEigenSolver<Matrix> solver;
  Matrix density = pair_density(t, options.prepare_cc && i == j);
  if (options.spin_summed_pno_density) density *= 2;
  diagonalize(solver, density);
  check_occupations(solver.eigenvalues(), "PNO");
  p.occupations = solver.eigenvalues().reverse();
  Eigen::Index rank = energies.size();
  if (!options.retain_all_pnos) {
    const double cutoff = i == j ? options.diagonal_pno_cutoff() : options.t_cut_pno;
    const auto kept = (p.occupations.array() >= cutoff).count();
    rank = std::min(rank, std::max<Eigen::Index>(options.min_pnos, kept));
  }
  const Matrix u = solver.eigenvectors().rightCols(rank).rowwise().reverse();
  diagonalize(solver, u.transpose() * energies.asDiagonal() * u);
  p.coefficients = u * solver.eigenvectors();
  p.denominators = denominators(occupied_sum, solver.eigenvalues(),
                                options.denominator_threshold);
  p.integrals = p.coefficients.transpose() * k * p.coefficients;
  p.initial = p.coefficients.transpose() * t * p.coefficients;
  p.before = pair_energy(k, t);
  p.after = pair_energy(p.integrals, p.initial);
  if (!std::isfinite(p.before) || !std::isfinite(p.after))
    throw std::runtime_error("Nonfinite PNO pair energy");
  return p;
}

}  // namespace

double semicanonical_energy(const Matrix& k, const Eigen::VectorXd& energies,
                            double occupied_sum, double threshold) {
  const Matrix t = k.cwiseQuotient(denominators(occupied_sum, energies, threshold));
  const double energy = pair_energy(k, t);
  if (!std::isfinite(energy)) throw std::runtime_error("Nonfinite semicanonical energy");
  return energy;
}

CcPairSpace cc_pair_space(PnoPair p, const Matrix& virtuals, double sum) {
  return {p.i, p.j, p.weak, virtuals * p.coefficients,
          std::move(p.initial), std::move(p.integrals),
          (sum - p.denominators.diagonal().array()) * 0.5};
}

PnoPair build_pno_pair(Eigen::Index i, Eigen::Index j, const Matrix& k,
                       const Eigen::VectorXd& energies, double occupied_sum,
                       const DlpnoMp2Options& options) {
  const Matrix t = k.cwiseQuotient(denominators(occupied_sum, energies,
                                                options.denominator_threshold));
  return truncate_pair(t, i, j, k, energies, occupied_sum, options);
}

CcPairSpace rebuild_cc(const PnoPair& p, double sum, const DlpnoMp2Options& options,
                       Eigen::VectorXd* occupations) {
  const Eigen::VectorXd energies = (sum - p.denominators.diagonal().array()) * 0.5;
  auto q = truncate_pair(p.initial, p.i, p.j, p.integrals, energies, sum, options);
  if (occupations) *occupations = std::move(q.occupations);
  q.weak = p.weak;
  return cc_pair_space(std::move(q), p.coefficients, sum);
}

}  // namespace tscf::detail
