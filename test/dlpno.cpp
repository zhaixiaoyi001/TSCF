// Orbital and full-domain PNO-MP2 regressions with optional stage benchmarks.
#include "tscf/dlpno.hpp"
#include "tscf/mp2.hpp"

#include "dlpno/pairs.hpp"
#include "dlpno/orbitals.hpp"
#include "dlpno/stability.hpp"
#include "dlpno/boys.hpp"
#include <Eigen/QR>
#include <random>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {

using namespace tscf;
using Eigen::Index;

// Fails with the violated numerical invariant.
void check(bool ok, const char* label) {
  if (!ok) throw std::runtime_error(label);
}

// Checks an expected exception, including failures propagated from workers.
template<class Error, class Work>
void rejects(Work work) {
  try {
    work();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("Expected DLPNO failure");
}

// Check directional derivatives independently using the second-order
// Taylor expansion of the orthogonal rotation at the identity.
void boys_derivatives() {
  detail::Moments m;
  for (int k = 0; k < 3; ++k) {
    m[k].resize(4, 4);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        m[k](i, j) = std::cos(2 * k + i + j + i * j);
  }
  const auto g = detail::boys_gradient(m);
  Matrix x = Matrix::Zero(4, 4);
  for (int i = 1; i < 4; ++i)
    for (int j = 0; j < i; ++j) {
      x(i, j) = std::sin(3 * i + j);
      x(j, i) = -x(i, j);
      const auto h = detail::boys_hessian(m, g, x);
      const auto value = [&](double t) {
        const Matrix u = Matrix::Identity(4, 4) + t * x + 0.5 * t * t * x * x;
        double sum = 0;
        for (const auto& a : m) sum += (u.transpose() * a * u).diagonal().squaredNorm();
        return sum;
      };
      constexpr double step = 5e-5;
      const double plus = value(step), minus = value(-step);
      check(std::abs((plus - minus) / (2 * step) - 0.5 * g.cwiseProduct(x).sum()) < 2e-6,
            "Boys directional gradient");
      check(std::abs((plus + minus - 2 * value(0)) / (step * step)
                     - 0.5 * h.cwiseProduct(x).sum()) < 2e-5, "Boys Hessian");
    }
  Matrix y = Matrix::Zero(4, 4);
  y(1, 3) = 1;
  y(3, 1) = -1;
  check(std::abs(detail::boys_hessian(m, g, x).cwiseProduct(y).sum() -
                 detail::boys_hessian(m, g, y).cwiseProduct(x).sum()) < 1e-10,
        "Boys Hessian symmetry");
}

// Distinguishes roundoff from an indefinite density and bounds finite DIIS
// excursions even when the current iteration is nearly converged.
void local_stability() {
  detail::check_occupations(Eigen::Vector2d(-1e-18, 1e-3), "PNO");
  detail::check_occupations(Eigen::Vector2d(-1e-18, 1e-20), "TNO", 1e-3);
  rejects<std::runtime_error>([] {
    detail::check_occupations(Eigen::Vector2d(-1e-8, 1e-3), "PNO");
  });
  const Eigen::VectorXd base = Eigen::Vector2d(0.1, 0.2);
  check(detail::safe_diis_step(base, base, 0), "stationary DIIS");
  check(detail::safe_diis_step(1.01 * base, base, 1e-3), "bounded DIIS");
  check(!detail::safe_diis_step(2 * base, base, 1e-6), "unsafe finite DIIS");
  check(!detail::safe_diis_step(base * std::numeric_limits<double>::infinity(), base, 1),
        "nonfinite DIIS");
}

// Places one overlap eigenvalue just above the default cutoff and verifies
// the corrected orbitals and the PAO transform used by triples together.
void pao_conditioning() {
  DlpnoOrbitals o;
  o.pao_overlap_thresh = 1e-8;
  o.paos = Matrix::Identity(3, 2);
  o.paos(0, 1) = 1.0 - 1.01e-8;
  o.paos(1, 1) = std::sqrt(1.0 - o.paos(0, 1) * o.paos(0, 1));
  RhfResult ref;
  ref.orbital_energies = Eigen::Vector3d(1, 2, 3);
  const auto d = detail::solve_domain(ref, o, {0, 1}, false);
  check(d.virtuals.cols() == 2 && (d.virtuals.transpose() * d.virtuals).isIdentity(1e-12),
        "near-cutoff PAO orthogonality");
  check(d.virtuals.isApprox(o.paos * d.transform, 1e-11), "corrected PAO transform");
  check(d.energies.isApprox(Eigen::Vector2d(1, 2), 1e-12), "corrected PAO spectrum");

  // Simulate loss of rank after the initial cutoff. A silent rank change
  // would invalidate the retained domain dimensions.
  Matrix q = Matrix::Ones(3, 2);
  Matrix x = Matrix::Identity(2, 2);
  try {
    detail::check_pao_orthogonality(q, x, 7);
  } catch (const std::runtime_error& error) {
    const std::string_view message(error.what());
    check(message.find("PAO orthogonality check failed") != std::string_view::npos &&
          message.find("first PAO index 7") != std::string_view::npos &&
          message.find("initial residual") != std::string_view::npos &&
          message.find("tolerance") != std::string_view::npos, "PAO failure diagnostic");
    return;
  }
  throw std::runtime_error("Expected rank-deficient PAO failure");
}

// Returns the indices of all normalized PAOs.
std::vector<Index> all(const DlpnoOrbitals& orbitals) {
  std::vector<Index> indices(orbitals.paos.cols());
  std::iota(indices.begin(), indices.end(), 0);
  return indices;
}

// Verifies occupied and virtual projectors, PAO normalization, and the
// semicanonical spectrum independently of eigenvector phases.
void verify(const AoIntegrals& ao, const RhfResult& ref, const DlpnoOrbitals& o) {
  const auto& s = ao.overlap();
  const auto active = ref.coefficients.middleCols(o.frozen, ref.occupied - o.frozen);
  const Index nv = ref.coefficients.cols() - ref.occupied;
  const auto v = ref.coefficients.rightCols(nv);
  check((o.rotation.transpose() * o.rotation).isIdentity(1e-10), "rotation");
  check((o.occupied.transpose() * s * o.occupied).isIdentity(1e-10), "occupied metric");
  check((o.occupied * o.occupied.transpose()).isApprox(active * active.transpose(), 1e-10),
        "occupied projector");
  const Matrix u = active.transpose() * s * o.occupied;
  check(o.fock.isApprox(u.transpose() * ref.orbital_energies.segment(o.frozen, u.rows())
                                            .asDiagonal() * u, 1e-10), "occupied Fock");
  const Matrix p = v * o.paos;
  check(((p.transpose() * s * p).diagonal().array() - 1).abs().maxCoeff() < 1e-10,
        "PAO normalization");
  check((ref.coefficients.leftCols(ref.occupied).transpose() * s * p).isZero(1e-10),
        "PAOs exclude all occupied");
  for (Index i = 0; i < p.cols(); ++i) {
    const Eigen::VectorXd a = v.transpose() * s.col(o.pao_sources[i]);
    check(o.paos.col(i).isApprox(a.normalized(), 1e-10), "PAO source mapping");
  }
  const auto domains = semicanonicalize_domains(ao, ref, o, {all(o), {}, {1, 0}});
  const auto& d = domains.front();
  check(d.energies.size() == nv && d.energies.isApprox(ref.orbital_energies.tail(nv), 1e-10),
        "full virtual spectrum");
  check((d.coefficients.transpose() * s * d.coefficients).isIdentity(1e-10), "virtual metric");
  check(d.coefficients.isApprox(p * d.transform, 1e-10), "PAO transform");
  check(domains[1].coefficients.cols() == 0, "empty domain");
  const auto& sub = domains.back();
  const Matrix q = v.transpose() * s * sub.coefficients;
  check(q.cols() > 0 && (q.transpose() * q).isIdentity(1e-10), "domain metric");
  check((q.transpose() * ref.orbital_energies.tail(nv).asDiagonal() * q)
            .isApprox(Matrix(sub.energies.asDiagonal()), 1e-10), "domain Fock");
}

// Measures median elapsed time for repeated independent domain solves after
// warming up. Timing is diagnostic and never used as a pass criterion.
void benchmark(const AoIntegrals& ao, const RhfResult& ref, const DlpnoOrbitals& o) {
  std::vector<std::vector<Index>> batch(1024, all(o));
  std::vector<double> times;
  for (int i = 0; i < 8; ++i) {
    const auto start = std::chrono::steady_clock::now();
    const auto result = semicanonicalize_domains(ao, ref, o, batch);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    if (i) times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
    check(result.back().energies.size() == 19, "benchmark rank");
  }
  std::sort(times.begin(), times.end());
  std::cout << ao.threads() << " threads, 1024 domains " << times[3] << " ms\n";
}

// For T = diag(1, 0.2, 0.1), the normalized ii occupations are the
// squares of these amplitudes. Only the first two pass 0.03 * 1.
void diagonal_density() {
  Matrix k = Matrix::Zero(3, 3);
  k.diagonal() << -2, -0.4, -0.2;
  const Eigen::VectorXd e = Eigen::VectorXd::Zero(3);
  DlpnoMp2Options o;
  o.retain_all_pnos = false;
  o.t_cut_pno = 1;
  const auto mp2 = detail::build_pno_pair(0, 0, k, e, -2, o);
  check(mp2.occupations.isApprox(Eigen::Vector3d(2, 0.08, 0.02), 1e-12) &&
            mp2.initial.rows() == 1, "standalone MP2 diagonal density");
  o.prepare_cc = true;
  const auto ii = detail::build_pno_pair(0, 0, k, e, -2, o);
  const auto ij = detail::build_pno_pair(0, 1, k, e, -2, o);
  check(ii.occupations.isApprox(Eigen::Vector3d(1, 0.04, 0.01), 1e-12) &&
            ii.initial.rows() == 2 && ij.initial.rows() == 1, "CC singles cutoff");
  o.retain_all_pnos = true;
  const auto full = detail::build_pno_pair(0, 0, k, e, -2, o);
  o.retain_all_pnos = false;
  const auto rebuilt = detail::rebuild_cc(full, -2, o);
  check(rebuilt.amplitudes.rows() == 2 &&
            std::abs(detail::pair_energy(rebuilt.integrals, rebuilt.amplitudes) + 2.08) < 1e-12,
        "CC diagonal reprojection");
}

// Uses an asymmetric T with a known density spectrum and a null direction.
// Checks both orientations of a rectangular projection via the full space.
void pair_algebra() {
  Matrix k(3, 3);
  k << -2, -4, 0, 0, -2, 0, 0, 0, 0;
  const Eigen::VectorXd e = Eigen::VectorXd::Zero(3);
  DlpnoMp2Options opts;
  const auto all = detail::build_pno_pair(0, 1, k, e, -2, opts);
  check(all.occupations.isApprox(Eigen::Vector3d(14, 6, 0), 1e-12) &&
        all.initial.rows() == 3, "pair density and zero occupation");
  opts.retain_all_pnos = false;
  opts.t_cut_pno = 7;
  const auto one = detail::build_pno_pair(0, 1, k, e, -2, opts);
  check(one.initial.rows() == 1 && std::abs(one.before + 20) < 1e-12 &&
        std::abs(one.after + 8) < 1e-12, "pair energy and rank");
  opts.t_cut_pno = all.occupations[1];
  check(detail::build_pno_pair(0, 1, k, e, -2, opts).initial.rows() == 2, "inclusive cutoff");
  opts.t_cut_pno = 100;
  opts.min_pnos = 2;
  check(detail::build_pno_pair(0, 1, k, e, -2, opts).initial.rows() == 2, "minimum rank");
  Matrix target(4, 2), source = Matrix::Identity(4, 3);
  target << 0.6, 0, 0, 0.8, 0.8, 0, 0, 0.6;
  const Matrix dense = source * k * source.transpose();
  check(detail::project_pair(target, source, k, false).isApprox(target.transpose() * dense * target)
        && detail::project_pair(target, source, k, true).isApprox(
            target.transpose() * dense.transpose() * target), "neighbor projections");
}

// Compares full-rank results against conventional MP2 in three occupied bases.
double rotations(const AoIntegrals& ao, const RhfResult& ref, bool freeze) {
  const auto canonical = run_mp2(ao, ref, {freeze});
  DlpnoMp2Options opts;
  opts.orbitals.frozen_core = freeze;
  const Index n = canonical.occupied;
  const std::size_t v = canonical.virtuals;
  std::mt19937 rng(137);
  std::normal_distribution<double> normal;
  Matrix random(n, n);
  double boys = 0;
  // Include several core/valence mixtures, where Jacobi is poorly conditioned.
  const int random_trials = freeze ? 1 : 10;
  for (int mode = 0; mode < 2 + random_trials; ++mode) {
    opts.orbitals.localize = mode == 0;
    if (mode >= 2) {
      for (Index i = 0; i < random.size(); ++i) random.data()[i] = normal(rng);
      opts.orbitals.initial_rotation = random.householderQr().householderQ();
    }
    const auto r = run_dlpno_mp2(ao, ref, opts);
    if (!r.converged || std::abs(r.energy - canonical.energy) >= 1e-9)
      std::cerr << "mode " << mode << " frozen " << freeze << " iterations " << r.iterations
                << " residual " << r.residual << " error " << r.energy - canonical.energy << '\n';
    check(r.converged && r.corrected_energy && r.frozen == canonical.frozen &&
          std::abs(r.energy - canonical.energy) < 1e-9, "full PNO rotation invariance");
    check(r.space.min_rank == v && r.space.max_rank == v &&
          r.space.pairs == detail::triangular_size(n) && r.space.total_rank == v * r.space.pairs &&
          std::abs(r.pno_correction) < 1e-12, "full PNO space");
    if (!mode) boys = r.energy;
  }
  return boys;
}

// Verifies truncation accounting, progress events, and reproducibility on
// the same water reference. Optionally prints warmed median timings.
void local_water(const Molecule& mol, const AoIntegrals& ao, const RhfResult& ref, bool timing) {
  const double energy = rotations(ao, ref, true);
  const double full = rotations(ao, ref, false);
  check(std::abs(energy + 0.201608962502655) < 1e-9 &&
        std::abs(ref.energy + energy + 76.2284171363029) < 1e-9, "PySCF water MP2");
  DlpnoMp2Options opts;
  opts.diis_history = 0;
  const auto plain = run_dlpno_mp2(ao, ref, opts);
  check(plain.converged && std::abs(plain.energy - energy) < 1e-10, "Jacobi without DIIS");
  opts = {};
  opts.max_iterations = 1;
  const auto failed = run_dlpno_mp2(ao, ref, opts);
  check(!failed.converged && !failed.corrected_energy && failed.iterations == 1 &&
        failed.residual > 1e-10 && std::abs(failed.energy - failed.initial_energy) < 1e-12,
        "iteration exhaustion");
  opts = {};
  opts.retain_all_pnos = false;
  opts.t_cut_pno = 1e-5;
  const auto cut = run_dlpno_mp2(ao, ref, opts);
  check(cut.converged && cut.space.min_rank < cut.space.max_rank && cut.space.max_rank <= 19 &&
        cut.pno_correction < 0 && cut.corrected_energy &&
        *cut.corrected_energy == cut.energy + cut.pno_correction, "truncated PNO result");
  opts.max_iterations = 1;
  const auto start = run_dlpno_mp2(ao, ref, opts);
  check(std::abs(start.initial_energy - start.energy - cut.pno_correction) < 1e-12,
        "projected energy difference");
  if (timing)
    std::cout << std::setprecision(15) << "water frozen " << energy << " full " << full
              << " cut " << cut.energy << " correction " << cut.pno_correction
              << " ranks " << cut.space.min_rank << ' ' << cut.space.max_rank << ' '
              << cut.space.total_rank << '\n';
  for (int workers : {1, 2, 4}) {
    AoIntegrals parallel(mol, {"cc-pvdz"}, workers);
    DlpnoTiming times;
    std::size_t peak = 0;
    int steps = 0;
    bool space = false;
    const auto report = [&](const ProgressEvent& e) {
      if (auto m = std::get_if<MemoryEstimate>(&e)) peak = m->workspace_bytes;
      if (auto s = std::get_if<DlpnoSpace>(&e)) space = s->pairs == 10;
      if (auto i = std::get_if<DlpnoIteration>(&e)) steps = i->iteration;
      if (auto t = std::get_if<DlpnoTiming>(&e)) times = *t;
    };
    const auto r = run_dlpno_mp2(parallel, ref, {}, report);
    check(r.converged && std::abs(r.energy - energy) < 1e-10 && space &&
          steps == r.iterations && peak >= times.iteration_bytes && times.projection_bytes > 0,
          "PNO thread consistency and events");
    opts = {};
    opts.retain_all_pnos = false;
    opts.t_cut_pno = 1e-5;
    const auto truncated = run_dlpno_mp2(parallel, ref, opts);
    check(truncated.converged && truncated.space.total_rank == cut.space.total_rank &&
          std::abs(truncated.energy - cut.energy) < 1e-10, "truncated thread consistency");
    opts = {};
    // Overlap caching is optional. Drop at least one edge before rejecting
    // a budget too small even for packed Jacobi and DIIS storage.
    if (workers > 1) {
      opts.memory_bytes = times.iteration_bytes - 1;
      const auto reduced = run_dlpno_mp2(parallel, ref, opts);
      check(reduced.converged && std::abs(reduced.energy - energy) < 1e-10,
            "bounded pair overlaps");
      opts.memory_bytes = times.iteration_bytes - times.projection_bytes - 1;
      rejects<std::runtime_error>([&] { run_dlpno_mp2(parallel, ref, opts); });
    }
    opts.memory_bytes = 1;
    rejects<std::runtime_error>([&] { run_dlpno_mp2(parallel, ref, opts); });
    opts = {};
    opts.denominator_threshold = 100;
    rejects<std::runtime_error>([&] { run_dlpno_mp2(parallel, ref, opts); });
    if (!timing) continue;
    std::array<std::vector<double>, 4> samples;
    for (int repeat = 0; repeat < 7; ++repeat) {
      check(run_dlpno_mp2(parallel, ref, {}, report).converged, "benchmark convergence");
      samples[0].push_back(times.transform_seconds);
      samples[1].push_back(times.pno_seconds);
      samples[2].push_back(times.projection_seconds);
      samples[3].push_back(times.iteration_seconds);
    }
    std::cout << workers << " threads, " << steps << " steps, ms";
    for (auto& sample : samples) {
      std::sort(sample.begin(), sample.end());
      std::cout << ' ' << sample[3] * 1000;
    }
    std::cout << " bytes " << times.transform_bytes << ' ' << times.pno_bytes << ' '
              << times.projection_bytes << ' ' << times.iteration_bytes << '\n';
  }
}

// Compares with spherical cc-pVDZ PySCF RHF, frozen-core MP2, int1e_r
// Frobenius norms and the localized Boys objective for 0.957 Å, 104.5°.
void water(bool timing) {
  const double x = 1.429936713982118, y = 1.1071752995432071;
  Molecule mol{{{8, 0, 0, 0}, {1, x, y, 0}, {1, -x, y, 0}}};
  AoIntegrals ao(mol, {"cc-pvdz"});
  auto ref = run_rhf(ao, {100, 1e-11});
  check(std::abs(ref.energy + 76.0268081738003) < 1e-9, "water RHF");
  boys_derivatives();
  local_water(mol, ao, ref, timing);
  const auto r = ao.position();
  const double norms[] = {7.42096968975039, 6.66099164064397, 4.55659854197389};
  // PySCF parse_gaussian.load normalizes the bundled contractions.
  const auto scale = ao.overlap().diagonal().array().rsqrt().matrix().asDiagonal();
  auto o = prepare_dlpno_orbitals(ao, ref);
  check(o.frozen == 1 && !o.sweeps.empty(), "water active space");
  auto crossed = ref;
  crossed.coefficients.col(0).swap(crossed.coefficients.col(2));
  std::swap(crossed.orbital_energies[0], crossed.orbital_energies[2]);
  const auto restored = prepare_dlpno_orbitals(ao, crossed);
  check(restored.active_indices[1] == 0 && restored.occupied.isApprox(o.occupied, 1e-10) &&
        restored.fock.isApprox(o.fock, 1e-10), "corrected DLPNO occupied space");
  double objective = 0;
  for (int k = 0; k < 3; ++k) {
    check(std::abs((scale * r[k] * scale).norm() - norms[k]) < 1e-10, "AO position");
    check(r[k].isApprox(r[k].transpose(), 1e-12), "moment symmetry");
    objective += (o.occupied.transpose() * r[k] * o.occupied).diagonal().squaredNorm();
  }
  std::cout.precision(14);
  std::cout << "Boys " << objective << ", " << o.sweeps.size() << " sweeps\n";
  check(std::abs(objective - 2.654176291643435) < 1e-7, "Boys maximum");
  double previous = 0;
  for (const auto& sweep : o.sweeps) {
    check(sweep.objective >= previous - 1e-12, "Boys monotonicity");
    previous = sweep.objective;
  }
  check(std::abs(previous - objective) < 1e-10 && o.sweeps.back().max_angle <= 1e-6,
        "Boys diagnostics");
  verify(ao, ref, o);
  DlpnoOptions trust;
  trust.optimizer = LocOptimizer::trust_region;
  bool used_newton = false, final_jacobi = false;
  const auto optimized = prepare_dlpno_orbitals(ao, ref, trust, [&](const ProgressEvent& event) {
    if (const auto* step = std::get_if<BoysProgress>(&event)) {
      used_newton |= step->second_order;
      final_jacobi = !step->second_order;
      check(step->seconds >= 0 && std::isfinite(step->gradient), "Boys progress");
    }
  });
  verify(ao, ref, optimized);
  check(used_newton && final_jacobi && optimized.sweeps.back().max_angle <= trust.loc_tol,
        "Newton step followed by Jacobi verification");
  for (auto& atom : mol.atoms) atom.z += 2;
  const AoIntegrals shifted(mol, {"cc-pvdz"});
  const auto translated = prepare_dlpno_orbitals(shifted, ref, trust);
  // At a symmetric geometry a translation can exchange equivalent orbitals
  // or flip signs. Compare matched axes independently of those choices.
  const Matrix match = (translated.rotation.transpose() * optimized.rotation).cwiseAbs();
  check(match.rowwise().maxCoeff().minCoeff() > 1 - 1e-10, "Boys translation invariance");
  check(shifted.position()[2].isApprox(r[2] + 2 * ao.overlap(), 1e-11), "position origin");
  for (auto& atom : mol.atoms) atom.z -= 2;
  AoIntegrals parallel(mol, {"cc-pvdz"}, 4);
  const auto other = prepare_dlpno_orbitals(parallel, ref);
  verify(parallel, ref, other);
  check(other.occupied.isApprox(o.occupied, 1e-10) && other.paos.isApprox(o.paos, 1e-10),
        "thread consistency");
  if (timing) {
    benchmark(ao, ref, o);
    benchmark(parallel, ref, other);
  }

  DlpnoOptions opts;
  opts.loc_max_iter = 1;
  rejects<std::runtime_error>([&] { prepare_dlpno_orbitals(ao, ref, opts); });
  opts.localize = false;
  check(prepare_dlpno_orbitals(ao, ref, opts).rotation.isIdentity(), "canonical");
  Matrix u = Matrix::Identity(4, 4);
  u.topLeftCorner(2, 2) << 0.6, -0.8, 0.8, 0.6;
  opts.initial_rotation = u;
  const auto rotated = prepare_dlpno_orbitals(ao, ref, opts);
  check(rotated.rotation == u, "supplied rotation");
  verify(ao, ref, rotated);
  opts.initial_rotation = 2 * u;
  rejects<std::invalid_argument>([&] { prepare_dlpno_orbitals(ao, ref, opts); });
  rejects<std::invalid_argument>([&] { semicanonicalize_domains(parallel, ref, o, {{0}, {1, 1}}); });
  opts = {};
  opts.pao_overlap_thresh = 2;
  const auto cut = prepare_dlpno_orbitals(ao, ref, opts);
  check(!semicanonicalize_domains(ao, ref, cut, {{0}})[0].energies.size(), "rank cutoff");
  opts.pao_overlap_thresh = 1e-20;
  const auto redundant = prepare_dlpno_orbitals(ao, ref, opts);
  verify(ao, ref, redundant);
  opts.pao_overlap_thresh = 0;
  rejects<std::invalid_argument>([&] { prepare_dlpno_orbitals(ao, ref, opts); });
  // Dropping virtuals must never restore them through an AO-space complement.
  ref.coefficients.conservativeResize(Eigen::NoChange, 22);
  ref.orbital_energies.conservativeResize(22);
  verify(ao, ref, prepare_dlpno_orbitals(ao, ref));
  ref.converged = false;
  rejects<std::invalid_argument>([&] { run_dlpno_mp2(ao, ref); });
  rejects<std::invalid_argument>([&] { prepare_dlpno_orbitals(ao, ref); });
}

// Exercises a single occupied orbital, zero retained virtuals, and full
// correlation with degenerate occupied orbitals in tetrahedral methane.
void small_molecules() {
  AoIntegrals h2({{{1, 0, 0, 0}, {1, 0, 0, 1.4}}}, {"sto-3g"});
  auto ref = run_rhf(h2);
  rotations(h2, ref, true);
  DlpnoMp2Options invalid;
  invalid.orbitals.pao_norm_thresh = 1;
  rejects<std::runtime_error>([&] { run_dlpno_mp2(h2, ref, invalid); });
  invalid = {};
  invalid.t_cut_pno = std::numeric_limits<double>::quiet_NaN();
  rejects<std::invalid_argument>([&] { run_dlpno_mp2(h2, ref, invalid); });
  invalid = {};
  invalid.diis_history = -1;
  rejects<std::invalid_argument>([&] { run_dlpno_mp2(h2, ref, invalid); });
  const auto single = prepare_dlpno_orbitals(h2, ref);
  check(single.sweeps.empty(), "one occupied orbital");
  verify(h2, ref, single);
  DlpnoOptions discard;
  discard.pao_norm_thresh = 1;
  check(!prepare_dlpno_orbitals(h2, ref, discard).paos.cols(), "PAO norm cutoff");
  ref.coefficients.conservativeResize(Eigen::NoChange, 1);
  ref.orbital_energies.conservativeResize(1);
  check(run_dlpno_mp2(h2, ref).corrected_energy == 0, "empty MP2");
  const auto empty = prepare_dlpno_orbitals(h2, ref);
  check(empty.paos.cols() == 0 && empty.pao_sources.empty(), "empty virtual space");

  const double a = 1.19;
  AoIntegrals methane({{{6, 0, 0, 0}, {1, a, a, a}, {1, a, -a, -a},
                        {1, -a, a, -a}, {1, -a, -a, a}}}, {"sto-3g"});
  ref = run_rhf(methane);
  rotations(methane, ref, true);
  rotations(methane, ref, false);
  DlpnoOptions options;
  options.frozen_core = false;
  const auto full = prepare_dlpno_orbitals(methane, ref, options);
  check(full.frozen == 0 && full.occupied.cols() == 5, "all electrons");
  verify(methane, ref, full);
}

}  // namespace

// Runs regressions and optionally reports one- and four-worker timings.
int main(int argc, char** argv) {
  local_stability();
  pao_conditioning();
  pair_algebra();
  diagonal_density();
  small_molecules();
  water(argc == 2 && std::string_view(argv[1]) == "--benchmark");
}
