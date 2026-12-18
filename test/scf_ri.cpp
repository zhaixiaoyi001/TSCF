// Fitted RHF matrix, reference energy, post-HF and scratch regressions.
#include "tscf/ccsd.hpp"
#include "tscf/dlpno.hpp"
#include "tscf/mp2.hpp"
#include "integrals/basis_data.hpp"
#include "integrals/ri_integrals.hpp"
#include "rhf/fock.hpp"
#include "rhf/residual.hpp"
#include "common/linalg.hpp"
#include "common/progress_report.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace tscf;
namespace fs = std::filesystem;
using Mode = ScfIntegralMode;

// Fails the test with the name of the broken invariant.
void check(bool ok, const char* label) {
  if (!ok) throw std::runtime_error(label);
}

// Checks an absolute energy error and prints the actual value on failure.
void near(double actual, double reference, const char* label) {
  if (!(std::abs(actual - reference) < 1e-9)) {
    std::cerr.precision(15);
    std::cerr << label << " expected " << reference << " got " << actual << '\n';
    throw std::runtime_error(label);
  }
}

// Requires a specific failure so an unrelated resource error cannot pass.
template<class Work>
void rejects(Work work, const std::string& message) {
  try {
    work();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(message) != std::string::npos) return;
    throw;
  }
  throw std::runtime_error("Expected failure containing " + message);
}

// Uses strict thresholds so correlation also probes canonical orbital energies.
RhfOptions strict_scf() {
  RhfOptions o;
  o.criteria = ScfCriteria{1e-12, 1e-11, 1e-10, 1e-10, 1e-9, 1e-9};
  return o;
}

// Exercises method selection, threshold equality, pivot embedding and
// verification in the original metric independently of molecular integrals.
void overlap_methods() {
  using Method = OrthogonalizationMethod;
  OrthogonalizationOptions o;
  OverlapConditioning info{};
  const auto solve = [&](const Matrix& s) {
    auto [x, diagnostics] = detail::conditioning_orthogonalizer(s, o);
    info = diagnostics;
    check(info.conditioned_number <= o.max_condition && info.residual <= o.orthogonality_tol,
          "retained metric diagnostics");
    check((x.transpose() * s * x).isIdentity(1e-10), "original AO metric");
    return x;
  };
  Matrix s = Matrix::Identity(3, 3);
  s(0, 2) = s(2, 0) = 0.25;
  const Matrix symmetric = solve(s);
  check(info.selected == Method::symmetric && symmetric.isApprox(symmetric.transpose()),
        "Lowdin transform");
  o.s_threshold = info.minimum;
  check(solve(s).cols() == 3, "inclusive absolute cutoff");
  o.s_threshold = std::nextafter(info.minimum, 1.);
  check(solve(s).cols() == 2 && info.selected == Method::canonical, "absolute cutoff");
  o.s_threshold = 0;
  o.max_condition = 1.5;
  check(solve(s).cols() == 2, "condition cutoff");
  o = {};
  s(0, 2) = s(2, 0) = 1 - 1e-9;
  check(solve(s).cols() == 2 && info.selected == Method::canonical, "near dependence");
  s(0, 2) = s(2, 0) = 1;
  s.row(0) *= 4;
  s.col(0) *= 4;
  check(solve(s).cols() == 2 && info.selected == Method::canonical &&
        info.largest_rejected && info.smallest_retained > info.cutoff, "exact dependence");
  s(0, 2) = s(2, 0) = std::nextafter(4., 5.);
  check(solve(s).cols() == 2 && info.selected == Method::canonical, "roundoff dependence");
  s(0, 2) = s(2, 0) = 4;
  o.method = Method::partial_cholesky;
  const Matrix x = solve(s);
  check(info.dropped_pivots == 1 && !info.largest_rejected && info.fallback_reason.empty(),
        "pivot removals are independent of spectral truncation");
  check(info.selected == Method::partial_cholesky && x.cols() == 2 && x.row(2).isZero(),
        "stable Cholesky pivot in original AO order");
  check(std::abs(info.minimum) < 1e-12 &&
        std::abs(info.maximum - 2) < 1e-12, "forced Cholesky subset spectrum");
  o.method = Method::canonical;
  check(solve(s).cols() == 2 && info.selected == Method::canonical, "forced canonical");
  s(0, 2) = s(2, 0) = 5;
  rejects([&] { solve(s); }, "Indefinite");
  o.method = Method::partial_cholesky;
  // Stop after the first pivot, hiding a negative eigenvalue in the
  // unselected subspace. The original spectrum must still be checked.
  Matrix bad = Matrix::Identity(3, 3);
  bad(0, 1) = bad(1, 0) = bad(0, 2) = bad(2, 0) = 0.5;
  bad(1, 2) = bad(2, 1) = -0.9;
  o.cholesky_threshold = 0.8;
  rejects([&] { solve(bad); }, "Indefinite");
  s(0, 0) = 0;
  rejects([&] { solve(s); }, "diagonal");
  s(0, 0) = std::numeric_limits<double>::infinity();
  rejects([&] { solve(s); }, "Invalid AO");
  o.max_condition = 1;
  rejects([&] { solve(s); }, "options");

  o = {};
  o.diff_s_thresh = 0;
  rejects([&] { solve(bad); }, "options");

  // A deliberately unattainable tolerance for a dense frame leaves an
  // exactly representable one-pivot frame on the single Auto retry.
  o = {};
  o.orthogonality_tol = 1e-30;
  o.cholesky_threshold = 0.99;
  Matrix dense = Matrix::Identity(3, 3);
  dense(0, 1) = dense(1, 0) = 0.25;
  dense(0, 2) = dense(2, 0) = 0.3;
  dense(1, 2) = dense(2, 1) = 0.4;
  check(solve(dense).cols() == 1 && info.selected == Method::partial_cholesky &&
        !info.fallback_reason.empty(), "verified Auto fallback");
  std::ostringstream log;
  detail::stream_progress(&log, false)(info);
  check(log.str().find("Warning: Auto switched") != std::string::npos &&
        log.str().find(info.fallback_reason) != std::string::npos, "normal fallback warning");
  o.method = Method::symmetric;
  rejects([&] { solve(dense); }, "Symmetric AO overlap");

  Matrix q = Matrix::Identity(2, 2);
  q(1, 0) = 1e-4;
  const Matrix metric = Matrix::Identity(2, 2);
  double error = 1;
  check(detail::orthonormalize(q, &metric, nullptr, 1e-10, "AO", &error) &&
        error <= 1e-10 && (q.transpose() * q).isIdentity(1e-10), "symmetric correction");
}

// Compare the factored residual with explicit AO projection away from
// self-consistency, where sign, scale and orbital ordering are observable.
void projected_residual(const AoIntegrals& ao) {
  OrthogonalizationOptions o;
  o.s_threshold = 0.1;
  const Matrix& s = ao.overlap();
  const Matrix& f = ao.core_hamiltonian();
  const auto x = detail::conditioning_orthogonalizer(s, o).x;
  const Eigen::Index occupied = ao.electron_count() / 2;
  Matrix u = Matrix::Identity(x.cols(), x.cols());
  u(0, 0) = u(occupied, occupied) = 0.8;
  u(occupied, 0) = 0.6;
  u(0, occupied) = -0.6;
  const Matrix c = x * u.leftCols(occupied);
  const Matrix d = c * c.transpose();
  const Matrix fds = f * d * s;
  const Matrix expected = x.transpose() * (fds - fds.transpose()) * x;
  Matrix projected;
  const Matrix actual = detail::occupied_residual(f, x, c, u, projected);
  check(expected.norm() > 1e-4 && actual.isApprox(expected, 1e-11), "occupied residual");
  check(projected.isApprox((x.transpose() * f * x) * u.leftCols(occupied), 1e-11),
        "occupied gradient projection");
}

// Exercise direct requests after removing the eigenvalues that trigger the cap.
void screening(const AoIntegrals& ao, RhfOptions o) {
  const bool direct = o.integrals.mode != Mode::ri_jk;
  o.orthogonalization.s_threshold = 0.1;
  for (double threshold : {-1., 1e-6, 0.05}) {
    o.orthogonalization.diff_s_thresh = threshold;
    const bool capped = direct && threshold == 0.05;
    bool reported = false;
    std::vector<double> requests;
    const auto hf = run_rhf(ao, o, [&](const ProgressEvent& event) {
      if (const auto* info = std::get_if<OverlapConditioning>(&event)) {
        reported = true;
        check(info->minimum < 0.05 && info->smallest_retained >= 0.1 &&
              info->fock_precision_cap.has_value() == capped, "pre-truncation trigger");
      }
      if (const auto* p = std::get_if<FockPrecision>(&event)) requests.push_back(p->requested);
    });
    check(reported && hf.converged && requests.empty() == !direct, "direct Fock events");
    if (!direct) continue;
    if (capped) {
      check(*std::max_element(requests.begin(), requests.end()) == 1e-12, "direct Fock cap");
      check(*std::min_element(requests.begin(), requests.end()) < 1e-12, "adaptive tightening");
    } else {
      check(requests.front() == 1e-7, "uncapped Fock tolerance");
    }
  }
}

// Compare parallel H2 molecules 100 angstrom apart with twice the isolated
// energy. PySCF references use the bundled basis in the same subspace.
void separated_hydrogen(const AoIntegrals& monomer) {
  constexpr double d = 100 / 0.529177210903;
  const Molecule pair{{{1, 0, 0, 0}, {1, 0, 0, 1.4}, {1, d, 0, 0}, {1, d, 0, 1.4}}};
  const AoIntegrals dimer(pair, {"cc-pvdz"});
  for (bool reduced : {false, true}) {
    auto o = strict_scf();
    if (reduced) o.orthogonalization.s_threshold = 0.1;
    const auto a = run_rhf(monomer, o);
    const auto ab = run_rhf(dimer, o);
    check(a.converged && ab.converged && a.coefficients.cols() == (reduced ? 8 : 10) &&
          ab.coefficients.cols() == 2 * a.coefficients.cols(), "separated H2 rank");
    near(a.energy, -1.128709448980, "PySCF H2 RHF");
    near(ab.energy, 2 * a.energy, "separated RHF");
    const double mp2 = a.energy + run_mp2(monomer, a).energy;
    const double combined = ab.energy + run_mp2(dimer, ab).energy;
    check(std::abs(mp2 - (reduced ? -1.150916715597 : -1.155088688268)) < 1e-8,
          "PySCF H2 MP2");
    check(std::abs(combined - 2 * mp2) < 1e-8, "separated MP2");
  }
}

// Both convergence interfaces must preserve the electron count after pruning.
void reduced_reference(const AoIntegrals& ao) {
  auto o = strict_scf();
  o.orthogonalization.s_threshold = 0.1;
  for (int i = 0; i < 2; ++i) {
    const auto hf = run_rhf(ao, o);
    check(hf.converged && hf.coefficients.cols() < ao.overlap().rows(), "reduced reference");
    near(2 * hf.density.cwiseProduct(ao.overlap()).sum(), ao.electron_count(), "electron count");
    o.criteria.reset();
  }
}

// Selects a fitting method and auxiliary basis for a strict RHF reference.
RhfOptions fitting(Mode mode, const std::string& name) {
  auto o = strict_scf();
  o.integrals.mode = mode;
  o.integrals.auxiliary.name = name;
  return o;
}

// Checks PySCF RHF energies at 1.4 bohr. Even the QZ sets fit the f profile on H.
void def2_orbitals(const Molecule& h2, const fs::path& root) {
  const std::pair<const char*, double> references[] = {
      {"def2-SV(P)", -1.124568904327}, {"def2-SVP", -1.128901697491},
      {"def2-SVPD", -1.128911798647}, {"def2-TZVP", -1.132535660872},
      {"def2-TZVPD", -1.132668854508}, {"def2-TZVPP", -1.132964586167},
      {"def2-TZVPPD", -1.133022639874}, {"def2-QZVP", -1.133554583106},
      {"def2-QZVPD", -1.133562770599}, {"def2-QZVPP", -1.133554583106},
      {"def2-QZVPPD", -1.133562770599}, {"def2-mTZVP", -1.127977938333},
      {"def2-mTZVPP", -1.131225984455}};
  for (const auto& [name, energy] : references) {
    const auto result = run_rhf(AoIntegrals(h2, {name}), strict_scf());
    check(result.converged, name);
    near(result.energy, energy, name);
  }

  // Oxygen uses g shells here. Exercise both the f and g build profiles.
  const Molecule oxygen{{{8, 0, 0, 0}}};
  if (std::min({LIBINT2_MAX_AM_overlap, LIBINT2_MAX_AM_kinetic,
                LIBINT2_MAX_AM_elecpot, LIBINT2_MAX_AM_eri}) >= 4) {
    const auto system = detail::prepare_molecule(oxygen, {"def2-QZVPP"});
    check(system.basis.orbitals.max_l() == 4, "missing g shells");
  } else {
    rejects([&] { detail::prepare_molecule(oxygen, {"def2-QZVPP"}); }, "requires l=4");
  }

  // Synthetic Molpro records test override precedence without evaluating integrals.
  const auto path = root / "override.ecp";
  std::ofstream(path) << "ecp,I,46,0;1;2,1,1;\necp,Th,60,0;1;2,1,1;\n";
  for (const auto name : {"def2-mTZVP", "def2-mTZVPP"}) {
    const auto hi = detail::prepare_molecule({{{1, 0, 0, 0}, {53, 0, 0, 3}}}, {name});
    check(hi.electron_count == 26 && hi.basis.ecp.core_electrons[1] == 28, name);
    rejects([&] { detail::load_molecular_basis({name}, {{90, 0, 0, 0}}); }, "%ecp for Th");
    const BasisOptions options{name, {{"I", path.string()}, {"Th", path.string()}}};
    const auto mixed = detail::load_molecular_basis(options, {{53, 0, 0, 0}, {90, 0, 0, 4}});
    check(mixed.ecp.core_electrons == std::vector<int>({46, 60}), name);
  }
}

// Computes tiny-system reference contractions in full AO pair order, using
// an independent LDLT metric solve and four-center exchange for RI-J.
void matrices(const AoIntegrals& ao, const RhfOptions& o) {
  const bool jk = o.integrals.mode == Mode::ri_jk;
  const auto n = ao.overlap().rows();
  const Matrix identity = Matrix::Identity(n, n);
  detail::RiIntegrals fit(ao, resolve_scf_auxiliary_basis(ao.molecule(), o.integrals), 1e-12, {});
  const Matrix a = fit.three_center(identity, identity, 1);
  const Matrix eri = a.transpose() * fit.metric(1).ldlt().solve(a);
  Matrix exchange = eri;
  if (!jk) {
    const auto exact = transform_ovov(ao, identity, identity);
    exchange = Eigen::Map<const Matrix>(exact.data(), n * n, n * n);
  }
  detail::RhfFock builder(ao, o, 0, {});
  const Matrix sad = ao.sad_guess();
  const Matrix occupied = run_rhf(ao).coefficients.leftCols(1);
  const Matrix density = occupied * occupied.transpose();
  for (bool initial : {true, false}) {
    const Matrix& d = initial ? sad : density;
    Matrix j = Matrix::Zero(n, n), k = j;
    for (int i = 0; i < n; ++i)
      for (int l = 0; l < n; ++l)
        for (int u = 0; u < n; ++u)
          for (int v = 0; v < n; ++v) {
            j(i, l) += eri(i * n + l, u * n + v) * d(u, v);
            k(i, l) += exchange(i * n + u, l * n + v) * d(u, v);
          }
    const auto [actual_j, actual_k] = builder.fitted_terms(d, initial ? Matrix{} : occupied, 1e-15, {});
    check(j.isApprox(actual_j, 1e-10) && k.isApprox(actual_k, 1e-10), "independent J and K");
    const Matrix f = ao.core_hamiltonian() + 2 * actual_j - actual_k;
    check(f.isApprox(f.transpose(), 1e-14), "symmetric Fock matrix");
  }
  if (!jk) {
    const Matrix delta = builder.contribution(density - sad, {}, 1e-15, {});
    check((delta + builder.contribution(sad, {}, 1e-15, {})).isApprox(
          builder.contribution(density, {}, 1e-15, {}), 1e-11), "incremental RI-J");
  } else {
    // Compare repeated actions and a changed frame against direct contraction
    // of the indefinite density. A trial build must not invalidate the frame.
    Matrix frame = occupied;
    for (int i = 0; i < 3; ++i) {
      if (i == 2) frame = identity.leftCols(1);
      const Matrix tangent = identity.middleCols(i + 1, 1);
      const Matrix delta = frame * tangent.transpose() + tangent * frame.transpose();
      const Matrix expected = builder.contribution(delta, {}, 1e-15, {});
      check(builder.contribution(delta, frame, 1e-15, {}, &tangent).isApprox(expected, 1e-10),
            "RI-JK response frame");
    }
    auto truncated = o;
    truncated.integrals.metric_cutoff = 1e-3;
    FitMetric info{};
    detail::RhfFock reduced(ao, truncated, 0, [&](const ProgressEvent& event) {
      if (auto m = std::get_if<FitMetric>(&event)) info = *m;
    });
    check(info.rank && info.rank < info.dimension &&
          reduced.contribution(sad, {}, 1e-15, {}).allFinite(), "truncated JK metric");
  }
}

// Checks the dense post-HF providers against test/reference_scf_ri.py.
void correlation(const AoIntegrals& ao, const RhfResult& hf) {
  for (bool core : {true, false}) {
    Mp2Options mp;
    mp.frozen_core = core;
    near(run_mp2(ao, hf, mp).energy, core ? -.201594262028951 : -.203933430197176, "MP2");
    CcsdOptions cc;
    cc.frozen_core = core;
    cc.energy_convergence = 1e-12;
    cc.amplitude_convergence = 1e-9;
    // The fitted Fock matrix must follow the corrected coefficient order.
    auto reference = hf;
    if (core) {
      reference.coefficients.col(0).swap(reference.coefficients.col(3));
      std::swap(reference.orbital_energies[0], reference.orbital_energies[3]);
    }
    const auto result = run_ccsd_t(ao, reference, cc);
    near(result.ccsd_energy, core ? -.211159487610592 : -.213255815204358, "CCSD");
    near(result.triples_energy.value(), core ? -.003031921594523 : -.003054131096491, "(T)");
  }
}

// Compares the first RI-JK step with the full fractional SAD contraction.
void sad_exchange(const AoIntegrals& ao, RhfOptions options) {
  const Matrix d = ao.sad_guess();
  detail::RhfFock builder(ao, options, 0, {});
  const Matrix f = ao.core_hamiltonian() + builder.contribution(d, {}, 1e-15, {});
  const double energy = d.cwiseProduct(ao.core_hamiltonian() + f).sum() + ao.nuclear_repulsion();
  options.max_iterations = 1;
  near(run_rhf(ao, options).energy, energy, "fractional SAD exchange");
}

#if TSCF_RI_MAX_AM >= 5
// MOR41 acetyl halides have a slow Boys mode that exceeded 128 cyclic
// sweeps. Check against PySCF RI-JK energies and long cyclic Boys runs.
void acetyl_halide(Molecule molecule, double energy, double objective) {
  for (auto& atom : molecule.atoms) {
    atom.x /= 0.529177210903;
    atom.y /= 0.529177210903;
    atom.z /= 0.529177210903;
  }
  const AoIntegrals ao(molecule, {"def2-TZVP"}, 4);
  auto options = fitting(Mode::ri_jk, "def2/JK");
  options.criteria = ScfCriteria{1e-9, 1e-9, 1e-8, 1e-8, 2e-6, 2e-6};
  const auto ref = run_rhf(ao, options);
  near(ref.energy, energy, "MOR41 RHF");
  const auto local = prepare_dlpno_orbitals(ao, ref);
  double previous = 0;
  for (const auto& sweep : local.sweeps) {
    check(sweep.objective >= previous - 1e-11, "MOR41 Boys monotonicity");
    previous = sweep.objective;
  }
  std::cout << "MOR41 Boys " << local.sweeps.size() << " sweeps, objective "
            << std::setprecision(15) << previous << '\n';
  check(std::abs(previous - objective) < 1e-7, "MOR41 Boys objective");
  check(local.sweeps.back().max_angle <= 1e-6, "MOR41 Boys angle");
  check((local.rotation.transpose() * local.rotation).isIdentity(1e-10), "MOR41 rotation");
}
#endif

// Uses a larger orbital basis than fitting basis to force tiled disk builds.
// Varies both dimensions and checks successful, interrupted and failed I/O.
void storage(const Molecule& hydrogen, RhfOptions o, const fs::path& root) {
  const AoIntegrals ao(hydrogen, {"cc-pvtz"}, 4);
  o.scratch_directory = root / "cache";
  ScfFitPlan plan{};
  ScfFockTiming timing{};
  size_t peak = 0;
  bool incremental = false;
  const auto report = [&](const ProgressEvent& event) {
    if (auto p = std::get_if<ScfFitPlan>(&event)) plan = *p;
    if (auto t = std::get_if<ScfFockTiming>(&event)) timing = *t;
    if (auto s = std::get_if<ScfStage>(&event))
      incremental |= *s == ScfStage::incremental_fock_started;
    if (auto m = std::get_if<MemoryEstimate>(&event)) peak = m->workspace_bytes;
  };
  const auto ram = run_rhf(ao, o, report);
  const bool jk = o.integrals.mode == Mode::ri_jk;
  check(ram.converged && plan.workers == 4 && !plan.disk && !timing.bytes_read && !timing.bytes_written,
        "resident SCF cache");
  check(incremental != jk, "incremental build selection");
  const auto bytes = plan.cache_bytes;
  const auto width = plan.pair_columns;
  const auto rows = plan.factor_rows;
  // Here the metric has full rank and the complete generation panel fits.
  // Subtract the cache, raw panel and (JK only) whitened panel.
  const auto fixed = peak - (jk ? 3 : 2) * bytes;
  size_t previous = 0;
  for (const int fraction : {2, 4}) {
    o.memory_bytes = fixed + bytes / fraction;
    const auto disk = run_rhf(ao, o, report);
    check(disk.converged && plan.workers == 4 && plan.disk && peak <= o.memory_bytes && plan.pair_columns < width &&
          plan.factor_rows < rows && plan.factor_rows != previous, "disk tiling");
    previous = plan.factor_rows;
    check(timing.bytes_written == bytes &&
          timing.bytes_read == bytes * disk.iterations * (jk ? 1 : 2), "SCF I/O volume");
    near(disk.energy, ram.energy, "disk energy");
    check(fs::is_empty(o.scratch_directory), "normal cleanup");
  }
  if (jk) {
    auto constrained = o;
    constrained.optimizer = ScfOptimizer::trah;
    const auto result = run_rhf(ao, constrained, report);
    check(result.converged && plan.disk && peak <= constrained.memory_bytes, "disk TRAH");
    near(result.energy, ram.energy, "disk TRAH energy");
  }
  o.memory_bytes = fixed;
  rejects([&] { run_rhf(ao, o, report); }, "requested threads 4");
  const auto serial = run_rhf(AoIntegrals(hydrogen, {"cc-pvtz"}), o);
  near(serial.energy, ram.energy, "single worker");
  o.memory_bytes = fixed + bytes / 4;
  rejects([&] {
    run_rhf(ao, o, [&](const ProgressEvent& event) {
      if (std::holds_alternative<ScfFitPlan>(event)) {
        const auto job = fs::directory_iterator(o.scratch_directory)->path();
        fs::resize_file(fs::directory_iterator(job)->path(), 0);
      }
    });
  }, "reading scratch path");
  check(fs::is_empty(o.scratch_directory), "failed read cleanup");
  rejects([&] {
    run_rhf(ao, o, [](const ProgressEvent& event) {
      if (std::holds_alternative<ScfIteration>(event)) throw std::runtime_error("cancel");
    });
  }, "cancel");
  check(fs::is_empty(o.scratch_directory), "callback cleanup");
  o.scratch_directory = root / "file";
  std::ofstream(o.scratch_directory) << "not a directory\n";
  rejects([&] { run_rhf(ao, o); }, "preparing scratch directory");
  o.memory_bytes = 1;
  rejects([&] { run_rhf(ao, o); }, "memory budget too small");
}

}  // namespace

// Exercises the available angular momentum profile and PySCF reference energies.
int main() {
  const Molecule h2{{{1, 0, 0, 0}, {1, 0, 0, 1.4}}};
  const double x = 1.429936713982118, y = 1.1071752995432071;
  const Molecule water{{{8, 0, 0, 0}, {1, x, y, 0}, {1, -x, y, 0}}};
  const AoIntegrals hydrogen(h2, {"cc-pvdz"});
  const auto j = fitting(Mode::ri_j, "def2/J");
  const auto jk = fitting(Mode::ri_jk, "cc-pvdz/JK");
  near(run_rhf(hydrogen, j).energy, -1.128858075298, "H2 RI-J");
  const detail::ScratchDirectory suite(fs::temp_directory_path(), 0);
  rejects([&] {
    const detail::ScratchDirectory impossible(suite.path(), std::numeric_limits<size_t>::max());
  }, "scratch space");
  check(fs::is_empty(suite.path()), "disk preflight cleanup");
  def2_orbitals(h2, suite.path());
  for (const auto& o : {j, jk}) {
    matrices(hydrogen, o);
    storage(h2, o, suite.path());
  }
  const AoIntegrals ao(water, {"cc-pvdz"}, 2);
  for (auto o : {strict_scf(), j, jk}) {
    const auto& system = o.integrals.mode == Mode::ri_j ? hydrogen : ao;
    o.optimizer = ScfOptimizer::diis;
    const auto reference = run_rhf(system, o);
    for (auto mode : {ScfOptimizer::trah, ScfOptimizer::automatic}) {
      o.optimizer = mode;
      o.auto_trah_iter = 2;
      o.auto_trah_ninter = 2;
      o.auto_trah_tol = 1e6;
      bool switched = false;
      const auto optimized = run_rhf(system, o, [&](const ProgressEvent& e) {
        if (const auto* step = std::get_if<ScfIteration>(&e)) {
          if (!step->trah_reason.empty() && o.integrals.mode == Mode::ri_jk)
            check(step->fock_builds == step->iteration, "duplicate RI-JK entry build");
          switched |= !step->trah_reason.empty();
        }
      });
      check(optimized.converged && switched, "TRAH convergence");
      near(optimized.energy, reference.energy, "TRAH energy");
      check((optimized.orbital_energies - reference.orbital_energies).norm() < 1e-7,
            "TRAH canonical energies");
    }
  }
  overlap_methods();
  separated_hydrogen(hydrogen);
  for (const auto& options : {strict_scf(), j, jk}) screening(hydrogen, options);
  projected_residual(ao);
  reduced_reference(ao);
  for (auto options : {j, jk}) {
    options.orthogonalization.s_threshold = 0.1;
    // Oxygen def2/J exceeds the f-shell build profile.
    const auto& system = options.integrals.mode == Mode::ri_j ? hydrogen : ao;
    const auto reduced = run_rhf(system, options);
    check(reduced.converged && reduced.coefficients.cols() < system.overlap().rows(),
          "reduced fitted RHF");
    near(2 * reduced.density.cwiseProduct(system.overlap()).sum(), system.electron_count(),
         "reduced fitted electron count");
  }
  const auto hf = run_rhf(ao, jk);
  check(hf.converged && hf.integral_mode == Mode::ri_jk, "RI-JK reference");
  near(hf.energy, -76.026787275615, "water RI-JK");
  correlation(ao, hf);
  sad_exchange(ao, jk);
#if TSCF_RI_MAX_AM >= 5
  acetyl_halide({{{6, 2.1092353, -1.2865331, 0.0017769},
                  {6, 1.4781895, 0.0752809, -0.0004395},
                  {1, 3.1956777, -1.1825244, -0.0011265},
                  {1, 1.7719096, -1.8426244, -0.8776079},
                  {1, 1.7763453, -1.8373208, 0.8862165},
                  {8, 2.0119357, 1.1370977, -0.0033556},
                  {17, -0.3498529, -0.0420299, 0.0022622}}},
                -611.92267337761, 166.953677848);
  acetyl_halide({{{6, 2.1561647, -1.2942745, 0.0017122},
                  {6, 1.5544986, 0.0832198, -0.0003330},
                  {1, 3.2462753, -1.2149070, -0.0022126},
                  {1, 1.8008942, -1.8396849, -0.8769999},
                  {1, 1.8072291, -1.8335597, 0.8868054},
                  {8, 2.1128428, 1.1292877, -0.0019096},
                  {53, -0.6844646, -0.0087355, 0.0006635}}},
                -449.063216884011, 189.250797191);
#endif
#if TSCF_RI_MAX_AM >= 4
  const AoIntegrals def2(water, {"def2-svp"});
  near(run_rhf(def2, j).energy, -75.961134057929, "def2 RI-J");
  near(run_rhf(def2, fitting(Mode::ri_jk, "def2/JK")).energy, -75.960968973816, "def2 RI-JK");
#endif
}
