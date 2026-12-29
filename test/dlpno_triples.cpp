// Independent spin, full-domain reference and storage tests for local triples.
#include "dlpno/triples.hpp"

#include <Eigen/QR>
#include <algorithm>
#include <random>
#include <cmath>
#include <iostream>

namespace {
using namespace tscf;
using namespace tscf::detail;

// Reports a failed invariant to CTest.
void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

// Rejects nonfinite results as well as deviations exceeding the tolerance.
void near(double a, double b, double tol, const char* what) {
  if (!(std::abs(a - b) < tol)) {
    std::cerr.precision(16);
    std::cerr << what << " got " << a << " expected " << b << '\n';
    throw std::runtime_error(what);
  }
}

// Compare tiled three-center projection against explicit left and right
// coefficient matrices, including a rectangular metric and repeated LMO.
void ri_projection() {
  Triple p;
  p.key = {0, 0, 2};
  p.neighbors = {0, 2, 3};
  p.fit = {1, 0};
  p.paos = {0, 1, 3, 4};
  p.energies = Vector::Ones(3);
  p.rotation = Matrix::Random(4, 3);
  std::vector<OrbitalBlock> cache(2);
  Matrix left(8, 9), right(8, 27);
  Index q = 0;
  for (auto atom : p.fit) {
    auto& block = cache[atom];
    block.width = 10;
    block.pao_column = atom ? Indices{4, 5, -1, 8, 9} : Indices{5, 6, -1, 7, 8};
    block.rows = Matrix::Random(atom ? 5 : 3, 100);
    Matrix x = Matrix::Zero(10, 6), y = x;
    for (int i = 0; i < 3; ++i) {
      x(p.key[i], i) = 1;
      y(p.neighbors[i], i) = 1;
    }
    for (int i = 0; i < 4; ++i)
      x.row(block.pao_column[p.paos[i]]).tail(3) = p.rotation.row(i);
    y.rightCols(3) = x.rightCols(3);
    for (Index j = 0; j < block.rows.rows(); ++j, ++q) {
      Eigen::Map<Matrix> raw(block.rows.row(j).data(), 10, 10);
      raw = raw.selfadjointView<Eigen::Lower>().toDenseMatrix();
      const Matrix full = x.transpose() * raw * y;
      Eigen::Map<Matrix>(right.row(q).data(), 3, 6) = full.topRows(3);
      Eigen::Map<Matrix>(right.row(q).data() + 18, 3, 3) = full.bottomRightCorner(3, 3);
      Eigen::Map<Matrix>(left.row(q).data(), 3, 3) = full.topRightCorner(3, 3);
    }
  }
  const Matrix w = Matrix::Random(6, 8);
  const Matrix expected = (w * left).transpose() * (w * right);
  RiPanels scratch;
  for (int rows : {1, 2, 4}) {
    scratch.rows = rows;
    const double error = (project_ri(p, cache, w, scratch) - expected).norm() / expected.norm();
    std::cout << "RI projection rows " << rows << " relative error " << error << '\n';
    check(error <= 1e-10, "RI triples projection");
  }
}

// Checks that direct CCSD and both triples modes use the same pair model.
void check_cc_preset(const DlpnoCcsdOptions& cc, PnoPreset level, double pno) {
  const auto& m = cc.mp2;
  check(m.prepare_cc && m.preset == level && !m.retain_all_pnos &&
            m.t_cut_pno == pno && m.diagonal_pno_cutoff() == pno &&
            !m.t_cut_pno_singles && m.singles_pno_cutoff() == 0.03 * pno &&
            m.orbitals.select_semicore_columns && m.t_scale_pno_core == 0.01 &&
            m.coarse_fit_scale == 10 && !m.screen_ordered_pairs && m.classify_coarse_pairs &&
            m.semicanonical_singles && m.semicanonical_doubles && m.semicanonical_mp2 &&
            m.spin_summed_pno_density && m.weak_pairs == DlpnoWeakPairMode::energy_only &&
            m.full_occupied_interactions && cc.pair_singles_fock && cc.diagonal_pair_dressing &&
            !cc.mixed_singles_integrals, "semicanonical CCSD preset");
}

// Checks the pair and triples screens for both integral paths and verifies
// that standalone MP2 retains its own cutoffs and amplitude iterations.
void presets() {
  struct Expected {
    PnoPreset level;
    double mp2_pno, pno, pairs, doi, mkn, pre, coarse;
  };
  const Expected profiles[] = {
      {PnoPreset::loose, 1e-7, 1e-6, 1e-3, 2e-2, 1e-3, 1e-6, 1e-4},
      {PnoPreset::normal, 1e-8, 3.33e-7, 1e-4, 1e-2, 1e-3, 1e-6, 1e-5},
      {PnoPreset::tight, 1e-9, 1e-7, 1e-5, 5e-3, 1e-3, 1e-7, 1e-6},
      {PnoPreset::very_tight, 1e-10, 1e-8, 1e-6, 5e-3, 1e-4, 1e-8, 1e-7}};
  DlpnoCcsdTOptions t;
  auto& m = t.ccsd.mp2;
  check(t.t_cut_tno == 0 && t.max_weak_pairs == 3 && m.retain_all_pnos && !m.t_cut_pairs,
        "unscreened C++ defaults");
  t.max_iterations = 42;
  for (const auto& p : profiles) {
    for (bool ri : {true, false}) {
      DlpnoMp2Options mp2;
      mp2.integrals.ri = ri;
      apply_pno_preset(mp2, p.level);
      check(!mp2.prepare_cc && !mp2.semicanonical_mp2 && !mp2.spin_summed_pno_density &&
                mp2.t_cut_pno == p.mp2_pno && mp2.t_scale_pno_core == 1, "standalone MP2 preset");
      DlpnoCcsdOptions cc;
      cc.mp2.integrals.ri = ri;
      cc.mp2.t_cut_pno_singles = 0;
      apply_pno_preset(cc, p.level);
      check_cc_preset(cc, p.level, p.pno);
      m.integrals.ri = ri;
      for (bool iterative : {true, false}) {
        t.mode = iterative ? DlpnoTriplesMode::iterative : DlpnoTriplesMode::t0;
        apply_pno_preset(t, p.level);
        check_cc_preset(t.ccsd, p.level, p.pno);
        check(m.t_cut_pairs == p.pairs && m.t_cut_do == p.doi && m.t_cut_do_ij == 1e-5 &&
                  m.t_cut_mkn == (ri ? p.mkn : 0), "CC preset");
        near(m.t_cut_pre, p.pre, 1e-20, "distant pair screen");
        near(m.t_cut_pairs_mp2, p.coarse, 1e-20, "coarse pair screen");
        check(t.auto_triples_pre && t.max_iterations == 42 &&
                  t.t_cut_tno_pre == 1e-7 && t.t_cut_tno == 1e-9 &&
                  t.min_tnos == 9 && t.max_weak_pairs == 1 && t.t_cut_triples_weak == 1e-8 &&
                  t.t_cut_do_pre == 4 * p.doi && t.t_cut_do == 2 * p.doi &&
                  t.t_cut_mkn_pre == (ri ? 0.1 : 0) && t.t_cut_mkn == (ri ? 0.01 : 0),
              "shared triples screens");
        check(t.f_cut_t == (iterative ? 1e-3 : 0) && t.t_cut_iter == (iterative ? 1e-5 : 0),
              "iterative triples controls");
        near(t.iterative_tno_cutoff(false), 1e-8, 1e-20, "strong TNO cutoff");
        near(t.iterative_tno_cutoff(true), 1e-7, 1e-20, "weak TNO cutoff");
      }
    }
  }
}

// Sums every distinct ordering of occupied labels and all eight spin
// assignments. A virtual permutation contributes only if it preserves spin.
void ordered_sum() {
  const Matrix t = Matrix::Random(3, 9), v = Matrix::Random(3, 9);
  for (TripleKey key : {TripleKey{0, 1, 2}, TripleKey{0, 0, 1}, TripleKey{0, 1, 1}}) {
    double ordered = 0;
    auto labels = key;
    do {
      TripleKey axis{0, 1, 2};
      while (key[axis[0]] != labels[0] || key[axis[1]] != labels[1] || key[axis[2]] != labels[2])
        std::next_permutation(axis.begin(), axis.end());
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          for (int c = 0; c < 3; ++c) {
            TripleKey x{};
            x[axis[0]] = a;
            x[axis[1]] = b;
            x[axis[2]] = c;
            TripleKey perm{0, 1, 2};
            do {
              const int swaps = (perm[0] > perm[1]) + (perm[1] > perm[2]) + (perm[0] > perm[2]);
              for (int bits = 0; bits < 8; ++bits) {
                bool allowed = true;
                for (int u = 0; u < 3; ++u)
                  if (((bits >> u) ^ (bits >> perm[u])) & 1) allowed = false;
                if (allowed)
                  ordered += (swaps % 2 ? -1 : 1) * t(x[0], 3 * x[1] + x[2]) *
                             v(x[perm[0]], 3 * x[perm[1]] + x[perm[2]]);
              }
            } while (std::next_permutation(perm.begin(), perm.end()));
          }
    } while (std::next_permutation(labels.begin(), labels.end()));
    near(triple_energy(key, t, v), ordered / 6, 1e-11, "explicit spin sum");
  }
}

// Checks PySCF references generated with the same conventional RHF Fock.
void reference(const AoIntegrals& ao, const RhfResult& hf) {
  for (bool ri : {false, true})
    for (bool frozen : {true, false}) {
      DlpnoCcsdTOptions o;
      auto& cc = o.ccsd;
      if (ri) cc.mp2.integrals = {true, {"cc-pvdz/C"}};
      cc.mp2.orbitals.frozen_core = frozen;
      cc.energy_convergence = 1e-11;
      cc.max_iterations = 300;
      cc.diis_history = 12;
      cc.r1_convergence = cc.r2_convergence = 1e-9;
      const double ecc = ri ? (frozen ? -0.21131298175392 : -0.21340945809452)
                            : (frozen ? -0.21117537183546 : -0.21327170682315);
      const double et = ri ? (frozen ? -0.00303674840706 : -0.00305900915037)
                           : (frozen ? -0.00303270833833 : -0.00305492054049);
      o.mode = DlpnoTriplesMode::t0;
      cc.mp2.orbitals.localize = false;
      const auto r = run_dlpno_ccsd_t(ao, hf, o);
      check(r.converged && r.space.candidates == (frozen ? 16 : 30) &&
                r.space.refined.min_rank == 19 && !r.space.pre.triples,
            "canonical ranks");
      near(*r.ccsd.corrected_energy, ecc, 1e-8, "PySCF CCSD");
      near(*r.triples_energy, et, 1e-8, "PySCF (T)");
      near(*r.corrected_energy, ecc + et, 1e-8, "total correlation");
      o.mode = DlpnoTriplesMode::iterative;
      o.energy_convergence = 1e-12;
      o.residual_convergence = 1e-10;
      for (bool boys : {true, false}) {
        cc.mp2.orbitals.localize = boys;
        if (!boys) {
          std::mt19937 engine(1701);
          std::normal_distribution<double> normal;
          const int n = frozen ? 4 : 5;
          Matrix rotation(n, n);
          for (Index i = 0; i < n * n; ++i) rotation.data()[i] = normal(engine);
          cc.mp2.orbitals.initial_rotation = rotation.householderQr().householderQ();
        }
        const auto coupled = run_dlpno_ccsd_t(ao, hf, o);
        check(coupled.converged && coupled.iterations > 1, "coupled convergence");
        near(*coupled.triples_energy, et, 1e-8, "rotated (T)");
      }
    }
}

// Requires the expected diagnostic, propagating any unrelated failure.
template <class Work>
void rejects(Work work, const std::string& expected) {
  try {
    work();
  } catch (const std::exception& ex) {
    if (std::string(ex.what()).find(expected) != std::string::npos) return;
    throw;
  }
  throw std::runtime_error("Missing error " + expected);
}

// Direct six-loop projection for the substitution (0,1,2) -> (3,1,2).
// The stored neighbor (1,2,3) has a smaller, rotated virtual space.
void one_step() {
  std::vector<Triple> triples(2);
  auto& p = triples[0];
  auto& q = triples[1];
  p.key = {0, 1, 2};
  q.key = {1, 2, 3};
  p.neighbors = q.neighbors = {0, 1, 2, 3};
  p.coefficients = Matrix::Identity(3, 3);
  q.coefficients.resize(3, 2);
  q.coefficients << 0.6, 0, 0, 1, 0.8, 0;
  p.energies = Vector::LinSpaced(3, 1, 3);
  q.energies = Vector::LinSpaced(2, 1, 2);
  p.occupied_sum = q.occupied_sum = -3;
  DlpnoCcsdTResult result;
  Matrix& f = result.ccsd.mp2.occupied_fock;
  f = -Matrix::Identity(4, 4);
  f(0, 3) = f(3, 0) = 0.2;
  DlpnoCcsdTOptions o;
  o.max_iterations = 2;
  TripleStore store(o.ccsd, 0);
  std::vector<TripleState> state(2);
  for (int z = 0; z < 2; ++z) {
    const int n = z == 0 ? 3 : 2;
    auto& s = state[z];
    s.amplitudes[0].data = Matrix::Random(n, n * n);
    s.w.data = Matrix::Random(n, n * n);
    s.v.data = z ? Matrix::Zero(n, n * n).eval() : Matrix::Random(n, n * n).eval();
  }
  const auto& t = state[0].amplitudes[0].data;
  const auto& u = state[1].amplitudes[0].data;
  const auto r = triple_residual(0, f, triples, state, store, 0, t, 0);
  const auto uncoupled = triple_residual(0, f, triples, state, store, 0, t, 0.21);
  const auto& s = q.coefficients;
  const auto& v = state[0].v.data;
  double energy = 0;
  Matrix next(3, 9);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c) {
        const double d = 6 + a + b + c;
        double value = state[0].w.data(a, 3 * b + c) + d * t(a, 3 * b + c);
        near(uncoupled(a, 3 * b + c), value, 1e-13, "Fock cutoff");
        for (int x = 0; x < 2; ++x)
          for (int y = 0; y < 2; ++y)
            for (int z = 0; z < 2; ++z)
              value -= 0.2 * s(a, x) * s(b, y) * s(c, z) * u(y, 2 * z + x);
        near(r(a, 3 * b + c), value, 1e-13, "direct substitution");
        next(a, 3 * b + c) = t(a, 3 * b + c) - value / d;
        energy += 2 * next(a, 3 * b + c) *
                  (4 * v(a, 3 * b + c) + v(b, 3 * c + a) + v(c, 3 * a + b) -
                   2 * (v(c, 3 * b + a) + v(b, 3 * a + c) + v(a, 3 * c + b)));
      }
  iterate_triples(triples, state, store, 2, o, result, {});
  check(!result.converged && result.iterations == 2, "two evaluations");
  near((next - state[0].amplitudes[1].data).norm(), 0, 1e-13, "Jacobi update");
  near(result.iteration_energy, energy, 1e-12, "one-step energy");
}

// Two coupled triples keep changing while an isolated equation is frozen.
// Retain one hot pair of generations and check each remaining disk update.
void frozen_traffic() {
  ScratchDirectory root(std::filesystem::temp_directory_path(), 0);
  DlpnoCcsdTOptions o;
  o.ccsd.scratch_directory = root.path();
  o.max_iterations = 4;
  o.t_cut_iter = 1e-10;
  o.residual_convergence = 1e-12;
  DlpnoCcsdTResult result;
  auto& fock = result.ccsd.mp2.occupied_fock;
  fock = -Matrix::Identity(7, 7);
  fock(0, 3) = fock(3, 0) = 0.2;
  std::vector<Triple> triples(3);
  triples[0].key = {0, 1, 2};
  triples[1].key = {1, 2, 3};
  triples[2].key = {4, 5, 6};
  triples[0].neighbors = triples[1].neighbors = {0, 1, 2, 3};
  triples[2].neighbors = {4, 5, 6};
  for (auto& p : triples) {
    p.coefficients = Matrix::Ones(1, 1);
    p.energies = Vector::Ones(1);
    p.occupied_sum = -3;
  }
  TriplesPlan plan{};
  plan.spill_t = true;
  plan.disk_bytes = 12 * sizeof(double);
  plan.hot_bytes = 2 * sizeof(double);
  TripleStore store(o.ccsd, plan.disk_bytes);
  std::vector<TripleState> state(3);
  const auto order = prepare_triple_storage(triples, state, fock, 0, store, plan, result.timing);
  for (auto& s : state) {
    store.put(s.w, Matrix::Constant(1, 1, -6));
    store.put(s.v, Matrix::Ones(1, 1));
    store.put(s.amplitudes[0], Matrix::Ones(1, 1));
  }
  iterate_triples(triples, state, store, 2, o, result, {}, 0, plan.disk_bytes, 0, order);
  store.report(result.timing);
  check(result.iterations == 4 && result.timing.amplitudes.resident == plan.hot_bytes &&
        result.timing.amplitudes.written == 6 * sizeof(double),
        "four cold and two frozen T3 writes");
  check(result.timing.numerators.read == 20 * sizeof(double),
        "frozen equation reuses energy until final residual verification");
}

// Tests the strict cumulative cutoff, stable ties and the zero limit.
void classify() {
  std::vector<Triple> triples(20);
  DlpnoTriplesSpace space;
  classify_triples(triples, space);
  check(space.strong == 20, "zero contributions");
  space = {};
  for (int z = 0; z < 20; ++z) triples[z].energy = z % 2 ? 1 : -1;
  classify_triples(triples, space);
  check(space.strong == 19 && space.weak == 1 && triples.back().weak, "stable cumulative cutoff");
}

// Use distinct coarse and refined ranks so a reused or double-counted
// contribution changes the energy. Unfreeze oxygen to exceed 16 triples.
void adaptive(const AoIntegrals& ao, const RhfResult& hf) {
  DlpnoCcsdTOptions o;
  o.mode = DlpnoTriplesMode::t0;
  o.ccsd.mp2.orbitals.frozen_core = false;
  o.t_cut_tno_pre = 1;
  const auto full = run_dlpno_ccsd_t(ao, hf, o);
  o.t_cut_triples_weak = 1e-30;
  const auto refined = run_dlpno_ccsd_t(ao, hf, o);
  check(full.converged && refined.converged && refined.timing.stopped_early &&
            refined.space.pre.triples == refined.timing.sampled &&
            refined.space.refined.triples == full.space.refined.triples,
        "adaptive refine all");
  near(*refined.triples_energy, *full.triples_energy, 1e-13, "discard sample energy");
  o.t_cut_triples_weak = 1;
  const auto sampled = run_dlpno_ccsd_t(ao, hf, o);
  o.auto_triples_pre = false;
  const auto fixed = run_dlpno_ccsd_t(ao, hf, o);
  check(sampled.converged && fixed.converged && sampled.timing.sampled > 0 &&
            !sampled.timing.stopped_early && sampled.space.screened == full.space.refined.triples &&
            sampled.space.pre.triples == fixed.space.pre.triples && !fixed.timing.sampled,
        "adaptive complete screening");
  near(*sampled.triples_energy, *fixed.triples_energy, 1e-13, "count sample once");
}

// Forces partial screening and verifies the subtracted T0 space independently.
void screened(const AoIntegrals& ao, const RhfResult& hf) {
  DlpnoCcsdTOptions o;
  o.t_cut_triples_weak = 1e-4;
  o.t_cut_tno_pre = 1e-6;
  o.t_cut_tno = 1e-7;
  o.t_cut_do = 0.01;
  o.t_cut_do_pre = 0.02;
  o.t_cut_iter = 1;
  const auto r = run_dlpno_ccsd_t(ao, hf, o);
  check(r.converged && r.space.screened && r.space.strong && r.space.weak &&
            r.space.pre.triples == r.space.screened + r.space.refined.triples &&
            r.space.iterative.triples == r.space.strong + r.space.weak &&
            r.space.iterative.total_rank < r.space.refined.total_rank && r.screened_energy != 0 &&
            r.iterations > 2,
        "screening and reactivation");
  near(*r.corrected_energy,
       *r.ccsd.corrected_energy + r.screened_energy + r.refined_energy + r.iteration_energy -
           r.iteration_t0_energy,
       1e-13, "triples delta");
  o.f_cut_t = 100;
  const auto diagonal = run_dlpno_ccsd_t(ao, hf, o);
  near(diagonal.iteration_energy, r.iteration_t0_energy, 1e-13, "same iteration space");
  near(*diagonal.triples_energy, r.screened_energy + r.refined_energy, 1e-13, "zero delta");
  o.t_cut_triples_weak = 1;
  const auto all = run_dlpno_ccsd_t(ao, hf, o);
  check(all.converged && all.space.screened == 16 && !all.space.refined.triples &&
            !all.iterations && all.screened_energy != 0,
        "all screened");
  o = {};
  o.ccsd.mp2.t_cut_pairs = 1;
  o.max_weak_pairs = 1;
  const auto none = run_dlpno_ccsd_t(ao, hf, o);
  check(none.converged && none.space.excluded == 16 && none.triples_energy == 0,
        "repeated weak edge counted twice");
  o.max_weak_pairs = 2;
  const auto repeated = run_dlpno_ccsd_t(ao, hf, o);
  check(repeated.converged && repeated.space.excluded == 4 && repeated.space.refined.triples == 12,
        "two weak edges");
}

// Checks two-electron, empty, invalid and unconverged calculations.
void boundaries(const AoIntegrals& ao, const RhfResult& hf) {
  AoIntegrals he({{{2, 0, 0, 0}}}, {"sto-3g"});
  AoIntegrals h2({{{1, 0, 0, 0}, {1, 0, 0, 1.4}}}, {"sto-3g"});
  AoIntegrals boron({{{5, 0, 0, 0}}, 3}, {"sto-3g"});  // B3+ has no active occupied orbital.
  for (auto a : {&he, &h2, &boron}) {
    const auto r = run_dlpno_ccsd_t(*a, run_rhf(*a));
    check(r.converged && r.triples_energy == 0 && !r.space.candidates && !r.iterations,
          "zero triples");
  }
  DlpnoCcsdTOptions o;
  o.max_iterations = 1;
  const auto r = run_dlpno_ccsd_t(ao, hf, o);
  check(!r.converged && r.ccsd.converged && !r.triples_energy && !r.corrected_energy &&
            r.residual > o.residual_convergence && r.iteration_energy != 0,
        "iteration limit");
  o.ccsd.max_iterations = 1;
  const auto failed = run_dlpno_ccsd_t(ao, hf, o);
  check(!failed.converged && !failed.ccsd.converged && !failed.iterations && !failed.triples_energy,
        "CC exhaustion");
  o.min_tnos = 0;
  rejects([&] { run_dlpno_ccsd_t(ao, hf, o); }, "rank");
  o = {};
  o.t_cut_tno = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { run_dlpno_ccsd_t(ao, hf, o); }, "finite");
  o = {};
  o.t_cut_mkn = 1;
  rejects([&] { run_dlpno_ccsd_t(ao, hf, o); }, "require RI");
}

// Compares a fixed reference across teams, RAM and split disk volumes.
// Injects a write failure before transformation and a short read mid-solve.
void storage(const Molecule& water, const RhfResult& hf) {
  namespace fs = std::filesystem;
  const ScratchDirectory root(fs::temp_directory_path(), 0);
  for (bool ri : {false, true}) {
    DlpnoCcsdTOptions o;
    o.ccsd.scratch_directory = root.path();
    o.ccsd.volume_bytes = 128 * 1024;
    if (ri) o.ccsd.mp2.integrals = {true, {"cc-pvdz/C"}};
    o.t_cut_tno = 1e-7;
    o.t_cut_iter = 1e-5;
    double reference = 0;
    for (int workers : {1, 2, 4}) {
      AoIntegrals ao(water, {"cc-pvdz"}, workers);
      for (bool disk : {false, true}) {
        o.ccsd.force_disk = disk;
        // Sample at synchronization points when all writers have returned.
        // Include coexisting AO and CC files, but never sum successive passes.
        std::size_t peak = 0, actual = 0, iterations = 0;
        bool reused = false;
        const auto r = run_dlpno_ccsd_t(ao, hf, o, [&](const ProgressEvent& event) {
          if (const auto* estimate = std::get_if<MemoryEstimate>(&event))
            peak = std::max(peak, estimate->peak_disk_bytes);
          if (const auto* step = std::get_if<DlpnoStep>(&event)) {
            check(step->memory_bytes > 0, "nonzero task memory");
            if (step->name == "Local (T) cached PAO domain 1") reused = true;
            if (step->seconds)
              check(std::isfinite(*step->seconds) && *step->seconds >= 0, "task wall time");
          }
          if (std::holds_alternative<DlpnoTriplesIteration>(event)) ++iterations;
          if (!std::holds_alternative<DlpnoCcsdIteration>(event) &&
              !std::holds_alternative<DlpnoTriplesIteration>(event)) return;
          std::size_t live = 0;
          for (const auto& file : fs::recursive_directory_iterator(root.path()))
            if (file.is_regular_file()) live += file.file_size();
          actual = std::max(actual, live);
        });
        check(iterations == size_t(r.iterations), "terminal triples iteration");
        check(reused && (!ri || r.timing.coupled.metric_seconds == 0),
              "shared refined and iterative domains");
        check(disk ? (peak >= actual && actual > 0) : (!peak && !actual), "peak disk estimate");
        check(r.converged && r.ccsd.timing.workers == workers &&
              r.timing.refined.workers == workers && r.timing.coupled.workers == workers &&
              fs::is_empty(root.path()), "storage convergence and cleanup");
        if (!disk && workers == 1) reference = *r.corrected_energy;
        near(*r.corrected_energy, reference, 1e-10, "storage equivalence");
        if (disk) {
          check(r.timing.amplitudes.hits && r.timing.amplitudes.disk &&
                r.timing.numerators.disk, "cached Jacobi generations");
          check(r.timing.amplitudes.resident == r.timing.amplitudes.logical &&
                !r.timing.amplitudes.read && !r.timing.amplitudes.written,
                "hot T3 generations never make a disk round trip");
          check(r.timing.amplitudes.read + r.timing.numerators.read == r.timing.bytes_read &&
                r.timing.amplitudes.written + r.timing.numerators.written == r.timing.bytes_written,
                "only persistent triples traffic");
        }
        check(disk ? (r.timing.volumes > 1 && r.timing.bytes_read && r.timing.bytes_written)
                   : (!r.timing.volumes && !r.timing.bytes_read && !r.timing.bytes_written),
              "triples scratch accounting");
      }
    }
  }
  AoIntegrals ao(water, {"cc-pvdz"}, 4);
  DlpnoCcsdTOptions o;
  o.ccsd.scratch_directory = root.path();
  o.ccsd.force_disk = true;
  // Auto can spill the CC store. Memory forbids it.
  DlpnoCcsdTOptions limited;
  limited.ccsd.scratch_directory = root.path();
  limited.ccsd.mp2.integrals = {true, {"cc-pvdz/C"}};
  limited.ccsd.mp2.memory_bytes = 150000;
  rejects([&] { run_dlpno_ccsd_t(ao, hf, limited); }, "RI cache requires");
  limited.ccsd.mp2.memory_bytes = 4900000;
  const auto reduced = run_dlpno_ccsd_t(ao, hf, limited);
  const auto& cc = reduced.ccsd.timing;
  check(reduced.converged && cc.workers == 4 && !cc.ao.disk && !cc.volumes &&
        cc.factors.resident == cc.factors.logical && !cc.bytes_read && !cc.bytes_written &&
        cc.workspace_bytes <= limited.ccsd.mp2.memory_bytes && fs::is_empty(root.path()),
        "compact resident CC factors within automatic budget");
  // A tighter budget should migrate the packed AO rows exactly once
  // while preserving the same compact CC factors in memory.
  limited.ccsd.mp2.memory_bytes = 4700000;
  const auto migrated = run_dlpno_ccsd_t(ao, hf, limited);
  const auto& moved = migrated.ccsd.timing;
  check(migrated.converged && moved.ao.disk && moved.ao.written == moved.ao.logical &&
        !moved.volumes && !moved.bytes_read && !moved.bytes_written &&
        moved.factors.resident == cc.factors.logical && moved.workspace_bytes <= limited.ccsd.mp2.memory_bytes &&
        migrated.ccsd.iterations == reduced.ccsd.iterations && migrated.iterations == reduced.iterations &&
        fs::is_empty(root.path()), "AO migration keeps compact CC factors resident");
  near(*migrated.corrected_energy, *reduced.corrected_energy, 1e-10, "AO migration energy");
  limited.ccsd.mp2.memory_bytes = 4500000;
  const auto mixed_cc = run_dlpno_ccsd_t(ao, hf, limited);
  const auto& spilled = mixed_cc.ccsd.timing;
  const auto& factors = spilled.factors;
  check(mixed_cc.converged && spilled.volumes && spilled.workers == 4 &&
        factors.resident && factors.resident < factors.logical &&
        factors.read == factors.written + (mixed_cc.ccsd.iterations - 1) *
            (factors.logical - factors.resident) &&
        spilled.workspace_bytes <= limited.ccsd.mp2.memory_bytes && fs::is_empty(root.path()),
        "only nonresident pairs are reread after the initial fill");
  near(*mixed_cc.corrected_energy, *reduced.corrected_energy, 1e-10, "mixed CC storage energy");
  check(mixed_cc.ccsd.iterations == reduced.ccsd.iterations &&
        mixed_cc.iterations == reduced.iterations, "mixed storage convergence");
  limited.ccsd.mp2.storage = DlpnoStorageMode::memory;
  rejects([&] { run_dlpno_ccsd_t(ao, hf, limited); }, "available");
  limited.ccsd.force_disk = true;
  rejects([&] { run_dlpno_ccsd_t(ao, hf, limited); }, "conflicts");
  check(fs::is_empty(root.path()), "no forced memory scratch");

  for (bool write : {true, false}) {
    rejects(
        [&] {
          run_dlpno_ccsd_t(ao, hf, o, [&](const ProgressEvent& event) {
            const auto* mem = std::get_if<MemoryEstimate>(&event);
            const auto* it = std::get_if<DlpnoTriplesIteration>(&event);
            if (write && mem && mem->stage == MemoryStage::dlpno_triples && !fs::is_empty(root.path()))
              fs::create_directory(fs::directory_iterator(root.path())->path() / "triples-0.bin");
            if (!write && it && it->iteration == 1)
              fs::resize_file(fs::directory_iterator(root.path())->path() / "triples-0.bin", 0);
          });
        },
        write ? "opening for write" : "reading");
    check(fs::is_empty(root.path()), "failed scratch cleanup");
  }
  // Isolate the triples planner from the larger four-center CC store. Make
  // the persistent cubes exceed the budget at four workers.
  o.ccsd.force_disk = false;
  CorrelationIntegrals fit(ao, o.ccsd.mp2.integrals);
  std::vector<Triple> triples(16);
  for (auto& p : triples) {
    p.energies = Vector::Ones(19);
    p.neighbors = {0, 1, 2, 3};
  }
  o.ccsd.mp2.memory_bytes = 480000;
  rejects([&] { plan_triples(ao, o.ccsd, triples, 0, fit, true); }, "requested threads 4");
  AoIntegrals serial(water, {"cc-pvdz"});
  CorrelationIntegrals single(serial, o.ccsd.mp2.integrals);
  check(plan_triples(serial, o.ccsd, triples, 0, single, true).workers == 1,
        "one worker fits the same budget");
  o.ccsd.mp2.memory_bytes = 1900000;
  const auto plan = plan_triples(ao, o.ccsd, triples, 0, fit, true);
  check(plan.disk_bytes && plan.tile < 19 && plan.workers == 4 && plan.spill_t &&
            plan.bytes <= o.ccsd.mp2.memory_bytes,
        "automatic triples spill");
  o.ccsd.mp2.memory_bytes = 4100000;
  // A broad queue can hold all seven nonempty water fitting domains.
  // Tightening the allowance must preserve every solver in the team.
  auto fitted = o.ccsd;
  fitted.mp2.integrals = {true, {"cc-pvdz/C"}};
  fitted.mp2.memory_bytes = 100000000;
  CorrelationIntegrals provider(ao, fitted.mp2.integrals);
  auto distinct = triples;
  for (size_t i = 0; i < distinct.size(); ++i)
    for (int atom = 0; atom < 3; ++atom)
      if ((i % 7 + 1) & (1 << atom)) distinct[i].fit.push_back(atom);
  const auto wide = plan_triples(ao, fitted, distinct, 0, provider, false, 7);
  check(wide.metric_batch == 7 && wide.workers == 4, "reuse RI scratch across a broad queue");
  fitted.mp2.memory_bytes = wide.bytes - 1;
  const auto narrow = plan_triples(ao, fitted, distinct, 0, provider, false, 7);
  check(narrow.metric_batch == 6 && narrow.workers == 4 && narrow.bytes <= fitted.mp2.memory_bytes,
        "smaller RI batch at fixed concurrency");
  fitted.mp2.memory_bytes = 1;
  rejects([&] { plan_triples(ao, fitted, distinct, 0, provider, false, 7); }, "requested threads 4");
  const auto mixed = plan_triples(ao, o.ccsd, triples, 0, fit, true);
  check(mixed.disk_bytes == mixed.persistent / 2 && !mixed.spill_t, "only W/V spill");
  {
    TripleStore store(o.ccsd, mixed.disk_bytes, mixed.spill_t);
    TripleBlock w, t;
    store.reserve(w, 8);
    store.reserve(t, 8, true);
    store.put(w, Matrix::Ones(1, 1));
    store.put(t, Matrix::Ones(1, 1));
    Matrix buffer;
    check(store.get(w, buffer, 1, 1)(0, 0) == store.get(t, buffer, 1, 1)(0, 0), "mixed read");
    DlpnoTriplesTiming stats;
    store.report(stats);
    check(stats.numerators.read == 8 && !stats.amplitudes.read && !stats.amplitudes.written,
          "resident T3 has no traffic");
  }
  o.ccsd.mp2.memory_bytes = 1;
  rejects([&] { plan_triples(ao, o.ccsd, triples, 0, fit, true); }, "requires at least");
}

}  // namespace

// Reuses the reference water geometry and the same tight RHF solve.
int main() {
  ri_projection();
  presets();
  ordered_sum();
  one_step();
  frozen_traffic();
  classify();
  const double x = 1.429936713982118, y = 1.1071752995432071;
  Molecule water{{{8, 0, 0, 0}, {1, x, y, 0}, {1, -x, y, 0}}};
  AoIntegrals ao(water, {"cc-pvdz"}, 4);
  const auto hf = run_rhf(ao, {125, 1e-11});
  storage(water, hf);
  adaptive(ao, hf);
  screened(ao, hf);
  boundaries(ao, hf);
  reference(ao, hf);
}
