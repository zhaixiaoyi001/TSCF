// Full-domain, screened and storage regressions for the local CC equations.
// The small determinant-space oracle uses no CC intermediates.
#include "dlpno/cc.hpp"
#include "cc/ccsd_integrals.hpp"
#include "tscf/correlation_integrals.hpp"
#include "tscf/mp2.hpp"

#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <thread>

namespace {
using namespace tscf;
using namespace tscf::detail;
namespace fs = std::filesystem;

// Fails the test with a description of the violated invariant.
void check(bool ok, const char* label) {
  if (!ok) throw std::runtime_error(label);
}

// Compares signed energies or matrix elements and rejects nonfinite results.
void near(double a, double b, double tol, const char* label) {
  if (!(std::abs(a - b) < tol)) {
    std::cerr.precision(16);
    std::cerr << label << " " << a << " vs " << b << '\n';
    throw std::runtime_error(label);
  }
}

// Requires a diagnostic from the intended error path.
template<class Work>
void rejects(Work work, std::string_view message) {
  try {
    work();
  } catch (const std::exception& ex) {
    if (std::string_view(ex.what()).find(message) != std::string_view::npos) return;
    throw;
  }
  throw std::runtime_error("Missing expected failure");
}

// Applies one spin component of a†_p a_q to a vector over eight spin orbitals.
// The parity between the two bits supplies the fermion sign.
Vector excite(const Vector& x, int p, int q, int spin) {
  Vector y = Vector::Zero(256);
  const int a = 1 << (2 * p + spin), b = 1 << (2 * q + spin);
  for (int d = 0; d < 256; ++d) {
    if (!(d & b) || ((d ^ b) & a)) continue;
    const int parity = __builtin_parity((d ^ b) & ((a - 1) ^ (b - 1)));
    y[(d ^ b) ^ a] += parity ? -x[d] : x[d];
  }
  return y;
}

// Applies a spin-summed one-body substitution.
Vector e(const Vector& x, int p, int q) { return excite(x, p, q, 0) + excite(x, p, q, 1); }

// Applies exp(sign*T) by a terminating series for four electrons.
Vector exponential(const Vector& x, const Matrix& t1, const Matrix& t2, int sign) {
  Vector term = x, sum = x;
  for (int power = 1; power <= 4; ++power) {
    Vector next = Vector::Zero(256);
    for (int ia = 0; ia < 4; ++ia) {
      const Vector y = e(term, 2 + ia % 2, ia / 2);
      next += t1.data()[ia] * y;
      for (int jb = 0; jb < 4; ++jb)
        next += 0.5 * t2(ia, jb) * e(y, 2 + jb % 2, jb / 2);
    }
    term = (double(sign) / power) * next;
    sum += term;
  }
  return sum;
}

// Directly evaluates exp(-T) H exp(T) |ref> using the one-body Hamiltonian
// obtained by removing the occupied mean field from the supplied Fock matrix.
Vector oracle(const Vector& ref, const Matrix& f, const Matrix& eri,
              const Matrix& t1, const Matrix& t2) {
  const Vector psi = exponential(ref, t1, t2, 1);
  Vector h = Vector::Zero(256);
  for (int p = 0; p < 4; ++p)
    for (int q = 0; q < 4; ++q) {
      double one = f(p, q);
      for (int k = 0; k < 2; ++k)
        one -= 2 * eri(4*p+q, 5*k) - eri(4*p+k, 4*k+q);
      h += one * e(psi, p, q);
      for (int r = 0; r < 4; ++r)
        for (int s = 0; s < 4; ++s) {
          Vector two = e(e(psi, r, s), p, q);
          if (q == r) two -= e(psi, p, s);
          h += 0.5 * eri(4*p+q, 4*r+s) * two;
        }
    }
  return exponential(h, t1, t2, -1);
}

// Compares a fixed nonzero step with both the determinant oracle and TSCF's
// dense CCSD update. Only this tiny test constructs a global doubles matrix.
void one_step(bool ri) {
  AoIntegrals ao({{{1, 0, 0, 0}, {1, 0, 0, 1.4}, {1, 0, 0, 4.1}, {1, 0, 0, 5.6}}}, {"sto-3g"});
  const auto hf = run_rhf(ao, {100, 1e-11});
  DlpnoCcsdOptions o;
  if (ri) o.mp2.integrals = {true, {"cc-pvdz/C"}};
  DlpnoCcsdResult state;
  state.mp2 = run_dlpno_mp2(ao, hf, o.mp2);
  check(state.mp2.converged, "H4 preparation");
  PairGraph graph(state.mp2);
  LocalStore store(ao, hf, o, graph, state, {});
  Matrix x = hf.coefficients, f = Matrix::Zero(4, 4);
  x.leftCols(2) = hf.coefficients.leftCols(2) * state.mp2.occupied_rotation;
  f.topLeftCorner(2, 2) = state.mp2.occupied_fock;
  f.diagonal().tail(2) = hf.orbital_energies.tail(2);
  CorrelationIntegrals provider(ao, o.mp2.integrals);
  provider.factor(1);
  const auto values = provider.ovov(x, x, 0, 4, 1);
  const Matrix eri = Eigen::Map<const Matrix>(values.data(), 16, 16);
  CcsdIntegrals dense(2, 2);
  const int pairs[] = {0, 4, 5, 2, 3, 6, 7, 10, 14, 15};
  for (int i = 0; i < 10; ++i) {
    double line[10];
    for (int j = 0; j < 10; ++j) line[j] = eri(pairs[i], pairs[j]);
    dense.set_pair_row(i, line);
  }
  Matrix t1(2, 2), t2(4, 4), n1, n2;
  t1 << 0.011, -0.032, 0.027, -0.013;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j <= i; ++j)
      t2(i, j) = t2(j, i) = 0.004 * (3*i - 7*j + 2);
  for (const auto& p : graph.pairs) {
    const auto& c = p.coefficients;
    if (p.i == p.j) state.singles.push_back(c.transpose() * t1.row(p.i).transpose());
    state.doubles.push_back(c.transpose() * t2.block(2*p.i, 2*p.j, 2, 2) * c);
  }
  const auto r = cc_residual(graph, store, state, 1);
  ccsd_update_amplitudes(f, t1, t2, dense, n1, n2);
  const Vector ref = Vector::Unit(256, 15);
  const Vector h = oracle(ref, f, eri, t1, t2);
  for (int ia = 0; ia < 4; ++ia) {
    const int i = ia / 2, a = ia % 2;
    const Vector single = excite(ref, a+2, i, 0);
    const double d = f(i,i) - f(2+a,2+a);
    const double r1 = graph.get(i,i).coefficients.row(a).dot(r.singles[i]);
    near(r1, single.dot(h), 1e-11, "direct R1");
    near(t1(i,a) + r1/d, n1(i,a), 1e-11, "dense singles");
    for (int jb = 0; jb < 4; ++jb) {
      const int j = jb / 2, b = jb % 2;
      const auto& p = graph.get(i,j);
      Matrix block = p.coefficients * r.doubles[p.id] * p.coefficients.transpose();
      const double r2 = i <= j ? block(a,b) : block(b,a);
      near(r2, excite(single, b+2, j, 1).dot(h), 1e-11, "direct R2");
      near(t2(ia,jb) + r2/(d + f(j,j) - f(2+b,2+b)), n2(ia,jb), 1e-11, "dense doubles");
    }
  }
}

// Canonical occupied orbitals eliminate MP2 pair coupling. The loss from
// both successive projections must telescope to dense MP2 minus the final
// projected energy, even when the CC cutoff discards many directions.
void projection_loss(const AoIntegrals& ao, const RhfResult& ref, DlpnoCcsdOptions o) {
  o.mp2.orbitals.localize = false;
  o.mp2.retain_all_pnos = false;
  o.mp2.t_cut_pno = 1e-5;
  Mp2Options conventional;
  conventional.integrals = o.mp2.integrals;
  const auto dense = run_mp2(ao, ref, conventional);
  const auto r = run_dlpno_ccsd(ao, ref, o);
  check(r.converged && r.mp2.pno_correction < -1e-6, "nontrivial CC truncation");
  // CC reconstructs the localized orbitals from the original reference.
  auto crossed = ref;
  crossed.coefficients.col(0).swap(crossed.coefficients.col(2));
  std::swap(crossed.orbital_energies[0], crossed.orbital_energies[2]);
  const auto corrected = run_dlpno_ccsd(ao, crossed, o);
  near(corrected.corrected_energy.value(), r.corrected_energy.value(), 1e-10,
       "DLPNO-CCSD after core exchange");
  double projected = 0;
  for (const auto& p : r.mp2.cc_pairs) {
    if (p.i == p.j)
      check(r.singles[p.i].size() == p.coefficients.cols(), "diagonal singles dimension");
    for (Index a = 0; a < p.amplitudes.rows(); ++a)
      for (Index b = 0; b < p.amplitudes.cols(); ++b)
        projected += (p.i == p.j ? 1 : 2) * p.amplitudes(a,b) *
                     (2 * p.integrals(a,b) - p.integrals(b,a));
  }
  near(projected, r.mp2.energy, 1e-12, "reconstructed projected MP2");
  near(r.mp2.pno_correction, dense.energy - projected, 1e-10, "two-stage PNO loss");
  near(*r.corrected_energy, r.strong_energy + dense.energy - projected, 1e-10,
       "single CC truncation correction");
}

// Checks both full limits with conventional RHF and the project's /C basis.
// PySCF 2.15.1 references use a fixed RHF Fock and B V^-1 B^T for RI.
void full_limit(const Molecule& mol) {
  AoIntegrals ao(mol, {"cc-pvdz"}, 4);
  const auto ref = run_rhf(ao, {125, 1e-11});
  const auto dense = run_ccsd(ao, ref);
  check(dense.converged, "dense CCSD reference");
  for (bool ri : {false, true}) {
    DlpnoCcsdOptions o;
    if (ri) o.mp2.integrals = {true, {"cc-pvdz/C"}};
    o.energy_convergence = 1e-11;
    o.r1_convergence = o.r2_convergence = 1e-9;
    projection_loss(ao, ref, o);
    for (int rotation = 0; rotation < 3; ++rotation) {
      o.mp2.orbitals.localize = rotation == 1;
      if (rotation == 2)
        o.mp2.orbitals.initial_rotation = Matrix::Random(4, 4).householderQr().householderQ();
      const auto r = run_dlpno_ccsd(ao, ref, o);
      check(r.converged && r.mp2.space.min_rank == 19 && r.mp2.domains.strong == 10,
            "water full-domain ranks");
      near(*r.corrected_energy, ri ? -0.21131298175392 : -0.21117537183546, 1e-8, "PySCF CCSD");
      if (!ri) near(*r.corrected_energy, dense.energy, 1e-8, "canonical CCSD");
      near(r.strong_energy, *r.corrected_energy, 1e-12, "no full-domain corrections");
      check(!r.mp2.domains.distant && !r.mp2.domains.eliminated && !r.mp2.domains.weak,
            "all pairs strong");
    }
  }
}

// Uses independent spin sums to check energy weights, frozen weak doubles,
// and the disconnected T1 product on the weak edges.
void weak_checks(const AoIntegrals& ao, const RhfResult& ref, const DlpnoCcsdOptions& o,
                 DlpnoCcsdResult r) {
  const auto& domains = r.mp2.domains;
  check(domains.weak == 6 && domains.strong == 4 && r.mp2.space.min_rank < r.mp2.space.max_rank,
        "weak truncation");
  PairGraph graph(r.mp2);
  LocalStore store(ao, ref, o, graph, r, {});
  double strong = 0, weak = 0, product = 0;
  for (const auto& p : graph.pairs) {
    const auto& t = r.doubles[p.id];
    if (p.weak) check(t == p.amplitudes, "weak doubles changed");
    const Vector a = p.coefficients.transpose() * graph.get(p.i,p.i).coefficients * r.singles[p.i];
    const Vector b = p.coefficients.transpose() * graph.get(p.j,p.j).coefficients * r.singles[p.j];
    for (Index x = 0; x < a.size(); ++x)
      for (Index y = 0; y < b.size(); ++y) {
        const double k = (p.i == p.j ? 1 : 2) * (2*p.integrals(x,y) - p.integrals(y,x));
        (p.weak ? weak : strong) += k * (t(x,y) + a[x]*b[y]);
        if (p.weak) product += k * a[x]*b[y];
      }
  }
  check(std::abs(product) > 1e-10, "nonzero weak singles energy");
  near(strong, r.strong_energy, 1e-12, "strong energy");
  near(weak, r.weak_energy, 1e-12, "weak energy");
  near(*r.corrected_energy, strong + weak + domains.eliminated_energy +
       domains.dipole_energy + domains.pno_correction, 1e-12, "five energy terms");
  for (const auto& p : graph.pairs)
    if (p.weak) r.doubles[p.id].setZero();
  const auto perturbed = cc_residual(graph, store, r, 1);
  double r1 = 0, r2 = 0;
  for (const auto& v : perturbed.singles) r1 += v.squaredNorm();
  for (const auto& v : perturbed.doubles) r2 += v.squaredNorm();
  check(r1 > 1e-12 && r2 > 1e-12, "weak to strong and singles coupling");
}

// Reuses a single RHF solution across teams. Disk jobs exercise split blocks,
// volume rollover, caller-thread callbacks and automatic scratch cleanup.
void local(const Molecule& mol, const fs::path& root, bool distant) {
  const std::string basis = distant ? "sto-3g" : "cc-pvdz";
  AoIntegrals ao(mol, {basis}, 4);
  const auto ref = run_rhf(ao, {125, 1e-11});
  for (bool ri : {false, true}) {
    DlpnoCcsdOptions o;
    if (ri) o.mp2.integrals = {true, {"cc-pvdz/C"}};
    apply_pno_preset(o.mp2, PnoPreset::normal);
    o.mp2.t_cut_pre = 1e-6;
    o.mp2.t_cut_do_ij = 1e-5;
    o.mp2.t_cut_pairs_mp2 = 1e-6;
    if (!distant) o.mp2.t_cut_pairs = 1;
    o.scratch_directory = root;
    o.volume_bytes = 64 * 1024;
    const auto caller = std::this_thread::get_id();
    double energy = 0;
    for (int team : {1, 2, 4}) {
      AoIntegrals parallel(mol, {basis}, team);
      auto r = run_dlpno_ccsd(parallel, ref, o, [&](const ProgressEvent&) {
        check(caller == std::this_thread::get_id(), "worker callback");
      });
      check(r.converged && !r.timing.volumes, "RAM convergence");
      if (team == 1) energy = *r.corrected_energy;
      near(*r.corrected_energy, energy, 1e-10, "thread invariance");
      if (distant) {
        check(r.mp2.domains.distant == 16 && r.mp2.domains.dipole_energy < 0, "dimer screen");
        for (const auto& p : r.mp2.cc_pairs)
          check(p.neighbors.size() == 4 && p.paos.size() == 7 &&
                (!ri || p.fitting_atoms.size() == 3), "dimer locality");
      } else if (team == 4) weak_checks(ao, ref, o, r);
    }
    o.force_disk = true;
    const auto disk = run_dlpno_ccsd(ao, ref, o);
    check(disk.converged && disk.timing.volumes > 1 && disk.timing.bytes_written > 0 &&
          disk.timing.bytes_read == disk.iterations * disk.timing.bytes_written &&
          fs::is_empty(root), "volume lifecycle");
    near(*disk.corrected_energy, energy, 1e-10, "disk equivalence");
    if (distant) {
      // Force every energy contribution to be nonzero in the same job.
      o.force_disk = false;
      o.mp2.t_cut_pairs = 0.01;
      o.mp2.t_cut_pairs_mp2 = 0.001;
      // Discard a direction even with the tighter diagonal singles cutoff.
      o.mp2.t_cut_pno = 1e-3;
      const auto r = run_dlpno_ccsd(ao, ref, o);
      const auto& d = r.mp2.domains;
      check(r.converged && d.distant == 16 && d.eliminated && d.weak && d.strong &&
            d.dipole_energy < 0 && d.eliminated_energy < 0 && d.pno_correction < 0 &&
            r.weak_energy < 0 && r.strong_energy < 0, "five nonzero dimer terms");
      near(*r.corrected_energy, r.strong_energy + r.weak_energy + d.dipole_energy +
           d.eliminated_energy + r.mp2.pno_correction, 1e-12, "screened dimer energy");
    }
  }
}

// Exercises the limited-budget planner, including automatic spill, and injects
// file errors from progress callbacks before the first write and second read.
void storage(const Molecule& water, const fs::path& root) {
  AoIntegrals ao(water, {"cc-pvdz"}, 4);
  const auto ref = run_rhf(ao, {125, 1e-11});
  DlpnoCcsdOptions o;
  o.scratch_directory = root;
  o.mp2.memory_bytes = 2000000;
  rejects([&] { run_dlpno_ccsd(ao, ref, o); }, "requires at least");
  o.mp2.memory_bytes = 5200000;
  const auto small = run_dlpno_ccsd(ao, ref, o);
  check(small.converged && small.timing.workers == 4 && small.timing.volumes && small.timing.factors.block_rows < 300 &&
        small.timing.workspace_bytes <= o.mp2.memory_bytes,
        "automatic spill and bounded row buffer");
  near(*small.corrected_energy, -0.21117537183546, 1e-8, "blocked transform");
  o.mp2.memory_bytes = 100000000;
  o.force_disk = true;
  // Enter another disk job while the first still owns open scratch files.
  auto nested = o;
  nested.max_iterations = 1;
  bool isolated = false;
  run_dlpno_ccsd(ao, ref, nested, [&](const ProgressEvent& event) {
    if (!std::holds_alternative<DlpnoCcsdIteration>(event)) return;
    run_dlpno_ccsd(ao, ref, nested, [&](const ProgressEvent& inner) {
      if (std::holds_alternative<DlpnoCcsdIteration>(inner))
        isolated = std::distance(fs::directory_iterator(root), fs::directory_iterator{}) == 2;
    });
  });
  check(isolated && fs::is_empty(root), "overlapping scratch lifetimes");
  for (bool write : {true, false}) {
    rejects([&] {
      run_dlpno_ccsd(ao, ref, o, [&](const ProgressEvent& e) {
        const auto* estimate = std::get_if<MemoryEstimate>(&e);
        if (write && estimate && estimate->stage == MemoryStage::dlpno_ccsd)
          fs::create_directory(fs::directory_iterator(root)->path() / "local-0.bin");
        if (!write && std::holds_alternative<DlpnoCcsdIteration>(e))
          fs::resize_file(fs::directory_iterator(root)->path() / "local-0.bin", 0);
      });
    }, write ? "opening for write" : "reading");
    check(fs::is_empty(root), "cleanup after I/O failure");
  }
}

// H2 has a single diagonal pair. CCSD is exact in its retained orbital
// space, so compare directly with the SVD/FCI oracle in reference_dlpno_ccsd.py.
void truncated_hydrogen() {
  AoIntegrals ao({{{1, 0, 0, 0}, {1, 0, 0, 1.4}}}, {"cc-pvdz"});
  const auto hf = run_rhf(ao, {125, 1e-12});
  DlpnoCcsdOptions o;
  o.mp2.retain_all_pnos = false;
  o.mp2.t_cut_pno = 1e-3;
  o.energy_convergence = 1e-12;
  o.r1_convergence = o.r2_convergence = 1e-10;
  const auto r = run_dlpno_ccsd(ao, hf, o);
  check(r.converged && r.singles.size() == 1 && r.singles[0].size() == 8 &&
            r.singles[0].norm() > 1e-5, "truncated H2 singles");
  near(r.strong_energy, -0.0346434474927757, 1e-9, "H2 projected FCI");
  near(r.mp2.pno_correction, -8.329203934484206e-5, 1e-10, "H2 SVD projection loss");
}

// Covers empty and redundant PAOs, bad references, unsafe denominators,
// full correlation and the two independent iteration limits.
void boundaries(const Molecule& water) {
  AoIntegrals he({{{2, 0, 0, 0}}}, {"sto-3g"});
  const auto empty = run_dlpno_ccsd(he, run_rhf(he));
  check(empty.converged && empty.corrected_energy == 0 && !empty.iterations, "empty space");
  AoIntegrals h2({{{1, 0, 0, 0}, {1, 0, 0, 1.4}}}, {"sto-3g"});
  const auto hf = run_rhf(h2);
  DlpnoCcsdOptions o;
  o.mp2.orbitals.pao_overlap_thresh = 1e-20;
  const auto h = run_dlpno_ccsd(h2, hf, o);
  check(h.converged && h.mp2.space.min_rank == 1, "redundant PAO direction");
  near(*h.corrected_energy, run_ccsd(h2, hf).energy, 1e-8, "H2 full space");
  o.mp2.orbitals.pao_norm_thresh = 10;
  rejects([&] { run_dlpno_ccsd(h2, hf, o); }, "Empty PAO");
  o = {};
  o.denominator_threshold = 10;
  rejects([&] { run_dlpno_ccsd(h2, hf, o); }, "Unsafe DLPNO-CCSD");
  o.r1_convergence = 0;
  rejects([&] { run_dlpno_ccsd(h2, hf, o); }, "tolerances");
  auto bad = hf;
  bad.converged = false;
  rejects([&] { run_dlpno_ccsd(h2, bad); }, "converged RHF");
  AoIntegrals ao(water, {"sto-3g"});
  const auto ref = run_rhf(ao, {125, 1e-11});
  o = {};
  o.mp2.max_iterations = 1;
  auto r = run_dlpno_ccsd(ao, ref, o);
  check(!r.mp2.converged && !r.iterations && !r.corrected_energy, "MP2 limit");
  o = {};
  o.max_iterations = 1;
  r = run_dlpno_ccsd(ao, ref, o);
  check(r.mp2.converged && r.iterations == 1 && !r.converged && !r.corrected_energy &&
        r.r2_norm > 1e-7, "CC limit");
  o = {};
  o.mp2.t_cut_pairs_mp2 = 1;
  r = run_dlpno_ccsd(ao, ref, o);
  check(r.converged && r.mp2.domains.eliminated == 6, "coarse elimination");
  near(*r.corrected_energy, r.strong_energy + r.mp2.domains.eliminated_energy +
       r.mp2.pno_correction, 1e-12, "eliminated energy counted once");

  const double a = 1.19;
  AoIntegrals ch4({{{6, 0, 0, 0}, {1, a, a, a}, {1, a, -a, -a},
                    {1, -a, a, -a}, {1, -a, -a, a}}}, {"sto-3g"});
  const auto methane = run_rhf(ch4, {125, 1e-11});
  o = {};
  o.mp2.orbitals.frozen_core = false;
  r = run_dlpno_ccsd(ch4, methane, o);
  CcsdOptions dense;
  dense.frozen_core = false;
  check(r.converged && r.mp2.frozen == 0, "all electrons");
  near(*r.corrected_energy, run_ccsd(ch4, methane, dense).energy, 1e-8, "CH4 full correlation");
}

}  // namespace

// Runs numerical and storage checks in a job-private temporary root.
int main() {
  const double x = 1.429936713982118, y = 1.1071752995432071;
  Molecule water{{{8, 0, 0, 0}, {1, x, y, 0}, {1, -x, y, 0}}};
  one_step(false);
  one_step(true);
  truncated_hydrogen();
  full_limit(water);
  boundaries(water);
  const ScratchDirectory suite(fs::temp_directory_path(), 0);
  storage(water, suite.path());
  local(water, suite.path(), false);
  const auto monomer = water.atoms;
  for (auto atom : monomer) {
    atom.z += 38;
    water.atoms.push_back(atom);
  }
  local(water, suite.path(), true);
}
