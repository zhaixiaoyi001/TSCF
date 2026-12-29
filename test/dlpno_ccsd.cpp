// Full-domain, screened and storage regressions for the local CC equations.
// The small determinant-space oracle uses no CC intermediates.
#include "dlpno/cc.hpp"
#include "dlpno/domains.hpp"
#include "dlpno/orbitals.hpp"
#include "cc/ccsd_integrals.hpp"
#include "tscf/correlation_integrals.hpp"
#include "tscf/mp2.hpp"

#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <thread>
#include <tuple>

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

// Checks the linear R1 term with different, nonorthogonal singles subspaces.
// A centered difference with extrapolation cancels the higher T1 powers.
void mixed_singles_check(DlpnoCcsdResult& state, const PairGraph& graph, const LocalStore& store,
                         const Matrix& f, const Matrix& eri) {
  const Vector ref = Vector::Unit(256, 15);
  const Matrix doubles = Matrix::Zero(4, 4);
  for (const auto& p : graph.pairs)
    state.doubles.push_back(Matrix::Zero(p.energies.size(), p.energies.size()));
  state.singles.resize(2);
  const auto difference = [&](double scale) {
    Matrix t1(2, 2);
    for (Index i = 0; i < 2; ++i) {
      state.singles[i] = Vector::Constant(1, scale * (i == 0 ? 0.04 : -0.03));
      t1.row(i) = (graph.singles(i).coefficients * state.singles[i]).transpose();
    }
    const auto local = cc_residual(graph, store, state, 1);
    const Vector exact = oracle(ref, f, eri, t1, doubles);
    Vector error(2);
    for (Index i = 0; i < 2; ++i) {
      Vector singles(2);
      for (Index a = 0; a < 2; ++a) singles[a] = excite(ref, 2 + a, i, 0).dot(exact);
      error[i] = local.singles[i][0] - graph.singles(i).coefficients.col(0).dot(singles);
    }
    return error;
  };
  const Vector linear = (8 * (difference(1) - difference(-1)) -
                         (difference(2) - difference(-2))) / 12;
  near(linear.norm(), 0, 1e-11, "mixed-space linear R1");
}

// With T1 fixed at zero, the CCD residual is quadratic in T2. Its odd part
// tests linear couplings between different truncated pair spaces independently
// of the projection approximations in the quadratic intermediates.
void projected_ccd(const AoIntegrals& ao, const RhfResult& hf, const DlpnoCcsdOptions& o,
                   const DlpnoMp2Result& mp2, const Matrix& f, const Matrix& eri,
                   bool diagonal_only = false) {
  DlpnoCcsdResult state;
  state.mp2 = mp2;
  for (auto& p : state.mp2.cc_pairs) {
    const double angle = 0.2 + 0.6 * p.id;
    Vector c(2);
    c << std::cos(angle), std::sin(angle);
    p.coefficients = c;
    p.energies = Vector::Constant(1, c.array().square().matrix().dot(f.diagonal().tail(2)));
    Matrix k(2, 2);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        k(a, b) = eri(4*p.i + 2+a, 4*p.j + 2+b);
    p.integrals = c.transpose() * k * c;
    p.amplitudes = Matrix::Zero(1, 1);
  }
  // Retain both occupied labels even when the off-diagonal doubles
  // frame is absent. The (ii|jj) ladder must still connect the diagonals.
  if (diagonal_only)
    for (auto& p : state.mp2.cc_pairs) p.weak = p.i != p.j;
  PairGraph graph(state.mp2, DlpnoWeakPairMode::energy_only);
  LocalStore store(ao, hf, o, graph, state, {});
  state.singles.assign(2, Vector::Zero(1));
  state.doubles.assign(graph.pairs.size(), Matrix::Zero(1, 1));
  const Vector ref = Vector::Unit(256, 15);
  const auto error = [&](double sign) {
    Matrix t2 = Matrix::Zero(4, 4);
    for (const auto& p : graph.pairs) {
      if (p.weak) continue;
      const double t = sign * (0.07 - 0.02 * p.id);
      state.doubles[p.id](0, 0) = t;
      const Matrix block = t * p.coefficients * p.coefficients.transpose();
      t2.block(2 * p.i, 2 * p.j, 2, 2) = block;
      t2.block(2 * p.j, 2 * p.i, 2, 2) = block.transpose();
    }
    const Vector h = oracle(ref, f, eri, Matrix::Zero(2, 2), t2);
    const auto local = cc_residual(graph, store, state, 1);
    Vector delta = Vector::Zero(graph.pairs.size());
    for (const auto& p : graph.pairs) {
      if (p.weak) continue;
      Matrix exact(2, 2);
      for (int a = 0; a < 2; ++a) {
        const Vector single = excite(ref, a+2, p.i, 0);
        for (int b = 0; b < 2; ++b) exact(a, b) = excite(single, b+2, p.j, 1).dot(h);
      }
      const auto c = p.coefficients.col(0);
      delta[p.id] = local.doubles[p.id](0, 0) - c.dot(exact * c);
    }
    return delta;
  };
  near((error(1) - error(-1)).norm(), 0, 1e-11, "mixed-space linear CCD residual");
}

// Contracts the T1-dependent Fvv and Fov in dense virtual coordinates.
// A projector restricts every virtual index, including the internal T1.
std::pair<Vector, Vector> fock_action(const Matrix& eri, const Matrix& t, Index i,
                                     const Matrix& projector) {
  const Matrix s = t * projector;
  Vector action = Vector::Zero(4);
  for (Index p = 0; p < 4; ++p)
    for (Index b = 0; b < 2; ++b)
      for (Index l = 0; l < 2; ++l)
        for (Index c = 0; c < 2; ++c)
          action[p] += s(i, b) * s(l, c) *
              (2 * eri(4*p+2+b, 4*l+2+c) - eri(4*p+2+c, 4*l+2+b));
  return {projector * action.tail(2), action.head(2)};
}

// Compares changes in both residuals with explicit MO contractions. Each
// doubles space has rank one, so the projected T2 uses a squared overlap.
void diagonal_dressing_check(const AoIntegrals& ao, const RhfResult& hf,
                             const DlpnoCcsdOptions& o, DlpnoCcsdResult& state,
                             const PairGraph& graph, const LocalStore& store,
                             const Matrix& eri, const Matrix& t) {
  PairGraph dressed(state.mp2, DlpnoWeakPairMode::energy_only);
  dressed.pair_singles_fock = dressed.diagonal_pair_dressing = true;
  LocalStore reduced(ao, hf, o, dressed, state, {});
  check(reduced.tasks() + 2 == store.tasks(), "no independent singles integral blocks");
  for (Index i = 0; i < 2; ++i) state.singles[i] = t.row(i).transpose();
  for (const auto& p : graph.pairs) state.doubles[p.id](0, 0) = 0.033 - 0.011 * p.id;
  const auto before = cc_residual(graph, store, state, 1);
  const auto after = cc_residual(dressed, reduced, state, 1);
  Matrix delta = Matrix::Zero(2, 2);
  for (Index i = 0; i < 2; ++i) {
    const auto c = graph.get(i, i).coefficients.col(0);
    const auto full = fock_action(eri, t, i, Matrix::Identity(2, 2));
    const auto pair = fock_action(eri, t, i, c * c.transpose());
    for (Index k = 0; k < 2; ++k)
      if (graph.find(k, i)) delta(k, i) = pair.second[k] - full.second[k];
    const Vector expected = pair.first - full.first - t.transpose() * delta.col(i);
    near((after.singles[i] - before.singles[i] - expected).norm(), 0, 1e-11, "diagonal Fock R1");
  }
  for (const auto& p : graph.pairs) {
    if (p.weak) continue;
    double expected = 0;
    for (Index i : {p.i, p.j})
      for (Index k = 0; k < 2; ++k)
        if (const auto* ik = graph.find(i, k)) {
          const double s = p.coefficients.col(0).dot(ik->coefficients.col(0));
          expected -= delta(k, p.i + p.j - i) * s * s * state.doubles[ik->id](0, 0);
        }
    near(after.doubles[p.id](0, 0) - before.doubles[p.id](0, 0), expected, 1e-11, "diagonal Fock R2");
  }
}

// Tests the R1 Jacobian with rank-one doubles, full singles and an
// off-diagonal occupied Fock element. Form both virtual projections from
// the dense MO integrals, independently of the pair factorization.
void pair_fock_check(const AoIntegrals& ao, const RhfResult& hf, const DlpnoCcsdOptions& o,
                     const DlpnoMp2Result& mp2, const Matrix& f, const Matrix& eri) {
  for (bool skip : {false, true}) {
    DlpnoCcsdResult state;
    state.mp2 = mp2;
    state.mp2.cc_singles.resize(2);
    for (auto& s : state.mp2.cc_singles)
      s = {Matrix::Identity(2, 2), hf.orbital_energies.tail(2)};
    for (auto& p : state.mp2.cc_pairs) {
      p.weak = skip && p.i != p.j;
      const double angle = 0.4 + 0.7 * p.id;
      p.coefficients = (Vector(2) << std::cos(angle), std::sin(angle)).finished();
      p.energies = Vector::Ones(1);
      p.integrals = p.amplitudes = Matrix::Zero(1, 1);
      state.doubles.push_back(Matrix::Zero(1, 1));
    }
    PairGraph graph(state.mp2, DlpnoWeakPairMode::energy_only);
    graph.pair_singles_fock = true;
    LocalStore store(ao, hf, o, graph, state, {});
    Matrix t(2, 2);
    t << 0.011, -0.032, 0.027, -0.013;
    const auto sample = [&](double scale) {
      state.singles = {scale * t.row(0).transpose(), scale * t.row(1).transpose()};
      const auto r = cc_residual(graph, store, state, 1);
      Matrix out(2, 2);
      for (Index i = 0; i < 2; ++i) out.row(i) = r.singles[i].transpose();
      return out;
    };
    const Matrix linear = (8 * (sample(1) - sample(-1)) - (sample(2) - sample(-2))) / 12;
    Matrix expected = t * f.bottomRightCorner(2, 2) - f.topLeftCorner(2, 2).transpose() * t;
    for (Index i = 0; i < 2; ++i)
      for (Index k = 0; k < 2; ++k) {
        if (skip && i != k) continue;
        const Vector c = graph.get(i, k).coefficients.col(0);
        double integral = 0;
        for (Index a = 0; a < 2; ++a)
          for (Index b = 0; b < 2; ++b)
            integral += c[a] * c[b] * (2 * eri(4*i+2+a, 4*k+2+b) - eri(4*i+k, 4*(2+a)+2+b));
        expected.row(i) += integral * t.row(k).dot(c) * c.transpose();
      }
    near((linear - expected).norm(), 0, 1e-11, "pair-projected linear R1");
    diagonal_dressing_check(ao, hf, o, state, graph, store, eri, t);
  }
}

// Compares a fixed nonzero step with both the determinant oracle and TSCF's
// dense CCSD update. Only this tiny test constructs a global doubles matrix.
void one_step(bool ri, bool separate_singles = false, bool mixed = false,
              bool truncate_metric = false) {
  AoIntegrals ao({{{1, 0, 0, 0}, {1, 0, 0, 1.4}, {1, 0, 0, 4.1}, {1, 0, 0, 5.6}}}, {"sto-3g"});
  const auto hf = run_rhf(ao, {100, 1e-11});
  DlpnoCcsdOptions o;
  o.mixed_singles_integrals = mixed;
  if (ri) o.mp2.integrals = {true, {"cc-pvdz/C"}};
  if (truncate_metric) o.mp2.integrals.metric_cutoff = 1e-3;
  DlpnoCcsdResult state;
  state.mp2 = run_dlpno_mp2(ao, hf, o.mp2);
  check(state.mp2.converged, "H4 preparation");
  if (separate_singles) {
    const Vector one = Vector::Constant(2, std::sqrt(0.5));
    state.mp2.cc_singles.resize(2);
    for (auto& s : state.mp2.cc_singles)
      s = {one, Vector::Constant(1, hf.orbital_energies.tail(2).mean())};
    if (mixed) {
      auto& s = state.mp2.cc_singles[1];
      s.coefficients << 0.6, -0.8;
      s.energies[0] = s.coefficients.col(0).array().square().matrix().dot(hf.orbital_energies.tail(2));
    }
  }
  PairGraph graph(state.mp2);
  LocalStore store(ao, hf, o, graph, state, {});
  Matrix x = hf.coefficients, f = Matrix::Zero(4, 4);
  x.leftCols(2) = hf.coefficients.leftCols(2) * state.mp2.occupied_rotation;
  f.topLeftCorner(2, 2) = state.mp2.occupied_fock;
  f.diagonal().tail(2) = hf.orbital_energies.tail(2);
  CorrelationIntegrals provider(ao, o.mp2.integrals);
  const auto metric = provider.factor(1);
  if (truncate_metric) {
    check(metric.rank < metric.dimension, "rectangular CC metric");
    // Remove the optional shared projection, then force a partial AO tile.
    // The tiled path whitens before rotation and gives an independent check
    // of both mixed J/K orientations in the compact transformation.
    auto limited = o;
    limited.mp2.storage = DlpnoStorageMode::memory;
    limited.mp2.memory_bytes = state.timing.workspace_bytes;
    limited.factor_layout = DlpnoCcFactorLayout::compact;
    DlpnoCcsdResult tiled;
    tiled.mp2 = state.mp2;
    PairGraph other(tiled.mp2);
    LocalStore small(ao, hf, limited, other, tiled, {}, 0, nullptr, nullptr, false,
                     Index(state.timing.tile - 1));
    check(tiled.timing.tile < state.timing.tile &&
          tiled.timing.workspace_bytes <= limited.mp2.memory_bytes, "bounded RI transformation");
    for (const auto& p : graph.pairs)
      near((small.cross(p) - store.cross(p)).norm(), 0, 1e-11, "tiled mixed J/K");
  }
  const auto values = provider.ovov(x, x, 0, 4, 1);
  const Matrix eri = Eigen::Map<const Matrix>(values.data(), 16, 16);
  if (mixed && separate_singles) {
    mixed_singles_check(state, graph, store, f, eri);
    return;
  }
  CcsdIntegrals dense(2, 2);
  const int pairs[] = {0, 4, 5, 2, 3, 6, 7, 10, 14, 15};
  for (int i = 0; i < 10; ++i) {
    double line[10];
    for (int j = 0; j < 10; ++j) line[j] = eri(pairs[i], pairs[j]);
    dense.set_pair_row(i, line);
  }
  Matrix t1(2, 2), t2(4, 4), n1, n2;
  t1 << 0.011, -0.032, 0.027, -0.013;
  if (separate_singles)
    for (int i = 0; i < 2; ++i) t1.row(i).setConstant(t1.row(i).mean());
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j <= i; ++j)
      t2(i, j) = t2(j, i) = 0.004 * (3*i - 7*j + 2);
  for (const auto& p : graph.pairs) {
    const auto& c = p.coefficients;
    if (p.i == p.j)
      state.singles.push_back(graph.singles(p.i).coefficients.transpose() * t1.row(p.i).transpose());
    state.doubles.push_back(c.transpose() * t2.block(2*p.i, 2*p.j, 2, 2) * c);
  }
  const auto r = cc_residual(graph, store, state, 1);
  ccsd_update_amplitudes(f, t1, t2, dense, n1, n2);
  const Vector ref = Vector::Unit(256, 15);
  const Vector h = oracle(ref, f, eri, t1, t2);
  if (separate_singles)
    for (int i = 0; i < 2; ++i) {
      Vector dense_residual(2);
      for (int a = 0; a < 2; ++a) dense_residual[a] = excite(ref, 2 + a, i, 0).dot(h);
      near(r.singles[i][0], graph.singles(i).coefficients.col(0).dot(dense_residual),
           1e-11, "independent projected R1");
    }
  for (int ia = 0; ia < 4; ++ia) {
    const int i = ia / 2, a = ia % 2;
    const Vector single = excite(ref, a+2, i, 0);
    const double d = f(i,i) - f(2+a,2+a);
    if (!separate_singles) {
      const double r1 = graph.singles(i).coefficients.row(a).dot(r.singles[i]);
      near(r1, single.dot(h), 1e-11, "direct R1");
      near(t1(i,a) + r1/d, n1(i,a), 1e-11, "dense singles");
    }
    for (int jb = 0; jb < 4; ++jb) {
      const int j = jb / 2, b = jb % 2;
      const auto& p = graph.get(i,j);
      Matrix block = p.coefficients * r.doubles[p.id] * p.coefficients.transpose();
      const double r2 = i <= j ? block(a,b) : block(b,a);
      near(r2, excite(single, b+2, j, 1).dot(h), 1e-11, "direct R2");
      near(t2(ia,jb) + r2/(d + f(j,j) - f(2+b,2+b)), n2(ia,jb), 1e-11, "dense doubles");
    }
  }
  if (!separate_singles && !mixed) {
    projected_ccd(ao, hf, o, state.mp2, f, eri);
    projected_ccd(ao, hf, o, state.mp2, f, eri, true);
    pair_fock_check(ao, hf, o, state.mp2, f, eri);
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
      if (rotation == 2) {
        o.mp2.semicanonical_singles = o.mp2.semicanonical_doubles = o.mp2.semicanonical_mp2 = true;
        const auto independent = run_dlpno_ccsd(ao, ref, o);
        check(independent.converged && independent.mp2.cc_singles.size() == 4 &&
              !independent.mp2.iterations, "independent full-rank PNOs");
        near(*independent.corrected_energy, *r.corrected_energy, 1e-8, "full-rank PNO and guess invariance");
        o.mp2.full_occupied_interactions = true;
        o.mp2.weak_pairs = DlpnoWeakPairMode::energy_only;
        o.pair_singles_fock = true;
        const auto projected = run_dlpno_ccsd(ao, ref, o);
        check(projected.converged, "pair singles Fock full limit");
        near(*projected.corrected_energy, *r.corrected_energy, 1e-8, "pair Fock full-rank invariance");
        apply_pno_preset(o, PnoPreset::normal);
        o.mp2.retain_all_pnos = true;
        o.mp2.t_cut_do = o.mp2.t_cut_mkn = o.mp2.t_cut_do_ij = 0;
        o.mp2.set_cc_pair_cutoff(0);
        const auto dressed = run_dlpno_ccsd(ao, ref, o);
        check(dressed.converged, "diagonal dressing full limit");
        near(*dressed.corrected_energy, *r.corrected_energy, 1e-8, "diagonal dressing invariance");
      }
    }
  }
}

// Whole-column selection must preserve the semicore projector of the
// unlocalized input, even if the semicore columns are interleaved.
void semicore_columns() {
  AoIntegrals ao({{{30, 0, 0, 0}}}, {"def2-SVP"});
  const auto hf = run_rhf(ao, {125, 1e-11});
  check(hf.converged, "zinc reference");
  DlpnoOptions o;
  o.localize = false;
  o.select_semicore_columns = true;
  const Index n = hf.occupied - validate_orbitals(ao, hf, o);
  Matrix permutation = Matrix::Identity(n, n);
  permutation.col(1).swap(permutation.col(n - 1));
  o.initial_rotation = permutation;
  const auto input = prepare_orbitals(ao, hf, o, {}, nullptr, true);
  o.localize = true;
  const auto localized = prepare_orbitals(ao, hf, o, {}, nullptr, true);
  check(std::count(input.semicore.begin(), input.semicore.end(), true) == 4,
        "zinc semicore count");
  const Matrix overlap = input.rotation.transpose() * localized.rotation;
  for (Index i = 0; i < n; ++i) {
    check(localized.semicore[i] == (i >= n - 4), "semicore column order");
    near(overlap.row(i).tail(4).squaredNorm(), input.semicore[i] ? 1 : 0, 1e-11,
         "separate valence and semicore rotations");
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
  PairGraph zero_mode(r.mp2, DlpnoWeakPairMode::zero_doubles);
  zero_mode.overlaps = graph.overlaps;
  const auto zero = cc_residual(zero_mode, store, r, 1);
  for (const auto& p : graph.pairs)
    if (p.weak) r.doubles[p.id].setZero();
  const auto perturbed = cc_residual(graph, store, r, 1);
  double r1 = 0, r2 = 0;
  for (size_t i = 0; i < perturbed.singles.size(); ++i) {
    r1 += perturbed.singles[i].squaredNorm();
    near((zero.singles[i] - perturbed.singles[i]).norm(), 0, 1e-13, "zero weak doubles R1");
  }
  for (size_t i = 0; i < perturbed.doubles.size(); ++i) {
    r2 += perturbed.doubles[i].squaredNorm();
    near((zero.doubles[i] - perturbed.doubles[i]).norm(), 0, 1e-13, "zero weak doubles R2");
  }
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
    apply_pno_preset(o, PnoPreset::normal);
    o.mp2.t_cut_pairs_mp2 = 1e-6;
    if (!distant) o.mp2.t_cut_pairs = 1;
    o.scratch_directory = root;
    o.volume_bytes = 64 * 1024;
    const auto caller = std::this_thread::get_id();
    o.mp2.report_pairs = true;
    using Diagnostic = DlpnoPairDiagnostic;
    using Record = std::tuple<Diagnostic::Stage, size_t, size_t, size_t, size_t>;
    std::vector<Record> serial;
    double energy = 0;
    size_t integral_bytes = 0;
    int iterations = 0;
    for (int team : {1, 2, 4}) {
      AoIntegrals parallel(mol, {basis}, team);
      size_t cached_pairs = 0;
      std::vector<Record> records;
      auto r = run_dlpno_ccsd(parallel, ref, o, [&](const ProgressEvent& event) {
        check(caller == std::this_thread::get_id(), "worker callback");
        if (const auto* d = std::get_if<Diagnostic>(&event)) {
          records.emplace_back(d->stage, d->i, d->j, d->rank, d->occupation_count);
          if (d->stage == Diagnostic::Stage::fine)
            check(d->occupations && d->occupation_count >= d->rank &&
                  std::isfinite(d->occupations[0]), "live occupation spectrum");
        }
        if (const auto* timing = std::get_if<DlpnoTiming>(&event))
          cached_pairs = timing->cached_pair_blocks;
      });
      check(r.converged && !r.timing.volumes && !r.mp2.iterations, "RAM convergence");
      check(!r.timing.plans.empty() && r.timing.plans.back().accepted &&
            r.timing.plans.back().workspace <= o.mp2.memory_bytes, "CC storage plan diagnostics");
      if (ri && !distant)
        check(r.timing.profile.borrowed_panels > 0 && r.timing.profile.borrowed_bytes > 0,
              "strided shared projection panels");
      check(ri == (cached_pairs > 0), "shared RI projections in the coarse and fine passes");
      if (team == 1) serial = records;
      check(!records.empty() && records == serial, "ordered diagnostics and identical pair ranks");
      if (team == 1) energy = *r.corrected_energy;
      integral_bytes = r.timing.integral_bytes;
      iterations = r.iterations;
      near(*r.corrected_energy, energy, 1e-10, "thread invariance");
      if (distant) {
        check(r.mp2.domains.distant == 16 && r.mp2.domains.dipole_energy < 0, "dimer screen");
        if (ri) {
          check(r.timing.metric_hits == 2 && r.timing.projection_bytes > 0,
                "CC reuses both dimer metrics and occupied projections");
          DlpnoCcsdOptions expanded_opt = o;
          expanded_opt.force_disk = false;
          expanded_opt.mp2.storage = DlpnoStorageMode::memory;
          expanded_opt.factor_layout = DlpnoCcFactorLayout::compact;
          DlpnoCcsdResult expanded_state;
          expanded_state.mp2 = r.mp2;
          expanded_state.doubles = r.doubles;
          expanded_state.singles = r.singles;
          for (size_t i = 0; i < expanded_state.singles.size(); ++i)
            expanded_state.singles[i] = r.singles[i] + 0.02 * Vector::Ones(r.singles[i].size());
          for (size_t i = 0; i < expanded_state.doubles.size(); ++i)
            if (r.doubles[i].size())
              expanded_state.doubles[i] = r.doubles[i] +
                  0.03 * Matrix::Ones(r.doubles[i].rows(), r.doubles[i].cols());
          PairGraph expanded_graph(expanded_state.mp2, o.mp2.weak_pairs);
          expanded_graph.pair_singles_fock = o.pair_singles_fock;
          expanded_graph.diagonal_pair_dressing = o.diagonal_pair_dressing;
          const auto make_fit = [&] {
            auto fit = std::make_unique<CorrelationIntegrals>(parallel, o.mp2.integrals);
            DlpnoTiming ao_timing;
            auto fit_mp2 = o.mp2;
            fit_mp2.storage = DlpnoStorageMode::memory;
            fit->cache_ao(team, o.mp2.memory_bytes, ao_timing, fit_mp2, false);
            return fit;
          };
          auto expanded_fit = make_fit();
          LocalStore expanded_store(parallel, ref, expanded_opt, expanded_graph, expanded_state,
                                    {}, 0, expanded_fit.get());
          size_t expanded_projection = 0;
          for (const auto& p : expanded_state.timing.plans)
            if (!p.disk && p.reason.find("expanded projection") != std::string::npos)
              expanded_projection = p.projection;
          check(expanded_projection > 0 &&
                expanded_state.timing.projection_bytes == expanded_projection &&
                expanded_store.tasks() > 0, "expanded CC cache selected");
          check(expanded_state.timing.profile.borrowed_panels > 0 &&
                expanded_state.timing.profile.borrowed_bytes > 0 &&
                expanded_state.timing.workspace_bytes <= expanded_opt.mp2.memory_bytes,
                "expanded shared batch borrowed panels within budget");
          for (const auto& p : expanded_graph.pairs)
            check(expanded_store.compact(p), "explicit compact CC factor layout");
          auto dense_opt = expanded_opt;
          dense_opt.factor_layout = DlpnoCcFactorLayout::dense;
          DlpnoCcsdResult dense_state;
          dense_state.mp2 = expanded_state.mp2;
          PairGraph dense_graph(dense_state.mp2, o.mp2.weak_pairs);
          dense_graph.pair_singles_fock = o.pair_singles_fock;
          dense_graph.diagonal_pair_dressing = o.diagonal_pair_dressing;
          auto dense_fit = make_fit();
          LocalStore dense_store(parallel, ref, dense_opt, dense_graph, dense_state,
                                 {}, 0, dense_fit.get());
          for (const auto& p : dense_graph.pairs)
            check(dense_store.compact(p) == p.weak, "explicit dense CC factor layout");

          auto factor_rows = [](const LocalStore& store, const Pair& p) {
            const Index n = p.neighbors.size(), m = p.neighbors.size() + p.energies.size();
            const Index rcols = store.compact(p) ? n * (2 + m - n) + (m - n) * (m - n + 1) / 2 : m * m;
            std::vector<double> values, buffer;
            store.rows(p, buffer, [&](size_t first, size_t count, const double* data) {
              check(first == values.size() / size_t(rcols), "ordered factor blocks");
              values.insert(values.end(), data, data + count * rcols);
            });
            return values;
          };
          auto plain_opt = expanded_opt;
          plain_opt.mp2.storage = DlpnoStorageMode::automatic;
          plain_opt.scratch_directory = root;
          auto plain_fit = make_fit();
          DlpnoCcsdResult plain_state;
          plain_state.mp2 = r.mp2;
          plain_state.doubles = expanded_state.doubles;
          plain_state.singles = expanded_state.singles;
          PairGraph plain_graph(plain_state.mp2, o.mp2.weak_pairs);
          plain_graph.pair_singles_fock = o.pair_singles_fock;
          plain_graph.diagonal_pair_dressing = o.diagonal_pair_dressing;
          LocalStore plain_store(parallel, ref, plain_opt, plain_graph, plain_state, {},
                                 0, plain_fit.get(), nullptr, false);
          check(plain_state.timing.workspace_bytes <= plain_opt.mp2.memory_bytes, "bounded plain CC store");
          check(plain_state.timing.profile.borrowed_panels == 0 &&
                plain_state.timing.profile.borrowed_bytes == 0,
                "per-pair CC path does not borrow batch panels");
          for (size_t id = 0; id < expanded_graph.frame_count(); ++id) {
            const auto& p = expanded_graph.frame(id);
            if (!expanded_graph.active(p) ||
                (expanded_graph.diagonal_pair_dressing && id >= expanded_graph.pairs.size()))
              continue;
            check(expanded_store.compact(p) == plain_store.compact(p), "matching factor layout");
            const auto ea = factor_rows(expanded_store, p), eb = factor_rows(plain_store, p);
            check(ea.size() == eb.size() && !ea.empty(), "matching factor block sizes");
            near((Eigen::Map<const Vector>(ea.data(), ea.size()) -
                  Eigen::Map<const Vector>(eb.data(), eb.size())).norm(), 0, 1e-10,
                 "expanded batch factor blocks");
            near((expanded_store.cross(p) - plain_store.cross(p)).norm(), 0, 1e-11,
                 "expanded batch cross blocks");
            near((expanded_store.singles_linear(p) - plain_store.singles_linear(p)).norm(), 0, 1e-11,
                 "expanded batch singles blocks");
          }
          const auto ra = cc_residual(expanded_graph, expanded_store, expanded_state, team);
          const auto rb = cc_residual(plain_graph, plain_store, plain_state, team);
          for (size_t i = 0; i < ra.singles.size(); ++i)
            near((ra.singles[i] - rb.singles[i]).norm(), 0, 1e-10, "expanded batch R1");
          for (size_t i = 0; i < ra.doubles.size(); ++i)
            near((ra.doubles[i] - rb.doubles[i]).norm(), 0, 1e-10, "expanded batch R2");

          const auto batch_cc = run_dlpno_ccsd(parallel, ref, expanded_opt);
          check(batch_cc.converged, "expanded batch CC converges");
          near(*batch_cc.corrected_energy, *r.corrected_energy, 1e-8, "expanded batch CC energy");
        }
        for (const auto& p : r.mp2.cc_pairs)
          check(p.neighbors.size() == 8 && p.paos.size() == 7 &&
                (!ri || p.fitting_atoms.size() == 3), "dimer locality");
      } else {
        double weak = 0;
        for (const auto& p : r.mp2.cc_pairs) {
          if (!p.weak) continue;
          check(r.doubles[p.id] == p.amplitudes, "fixed semicanonical weak doubles");
          weak += 2 * (pair_energy(p.integrals, p.amplitudes) + p.weak_projection);
        }
        check(r.mp2.domains.weak == 6 && weak < 0, "six weak off-diagonal pairs");
        near(r.weak_energy, weak, 1e-12, "energy-only weak pairs");
      }
    }
    o.force_disk = true;
    o.mp2.detailed_profile = true;
    const auto disk = run_dlpno_ccsd(ao, ref, o);
    check(disk.converged && disk.timing.volumes > 1 && disk.timing.bytes_written > 0 &&
          disk.timing.bytes_read == disk.iterations * disk.timing.bytes_written &&
          fs::is_empty(root), "volume lifecycle");
    near(*disk.corrected_energy, energy, 1e-10, "disk equivalence");
    check(disk.iterations == iterations && disk.timing.factors.resident == 0 &&
          disk.timing.integral_bytes == disk.timing.bytes_written, "forced disk convergence and traffic");
    if (ri) {
      check(disk.timing.integral_bytes < integral_bytes, "compact strong RI dressing");
      if (!distant)
        check(disk.timing.profile.borrowed_panels > 0 &&
              disk.timing.profile.compact_unpack_worker_seconds > 0 &&
              disk.timing.profile.compact_read_worker_seconds > 0,
              "strided disk transform and compact iteration profile");
    }
    if (ri && distant) {
      check(disk.timing.metric_hits == 2 && disk.timing.projection_bytes &&
            disk.timing.ao.disk && !disk.timing.ao.resident,
            "disk reuses dimer metrics and shared AO projections, then releases read buffers");
      // Reuse the MP2 frames and obtain the smallest occupied-only plan
      // without allowing the failed preflight to migrate the AO cache.
      auto limited = o;
      limited.force_disk = false;
      limited.mp2.storage = DlpnoStorageMode::automatic;
      limited.mp2.scratch_directory = root;
      limited.factor_layout = DlpnoCcFactorLayout::compact;
      DlpnoTiming ao_timing;
      CorrelationIntegrals fit(ao, o.mp2.integrals);
      fit.cache_ao(4, o.mp2.memory_bytes, ao_timing, limited.mp2, false);
      const auto minimum = fit.minimum_ao_cache_bytes();
      DlpnoCcsdResult rebuilt;
      rebuilt.mp2 = disk.mp2;
      PairGraph graph(rebuilt.mp2, o.mp2.weak_pairs);
      graph.pair_singles_fock = o.pair_singles_fock;
      graph.diagonal_pair_dressing = o.diagonal_pair_dressing;
      limited.mp2.memory_bytes = 1;
      rejects([&] { LocalStore invalid(ao, ref, limited, graph, rebuilt, {}, 0, &fit); },
              "CC workspace");
      check(!fit.ao_stats().disk && !fit.ao_stats().written && fs::is_empty(root),
            "infeasible plan leaves resident AO rows intact");
      for (const auto& plan : rebuilt.timing.plans)
        if (!plan.disk && plan.ao_cache == minimum && plan.projection &&
            plan.projection < disk.timing.projection_bytes) limited.mp2.memory_bytes = plan.workspace;
      check(limited.mp2.memory_bytes > 1, "minimum occupied-only candidate");
      rebuilt.timing = {};
      LocalStore store(ao, ref, limited, graph, rebuilt, {}, 0, &fit);
      check(rebuilt.timing.projection_bytes > 0 &&
            rebuilt.timing.projection_bytes < disk.timing.projection_bytes &&
            rebuilt.timing.workspace_bytes == limited.mp2.memory_bytes &&
            rebuilt.timing.ao.disk && fit.cache_bytes() == minimum && !rebuilt.timing.factors.disk,
            "occupied-only CC cache with one-row AO migration");
      const auto residual = cc_residual(graph, store, disk, 4);
      double norm = 0;
      for (const auto& p : graph.pairs)
        if (!p.weak) norm += (p.i == p.j ? 1 : 2) * residual.doubles[p.id].squaredNorm();
      near(std::sqrt(norm), disk.r2_norm, 1e-11, "occupied-only CC residual");
    }
    if (!distant) {
      // Exercise the separately configurable coupled equations with shared
      // diagonal spaces, which are outside the four production presets.
      DlpnoCcsdOptions coupled;
      coupled.mp2.integrals = o.mp2.integrals;
      coupled.mp2.retain_all_pnos = false;
      coupled.mp2.t_cut_pno = o.mp2.t_cut_pno;
      coupled.mp2.t_cut_pairs = 1;
      weak_checks(ao, ref, coupled, run_dlpno_ccsd(ao, ref, coupled));
    } else {
      // Force every energy contribution to be nonzero in the same job.
      o.force_disk = false;
      o.mp2.t_cut_pairs = 0.01;
      o.mp2.t_cut_pairs_mp2 = 0.001;
      // Force a nonzero strong-pair projection loss.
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

// Hold orbitals and nonzero amplitudes fixed. With one worker and no DIIS
// history the transform determines the minimum workspace for a full tile.
void compact_tiles(const Molecule& water, const RhfResult& ref) {
  AoIntegrals ao(water, {"cc-pvdz"}, 1);
  DlpnoCcsdOptions o;
  o.mp2.integrals = {true, {"cc-pvdz/C"}};
  o.mp2.storage = DlpnoStorageMode::memory;
  o.mixed_singles_integrals = true;
  o.diis_history = 0;
  o.factor_layout = DlpnoCcFactorLayout::dense;
  DlpnoCcsdResult state;
  state.mp2 = run_dlpno_mp2(ao, ref, o.mp2);
  for (const auto& p : state.mp2.cc_pairs) {
    state.doubles.push_back(p.amplitudes);
    if (p.i == p.j) state.singles.push_back(Vector::Constant(p.energies.size(), 0.01));
  }
  PairGraph dense_graph(state.mp2);
  LocalStore dense(ao, ref, o, dense_graph, state, {});
  const auto expected = cc_residual(dense_graph, dense, state, 1);
  o.factor_layout = DlpnoCcFactorLayout::compact;
  const auto full_tile = state.timing.tile;
  for (bool partial : {false, true}) {
    PairGraph graph(state.mp2);
    state.timing = {};
    LocalStore compact(ao, ref, o, graph, state, {});
    check((state.timing.tile < full_tile) == partial && !state.timing.volumes &&
          state.timing.workspace_bytes <= o.mp2.memory_bytes, "budget-selected compact tile");
    const auto residual = cc_residual(graph, compact, state, 1);
    for (const auto& p : graph.pairs) {
      near((compact.cross(p) - dense.cross(p)).norm(), 0, 1e-10, "compact mixed J/K");
      near((residual.doubles[p.id] - expected.doubles[p.id]).norm(), 0, 1e-10, "compact R2");
      if (p.i != p.j) continue;
      check(compact.singles_linear(p).size() > 0, "mixed singles operator present");
      near((compact.singles_linear(p) - dense.singles_linear(p)).norm(), 0, 1e-10,
           "compact mixed singles");
      near((residual.singles[p.i] - expected.singles[p.i]).norm(), 0, 1e-10, "compact R1");
    }
    o.mp2.memory_bytes = state.timing.workspace_bytes - 1;
  }
}

// Exercises the limited-budget planner, including automatic spill, and injects
// file errors from progress callbacks before the first write and second read.
void storage(const Molecule& water, const fs::path& root) {
  AoIntegrals ao(water, {"cc-pvdz"}, 4);
  const auto ref = run_rhf(ao, {125, 1e-11});
  compact_tiles(water, ref);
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
  o.mp2.semicanonical_singles = o.mp2.semicanonical_doubles = o.mp2.semicanonical_mp2 = true;
  o.mp2.weak_pairs = DlpnoWeakPairMode::zero_doubles;
  o.mp2.full_occupied_interactions = true;
  o.mp2.strong_pair_mask = std::vector<std::pair<Index, Index>>{{0, 0}, {1, 1}, {2, 2}, {3, 3}};
  r = run_dlpno_ccsd(ao, ref, o);
  check(r.converged && r.mp2.cc_pairs.size() == 10 && r.mp2.domains.eliminated == 6 &&
        r.mp2.domains.weak == 0 && r.mp2.domains.strong == 4, "integral-only screened pairs");
  near(*r.corrected_energy, r.strong_energy + r.mp2.domains.eliminated_energy +
       r.mp2.pno_correction, 1e-12, "integral-only frames add no energy");

  o = {};
  o.freeze_singles = true;
  o.mp2.retain_all_pnos = false;
  o.mp2.t_cut_pno = o.mp2.t_cut_pairs = 1;
  o.mp2.semicanonical_singles = o.mp2.semicanonical_doubles = o.mp2.semicanonical_mp2 = true;
  o.mp2.weak_pairs = DlpnoWeakPairMode::zero_doubles;
  const auto narrow = run_dlpno_ccsd(ao, ref, o);
  o.mp2.weak_integral_pno_scale = 0;
  const auto wide = run_dlpno_ccsd(ao, ref, o);
  check(narrow.converged && wide.converged && wide.mp2.domains.weak == 6,
        "weak integral space convergence");
  for (const auto& p : wide.mp2.cc_pairs)
    check(p.energies.size() == narrow.mp2.cc_pairs[p.id].energies.size() + (p.weak ? 1 : 0),
          "only weak integral ranks grow");
  for (const auto& s : wide.singles) check(s.isZero(), "T1 remains frozen");
  near(wide.weak_energy, narrow.weak_energy, 1e-13, "weak MP2 ledger unchanged");
  near(wide.mp2.pno_correction, narrow.mp2.pno_correction, 1e-13, "strong PNO correction unchanged");

  o.mp2.weak_integral_pno_scale = 1;
  o.mp2.weak_pairs = DlpnoWeakPairMode::energy_only;
  o.mp2.full_occupied_interactions = true;
  o.freeze_singles = false;
  o.pair_singles_fock = true;
  const auto sparse = run_dlpno_ccsd(ao, ref, o);
  check(sparse.converged && sparse.mp2.domains.strong == 4, "diagonal strong frames");
  near(sparse.weak_energy, narrow.weak_energy, 1e-13, "weak energy with full occupied sums");
  o.mixed_singles_integrals = true;
  rejects([&] { run_dlpno_ccsd(ao, ref, o); }, "Pair singles Fock requires");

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

// Exercises weighted metric eviction order, tie-breaks and cache contracts.
void metric_cache_weights() {
  const auto matrix = [](Eigen::Index n, double base) {
    Matrix m(n, n);
    for (Eigen::Index r = 0; r < n; ++r)
      for (Eigen::Index c = 0; c < n; ++c) m(r, c) = base + 10 * r + c;
    return m;
  };
  const Indices k1{1}, k2{2}, k3{3}, k10{10};

  // Unweighted trim keeps evicting lexicographic begin(), even for small entries.
  {
    MetricCache cache;
    const Matrix f1 = matrix(2, 1), f2 = matrix(4, 2), f3 = matrix(3, 3);
    cache.save(k3, f3);
    cache.save(k2, f2);
    cache.save(k1, f1);
    const auto b1 = MetricCache::entry_bytes(k1, f1.size());
    const auto b2 = MetricCache::entry_bytes(k2, f2.size());
    const auto b3 = MetricCache::entry_bytes(k3, f3.size());
    check(cache.bytes() == b1 + b2 + b3, "metric cache reservation sum");
    cache.save(k1, matrix(5, 9));
    check(cache.bytes() == b1 + b2 + b3, "duplicate save keeps reservation");
    cache.trim(b1 + b2 + b3 - 1);
    check(cache.bytes() == b2 + b3 && cache.take(k1).size() == 0,
          "unweighted trim evicts lexicographic begin");
    check(cache.take(k2) == f2, "take transfers unmodified factor");
    const auto after_take = cache.bytes();
    check(cache.take(k2).size() == 0 && cache.bytes() == after_take,
          "take releases reservation once");
    check(cache.take(k3) == f3 && cache.bytes() == 0, "take drains metric bytes");
  }

  // Weighted trim drops lower weights first; missing keys have zero weight and
  // eviction stops as soon as the byte limit fits.
  {
    MetricCache cache;
    const Indices a{10}, b{20}, c{30}, d{40}, e{50};
    const Matrix fa = matrix(4, 10), fb = matrix(4, 20), fc = matrix(4, 30),
                 fd = matrix(4, 40), fe = matrix(4, 50);
    for (const auto& item : {std::make_pair(a, fa), {b, fb}, {c, fc}, {d, fd}, {e, fe}})
      cache.save(item.first, item.second);
    const auto total = cache.bytes();
    const auto bd = MetricCache::entry_bytes(d, fd.size());
    const auto bc = MetricCache::entry_bytes(c, fc.size());
    const MetricCache::Weights weights{{a, 9}, {b, 2}, {c, 1}, {e, 2}};
    cache.trim(total + 100, weights);
    check(cache.bytes() == total, "weighted trim keeps fitting cache");
    cache.trim(total - 1, weights);
    check(cache.bytes() == total - bd, "weighted trim evicts only enough bytes");
    check(cache.take(d).size() == 0, "unlisted domain has zero weight");
    cache.save(d, fd);
    cache.trim(total - bd - bc, weights);
    check(cache.bytes() == total - bd - bc && cache.take(c).size() == 0 &&
          cache.take(b) == fb && cache.take(e) == fe && cache.take(a) == fa &&
          cache.bytes() == 0, "weight priority and surviving factor values");
    cache.save(a, fa);
    cache.trim(0, weights);
    check(cache.bytes() == 0 && cache.take(a).size() == 0, "zero-limit weighted trim");
  }

  // Equal weight retains smaller entries even when the larger one sorts first.
  {
    MetricCache cache;
    const Matrix large = matrix(4, 4), small = matrix(2, 8);
    cache.save(k1, large);
    cache.save(k3, small);
    const auto bl = MetricCache::entry_bytes(k1, large.size());
    const auto bs = MetricCache::entry_bytes(k3, small.size());
    check(bl > bs, "test fixture size ordering");
    const MetricCache::Weights weights{{k1, 5}, {k3, 5}};
    cache.trim(bl + bs - 1, weights);
    check(cache.bytes() == bs && cache.take(k1).size() == 0 && cache.take(k3) == small,
          "equal weight retains smaller entry");
  }

  // Equal weight and byte size break ties deterministically in lexicographic order.
  for (int reverse = 0; reverse < 2; ++reverse) {
    MetricCache cache;
    const Matrix f2 = matrix(3, 2), f10 = matrix(3, 10);
    if (reverse) {
      cache.save(k10, f10);
      cache.save(k2, f2);
    } else {
      cache.save(k2, f2);
      cache.save(k10, f10);
    }
    const auto bytes = MetricCache::entry_bytes(k2, f2.size());
    const MetricCache::Weights weights{{k2, 7}, {k10, 7}};
    cache.trim(2 * bytes - 1, weights);
    check(cache.bytes() == bytes && cache.take(k2).size() == 0 && cache.take(k10) == f10,
          "lexicographic tie-break independent of insertion order");
  }

  // retain() and take() compose with weighted eviction reservations.
  {
    MetricCache cache;
    const Matrix f1 = matrix(2, 1), f2 = matrix(2, 2), f10 = matrix(2, 3);
    cache.save(k1, f1);
    cache.save(k2, f2);
    cache.save(k10, f10);
    cache.retain([&](const Indices& atoms) { return atoms != k2; });
    const auto b1 = MetricCache::entry_bytes(k1, f1.size());
    check(cache.bytes() == 2 * b1 && cache.take(k2).size() == 0,
          "retain drops unneeded domains and bytes");
    cache.trim(b1, MetricCache::Weights{{k1, 0}, {k10, 100}});
    check(cache.bytes() == b1 && cache.take(k1).size() == 0 && cache.take(k10) == f10,
          "weighted trim honors explicit zero and positive weights");
    cache.save(k10, f10);
    cache.trim(0, MetricCache::Weights{{k10, 100}});
    check(cache.bytes() == 0 && cache.take(k10).size() == 0, "zero limit clears all weights");
  }
}

}  // namespace

// Runs numerical and storage checks in a job-private temporary root.
int main() {
  metric_cache_weights();
  const double x = 1.429936713982118, y = 1.1071752995432071;
  Molecule water{{{8, 0, 0, 0}, {1, x, y, 0}, {1, -x, y, 0}}};
  one_step(false);
  one_step(true);
  one_step(false, true);
  one_step(true, true);
  one_step(false, true, true);
  one_step(true, true, true);
  one_step(true, false, true);
  one_step(true, false, true, true);
  semicore_columns();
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
