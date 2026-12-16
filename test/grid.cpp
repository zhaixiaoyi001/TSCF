// Analytic grid checks and optional molecular DOI and DLPNO benchmark.
#include "dlpno/domains.hpp"
#include "integrals/partition.hpp"
#include "integrals/quadrature.hpp"
#include <Eigen/Geometry>
#include <iostream>
#include <omp.h>

namespace tscf {
// Visits the frozen tensor-product baseline in legacy_grid.cpp.
void visit_legacy_grid(const Molecule&, bool, int, size_t,
                       const std::function<void(int, const GridBlock&)>&);
}

namespace {
using namespace tscf;
const Molecule water{{{8, 0, 0, 0}, {1, 1.429936714, 1.1071753, 0},
                      {1, -1.429936714, 1.1071753, 0}}};

// Rejects nonfinite values as well as failures of the requested invariant.
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

// The two moments test the radial Jacobian, sphere normalization and
// angular symmetry. Inspect every generated weight, including pruned shells.
void moments(GridOptions o) {
  const Molecule atom{{{8, 0, 0, 0}}};
  double integral = 0, moment = 0;
  size_t points = 0, blocks = 0;
  auto stats = visit_grid(atom, o, 1, [&](int, const GridBlock& b) {
    check(b.weights.minCoeff() >= 0 && size_t(b.points.rows()) <= o.block_size, "weights or tile");
    ++blocks;
    points += b.points.rows();
    const Eigen::ArrayXd q = b.weights.array() * (-b.points.rowwise().squaredNorm().array()).exp();
    integral += q.sum();
    moment += (q * b.points.col(0).array().square()).sum();
  });
  const double exact = std::pow(std::acos(-1.), 1.5);
  check(stats.points == points && stats.blocks == blocks && std::abs(integral - exact) < 1e-9 &&
        std::abs(2 * moment - exact) < 1e-9, "Gaussian quadrature");
}

// Checks normalized cell factors, strict SSF saturation and permutation symmetry.
void partition_test(GridPartition rule) {
  Molecule reversed = water;
  std::reverse(reversed.atoms.begin(), reversed.atoms.end());
  detail::Partition a(water, rule), b(reversed, rule);
  Eigen::VectorXd d, p;
  for (double x : {0., 0.01, 0.5, 1.3, 17., 1000.}) {
    const Eigen::RowVector3d point(x, 0.4 * x, 0.2 * x);
    double total = 0;
    for (int i = 0; i < 3; ++i) {
      const double w = a.weight(i, point, d, p);
      check(w >= 0 && w <= 1 && std::abs(w - b.weight(2-i, point, d, p)) < 1e-14, "partition");
      if (rule == GridPartition::Stratmann && x < 0.1) check(w == (i == 0), "SSF cutoff");
      total += w;
    }
    check(std::abs(total - 1) < 1e-14, "partition sum");
  }
}

// More than 1075 equal 1/2 factors underflow in double precision. At the
// center of a ring of identical atoms each normalized cell still has weight 1/N.
void large_partition() {
  Molecule ring;
  constexpr int count = 1100;
  for (int i = 0; i < count; ++i) {
    const double angle = (2 * std::acos(-1.) / count) * i;
    ring.atoms.push_back({1, std::cos(angle), std::sin(angle), 0});
  }
  detail::Partition cells(ring, GridPartition::Becke);
  Eigen::VectorXd d, p;
  const double w = cells.weight(0, Eigen::RowVector3d::Zero(), d, p);
  check(std::abs(w * count - 1) < 1e-10, "partition underflow");
}

// Each reduced budget must exhaust the previous fallback before changing
// the next parameter. A single streamed point is the lower bound.
void planning() {
  const auto plan = [](size_t bytes) {
    return detail::plan_grid(water, {}, 4, bytes, 0, 0, 64);
  };
  const auto full = plan(SIZE_MAX);
  const auto one = plan(full.bytes - 1);
  const auto stream = plan(one.bytes - 1);
  const auto small = plan(stream.bytes - 1);
  check(full.templates == 2 && one.templates == 1 && !stream.templates &&
        stream.workers == 4 && small.workers == 4 &&
        small.options.block_size == 256, "memory fallback order");
  // Even the smallest point block needs four sets of caller scratch.
  auto tiny = full.options;
  tiny.block_size = 1;
  const auto single = detail::plan_grid(water, tiny, 1, 160000, 0, 100000, 64);
  check(single.workers == 1 && !single.templates, "single grid worker fits");
  try {
    detail::plan_grid(water, tiny, 4, 160000, 0, 100000, 64);
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("accepted impossible grid budget");
}

// Constructs an unpruned reference without AO screening.
GridOptions dense(size_t radial, size_t angular) {
  GridOptions o;
  o.radial_points = radial;
  o.angular_points = angular;
  o.pruning = GridPruning::None;
  o.ao_screening = 0;
  return o;
}

// Maximum absolute error across both types of DOI.
double error(const detail::Locality& a, const detail::Locality& b) {
  return std::max((a.pao_doi - b.pao_doi).cwiseAbs().maxCoeff(),
                  (a.occupied_doi - b.occupied_doi).cwiseAbs().maxCoeff());
}

// Times the original full-AO DOI contraction on one worker. Preserve the old
// workspace expression so the report compares the same payload estimates.
detail::Locality legacy(const AoIntegrals& ao, const RhfResult& hf,
                        const DlpnoOrbitals& orbitals, bool fine, DlpnoTiming& t) {
  const auto start = omp_get_wtime();
  const auto a = orbitals.occupied.rows(), n = orbitals.occupied.cols(), p = orbitals.paos.cols();
  Matrix coefficients(a, n + p);
  coefficients.leftCols(n) = orbitals.occupied;
  coefficients.rightCols(p).noalias() = hf.coefficients.rightCols(orbitals.paos.rows()) * orbitals.paos;
  Matrix sum = Matrix::Zero(n, n + p);
  t = {};
  visit_legacy_grid(ao.molecule(), fine, 1, 512, [&](int, const GridBlock& b) {
    Matrix square = evaluate_aos(ao, b.points) * coefficients;
    square.array() *= square.array();
    sum.noalias() += square.leftCols(n).transpose() * b.weights.asDiagonal() * square;
    t.grid_points += b.points.rows();
    ++t.grid_blocks;
  });
  detail::Locality d;
  d.pao_doi = sum.rightCols(p).cwiseMax(0).cwiseSqrt();
  d.occupied_doi = sum.leftCols(n).cwiseMax(0).cwiseSqrt();
  t.grid_seconds = omp_get_wtime() - start;
  t.grid_bytes = sizeof(double) * (10 * a * a + n * (n + p) + 512 * (32 + 3*a + 2*n + p));
  return d;
}

// Compares energies and discrete selection independently. A changed graph
// can leave a rounded energy unchanged.
void chain(const AoIntegrals& ao, const RhfResult& hf, const std::string& label) {
  DlpnoCcsdTOptions o;
  apply_pno_preset(o, PnoPreset::normal);
  o.ccsd.mp2.grid = dense(150, 2030);
  const auto ref = run_dlpno_ccsd_t(ao, hf, o);
  check(ref.converged, "reference chain");
  for (bool fine : {false, true}) {
    o.ccsd.mp2.grid = grid_options(fine);
    const auto r = run_dlpno_ccsd_t(ao, hf, o);
    check(r.converged, "DLPNO chain");
    const auto& pairs = r.ccsd.mp2.cc_pairs;
    const auto& expected = ref.ccsd.mp2.cc_pairs;
    check(pairs.size() == expected.size(), "pair count");
    for (size_t i = 0; i < pairs.size(); ++i) {
      const auto& a = pairs[i];
      const auto& b = expected[i];
      check(a.i == b.i && a.j == b.j && a.weak == b.weak && a.paos == b.paos &&
            a.neighbors == b.neighbors, "pair graph and domains");
    }
    const auto& a = r.space;
    const auto& b = ref.space;
    check(a.candidates == b.candidates && a.excluded == b.excluded && a.screened == b.screened &&
          a.strong == b.strong && a.weak == b.weak && a.pre.total_rank == b.pre.total_rank &&
          a.refined.total_rank == b.refined.total_rank && a.iterative.total_rank == b.iterative.total_rank,
          "triples screens");
    const double delta = std::abs(*r.corrected_energy - *ref.corrected_energy);
    std::cout << label << " chain " << fine << ' ' << pairs.size() << ' ' << a.candidates
              << ' ' << a.excluded << ' ' << a.screened << ' ' << delta << std::endl;
    check(delta < (fine ? 1e-7 : 1e-6), "DLPNO energy");
  }
}

// Integrates an off-center Gaussian before and after a rigid rotation and
// atom permutation. The test includes the hydrogen–oxygen radius correction.
void rotation_test() {
  Molecule rotated = water;
  const Eigen::Matrix3d rotation = Eigen::AngleAxisd(
      0.73, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  for (auto& a : rotated.atoms) {
    const Eigen::Vector3d p = rotation * Eigen::Vector3d(a.x, a.y, a.z);
    a.x = p.x();
    a.y = p.y();
    a.z = p.z();
  }
  std::reverse(rotated.atoms.begin(), rotated.atoms.end());
  for (bool fine : {false, true}) {
    const auto integrate = [&](const Molecule& mol, const Eigen::Vector3d& center) {
      double sum = 0;
      visit_grid(mol, fine, 1, 127, [&](int, const GridBlock& b) {
        check(b.points.rows() <= 127, "subdivided block size");
        sum += b.weights.dot((-(b.points.rowwise() - center.transpose()).rowwise()
                                 .squaredNorm().array()).exp().matrix());
      });
      return sum / std::pow(std::acos(-1.), 1.5);
    };
    const Eigen::Vector3d center(0.3, 0.1, -0.2);
    const double x = integrate(water, center), y = integrate(rotated, rotation * center);
    const double tolerance = fine ? 1e-7 : 1e-6;
    check(std::abs(x - 1) < tolerance && std::abs(x - y) < tolerance, "grid rotation");
  }
}

// Compares the normal local MP2 pair screen and corrected correlation energy
// against a separate run using the denser reference.
void energy_test(const AoIntegrals& ao, const RhfResult& hf, const std::string& label) {
  DlpnoMp2Options o;
  apply_pno_preset(o, PnoPreset::normal);
  o.t_cut_do_ij = 1e-5;
  o.t_cut_pre = 1e-6;
  o.grid = dense(150, 2030);
  const auto ref = run_dlpno_mp2(ao, hf, o);
  check(ref.converged, "reference MP2 convergence");
  for (bool fine : {false, true}) {
    o.grid.reset();
    o.fine_grid = fine;
    const auto r = run_dlpno_mp2(ao, hf, o);
    check(r.converged && r.domains.distant == ref.domains.distant &&
          r.domains.strong == ref.domains.strong && r.space.total_rank == ref.space.total_rank,
          "local MP2 pair selection");
    const double delta = std::abs(*r.corrected_energy - *ref.corrected_energy);
    std::cout << label << " MP2 " << fine << ' ' << r.domains.strong << ' '
              << r.domains.distant << ' ' << delta << std::endl;
    check(delta <= (fine ? 1e-7 : 1e-6), "MP2 energy");
  }
}

// Compares identical localized orbitals across quadratures and workspace limits.
void compare(const std::string& label, const Molecule& mol, const std::string& basis, bool bench) {
  AoIntegrals ao(mol, {basis}, bench ? 1 : 3);
  const auto hf = run_rhf(ao, {150, 1e-10});
  const auto orbitals = prepare_dlpno_orbitals(ao, hf);
  DlpnoMp2Options opts;
  apply_pno_preset(opts, PnoPreset::normal);
  DlpnoTiming t;
  const auto measure = [&](GridOptions o) {
    opts.grid = o;
    return detail::measure_locality(ao, hf, orbitals, opts, t);
  };
  const auto reference = measure(dense(150, 2030));
  const auto report = [&](const std::string& name, const detail::Locality& data) {
    const auto domains = detail::select_domains(data, opts.t_cut_do, 0);
    std::cout << label << ' ' << name << ' ' << t.grid_points << ' ' << t.grid_blocks
              << ' ' << t.grid_bytes << ' ' << t.grid_seconds << ' ' << error(data, reference)
              << ' ' << t.grid_screened_fraction << ' '
              << (domains.paos != detail::select_domains(reference, opts.t_cut_do, 0).paos) << std::endl;
  };
  report("reference", reference);
  const auto high = measure(dense(120, 1454));
  report("high", high);
  if (bench) {
    for (bool fine : {false, true}) {
      auto old = legacy(ao, hf, orbitals, fine, t);
      old.pao_atom = reference.pao_atom;
      old.atom_paos = reference.atom_paos;
      report(fine ? "legacy-fine" : "legacy", old);
    }
    GridOptions o;
    o.ao_screening = 0;
    if (label == "water") {
      // Force a streamed product while retaining the same one-worker tile.
      opts.memory_bytes = 1000000;
      report("streamed", measure(o));
      opts.memory_bytes = SIZE_MAX;
    }
    o.partition = GridPartition::Becke;
    report("equal", measure(o));
    o.partition = GridPartition::Stratmann;
    report("SSF", measure(o));
    o.partition = GridPartition::BeckeTreutler;
    report("adjusted", measure(o));
    o.pruning = GridPruning::Treutler;
    report("Treutler", measure(o));
    o = dense(120, 1454);
    o.partition = GridPartition::Becke;
    report("high-equal", measure(o));
    o.partition = GridPartition::BeckeTreutler;
    o.radial = RadialGrid::MuraKnowles;
    report("MK", measure(o));
  }
  check(error(high, reference) < 1e-7, "reference convergence");
  for (bool fine : {false, true}) {
    const auto o = grid_options(fine);
    const auto result = measure(o);
    report(fine ? "fine" : "normal", result);
    check(error(result, reference) <= (fine ? 1e-6 : 1e-5), "DOI accuracy");
    check(detail::select_domains(result, opts.t_cut_do, 0).paos ==
          detail::select_domains(reference, opts.t_cut_do, 0).paos, "domain selection");
    if (!bench) {
      const GridEvaluator eval(ao, o);
      const Matrix identity = Matrix::Identity(ao.overlap().rows(), ao.overlap().rows());
      size_t omitted = 0;
      visit_grid(mol, o, 1, [&](int, const GridBlock& b) {
        size_t active;
        const auto packed = eval.orbitals(b.points, identity, &active);
        omitted += identity.rows() - active;
        check((packed - evaluate_aos(ao, b.points)).cwiseAbs().maxCoeff() <= o.ao_screening,
              "AO screening bound");
      });
      check(omitted > 0, "screening inactive");
      opts.memory_bytes = 300000;
      const auto limited = measure(o);
      check(t.grid_bytes <= opts.memory_bytes && error(limited, result) < 1e-11, "grid budget");
      opts.memory_bytes = SIZE_MAX;
    }
  }
  if (bench) energy_test(ao, hf, label);
  if (bench && (label == "water" || label == "HI")) chain(ao, hf, label);
}
}  // namespace

// Runs the fast regression by default. The extended suite prints raw metrics.
int main(int argc, char**) {
  if (argc > 1) omp_set_num_threads(1);
  planning();
  large_partition();
  rotation_test();
  for (auto rule : {GridPartition::Becke, GridPartition::BeckeTreutler, GridPartition::Stratmann})
    partition_test(rule);
  for (auto o : {grid_options(false), grid_options(true), dense(120, 1454), dense(150, 2030)}) {
    moments(o);
    o.pruning = GridPruning::Treutler;
    moments(o);
    o.radial = RadialGrid::MuraKnowles;
    moments(o);
  }
  compare("water", water, "cc-pvdz", argc > 1);
  if (argc == 1) return 0;
  compare("diffuse", water, "aug-cc-pvdz", true);
  compare("HF", {{{1, 0, 0, 0}, {9, 0, 0, 1.73}}}, "cc-pvdz", true);
  compare("HCl", {{{1, 0, 0, 0}, {17, 0, 0, 2.41}}}, "cc-pvdz", true);
  compare("HI", {{{1, 0, 0, 0}, {53, 0, 0, 3.04}}}, "lanl2dz", true);
  compare("ammonia", {{{7, 0, 0, 0.6}, {1, 1.78, 0, 0}, {1, -0.89, 1.54, 0},
                       {1, -0.89, -1.54, 0}}}, "cc-pvdz", true);
  compare("ethylene", {{{6, 1.26, 0, 0}, {6, -1.26, 0, 0}, {1, 2.32, 1.75, 0},
                        {1, 2.32, -1.75, 0}, {1, -2.32, 1.75, 0}, {1, -2.32, -1.75, 0}}},
          "cc-pvdz", true);
  auto cluster = water;
  for (double z : {5.6, 11.2}) {
    for (auto a : water.atoms) {
      a.z += z;
      cluster.atoms.push_back(a);
    }
    compare(z < 6 ? "dimer" : "trimer", cluster, "cc-pvdz", true);
    if (z < 6) {
      AoIntegrals ao(cluster, {"sto-3g"});
      chain(ao, run_rhf(ao, {150, 1e-10}), "dimer-minimal");
    }
  }
}
