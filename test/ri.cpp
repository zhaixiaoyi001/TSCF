// Independent water references, numerical quadrature, local spaces and RI.
#include "tscf/correlation_integrals.hpp"
#include "tscf/grid.hpp"
#include "common/scratch.hpp"
#include "common/linalg.hpp"
#include "integrals/ao2mo.hpp"
#include "integrals/packed_rows.hpp"
#include "integrals/ri_tiles.hpp"
#include "tscf/dlpno.hpp"
#include "tscf/mp2.hpp"
#include "dlpno/domains.hpp"
#include "dlpno/pairs.hpp"

#include <Eigen/Cholesky>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace tscf;
using Eigen::Index;

// Fails with a short description of the violated invariant.
void check(bool ok, const char* label) {
  if (!ok) throw std::runtime_error(label);
}

// Requires a failed numerical preflight.
template<class Work>
void rejects(Work work) {
  try {
    work();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("Expected rejected RI input");
}

// Compares integrated AO products with the analytic overlap.
void grid(const AoIntegrals& ao) {
  for (bool fine : {false, true}) {
    Matrix s = Matrix::Zero(ao.overlap().rows(), ao.overlap().cols());
    visit_grid(ao.molecule(), fine, 1, 512, [&](int, const GridBlock& b) {
      const Matrix a = evaluate_aos(ao, b.points);
      s.noalias() += a.transpose() * b.weights.asDiagonal() * a;
    });
    const double error = (s - ao.overlap()).cwiseAbs().maxCoeff();
    std::cout << "Overlap error " << error << '\n';
    check(error < (fine ? 1e-8 : 1e-6), "grid overlap");
  }
}

// Check the retained frame independently in the exact sum/difference
// eigenbasis of a normalized two-function metric. This avoids cancellation
// when directly multiplying the large inverse square roots by the metric.
void near_dependent_metrics() {
  for (double gap : {2.1e-8, 2.1e-10, 2.1e-12, 1e-15}) {
    Matrix s = Matrix::Ones(2, 2);
    s(0, 1) = s(1, 0) = 1 - gap;
    // Evaluate Xᵀ S X by scaling the two analytic eigendirections.
    const auto residual = [&](const Matrix& x) {
      Matrix y(2, x.cols());
      y.row(0) = std::sqrt((1 - s(0, 1)) / 2) * (x.row(0) - x.row(1));
      y.row(1) = std::sqrt((1 + s(0, 1)) / 2) * (x.row(0) + x.row(1));
      return (y.transpose() * y - Matrix::Identity(x.cols(), x.cols())).cwiseAbs().maxCoeff();
    };
    const auto [x, dual, rank, original, condition] = detail::gensqrtinv(s, false, 1e10);
    check(x.cols() == (gap > 2e-10 ? 2 : 1) && condition <= 1e10 &&
          residual(x) <= 1e-10, "near-dependent AO metric");
    check((x.transpose() * dual).isIdentity(1e-10), "corrected AO dual frame");
    // The molecular legacy settings must preserve the same eigenspace,
    // including close to the condition limit where direct products lose digits.
    OrthogonalizationOptions options;
    options.method = OrthogonalizationMethod::canonical;
    options.s_threshold = 0;
    const auto [canonical, overlap] = detail::conditioning_orthogonalizer(s, options);
    check(canonical.cols() == x.cols() && overlap.conditioned_number <= options.max_condition &&
          residual(canonical) <= options.orthogonality_tol, "molecular legacy cutoff");
    FitMetric info;
    const Matrix w = whiten_metric(s, 1e-12, info);
    check(w.rows() == (gap > 2e-12 ? 2 : 1) && residual(w.transpose()) <= 1e-8,
          "near-dependent Coulomb metric");
  }
}

// Checks rank truncation, indefiniteness, empty rank and nonfinite data.
void metric_failures() {
  FitMetric info;
  Matrix v = Matrix::Identity(2, 2);
  v(1, 1) = 1e-14;
  const Matrix w = whiten_metric(v, 1e-12, info);
  check(info.rank == 1 && (w * v * w.transpose()).isIdentity(), "metric rank");
  v(1, 1) = -1;
  rejects([&] { whiten_metric(v, 1e-12, info); });
  v.setZero();
  rejects([&] { whiten_metric(v, 1e-12, info); });
  v(0, 0) = std::numeric_limits<double>::infinity();
  rejects([&] { whiten_metric(v, 1e-12, info); });
}

// Separates shell generation, volume transfers and row-panel concurrency.
// Exercise large logical offsets without allocating a multi-GiB file.
void packed_panels() {
  using namespace tscf::detail;
  PackedRows layout;
  layout.row = array_bytes<double>(triangular_size(1953));
  layout.volume = scratch_volume_bytes;
  const auto boundary = layout.volume / layout.row;
  const auto first = boundary - 1;
  size_t transferred = 0, pieces = 0;
  layout.fragments({first, 6, {}, {}}, [&](ScratchBlock part, size_t offset) {
    check(part.size <= scratch_io_block_bytes && part.offset + part.size <= layout.volume &&
          offset * sizeof(double) == transferred &&
          part.volume * layout.volume + part.offset == first * layout.row + transferred,
          "32 MiB transfer and 4 GiB volume boundaries");
    transferred += part.size;
    ++pieces;
  });
  check(pieces >= 3 && transferred == 6 * layout.row, "complete split range");

  ScratchDirectory root(std::filesystem::temp_directory_path(), 0);
  PackedRows rows;
  rows.offsets = {0, 12, 16};
  rows.partition(2);
  rows.root = root.path();
  rows.row = sizeof(double);
  rows.volume = 3 * rows.row;
  rows.stats.logical = 16 * rows.row;
  rows.open();
  const std::vector<Index> shells{0, 1, 12, 15, 16};
  size_t generated = 0;
  for (size_t begin = 0; begin < 16;) {
    const auto end = PackedRows::panel_end(shells, begin, 12);
    check(end == (begin ? 16 : 12), "11-row shell generated in one panel");
    const Eigen::VectorXd data = Eigen::VectorXd::LinSpaced(end - begin, begin, end - 1);
    rows.write({begin, end - begin, {}, {}}, data.data());
    begin = end;
    ++generated;
  }
  check(generated == 2 && rows.stats.block_rows == 2, "generation independent of read blocks");
  rows.capacity = 8 * rows.row;
  const std::vector<Index> selected{0, 1, 3, 4, 5, 7, 8, 11, 12, 13, 14, 15};
  for (int pass = 0; pass < 2; ++pass) {
    size_t visits = 0;
    rows.panels(selected, [&](size_t start, const auto& data) {
      check(data.size() == 6 && start == 6 * visits++, "multiple blocks per contraction");
      for (size_t i = 0; i < data.size(); ++i)
        check(*data[i] == selected[start + i], "pinned partial blocks survive eviction");
    });
    check(visits == 2 && rows.used == rows.capacity, "bounded read cache");
  }
}

// PySCF parse_gaussian.load of the project files, conventional RHF,
// int2c2e, aux_e2, direct solve and occupied-major spin-adapted contraction.
struct Reference {
  std::string name;
  size_t functions, shells;
  double metric_norm, integral_norm, frozen, full;
};

// Validates the metric, whitened integrals, density and local full limit.
void reference(const Molecule& mol, const Reference& ref, bool mixed = false) {
  AoIntegrals ao(mol, {ref.name});
  const auto hf = run_rhf(ao, {100, 1e-11});
  Mp2Options opts;
  opts.integrals.ri = true;
  opts.integrals.auxiliary.name = ref.name + "/C";
  if (mixed) opts.integrals.auxiliary.atom_bases = {"", "aug-cc-pvdz/C", ""};
  CorrelationIntegrals ri(ao, opts.integrals);
  check(ri.select() == ref.functions && ri.shell_count() == ref.shells, "auxiliary dimensions");
  const Matrix v = ri.metric(1);
  const auto info = ri.factor(1);
  check(std::abs(v.norm() - ref.metric_norm) < 1e-8 && info.rank == ref.functions &&
        info.condition > 1 && ri.factor(1).seconds == 0, "fitting spectrum or reuse");
  const Matrix occ = hf.coefficients.middleCols(1, 4);
  const Matrix virt = hf.coefficients.rightCols(hf.coefficients.cols() - 5);
  const Matrix l = ri.factors(occ, virt, 1);
  check(std::abs((l.transpose() * l).norm() - ref.integral_norm) < 1e-8, "RI integral norm");
  opts.compute_density = true;
  const auto frozen = run_mp2(ao, hf, opts);
  check(std::abs(frozen.energy - ref.frozen) < 1e-9 &&
        std::abs(frozen.density.trace() - 8) < 1e-10, "frozen RI energy and density");
  opts.frozen_core = false;
  check(std::abs(run_mp2(ao, hf, opts).energy - ref.full) < 1e-9, "full RI energy");
  DlpnoMp2Options local;
  local.integrals = opts.integrals;
  const auto result = run_dlpno_mp2(ao, hf, local);
  check(result.converged && std::abs(*result.corrected_energy - frozen.energy) < 1e-9,
        "full-domain RI recovery");
  if (ref.name == "aug-cc-pvdz") {
    // With all five occupied orbitals and a smaller fitting basis the full
    // factor construction exceeds even the metric eigensolver peak.
    opts.integrals.auxiliary.name = "def2-svp/C";
    CorrelationIntegrals small(ao, opts.integrals);
    const auto expected = run_mp2(ao, hf, opts);
    opts.memory_bytes = small.fit_bytes(1) + 36000;
    const auto streamed = run_mp2(ao, hf, opts);
    check(streamed.density.isApprox(expected.density, 1e-11) &&
          std::abs(streamed.energy - expected.energy) < 1e-12, "streamed RI-MP2 density");
  }
  if (mixed || ref.name != "cc-pvdz") return;

  // The metric eigensolver and full factor construction peak separately.
  // This budget formerly forced repeated narrow three-center transforms.
  opts.frozen_core = true;
  opts.memory_bytes = ri.fit_bytes(1) + 36000;
  size_t width = 0;
  const auto tiled = run_mp2(ao, hf, opts, [&](const ProgressEvent& e) {
    if (auto b = std::get_if<Mp2BatchPlan>(&e)) width = b->width;
  });
  check(width == 10 && tiled.density.isApprox(frozen.density, 1e-11) &&
        std::abs(tiled.energy - frozen.energy) < 1e-12, "RI density after metric workspace reuse");
  const AoIntegrals four(mol, {ref.name}, 4);
  rejects([&] { run_mp2(four, hf, opts); });
  opts.memory_bytes = ri.fit_bytes(4) + 36000;
  const auto limited_mp2 = run_mp2(four, hf, opts, [&](const ProgressEvent& e) {
    if (auto b = std::get_if<Mp2BatchPlan>(&e)) width = b->width;
    if (auto m = std::get_if<MemoryEstimate>(&e))
      check(m->workspace_bytes <= opts.memory_bytes, "parallel RI-MP2 density budget");
  });
  check(width == 10 && limited_mp2.density.isApprox(frozen.density, 1e-11) &&
        std::abs(limited_mp2.energy - frozen.energy) < 1e-12, "four-worker RI-MP2 workspace reuse");
  opts.memory_bytes = 1;
  rejects([&] { run_mp2(ao, hf, opts); });

  // Compare whole, unaligned and short final batches to the full factor path.
  for (const auto& [first, count] : std::vector<std::pair<int, int>>{{0, 19}, {5, 7}, {16, 3}}) {
    const auto expected = ri.ovov(occ, virt, first, count, 1, &l);
    const auto actual = ri.ovov(occ, virt, first, count, 2);
    for (size_t k = 0; k < expected.size(); ++k)
      check(std::abs(expected[k] - actual[k]) < 1e-12, "streamed RI OVOV");
  }
  Mp2Options exact_options;
  exact_options.compute_density = true;
  const auto full = run_mp2(ao, hf, exact_options);
  exact_options.memory_bytes = 120000;
  const auto fused = run_mp2(ao, hf, exact_options, [&](const ProgressEvent& e) {
    if (auto b = std::get_if<Mp2BatchPlan>(&e)) width = b->width;
    if (auto m = std::get_if<MemoryEstimate>(&e))
      check(m->workspace_bytes <= exact_options.memory_bytes, "fused MP2 memory");
  });
  check(width > 3 && width < 19 && fused.density.isApprox(full.density, 1e-11) &&
        std::abs(fused.energy - full.energy) < 1e-12, "fused MP2 density");
  detail::AoPairSource source(ao);
  const auto parallel = detail::fused_ovov(source, occ, virt, 2, 7, 4);
  const auto direct_batch = detail::ovov_batch(ao, occ, virt, 2, 7, 0);
  for (size_t k = 0; k < direct_batch.size(); ++k)
    check(std::abs(parallel[k] - direct_batch[k]) < 1e-12, "parallel fused OVOV");

  // O and the second H form a noncontiguous principal submatrix.
  const Matrix raw = ri.three_center(occ, virt, 1);
  Matrix sub(70, 70), b(70, raw.cols());
  for (int i = 0; i < 70; ++i) {
    const int u = i < 56 ? i : i + 14;
    b.row(i) = raw.row(u);
    for (int j = 0; j < 70; ++j) sub(i, j) = v(u, j < 56 ? j : j + 14);
  }
  check(ri.select({0, 2}) == 70 && ri.metric(1).isApprox(sub), "metric subblock");
  ri.factor(1);
  const auto blocks = ri.pair_blocks(occ, virt, {{0, 3}, {0, 0}}, 2, 7);
  const Matrix direct = b.leftCols(19).transpose() * sub.ldlt().solve(b.rightCols(19));
  check(blocks.front().isApprox(direct, 1e-10), "local direct solve");

  const Matrix diagonal = b.leftCols(19).transpose() * sub.ldlt().solve(b.leftCols(19));
  check(blocks[1].isApprox(diagonal, 1e-10), "diagonal RI pair with uneven tiles");

  // Cached AO slices must preserve the shell order of a disjoint domain.
  DlpnoTiming cache;
  rejects([&] { ri.cache_ao(2, 1, cache); });
  ri.cache_ao(2, 10000000, cache);
  check(ri.cache_bytes() == cache.cache_bytes && ri.select({0, 2}) == 70 &&
        ri.metric(2).isApprox(sub) && ri.three_center(occ, virt, 2).isApprox(b, 1e-12),
        "packed AO and metric cache");
  ri.factor(2);
  const auto domain = ri.take_factor();
  check(domain.cols() == 70 && (domain * sub * domain.transpose()).isIdentity(1e-9), "detached domain whitening");
  ri.release_ao();
  check(ri.cache_bytes() == 84 * 84 * sizeof(double), "retain only the full metric");

  // Triples keep the full metric after releasing AO rows. Include unequal,
  // noncontiguous domains and more tasks than workers to check ordering.
  const detail::Indices oh{0, 2}, hydrogen{1}, oxygen_domain{0};
  std::vector<size_t> dimensions;
  const auto factors = detail::factor_domains(ri, {&oh, &hydrogen, &oxygen_domain},
      opts.integrals.metric_cutoff, 2, [&](const ProgressEvent& event) {
        dimensions.push_back(std::get<FitMetric>(event).dimension);
      });
  check(dimensions == std::vector<size_t>{70, 14, 56}, "ordered local metric diagnostics");
  check((factors[0] * sub * factors[0].transpose()).isIdentity(1e-9) &&
        (factors[1] * v.block(56, 56, 14, 14) * factors[1].transpose()).isIdentity(1e-9) &&
        (factors[2] * v.topLeftCorner(56, 56) * factors[2].transpose()).isIdentity(1e-9),
        "batched whitening after AO release");
  // Two exact hits surround a miss. The consumed factors must retain the
  // original row order even when the one remaining metric is solved alone.
  detail::MetricCache metrics;
  metrics.save(oh, factors[0]);
  metrics.save(oxygen_domain, factors[2]);
  const auto limit = metrics.bytes();
  size_t metric_hits = 0;
  dimensions.clear();
  const auto reused = detail::factor_domains(ri, {&oh, &hydrogen, &oxygen_domain},
      opts.integrals.metric_cutoff, 2, [&](const ProgressEvent& event) {
        dimensions.push_back(std::get<FitMetric>(event).dimension);
      }, &metrics, &metric_hits);
  check(limit && !metrics.bytes() && metric_hits == 2 && dimensions == std::vector<size_t>{14} &&
        reused[0] == factors[0] && reused[2] == factors[2] &&
        (reused[1] * v.block(56, 56, 14, 14) * reused[1].transpose()).isIdentity(1e-9),
        "mixed cached and uncached metrics");
  metrics.save(oh, factors[0]);
  metrics.save(oxygen_domain, factors[2]);
  metrics.trim(limit - 1);
  check(metrics.bytes() && metrics.bytes() < limit, "bounded metric eviction");
  metrics.trim(0);
  check(!metrics.bytes(), "release optional metrics");

  // A single packed row crosses several volumes. A second domain visit
  // should need no reads once its hot blocks are pinned.
  const detail::ScratchDirectory root(std::filesystem::temp_directory_path(), 0);
  DlpnoMp2Options storage;
  storage.storage = DlpnoStorageMode::disk;
  storage.detailed_profile = true;
  storage.volume_bytes = 1024;
  storage.scratch_directory = root.path();
  ri.cache_ao(2, 10000000, cache, storage, false);
  ri.grow_ao(1000000);
  ri.select({0, 2});
  check(ri.three_center(occ, virt, 2).isApprox(b, 1e-12), "disk shell order");
  const auto panel_stats = ri.ao_stats();
  check(panel_stats.generated_panels > 0 && panel_stats.consumed_panels > 0 &&
        panel_stats.min_panel_rows > 0 &&
        panel_stats.min_panel_rows <= panel_stats.max_panel_rows &&
        panel_stats.expanded_rows >= 70 && panel_stats.projected_rows >= 70 &&
        panel_stats.expansion_worker_seconds > 0 && panel_stats.contraction_worker_seconds > 0,
        "AO panel and projection diagnostics");
  const auto first_read = ri.ao_stats().read;
  check(ri.three_center(occ, virt, 2).isApprox(b, 1e-12) &&
        ri.ao_stats().hits && ri.ao_stats().read == first_read, "packed AO hits");
  // Each factor generation visits the same hot AO blocks exactly once.
  // Count real visits, including the short last tile, without timing thresholds.
  ri.factor(1);
  auto hits = ri.ao_stats().hits;
  ri.factors(occ, virt, 1);
  const auto visits = ri.ao_stats().hits - hits;
  hits += visits;
  detail::RiTiles tiles(ri, occ, virt, 1, 5);
  for (Index first = 0; first < virt.cols(); first += 5) tiles.ovov(first);
  check(visits && ri.ao_stats().hits - hits == 13 * visits, "four RI batches reuse adjacent factors");
  hits = ri.ao_stats().hits;
  const auto pinned = ri.pair_blocks(occ, virt, {{0, 3}, {0, 0}}, 1, 5, 100000);
  check(ri.ao_stats().hits - hits == 4 * visits && pinned[0].isApprox(direct, 1e-10) &&
        pinned[1].isApprox(diagonal, 1e-10), "generate each pinned pair tile once");
  const auto disk_minimum = ri.minimum_ao_cache_bytes();
  while (ri.shrink_ao()) {}
  check(ri.ao_stats().block_rows == 1 && ri.cache_bytes() == disk_minimum &&
        ri.three_center(occ, virt, 2).isApprox(b, 1e-12),
        "single-row eviction across volumes");
  ri.release_ao();
  check(std::filesystem::is_empty(root.path()), "AO directory cleanup");
  storage.storage = DlpnoStorageMode::automatic;
  ri.cache_ao(2, 10000000, cache, storage, false);
  const auto migrated = ri.migrated_ao_cache_bytes();
  check(ri.minimum_ao_cache_bytes() == disk_minimum && !ri.ao_stats().disk &&
        migrated < ri.cache_bytes() && ri.shrink_ao() &&
        ri.ao_stats().disk && ri.cache_bytes() == migrated, "late AO migration and exact plan");
  ri.select({0, 2});
  check(ri.three_center(occ, virt, 2).isApprox(b, 1e-12), "migrated AO rows");
  ri.release_ao();

  storage.storage = DlpnoStorageMode::memory;
  ri.cache_ao(2, 500000, cache, storage, true);
  const auto oxygen = ri.atom_bytes(0);
  check(oxygen == 56 * 300 * sizeof(double) && ri.minimum_ao_cache_bytes() == ri.cache_bytes() &&
        !ri.shrink_ao(), "releasable RAM blocks");
  ri.select({0, 2});
  check(ri.three_center(occ, virt, 2).isApprox(b, 1e-12), "segmented shell order");
  ri.release_atom(0);
  check(ri.cache_bytes() + oxygen == cache.cache_bytes, "incremental projection release");
  ri.release_ao();
  check(detail::matrix_bytes(6000, detail::triangular_size(2000)) == 96048000000ULL,
        "large packed AO sizing");
  detail::PackedRows panel_rows;
  const std::vector<Index> shell_ends{0, 3, 7};
  check(detail::PackedRows::panel_end(shell_ends, 0, 3) == 3 &&
        detail::PackedRows::panel_end(shell_ends, 3, 2) == 5, "complete and split shell panels");
  panel_rows.generated_panel(0, 3, shell_ends);
  panel_rows.generated_panel(3, 5, shell_ends);
  panel_rows.record_panel(7);
  check(panel_rows.stats.generated_panels == 2 && panel_rows.stats.split_shell_panels == 1 &&
        panel_rows.stats.min_panel_rows == 2 && panel_rows.stats.max_panel_rows == 7,
        "combined generation and consumption panel diagnostics");
  rejects([&] { detail::matrix_bytes(SIZE_MAX, 2); });

  auto limited = local;
  limited.memory_bytes = 690000;
  limited.scratch_directory = root.path();
  DlpnoTiming report;
  const auto reduced = run_dlpno_mp2(ao, hf, limited, [&](const ProgressEvent& event) {
    if (const auto* t = std::get_if<DlpnoTiming>(&event)) report = *t;
  });
  check(reduced.converged && report.ao.disk && report.ao.written &&
        report.transform_bytes <= limited.memory_bytes &&
        std::abs(*reduced.corrected_energy - *result.corrected_energy) < 1e-10,
        "automatic RI local MP2 spill");
  rejects([&] { run_dlpno_mp2(four, hf, limited); });
  limited.storage = DlpnoStorageMode::memory;
  rejects([&] { run_dlpno_mp2(ao, hf, limited); });
  // A four-worker transform fits after migrating the RI rows. The same
  // budget cannot cover a resident cache and all worker matrices.
  limited.memory_bytes += ri.fit_bytes(4) - ri.fit_bytes(1);
  rejects([&] { run_dlpno_mp2(four, hf, limited); });
  for (const auto mode : {DlpnoStorageMode::automatic, DlpnoStorageMode::disk}) {
    limited.storage = mode;
    const auto spilled = run_dlpno_mp2(four, hf, limited, [&](const ProgressEvent& e) {
      if (const auto* t = std::get_if<DlpnoTiming>(&e)) report = *t;
    });
    check(spilled.converged && report.workers == 4 && report.ao.disk &&
          report.transform_bytes <= limited.memory_bytes &&
          std::abs(*spilled.corrected_energy - *result.corrected_energy) < 1e-10,
          "fixed-team RI local MP2 spill");
  }
  check(std::filesystem::is_empty(root.path()), "limited MP2 cleanup");

  CorrelationIntegrals exact(ao, {});
  const auto bytes = detail::eri_cache_bytes(occ.rows(), SIZE_MAX);
  check(bytes && !source.cache_quartets(bytes - 1, 2), "ERI cache respects budget");
  const auto streamed = source.half_transform(occ, virt, 2);
  size_t expected = 0;
  for (const auto& bra : source.shell_pairs())
    for (const auto& ket : source.shell_pairs())
      expected += ket.begin <= bra.begin && bra.bound * ket.bound >= 1e-12;
  check(expected == 3081 && source.cache_quartets(bytes, 2) == expected, "one Libint call per surviving quartet");
  check(source.half_transform(occ, virt, 2).isApprox(streamed, 1e-11),
        "cached and streamed half transforms");
  const auto conventional = transform_ovov(ao, occ, virt);
  const Eigen::Map<const Matrix> k(conventional.data(), 76, 76);
  const auto pair = exact.pair_blocks(occ, virt, {{1, 3}, {0, 3}, {3, 3}}, 2, 8);
  check(pair[0].isApprox(k.block(19, 57, 19, 19), 1e-11) &&
        pair[1].isApprox(k.block(0, 57, 19, 19), 1e-11) &&
        pair[2].isApprox(k.block(57, 57, 19, 19), 1e-11), "tiled four-center pairs");
  grid(ao);
  const auto o = prepare_dlpno_orbitals(ao, hf);
  apply_pno_preset(local, PnoPreset::normal);
  DlpnoTiming timing;
  const auto data = detail::measure_locality(ao, hf, o, local, timing);
  check(data.populations.rowwise().sum().isOnes(1e-10) && data.pao_doi.minCoeff() > 0 &&
        data.occupied_doi.isApprox(data.occupied_doi.transpose()), "DOI and atomic populations");
  const auto domains = detail::select_domains(data, 0.08, 0.05);
  for (Index i = 0; i < 4; ++i) {
    const auto& paos = domains.paos[i];
    for (auto u : paos) {
      const auto& atom = data.atom_paos[data.pao_atom[u]];
      check(std::includes(paos.begin(), paos.end(), atom.begin(), atom.end()), "atom expansion");
    }
  }
  check(detail::domain_union({0, 2}, {1, 2}) == detail::Indices{0, 1, 2}, "pair union");
}

// Exercises both CC screens, projected semicanonical amplitudes and the
// allocation of projection losses between weak pairs and the PNO correction.
void cc_spaces(const Molecule& mol) {
  AoIntegrals ao(mol, {"cc-pvdz"}, 2);
  const auto hf = run_rhf(ao, {100, 1e-11});
  DlpnoMp2Options opts;
  opts.integrals = {true, {"cc-pvdz/C"}};
  opts.prepare_cc = true;
  apply_pno_preset(opts, PnoPreset::normal);
  opts.t_cut_pairs = 1;
  opts.t_cut_pairs_mp2 = 0;
  opts.t_cut_pno = 0;
  const auto all = run_dlpno_mp2(ao, hf, opts);
  check(all.converged && !all.iterations && all.cc_singles.size() == 4 &&
        all.domains.weak == 6 && all.domains.strong == 4, "semicanonical weak pairs");
  opts.t_cut_pno = 1e-4;
  const auto cut = run_dlpno_mp2(ao, hf, opts);
  check(cut.converged && cut.space.total_rank < all.space.total_rank &&
        std::abs(*cut.corrected_energy - *all.corrected_energy) < 1e-12, "CC correction");
  double energy = 0;
  for (size_t k = 0; k < cut.cc_pairs.size(); ++k) {
    const auto& p = cut.cc_pairs[k];
    const auto& source = all.cc_pairs[k];
    check((p.coefficients.transpose() * p.coefficients).isIdentity(1e-9), "CC orthogonality");
    check(p.amplitudes.isApprox(detail::project_pair(p.coefficients, source.coefficients,
                                                    source.amplitudes, false), 1e-8), "CC projection");
    const double projected = detail::pair_energy(p.integrals, p.amplitudes);
    if (p.weak)
      check(std::abs(projected + p.weak_projection -
                     detail::pair_energy(source.integrals, source.amplitudes)) < 1e-12,
            "weak energy before truncation");
    else
      check(!p.weak_projection, "strong loss belongs in the PNO correction");
    energy += (p.i == p.j ? 1 : 2) * (projected + p.weak_projection);
  }
  check(std::abs(energy + cut.pno_correction - *cut.corrected_energy) < 1e-12, "weak count");
  apply_pno_preset(opts, PnoPreset::tight);
  opts.t_cut_pairs = 1;
  opts.t_cut_pairs_mp2 = 0;
  const auto tight = run_dlpno_mp2(ao, hf, opts);
  check(tight.converged && !tight.iterations && tight.domains.weak == 6 &&
        std::abs(*tight.corrected_energy - *cut.corrected_energy) < 1e-12,
        "tight semicanonical weak pairs");
  opts.t_cut_pairs_mp2 = 1;
  const auto diag = run_dlpno_mp2(ao, hf, opts);
  check(diag.converged && diag.domains.eliminated == 6 && diag.domains.strong == 4 &&
        diag.domains.weak == 0 && diag.cc_pairs.size() == 4 &&
        std::abs(diag.energy + diag.pno_correction + diag.domains.eliminated_energy -
                 *diag.corrected_energy) < 1e-12, "coarse elimination");
}

// Checks local selection and fixed-order reduction with the same RHF input.
void local_system(const Molecule& mol, bool distant = false) {
  AoIntegrals ao(mol, {"sto-3g"});
  const auto ref = run_rhf(ao, {100, 1e-11});
  for (bool ri : {false, true}) {
    DlpnoMp2Options opts;
    if (ri) opts.integrals = {true, {"cc-pvdz/C"}};
    apply_pno_preset(opts, PnoPreset::normal);
    opts.t_cut_do_ij = 1e-5;
    opts.t_cut_pre = 1e-6;
    double energy = 0;
    for (int workers : {1, 2, 4}) {
      AoIntegrals parallel(mol, {"sto-3g"}, workers);
      bool fitted = false;
      const auto result = run_dlpno_mp2(parallel, ref, opts, [&](const ProgressEvent& event) {
        if (std::holds_alternative<FitMetric>(event)) fitted = true;
      });
      check(result.converged && fitted == ri, "local convergence and integral independence");
      if (workers == 1) energy = *result.corrected_energy;
      check(std::abs(energy - *result.corrected_energy) < 1e-10, "thread reproducibility");
      const auto& d = result.domains;
      if (distant)
        check(d.distant == 16 && d.strong == 20 && d.dipole_energy < 0 && d.max_paos == 7 &&
              std::abs(energy - result.energy - d.dipole_energy - result.pno_correction) < 1e-12,
              "distant dimer pairs");
    }
  }
}

}  // namespace

// Runs the fixed stage-one water geometry and additional systems in bohr.
int main() {
  const double x = 1.429936713982118, y = 1.1071752995432071;
  Molecule mol{{{8, 0, 0, 0}, {1, x, y, 0}, {1, -x, y, 0}}};
  metric_failures();
  packed_panels();
  near_dependent_metrics();
  grid(AoIntegrals({{{8, 0, 0, 0}}}, {"6-31g*"}));
  reference(mol, {"cc-pvdz", 84, 30, 142.05585774433717, 0.8359057008004771,
                  -0.201593839800423, -0.203933000760199});
  reference(mol, {"aug-cc-pvdz", 118, 40, 451.60887855874034, 0.8601674764487367,
                  -0.219311599216990, -0.221802995934253});
  reference(mol, {"def2-svp", 76, 28, 186.14996606403594, 0.833436130329873,
                  -0.200998933687058, -0.203459944853767});
  reference(mol, {"cc-pvdz", 93, 33, 244.08925929795248, 0.8359181339313716,
                  -0.20159638643203015, -0.20393553749884402}, true);
  cc_spaces(mol);
  local_system({{{1, 0, 0, 0}, {1, 0, 0, 1.4}}});
  const double a = 1.19;
  local_system({{{6, 0, 0, 0}, {1, a, a, a}, {1, a, -a, -a}, {1, -a, a, -a}, {1, -a, -a, a}}});
  local_system({{{6, 0, 0, -1.455}, {6, 0, 0, 1.455}, {1, 1.94, 0, -2.14},
                 {1, -0.97, 1.68, -2.14}, {1, -0.97, -1.68, -2.14}, {1, -1.94, 0, 2.14},
                 {1, 0.97, 1.68, 2.14}, {1, 0.97, -1.68, 2.14}}});
  local_system(mol);
  const auto monomer = mol.atoms;
  for (auto atom : monomer) {
    atom.z += 38;
    mol.atoms.push_back(atom);
  }
  local_system(mol, true);
}
