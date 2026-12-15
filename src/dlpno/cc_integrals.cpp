// Static integrals for the T1-transformed local equations. An exact row is
// (mu nu|xy) times the symmetric AO product on the other leg. An RI row
// uses the same whitened factor on both legs. Neither requires a vvvv array.
#include "cc.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"
#include "tscf/correlation_integrals.hpp"

#include <algorithm>
#include <stdexcept>

namespace tscf::detail {

PairGraph::PairGraph(const DlpnoMp2Result& mp2)
    : pairs(mp2.cc_pairs), slots(triangular_size(mp2.occupied_fock.rows()), pairs.size()),
      overlaps(pairs.size()) {
  for (const auto& p : pairs) slots[pair_slot(p.i, p.j)] = p.id;
}

const Pair* PairGraph::find(Index i, Index j) const {
  const auto id = slots[pair_slot(i, j)];
  return id == pairs.size() ? nullptr : &pairs[id];
}

namespace {

// Enumerates exactly the retained kl edges within the common neighborhood.
// This includes all diagonal and triangle edges used by the singles terms.
template<class Visit>
void edges(const PairGraph& graph, const Pair& p, Visit visit) {
  for (auto k : p.neighbors)
    for (auto l : p.neighbors)
      if (k <= l)
        if (auto q = graph.find(k, l)) visit(*q);
}

// Estimates simultaneously live numerical payloads, including a private
// factor read buffer on disk. Limit the tile first and then the worker team.
bool plan(const AoIntegrals& ao, const DlpnoCcsdOptions& o, const PairGraph& graph,
          CorrelationIntegrals& fit, bool disk, DlpnoCcsdTiming& t, size_t retained_bytes) {
  const size_t a = ao.overlap().rows(), aa = matrix_bytes(a, a);
  size_t base = checked_sum(retained_bytes, checked_product(12, aa)), packed = 0, total = 0, largest = 0;
  size_t max_m = 0, max_rows = 0, max_fit = 0, metadata = 0;
  const Pair* biggest = nullptr;
  for (const auto& p : graph.pairs) {
    const size_t r = p.energies.size(), n = p.neighbors.size(), m = n + r;
    const size_t aux = fit.select(p.fitting_atoms);
    const size_t rows = aux ? aux : triangular_size(a);
    if (aux > max_fit) {
      biggest = &p;
      max_fit = aux;
    }
    max_rows = std::max(max_rows, rows);
    max_m = std::max(max_m, m);
    const auto bytes = matrix_bytes(rows, checked_product(m, m));
    total = checked_sum(total, bytes);
    largest = std::max(largest, bytes);
    if (disk) {
      const auto chunk = std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double);
      metadata = checked_sum(metadata, checked_product(128, 1 + bytes / sizeof(double) / chunk));
    }
    // Input pair, projected amplitudes, T1-dressed intermediates, residuals,
    // AO coefficients, neighbor lists and block descriptors.
    base = checked_sum(base, checked_sum(1024, checked_product(16, matrix_bytes(m, m))));
    base = checked_sum(base, checked_product(3, matrix_bytes(a, m)));
    if (!p.weak) packed = checked_sum(packed, matrix_bytes(r, r));
    if (p.i == p.j) packed = checked_sum(packed, array_bytes<double>(r));
    edges(graph, p, [&](const Pair& q) {
      base = checked_sum(base, checked_sum(96, matrix_bytes(r, q.energies.size())));
    });
    if (!p.weak)
      for (auto k : p.neighbors)
        for (auto j : {p.j, p.i})
          base = checked_sum(base, checked_product(2, matrix_bytes(r, graph.get(j, k).energies.size())));
  }
  if (biggest) fit.select(biggest->fitting_atoms);
  const size_t h = std::min(o.diis_history, o.max_iterations);
  base = checked_sum(base, checked_product(6 + 2 * h, packed));
  base = checked_sum(base, checked_product(8, matrix_bytes(h + 1, h + 1)));
  base = checked_sum(base, disk ? metadata : total);
  const auto worker = checked_sum(checked_product(36, matrix_bytes(max_m, max_m)), disk ? largest : 0);
  t.integral_bytes = total;
  t.workers = std::min<size_t>(ao.threads(), graph.pairs.size());
  t.tile = max_m;
  for (;;) {
    const auto iteration = checked_product(t.workers, worker);
    const auto transform = biggest ?
        checked_sum(fit.fit_bytes(t.workers), checked_sum(matrix_bytes(max_rows, checked_product(max_m, a)),
            checked_product(2, matrix_bytes(max_rows, checked_product(t.tile, a))))) :
        ovov_workspace_bytes(ao, t.tile, max_m, max_m, t.workers);
    t.workspace_bytes = checked_sum(base, std::max(iteration, checked_sum(transform, disk ? largest : 0)));
    if (t.workspace_bytes <= o.mp2.memory_bytes) return true;
    if (biggest) return false;
    if (t.tile > 1) t.tile = (t.tile + 1) / 2;
    else if (t.workers > 1) --t.workers;
    else return false;
  }
}

// Contracts the leg outside the target PNO span before projecting. In
// particular, replacing a neighboring PNO by its image in p would lose
// the complementary-space part of the particle-hole interaction.
Matrix mixed_terms(const PairGraph& graph, const Pair& p, const Matrix& x,
                   const Matrix& factors, const Matrix& raw, const AoPairSource* source,
                   const Matrix& virtuals) {
  const Index n = p.neighbors.size(), m = x.cols(), r = m - n, a = x.rows();
  Index width = 0;
  for (auto j : {p.j, p.i})
    for (auto k : p.neighbors) width += 2 * graph.get(j, k).energies.size();
  Matrix cross(r, width);
  Index col = 0;
  for (auto j : {p.j, p.i}) {
    const auto i = j == p.j ? p.i : p.j;
    const Index u = std::find(p.neighbors.begin(), p.neighbors.end(), i) - p.neighbors.begin();
    for (Index k = 0; k < n; ++k) {
      const auto& q = graph.get(j, p.neighbors[k]);
      const Matrix other = virtuals * q.coefficients;
      Matrix direct = Matrix::Zero(r, a), exchange = Matrix::Zero(r, a);
      for (Index z = 0; z < factors.rows(); ++z) {
        const Eigen::Map<const Matrix> b(factors.row(z).data(), m, m);
        if (source) {
          const auto [mu, nu] = source->ao_pairs()[z];
          direct.col(nu) += b(u, k) * x.row(mu).tail(r).transpose();
          exchange.col(nu) += x(mu, k) * b.row(u).tail(r).transpose();
          if (mu != nu) {
            direct.col(mu) += b(u, k) * x.row(nu).tail(r).transpose();
            exchange.col(mu) += x(nu, k) * b.row(u).tail(r).transpose();
          }
        } else {
          const Eigen::Map<const Matrix> half(raw.row(z).data(), m, a);
          direct += b(u, k) * half.bottomRows(r);
          exchange.noalias() += b.row(u).tail(r).transpose() * half.row(k);
        }
      }
      cross.middleCols(col, other.cols()).noalias() = direct * other;
      col += other.cols();
      cross.middleCols(col, other.cols()).noalias() = exchange * other;
      col += other.cols();
    }
  }
  return cross;
}

}  // namespace

LocalStore::LocalStore(const AoIntegrals& ao, const RhfResult& ref, const DlpnoCcsdOptions& o,
                       PairGraph& graph, DlpnoCcsdResult& result, const ProgressCallback& progress,
                       size_t retained_bytes, CorrelationIntegrals* shared)
    : blocks_(graph.pairs.size()), coefficients_(graph.pairs.size()) {
  std::unique_ptr<CorrelationIntegrals> owned;
  if (!shared) owned = std::make_unique<CorrelationIntegrals>(ao, o.mp2.integrals);
  auto& fit = shared ? *shared : *owned;
  retained_bytes = checked_sum(retained_bytes, fit.cache_bytes());
  auto& t = result.timing;
  if (o.force_disk || !plan(ao, o, graph, fit, false, t, retained_bytes)) {
    if (o.mp2.integrals.ri && !o.force_disk)
      throw std::runtime_error("RI-DLPNO-CCSD requires " + std::to_string(t.workspace_bytes) +
                               " bytes, available " + std::to_string(o.mp2.memory_bytes));
    if (!plan(ao, o, graph, fit, true, t, retained_bytes))
      throw std::runtime_error("DLPNO-CCSD requires at least " + std::to_string(t.workspace_bytes) +
                               " workspace bytes");
    directory_ = std::make_unique<ScratchDirectory>(o.scratch_directory, t.integral_bytes);
    volumes_ = std::make_unique<ScratchVolumes>(*directory_, "local");
  }
  if (progress) progress(MemoryEstimate{MemoryStage::dlpno_ccsd, rhf_reference_bytes(ao, ref),
                                         t.workspace_bytes});
  const ScopedThreads team(t.workers);
  ScratchLayout layout(o.volume_bytes);
  // The preflight uses the untruncated auxiliary dimension as an upper bound.
  // Report the actual factor payload after numerical rank selection.
  t.integral_bytes = 0;
  const Index a = ref.coefficients.rows();
  const Matrix occ = ref.coefficients.middleCols(result.mp2.frozen, result.mp2.occupied_fock.rows()) *
                     result.mp2.occupied_rotation;
  const Matrix virt = ref.coefficients.rightCols(ref.coefficients.cols() - ref.occupied);
  if (!o.mp2.integrals.ri) source_ = std::make_unique<AoPairSource>(ao);
  std::multimap<std::vector<Index>, size_t> order;
  for (const auto& p : graph.pairs) {
    order.emplace(p.fitting_atoms, p.id);
    edges(graph, p, [&](const Pair& q) {
      graph.overlaps[p.id].emplace(q.id, p.coefficients.transpose() * q.coefficients);
    });
  }
  for (const auto& [atoms, id] : order) {
    const auto& p = graph.pairs[id];
    auto& b = blocks_[id];
    auto& x = coefficients_[id];
    const Index n = p.neighbors.size(), m = n + p.energies.size();
    x.resize(a, m);
    for (Index k = 0; k < n; ++k) x.col(k) = occ.col(p.neighbors[k]);
    x.rightCols(m - n).noalias() = virt * p.coefficients;
    fit.select(atoms);
    b.rows = source_ ? source_->ao_pairs().size() : fit.factor(t.workers, progress).rank;
    b.cols = m * m;
    t.integral_bytes = checked_sum(t.integral_bytes, matrix_bytes(b.rows, b.cols));
    b.factors.resize(b.rows, b.cols);
    Matrix raw;
    if (!source_) raw.resize(b.rows, m * a);
    for (Index first = 0; first < m; first += t.tile) {
      const Index count = std::min<Index>(t.tile, m - first);
      const Matrix part = x.middleCols(first, count);
      if (source_)
        b.factors.middleCols(first * m, count * m) = source_->half_transform(part, x, t.workers);
      else
        raw.middleCols(first * a, count * a) = fit.factors(part, Matrix::Identity(a, a), t.workers);
    }
    if (!source_)
      Eigen::Map<Matrix>(b.factors.data(), b.rows * m, m).noalias() =
          Eigen::Map<const Matrix>(raw.data(), b.rows * m, a) * x;
    if (!p.weak) b.cross = mixed_terms(graph, p, x, b.factors, raw, source_.get(), virt);
    if (volumes_) {
      const size_t chunk = std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double);
      for (size_t pos = 0; pos < size_t(b.factors.size()); pos += chunk) {
        const auto count = std::min(chunk, b.factors.size() - pos);
        b.locations.push_back(layout.append(array_bytes<double>(count)));
        volumes_->write(b.locations.back(), 0, b.factors.data() + pos, count);
      }
      b.factors.resize(0, 0);
    }
  }
  t.volumes = layout.volume_sizes().size();
}

const Matrix& LocalStore::factors(const Pair& p, Matrix& buffer) const {
  const auto& b = blocks_[p.id];
  if (!volumes_) return b.factors;
  buffer.resize(b.rows, b.cols);
  auto* dst = buffer.data();
  std::lock_guard<std::mutex> lock(io_);
  for (auto block : b.locations) {
    volumes_->read(block, dst);
    dst += block.size / sizeof(double);
  }
  return buffer;
}

Matrix LocalStore::bra(const Pair& p, Index row) const {
  const auto [mu, nu] = source_->ao_pairs()[row];
  const auto& x = coefficients_[p.id];
  Matrix left = x.row(mu).transpose() * x.row(nu);
  if (mu != nu) left.noalias() += x.row(nu).transpose() * x.row(mu);
  return left;
}

void LocalStore::report(DlpnoCcsdTiming& timing) const {
  if (!volumes_) return;
  const auto& stats = volumes_->io();
  timing.bytes_read = stats.bytes_read;
  timing.bytes_written = stats.bytes_written;
  timing.io_seconds = stats.seconds;
}

}  // namespace tscf::detail
