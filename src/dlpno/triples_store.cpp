// Pass-local workspace planning and variable-length triples scratch blocks.
#include "common/workspace.hpp"
#include "integrals/ri_tiles.hpp"
#include "triples.hpp"

namespace tscf::detail {

TripleStore::TripleStore(const DlpnoCcsdOptions& o, size_t bytes, bool spill_t)
    : layout_(o.volume_bytes), generations_(o.volume_bytes),
      chunk_(std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double) * sizeof(double)) {
  if (!chunk_) throw std::invalid_argument("Invalid triples volume limit");
  if (bytes) {
    directory_ = std::make_unique<ScratchDirectory>(o.scratch_directory, bytes);
    if (spill_t) dynamic_ = std::make_unique<ScratchVolumes>(*directory_, "amplitudes");
    volumes_ = std::make_unique<ScratchVolumes>(*directory_, "triples");
  }
}

void TripleStore::reserve(TripleBlock& block, size_t bytes, bool amplitude, bool resident) {
  block.amplitude = amplitude;
  if (resident || !volumes_ || (amplitude && !dynamic_)) return;
  while (bytes) {
    const auto count = std::min(bytes, chunk_);
    block.locations.push_back((amplitude ? generations_ : layout_).append(count));
    bytes -= count;
  }
}

void TripleStore::put(TripleBlock& block, Matrix data) {
  if (block.locations.empty()) {
    block.data = std::move(data);
    return;
  }
  const double* ptr = data.data();
  auto& stream = block.amplitude ? dynamic_ : volumes_;
  for (auto b : block.locations) {
    stream->write(b, 0, ptr, b.size / sizeof(double));
    ptr += b.size / sizeof(double);
  }
}

const Matrix& TripleStore::get(const TripleBlock& block, Matrix& buffer, Index rows, Index cols) {
  if (block.locations.empty()) {
    if (block.amplitude && dynamic_) ++hits_;
    return block.data;
  }
  if (block.amplitude) ++misses_;
  buffer.resize(rows, cols);
  double* ptr = buffer.data();
  auto& stream = block.amplitude ? dynamic_ : volumes_;
  for (auto b : block.locations) {
    stream->read(b, ptr);
    ptr += b.size / sizeof(double);
  }
  return buffer;
}

void TripleStore::report(DlpnoTriplesTiming& timing) const {
  if (!volumes_) return;
  const auto record = [&](DlpnoStorageStats& stats, const ScratchIo& io) {
    stats.disk = true;
    stats.read = io.bytes_read;
    stats.written = io.bytes_written;
    stats.seconds = io.seconds;
    timing.io_seconds += io.seconds;
    timing.bytes_read = checked_sum(timing.bytes_read, io.bytes_read);
    timing.bytes_written = checked_sum(timing.bytes_written, io.bytes_written);
  };
  timing.volumes += layout_.volume_sizes().size() + generations_.volume_sizes().size();
  record(timing.numerators, volumes_->io());
  if (dynamic_) {
    record(timing.amplitudes, dynamic_->io());
    timing.amplitudes.hits = hits_;
    timing.amplitudes.misses = misses_;
  }
}

size_t integral_bytes(size_t rank, size_t neighbors, size_t width) {
  const auto prefix = checked_product(3, checked_sum(neighbors, rank));
  return matrix_bytes(checked_product(3, width), checked_sum(prefix, checked_product(rank, rank)));
}

TriplesPlan plan_triples(const AoIntegrals& ao, const DlpnoCcsdOptions& o,
                         const std::vector<Triple>& triples, size_t base, CorrelationIntegrals& fit,
                         bool coupled, size_t domains) {
  size_t r = 0, n = 0, aux = 0, persistent = 0, active = 0, paos = 0;
  const size_t a = ao.overlap().rows();
  const Triple* largest = nullptr;
  for (const auto& p : triples) {
    const size_t rank = p.energies.size();
    if (!rank) continue;
    ++active;
    paos = std::max(paos, p.paos.size());
    r = std::max(r, rank);
    n = std::max(n, p.neighbors.size());
    const auto rows = fit.select(p.fit);
    if (rows > aux) {
      largest = &p;
      aux = rows;
    }
    if (coupled)
      persistent = checked_sum(persistent,
                               checked_product(4, matrix_bytes(rank, checked_product(rank, rank))));
  }
  if (!active || !domains) throw std::invalid_argument("No active TNO spaces");
  if (largest) fit.select(largest->fit);
  const auto cube = matrix_bytes(r, checked_product(r, r));
  const auto chunk = std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double);
  if (!chunk) throw std::invalid_argument("Invalid triples volume limit");
  TriplesPlan plan{};
  plan.persistent = persistent;
  const auto mode = o.storage_mode();
  // Each tier moves two equal-sized cubes per triple. Independent passes
  // have no persistent state, even for explicitly disk-backed jobs.
  for (int tier = 0; tier <= (coupled ? 2 : 0); ++tier) {
    if (coupled && mode == DlpnoStorageMode::disk && tier != 2) continue;
    if (tier && mode == DlpnoStorageMode::memory) break;
    plan.disk_bytes = checked_product(tier, persistent / 2);
    plan.spill_t = tier == 2;
    size_t fixed = checked_sum(base, persistent - plan.disk_bytes);
    if (coupled) fixed = checked_sum(fixed, checked_product(768, triples.size()));
    if (coupled)
      for (const auto& p : triples)
        fixed = checked_sum(fixed, array_bytes<TripleNeighbor>(checked_product(3, p.neighbors.size())));
    if (tier) fixed = checked_sum(fixed, checked_product(128, plan.disk_bytes / sizeof(double) / chunk));
    plan.workers = std::min<size_t>(ao.threads(), active);
    plan.metric_batch = std::min<size_t>(plan.workers, domains);
    plan.tile = r;
    plan.ri_rows = 1;
    // A single pair of panels fits the existing 12-square worker allowance.
    // Reserve additional rows only from slack after all fixed costs fit.
    const auto panel = matrix_bytes(3 + paos, paos + r);
    for (;;) {
      const size_t tile = plan.tile;
      const auto transform =
          aux ? matrix_bytes(aux, checked_sum(checked_product(3, n + r),
                                          checked_sum(triangular_size(r), 6 * r)))
              : ovov_workspace_bytes(ao, 3, r, tile, 1);
      const auto packed = matrix_bytes(n, checked_product(r, r));
      // W and V survive across tiles. Projection scratch and the AO
      // transform overlap only when keeping all three projected panels.
      const auto common = checked_sum(checked_product(12, matrix_bytes(a, a)),
                                     checked_product(2, cube));
      const auto integrals = integral_bytes(r, n, aux ? r : tile);
      const auto contraction = matrix_bytes(std::min<size_t>(tile, triples_contraction_batch),
                                            checked_sum(checked_product(2, checked_product(r, r)), n));
      auto worker = checked_sum(common, std::max(checked_sum(integrals,
          std::max(transform, checked_sum(packed, contraction))), coupled ? cube : 0));
      if (coupled) worker = std::max(worker, checked_sum(checked_product(8, cube), matrix_bytes(a, a)));
      // While factoring, the contraction workspace is idle except for RI
      // panels kept across batches. fit_bytes includes one eigensolver.
      const auto idle = checked_product(plan.workers, worker - std::min(worker, panel));
      const auto solvers = checked_product(plan.metric_batch - 1, metric_scratch_bytes(aux));
      const auto payload = checked_sum(checked_product(plan.workers, worker),
                                      checked_product(plan.metric_batch, matrix_bytes(aux, aux)));
      plan.bytes = checked_sum(fixed, checked_sum(fit.fit_bytes(plan.workers),
          checked_sum(payload, solvers - std::min(solvers, idle))));
      if (plan.bytes <= o.mp2.memory_bytes) {
        if (aux) {
          const auto spare = (o.mp2.memory_bytes - plan.bytes) / plan.workers;
          plan.ri_rows += std::min<size_t>(3, spare / panel);
          plan.bytes += checked_product(plan.workers * (plan.ri_rows - 1), panel);
        }
        const auto extra = checked_product(plan.workers, checked_product(3, packed));
        plan.reuse = tile < r && extra <= o.mp2.memory_bytes - plan.bytes;
        if (plan.reuse) plan.bytes += extra;
        if (!aux) {
          plan.eri_bytes = eri_cache_bytes(a, o.mp2.memory_bytes - plan.bytes);
          plan.bytes += plan.eri_bytes;
        }
        if (tier) {
          // Tier 2 caches both Jacobi generations. Tier 1 already has
          // resident amplitudes and can keep some immutable W/V pairs.
          plan.hot_bytes = std::min(persistent / 2, o.mp2.memory_bytes - plan.bytes);
          plan.bytes += plan.hot_bytes;
        }
        if (aux) {
          // Additional domains only retain their factor. Their solvers and
          // contractions reuse the fixed team rather than allocating workers.
          const auto square = matrix_bytes(aux, aux);
          const auto extra_domains = std::min(std::min(domains, active) - plan.metric_batch,
                                              (o.mp2.memory_bytes - plan.bytes) / square);
          plan.metric_batch += extra_domains;
          plan.bytes += extra_domains * square;
        }
        if (coupled) {
          const auto buffers = checked_sum(checked_product(8, cube), matrix_bytes(a, a));
          plan.iteration_bytes = checked_sum(checked_sum(fixed, plan.hot_bytes),
                                             checked_product(plan.workers, buffers));
        }
        return plan;
      }
      if (!aux && tile > 1) plan.tile = (tile + 1) / 2;
      else break;
    }
  }
  insufficient_memory("Local triples", ao.threads(), o.mp2.memory_bytes, plan.bytes,
                      plan.disk_bytes ? "disk" : "memory", "TNO integrals and triples cubes");
}

}  // namespace tscf::detail
