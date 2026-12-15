// Pass-local workspace planning and variable-length triples scratch blocks.
#include "triples.hpp"

namespace tscf::detail {

TripleStore::TripleStore(const DlpnoCcsdOptions& o, size_t bytes)
    : layout_(o.volume_bytes),
      chunk_(std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double) * sizeof(double)) {
  if (bytes) {
    directory_ = std::make_unique<ScratchDirectory>(o.scratch_directory, bytes);
    volumes_ = std::make_unique<ScratchVolumes>(*directory_, "triples");
  }
}

void TripleStore::reserve(TripleBlock& block, size_t bytes) {
  if (!volumes_) return;
  while (bytes) {
    const auto count = std::min(bytes, chunk_);
    block.locations.push_back(layout_.append(count));
    bytes -= count;
  }
}

void TripleStore::put(TripleBlock& block, Matrix data) {
  if (!volumes_) {
    block.data = std::move(data);
    return;
  }
  const double* ptr = data.data();
  std::lock_guard<std::mutex> lock(io_);
  for (auto b : block.locations) {
    volumes_->write(b, 0, ptr, b.size / sizeof(double));
    ptr += b.size / sizeof(double);
  }
}

const Matrix& TripleStore::get(const TripleBlock& block, Matrix& buffer, Index rows, Index cols) {
  if (!volumes_) return block.data;
  buffer.resize(rows, cols);
  double* ptr = buffer.data();
  std::lock_guard<std::mutex> lock(io_);
  for (auto b : block.locations) {
    volumes_->read(b, ptr);
    ptr += b.size / sizeof(double);
  }
  return buffer;
}

void TripleStore::report(DlpnoTriplesTiming& timing) const {
  if (!volumes_) return;
  const auto& io = volumes_->io();
  timing.volumes += layout_.volume_sizes().size();
  timing.io_seconds += io.seconds;
  timing.bytes_read += io.bytes_read;
  timing.bytes_written += io.bytes_written;
}

size_t integral_bytes(size_t rank, size_t neighbors, size_t width) {
  return matrix_bytes(checked_product(3, width), checked_product(3 + rank, neighbors + rank));
}

TriplesPlan plan_triples(const AoIntegrals& ao, const DlpnoCcsdOptions& o,
                         const std::vector<Triple>& triples, size_t base, CorrelationIntegrals& fit,
                         bool coupled) {
  size_t r = 0, n = 0, aux = 0, persistent = 0, integrals = 0;
  const size_t a = ao.overlap().rows();
  const Triple* largest = nullptr;
  for (const auto& p : triples) {
    const size_t rank = p.energies.size();
    if (!rank) continue;
    r = std::max(r, rank);
    n = std::max(n, p.neighbors.size());
    const auto rows = fit.select(p.fit);
    if (rows > aux) {
      largest = &p;
      aux = rows;
    }
    integrals = checked_sum(integrals, integral_bytes(rank, p.neighbors.size(), rank));
    if (coupled)
      persistent = checked_sum(persistent,
                               checked_product(4, matrix_bytes(rank, checked_product(rank, rank))));
  }
  if (largest) fit.select(largest->fit);
  const auto cube = matrix_bytes(r, checked_product(r, r));
  const auto payload = checked_sum(persistent, integrals);
  const auto chunk = std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double);
  TriplesPlan plan{};
  for (bool disk : {false, true}) {
    if (!disk && o.force_disk) continue;
    plan.disk_bytes = disk ? payload : 0;
    plan.workers = std::min<size_t>(ao.threads(), triples.size());
    plan.tile = r;
    for (;;) {
      const size_t tile = plan.tile;
      size_t fixed = checked_sum(base, disk ? 0 : persistent);
      // Account for the block descriptors, volume map, and split I/O ranges.
      size_t blocks = 0;
      for (const auto& p : triples)
        if (p.energies.size()) blocks = checked_sum(blocks, 4 + (p.energies.size() + tile - 1) / tile);
      fixed = checked_sum(fixed, checked_product(192, blocks));
      if (disk) fixed = checked_sum(fixed, checked_product(128, payload / sizeof(double) / chunk));
      const auto transform =
          aux ? matrix_bytes(aux, checked_sum(checked_product(3 + r, n + r), 6 * r))
              : ovov_workspace_bytes(ao, 3, r, tile, 1);
      // Include both the packed doubles and the largest local contraction.
      // Projecting three axes simultaneously requires at most two temporaries.
      const auto packed = matrix_bytes(n, checked_product(r, r));
      auto worker = checked_sum(checked_product(12, matrix_bytes(a, a)),
                                integral_bytes(r, n, disk ? tile : r));
      worker =
          checked_sum(worker, std::max(transform, checked_sum(packed, checked_product(3, cube))));
      if (coupled)
        worker = std::max(worker, checked_sum(checked_product(8, cube), matrix_bytes(a, a)));
      plan.bytes = checked_sum(
          fixed, checked_sum(fit.fit_bytes(plan.workers), checked_product(plan.workers, worker)));
      // A dispatch batch holds at most one independent metric per worker.
      if (aux) {
        plan.bytes = checked_sum(plan.bytes, checked_product(plan.workers,
            matrix_bytes(aux, aux)));
        if (plan.bytes > o.mp2.memory_bytes)
          throw std::runtime_error("RI local triples require " + std::to_string(plan.bytes) +
                                   " bytes, available " + std::to_string(o.mp2.memory_bytes));
      }
      if (plan.bytes <= o.mp2.memory_bytes) return plan;
      if (tile > 1)
        plan.tile = (tile + 1) / 2;
      else if (plan.workers > 1) {
        --plan.workers;
        plan.tile = r;
      } else
        break;
    }
  }
  throw std::runtime_error("Local triples require at least " + std::to_string(plan.bytes) +
                           " workspace bytes");
}

}  // namespace tscf::detail
