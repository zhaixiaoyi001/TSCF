// Supplies conventional or fitted MO integral blocks to correlation methods.
#include "common/workspace.hpp"
#include "common/step.hpp"
#include "tscf/correlation_integrals.hpp"
#include "ri_integrals.hpp"
#include "ri_tiles.hpp"
#include "ao2mo.hpp"
#include "common/array_size.hpp"
#include "runtime/execution.hpp"

namespace tscf {
using Eigen::Index;

CorrelationIntegrals::CorrelationIntegrals(const AoIntegrals& ao,
    const CorrelationIntegralOptions& options, const ProgressCallback& progress) : ao_(ao) {
  auto names = resolve_auxiliary_basis(ao.molecule(), options);
  if (options.ri)
    fit_ = std::make_unique<detail::RiIntegrals>(ao, names, options.metric_cutoff, progress);
}

CorrelationIntegrals::~CorrelationIntegrals() = default;

void CorrelationIntegrals::cache_ao(int workers, size_t available, DlpnoTiming& timing) {
  DlpnoMp2Options options;
  options.storage = DlpnoStorageMode::memory;
  cache_ao(workers, available, timing, options, false);
}

void CorrelationIntegrals::cache_ao(int workers, size_t available, DlpnoTiming& timing,
                                    const DlpnoMp2Options& options, bool triples,
                                    const ProgressCallback& progress, size_t retained) {
  using namespace detail;
  if (!fit_) return;
  validate_threads(workers);
  fit_->detailed_profile = options.detailed_profile;
  if (options.volume_bytes < sizeof(double)) throw std::invalid_argument("Invalid AO volume limit");
  const auto q = select(), pairs = triangular_size(ao_.overlap().rows());
  const auto metric_bytes = matrix_bytes(q, q);
  release_ao();
  fit_->full_metric.resize(0, 0);
  fit_->packed_rows = std::make_unique<PackedRows>();
  auto& rows = *fit_->packed_rows;
  rows.root = options.scratch_directory;
  rows.volume = options.volume_bytes / sizeof(double) * sizeof(double);
  rows.row = array_bytes<double>(pairs);
  rows.stats.logical = matrix_bytes(q, pairs);
  rows.stats.automatic = options.storage == DlpnoStorageMode::automatic;
  // Reserve for the worst-case single-row index, including LRU nodes.
  rows.metadata = checked_product(q, 2 * sizeof(PackedRows::Block) + 96);
  const auto fixed = checked_sum(rows.metadata, checked_sum(metric_bytes, fit_->shell_bytes()));
  const auto required = checked_sum(fixed, options.storage == DlpnoStorageMode::memory ?
                                            rows.stats.logical : rows.row);
  if (required > available)
    insufficient_memory("DLPNO-MP2", workers, available, required,
                        options.storage == DlpnoStorageMode::memory ? "memory" : "disk",
                        "Coulomb metric and RI cache");
  const auto target = std::min(scratch_io_block_bytes, (available - fixed) / 16);
  const auto limit = std::max<size_t>(1, target / rows.row);
  // Keep the original shell order within each atom. A large shell may
  // span more than one row block, and a row may span several files.
  rows.offsets.push_back(0);
  for (Index atom = 0; atom < Index(ao_.molecule().atoms.size()); ++atom)
    rows.offsets.push_back(checked_sum(rows.offsets.back(), select({atom})));
  select();
  const bool disk = options.storage == DlpnoStorageMode::disk || rows.stats.logical > available - fixed;
  // A projected atom may need roughly twice the packed AO storage.
  const bool segmented = triples && rows.stats.logical > (available - fixed) / 4;
  const auto& shells = fit_->shell_offsets();
  size_t widest = 1;
  for (size_t i = 1; i < shells.size(); ++i)
    widest = std::max(widest, size_t(shells[i] - shells[i - 1]));
  // File blocks are a read-cache policy. Generate across atoms so that
  // Libint sees multiple complete shells per worker even for very wide rows.
  // Segmented RAM can hold a whole atom without any additional staging.
  rows.partition(segmented && !disk ? q : limit);
  if (rows.index.size() != q) throw std::logic_error("Incomplete auxiliary atom map");
  const auto average = 1 + (q - 1) / fit_->shell_count();
  const auto panel = std::min((available - fixed) / rows.row,
      std::max({limit, widest, checked_product(average, 2 * size_t(workers))}));
  const auto memory = checked_sum(retained, fixed);
  const auto scratch = disk ? rows.stats.logical : 0;
  Step metric_step(progress, "RI Coulomb metric", memory);
  fit_->full_metric = metric(workers);
  timing.cache_metric_seconds = metric_step.finish();
  const auto block_bytes = checked_product(rows.row, std::min(panel, q));
  const auto peak = checked_sum(memory, disk ? block_bytes : rows.stats.logical);
  Step cache(progress, "RI AO three-center cache", peak, scratch);
  size_t batch = 0;
  if (disk) {
    rows.open();
    for (size_t first = 0; first < q;) {
      const auto end = PackedRows::panel_end(shells, first, panel);
      Step block_step(progress, "RI cache rows " + std::to_string(first + 1) +
                      " to " + std::to_string(end), peak, scratch);
      const auto data = fit_->packed_range(0, pairs, workers, first, end - first);
      rows.generated_panel(first, end, shells);
      rows.write({first, end - first, {}, {}}, data.data());
      block_step.finish();
      first = end;
    }
  } else if (!segmented) {
    fit_->packed_ao = fit_->packed(0, pairs, workers);
    rows.generated_panel(0, q, shells);
  } else {
    for (auto& block : rows.blocks) {
      Step block_step(progress, "RI cache batch " + std::to_string(++batch) +
                      " / " + std::to_string(rows.blocks.size()), peak, scratch);
      block.data = fit_->packed_range(0, pairs, workers, block.first, block.count);
      rows.generated_panel(block.first, block.first + block.count, shells);
      block_step.finish();
    }
    rows.used = rows.stats.logical;
  }
  timing.cache_three_center_seconds = cache.finish();
  timing.cache_bytes = cache_bytes();
  timing.ao = ao_stats();
}

bool CorrelationIntegrals::shrink_ao(const ProgressCallback& progress, size_t live_bytes) {
  if (!fit_ || !fit_->packed_rows) return false;
  auto& rows = *fit_->packed_rows;
  if (rows.volumes) {
    const auto minimum = detail::checked_product(rows.row, rows.stats.block_rows);
    if (rows.capacity <= minimum) {
      if (rows.stats.block_rows == 1) return false;
      rows.partition((rows.stats.block_rows + 1) / 2);
      rows.capacity = detail::checked_product(rows.row, rows.stats.block_rows);
      return true;
    }
    rows.capacity = minimum;
    while (rows.used > minimum) rows.evict(rows.lru.back());
    return true;
  }
  if (!rows.stats.automatic) return false;
  detail::Step migration(progress, "RI AO cache migration to disk",
                         std::max(live_bytes, cache_bytes()), rows.stats.logical);
  rows.open();
  for (auto& block : rows.blocks) {
    rows.write(block, fit_->packed_ao.size() ? fit_->packed_ao.row(block.first).data()
                                            : block.data.data());
    block.data.resize(0, 0);
  }
  rows.used = 0;
  fit_->packed_ao.resize(0, 0);
  migration.finish();
  return true;
}

size_t CorrelationIntegrals::grow_ao(size_t surplus) {
  if (!fit_ || !fit_->packed_rows || !fit_->packed_rows->volumes) return 0;
  auto& rows = *fit_->packed_rows;
  const auto extra = std::min(surplus, rows.stats.logical - rows.capacity);
  rows.capacity += extra;
  const auto target = std::min(rows.capacity, detail::scratch_io_block_bytes) / rows.row;
  if (target > rows.stats.block_rows && rows.blocks.size() > rows.atoms.size() - 1)
    rows.partition(target);
  return extra;
}

size_t CorrelationIntegrals::migrated_ao_cache_bytes() const {
  if (!fit_) return 0;
  if (!fit_->packed_rows || !fit_->packed_rows->stats.automatic || fit_->packed_rows->volumes)
    return cache_bytes();
  const auto& rows = *fit_->packed_rows;
  return detail::checked_sum(detail::array_bytes<double>(fit_->full_metric.size()),
      detail::checked_sum(rows.metadata, detail::checked_product(rows.row, rows.stats.block_rows)));
}

size_t CorrelationIntegrals::minimum_ao_cache_bytes() const {
  if (!fit_ || !fit_->packed_rows) return cache_bytes();
  const auto& rows = *fit_->packed_rows;
  if (!rows.volumes && !rows.stats.automatic) return cache_bytes();
  return detail::checked_sum(detail::array_bytes<double>(fit_->full_metric.size()),
                             detail::checked_sum(rows.metadata, rows.row));
}

DlpnoStorageStats CorrelationIntegrals::ao_stats() const {
  if (!fit_ || !fit_->packed_rows) return {};
  const auto& rows = *fit_->packed_rows;
  auto stats = rows.stats;
  stats.resident = rows.used + detail::array_bytes<double>(fit_->packed_ao.size());
  if (rows.volumes) {
    const auto& io = rows.volumes->io();
    stats.read = io.bytes_read;
    stats.written = io.bytes_written;
    stats.seconds = io.seconds;
  }
  return stats;
}

size_t CorrelationIntegrals::atom_bytes(Index atom) const {
  if (!fit_ || !fit_->packed_rows || fit_->packed_rows->volumes || fit_->packed_ao.size()) return 0;
  const auto& rows = *fit_->packed_rows;
  size_t bytes = 0;
  for (size_t i = rows.atoms.at(atom); i < rows.atoms.at(atom + 1); ++i)
    bytes = detail::checked_sum(bytes, detail::array_bytes<double>(rows.blocks[i].data.size()));
  return bytes;
}

void CorrelationIntegrals::release_atom(Index atom) {
  if (fit_ && fit_->packed_rows) fit_->packed_rows->release(atom);
}

void CorrelationIntegrals::release_ao() {
  if (!fit_) return;
  fit_->packed_ao.resize(0, 0);
  fit_->packed_rows.reset();
}

std::size_t CorrelationIntegrals::cache_bytes() const {
  if (!fit_) return 0;
  const auto dense = detail::array_bytes<double>(detail::checked_sum(
                    fit_->packed_ao.size(), fit_->full_metric.size()));
  if (!fit_->packed_rows) return dense;
  const auto& rows = *fit_->packed_rows;
  return detail::checked_sum(detail::checked_sum(dense, rows.metadata),
                             rows.volumes ? rows.capacity : rows.used);
}

Matrix CorrelationIntegrals::take_factor() {
  if (!fit_ || !fit_->inverse_root().size()) throw std::logic_error("Missing RI factor");
  return fit_->take_factor();
}

std::size_t CorrelationIntegrals::select(const std::vector<Index>& atoms) {
  if (fit_) return fit_->select(atoms);
  if (!atoms.empty()) throw std::invalid_argument("Fitting atoms require RI");
  return 0;
}

std::size_t CorrelationIntegrals::shell_count() const {
  return fit_ ? fit_->shell_count() : 0;
}

std::size_t CorrelationIntegrals::fit_bytes(int workers) const {
  return fit_ ? fit_->fit_bytes(workers) : 0;
}

Matrix CorrelationIntegrals::metric(int workers) const {
  if (!fit_) throw std::logic_error("Coulomb metric requires RI");
  return fit_->metric(workers);
}

FitMetric CorrelationIntegrals::factor(int workers, const ProgressCallback& progress) {
  return fit_ ? fit_->factor(workers, progress) : FitMetric{};
}

Matrix CorrelationIntegrals::three_center(const Matrix& occ, const Matrix& virt, int workers) const {
  if (!fit_) throw std::invalid_argument("Missing auxiliary basis");
  return fit_->three_center(occ, virt, workers);
}

Matrix CorrelationIntegrals::factors(const Matrix& occ, const Matrix& virt, int workers) const {
  if (!fit_ || !fit_->inverse_root().size()) throw std::logic_error("RI metric has not been factored");
  return fit_->inverse_root() * three_center(occ, virt, workers);
}

Matrix CorrelationIntegrals::whiten(const Eigen::Ref<const Matrix>& raw) const {
  if (!fit_ || !fit_->inverse_root().size() || fit_->inverse_root().cols() != raw.rows())
    throw std::invalid_argument("Missing or incompatible RI metric factor");
  return fit_->inverse_root() * raw;
}

std::vector<double> CorrelationIntegrals::ovov(const Matrix& occ, const Matrix& virt,
    Index first, Index width, int workers, const Matrix* cached) const {
  detail::validate_threads(workers);
  if (!fit_) return transform_ovov(ao_, occ, virt, first, width);
  const Index n = occ.cols(), v = virt.cols();
  if (occ.rows() != ao_.overlap().rows() || virt.rows() != occ.rows() || n == 0 ||
      first < 0 || width <= 0 || first > v - width || !fit_->inverse_root().size() ||
      (cached && (cached->cols() != n * v || cached->rows() != fit_->inverse_root().rows())))
    throw std::invalid_argument("Invalid RI OVOV batch or factor dimensions");
  if (!cached) return detail::RiTiles(*this, occ, virt, workers, width).ovov(first);
  std::vector<double> out(detail::checked_product(n * v, n * width));
  Eigen::Map<Matrix> k(out.data(), n * v, n * width);
  for (Index j = 0; j < n; ++j)
    k.middleCols(j * width, width).noalias() =
        cached->transpose() * cached->middleCols(j * v + first, width);
  return out;
}

std::vector<Matrix> CorrelationIntegrals::pair_blocks(const Matrix& occ, const Matrix& virt,
    const std::vector<Pair>& requests, int workers, Index tile_width, size_t cache_bytes) const {
  detail::validate_threads(workers);
  const Index n = occ.cols(), v = virt.cols(), a = ao_.overlap().rows();
  if (tile_width == 0) tile_width = v;
  if (!v || tile_width < 1 || occ.rows() != a || virt.rows() != a || !occ.allFinite() || !virt.allFinite())
    throw std::invalid_argument("Invalid local integral coefficients");
  std::vector<Matrix> result(requests.size());
  if (requests.empty()) return result;
  std::vector<Index> slot(n, -1), columns;
  const auto include = [&](Index i) {
    if (slot[i] < 0) {
      slot[i] = columns.size();
      columns.push_back(i);
    }
  };
  for (const auto& [i, j] : requests) {
    if (i < 0 || j < 0 || i >= n || j >= n) throw std::invalid_argument("Invalid occupied pair");
    if (fit_) include(i);
    include(j);
  }
  Matrix selected(a, columns.size());
  for (Index c = 0; c < selected.cols(); ++c) selected.col(c) = occ.col(columns[c]);
  for (auto& k : result) k.resize(v, v);
  if (fit_) {
    // Each off-diagonal tile pair supplies both occupied orientations.
    detail::RiTiles tiles(*this, selected, virt, workers, tile_width, cache_bytes,
                          fit_->inverse_root().rows());
    for (Index b = 0; b < v; b += tile_width) {
      const Index nb = std::min(tile_width, v - b);
      tiles.visit(b, false, [&](Index u, Index nu, const Matrix& left, const Matrix& right) {
        detail::parallel_ranges(requests.size(), workers, [&](auto first, auto end, int) {
          for (auto k = first; k < end; ++k) {
            const auto [i, j] = requests[k];
            result[k].block(u, b, nu, nb).noalias() =
                left.middleCols(slot[i] * nu, nu).transpose() * right.middleCols(slot[j] * nb, nb);
            if (u == b) continue;
            if (i == j)
              result[k].block(b, u, nb, nu) = result[k].block(u, b, nu, nb).transpose();
            else
              result[k].block(b, u, nb, nu).noalias() =
                  right.middleCols(slot[i] * nb, nb).transpose() * left.middleCols(slot[j] * nu, nu);
          }
        });
      });
    }
    return result;
  }

  detail::AoPairSource source(ao_);
  source.cache_quartets(cache_bytes, workers);
  const auto& pairs = source.ao_pairs();
  std::vector<std::vector<size_t>> by_ket(columns.size());
  for (size_t k = 0; k < requests.size(); ++k) by_ket[slot[requests[k].second]].push_back(k);
  // Each ket column feeds only its requested bra orbitals. Writing distinct
  // output columns avoids reductions and any four-index global tensor.
  for (Index b = 0; b < v; b += tile_width) {
    const Index width = std::min(tile_width, v - b);
    const Matrix half = source.half_transform(selected, virt.middleCols(b, width), workers);
    detail::parallel_ranges(half.cols(), workers, [&](Index first, Index end, int) {
      Matrix triangle(a, a);
      for (Index jb = first; jb < end; ++jb) {
        for (size_t k = 0; k < pairs.size(); ++k)
          triangle(pairs[k].first, pairs[k].second) = half(k, jb);
        for (const auto k : by_ket[jb / width]) {
          const auto [i, j] = requests[k];
          const Index col = b + jb % width;
          // For i == j each worker owns a lower column and the matching
          // upper row. The diagonal belongs only to the column.
          const Index start = i == j ? col : 0;
          result[k].col(col).tail(v - start) =
              detail::transform_ao_pair(triangle, occ.col(i), virt.rightCols(v - start)).transpose();
          if (i == j && col + 1 < v)
            result[k].row(col).tail(v - col - 1) = result[k].col(col).tail(v - col - 1).transpose();
        }
      }
    });
  }
  return result;
}

}  // namespace tscf
