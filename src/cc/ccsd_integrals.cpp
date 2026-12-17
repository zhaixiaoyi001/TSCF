// Plans integral storage and performs the two-stage AO-to-MO
// transform for CCSD.

#include "common/workspace.hpp"
#include "ccsd_integrals.hpp"

#include "common/array_size.hpp"
#include "integrals/ao2mo.hpp"
#include "runtime/execution.hpp"

#include <libint2.hpp>

#if !LIBINT2_CONSTEXPR_STATICS
#include <libint2/statics_definition.h>
#endif

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace tscf::detail {
namespace {

constexpr std::size_t pair_tile = 16;

using Clock = std::chrono::steady_clock;

// Converts a double count to bytes with overflow checking.
std::size_t double_bytes(std::size_t count) {
  return checked_product(count, sizeof(double));
}

// Counts unique OO and OV pairs, which contain at least one occupied index.
std::size_t mixed_pair_count(std::size_t occupied, std::size_t virtuals) {
  return checked_sum(triangular_size(occupied), checked_product(occupied, virtuals));
}

// Counts stored integrals in the mixed-by-mixed triangle
// and mixed-by-VV rectangle.
std::size_t mixed_size(std::size_t mixed_pairs, std::size_t virtual_pairs) {
  return checked_sum(triangular_size(mixed_pairs), checked_product(mixed_pairs, virtual_pairs));
}

// Lists active spatial MO pairs in OO, OV, then VV storage order.
std::vector<AoPair> mo_pair_order(std::size_t occupied, std::size_t virtuals) {
  std::vector<AoPair> pairs;
  pairs.reserve(triangular_size(occupied + virtuals));
  for (std::size_t i = 0; i < occupied; ++i)
    for (std::size_t j = 0; j <= i; ++j) pairs.push_back({i, j});
  for (std::size_t i = 0; i < occupied; ++i)
    for (std::size_t a = 0; a < virtuals; ++a) pairs.push_back({i, occupied + a});
  for (std::size_t a = 0; a < virtuals; ++a)
    for (std::size_t b = 0; b <= a; ++b) pairs.push_back({occupied + a, occupied + b});
  return pairs;
}

// Groups whole rows of the virtual-pair triangle into blocks and appends disk
// locations to `layout` when supplied.
std::vector<VirtualIntegralBlock> virtual_blocks(std::size_t pairs, std::size_t block_bytes,
                                                  ScratchLayout* layout) {
  std::vector<VirtualIntegralBlock> blocks;
  for (std::size_t begin = 0; begin < pairs;) {
    const auto offset = triangular_size(begin);
    std::size_t end = begin + 1;
    while (end < pairs && double_bytes(triangular_size(end + 1) - offset) <= block_bytes)
      ++end;
    const auto bytes = double_bytes(triangular_size(end) - offset);
    blocks.push_back({begin, end, layout ? layout->append(bytes) : ScratchBlock{0, 0, bytes}});
    begin = end;
  }
  return blocks;
}

// Estimates peak scratch bytes by tracking half-transform volume releases and
// completed virtual-block writes in bra-transform order.
std::size_t disk_peak(const CcsdIntegralStorage& storage, std::size_t mixed_pairs) {
  std::size_t live_bytes = 0;
  const auto& half_sizes = storage.half_layout.volume_sizes();
  for (auto size : half_sizes) live_bytes = checked_sum(live_bytes, size);
  std::size_t peak = live_bytes;
  std::size_t next_virtual = 0;
  for (std::size_t i = 0; i < storage.half_blocks.size(); ++i) {
    const auto& half = storage.half_blocks[i];
    if (storage.disk_half && (i + 1 == storage.half_blocks.size() ||
                             half.location.volume != storage.half_blocks[i + 1].location.volume))
      live_bytes -= half_sizes[half.location.volume];
    while (storage.disk_virtuals && next_virtual < storage.virtual_blocks.size() &&
           mixed_pairs + storage.virtual_blocks[next_virtual].end <= half.end) {
      live_bytes = checked_sum(live_bytes, storage.virtual_blocks[next_virtual++].location.size);
    }
    peak = std::max(peak, live_bytes);
  }
  const auto volume_count = checked_sum(half_sizes.size(),
                                        storage.virtual_layout.volume_sizes().size());
  return checked_sum(peak, checked_product(volume_count, 4096));
}

// Sizes RAM buffers and chooses where the half transform and virtual blocks
// reside. Throws if the working set or one required disk row cannot fit.
CcsdIntegralStorage plan_storage(const libint2::BasisSet& basis, std::size_t n_mo,
                                 std::size_t occupied, int threads, std::size_t memory,
                                 CcsdIterationWorkspace iteration, std::size_t triples_workspace,
                                 CcsdStorageLimits limits, bool estimate_memory, std::size_t layout_bytes) {
  if (limits.volume_bytes > scratch_volume_bytes || limits.block_bytes == 0 ||
      limits.volume_bytes == 0)
    throw std::invalid_argument("Invalid CCSD scratch block or volume size");

  const auto pairs = ao_pair_counts(basis);
  const std::size_t n_ao = basis.nbf();
  const std::size_t p_ao = pairs.ao_pairs;
  const std::size_t p_mo = triangular_size(n_mo);
  const std::size_t p_vv = triangular_size(n_mo - occupied);
  const std::size_t p_mixed = p_mo - p_vv;
  const std::size_t half_bytes = double_bytes(checked_product(p_ao, p_mo));
  const std::size_t virtual_bytes = double_bytes(triangular_size(p_vv));

  const auto coefficient_count = checked_product(n_ao, n_mo);
  const auto mo_square = checked_product(n_mo, n_mo);
  const auto ao_square = checked_product(n_ao, n_ao);
  const auto payload = double_bytes(checked_sum(mixed_size(p_mixed, p_vv),
                                                 checked_sum(coefficient_count, mo_square)));
  const auto mixed = checked_sum(payload, array_bytes<std::size_t>(checked_sum(p_mixed, 1)));
  const auto resident = checked_sum(mixed, layout_bytes);
  const auto per_worker_transform = checked_sum(coefficient_count,
                                                 checked_product(std::min(n_mo, pair_tile), n_mo));
  const auto first_workers = std::min<std::size_t>(threads, pairs.shell_pairs);
  const auto second_workers = std::min<std::size_t>(threads, p_mo);
  const auto first_scratch = double_bytes(checked_product(first_workers, checked_sum(
      checked_product(ao_square, pairs.max_shell_pairs), per_worker_transform)));
  const auto second_scratch = double_bytes(checked_product(second_workers,
                                                           checked_sum(ao_square, per_worker_transform)));
  const auto ao_metadata = checked_sum(checked_product(p_ao, sizeof(AoPair)),
      checked_product(pairs.shell_pairs, 2 * sizeof(AoShellPair)));
  const auto transform_metadata = checked_sum(ao_metadata, checked_sum(
      array_bytes<AoPair>(p_mo), array_bytes<std::size_t>(basis.size())));
  const auto min_half_panel = double_bytes(checked_product(pairs.max_shell_pairs,
                                                           checked_sum(p_mo, 1)));
  const auto min_half_read = double_bytes(checked_sum(p_ao, p_mo));
  const auto min_resident_half = checked_sum(half_bytes, std::max(
      first_scratch, checked_sum(second_scratch, double_bytes(p_mo))));
  const auto min_disk_half = std::max(checked_sum(first_scratch, min_half_panel),
                                     checked_sum(second_scratch, min_half_read));
  const auto min_transform = checked_sum(transform_metadata,
                                          std::min(min_resident_half, min_disk_half));
  const auto iteration_work = checked_sum(iteration.serial_bytes,
      checked_product(iteration.max_workers - 1, iteration.extra_worker_bytes));
  const auto fixed = checked_sum(resident, std::max(min_transform, iteration_work));
  const auto min_virtual_block = double_bytes(p_vv);
  // (T) retains the mixed integrals and releases (vv|vv) before allocating its workspace.
  const auto minimum = std::max(checked_sum(fixed, min_virtual_block),
                                checked_sum(mixed, triples_workspace));
  if (memory < minimum)
    insufficient_memory(triples_workspace ? "CCSD(T)" : "CCSD", threads, memory, minimum, "disk",
                        "mixed integrals, virtual row and solver workspace");

  const bool disk_virtuals = virtual_bytes > memory - fixed;
  const auto available = memory - resident - (disk_virtuals ? 0 : virtual_bytes);
  const auto target = std::min(limits.block_bytes, limits.volume_bytes);
  const auto virtual_buffer = disk_virtuals
      ? std::max(min_virtual_block, std::min(target, (memory - fixed) / 3))
      : std::max(min_virtual_block, target);
  const auto half_available = available - (disk_virtuals ? virtual_buffer : 0) -
                              transform_metadata;
  const bool disk_half = min_resident_half > half_available;
  if (disk_virtuals && min_virtual_block > limits.volume_bytes)
    throw std::runtime_error("CCSD scratch volume is too small for a virtual pair row");
  if (disk_half && double_bytes(p_ao) > limits.volume_bytes)
    throw std::runtime_error("CCSD scratch volume is too small for a half-transform pair column");

  const auto second_bytes_per_pair = double_bytes(checked_sum(p_mo, disk_half ? p_ao : 0));
  const auto second_available = half_available - second_scratch - (disk_half ? 0 : half_bytes);
  auto width = std::min({p_mo, second_available / second_bytes_per_pair,
                         std::max<std::size_t>(1, target / double_bytes(p_ao))});
  std::size_t ao_panel_rows = p_ao;
  if (disk_half) {
    const auto first_available = half_available - first_scratch;
    const auto per_ao_row = first_available / pairs.max_shell_pairs / sizeof(double);
    width = std::min(width, per_ao_row - p_mo);
    const auto row_bytes = double_bytes(checked_sum(p_mo, width));
    // Stage enough rows for sizable contiguous writes to each MO-pair block.
    const auto panel_target = std::max(target, checked_product(1024 * 1024, p_mo / width));
    ao_panel_rows = std::min(p_ao, std::min(first_available,
                            std::max(min_half_panel, panel_target)) / row_bytes);
    ao_panel_rows = std::max(ao_panel_rows, pairs.max_shell_pairs);
  }

  CcsdIntegralStorage storage{disk_half, disk_virtuals, ao_panel_rows, 0, 0, 0, 0, 0.0,
                              ScratchLayout(limits.volume_bytes), ScratchLayout(limits.volume_bytes),
                              {}, {}};
  for (std::size_t begin = 0; begin < p_mo; begin += width) {
    const auto count = std::min(width, p_mo - begin);
    const auto bytes = double_bytes(checked_product(p_ao, count));
    const auto location = disk_half ? storage.half_layout.append(bytes) : ScratchBlock{0, 0, bytes};
    storage.half_blocks.push_back({begin, begin + count, location});
    if (disk_half) storage.max_half_block_bytes = std::max(bytes, storage.max_half_block_bytes);
  }
  storage.virtual_blocks = virtual_blocks(p_vv, virtual_buffer,
                                           disk_virtuals ? &storage.virtual_layout : nullptr);
  if (disk_virtuals)
    for (const auto& block : storage.virtual_blocks)
      storage.max_virtual_block_bytes = std::max(block.location.size,
                                                  storage.max_virtual_block_bytes);
  storage.iteration_workers = iteration.max_workers;
  const auto iteration_bytes = checked_sum(iteration_work, storage.max_virtual_block_bytes);
  storage.peak_disk_bytes = disk_peak(storage, p_mixed);
  // Reserve the optional ERI cache only after selecting the disk layout.
  const auto panel = disk_half ? matrix_bytes(ao_panel_rows, checked_sum(p_mo, width)) : half_bytes;
  storage.eri_bytes = eri_cache_bytes(n_ao, half_available - first_scratch - panel);
  if (estimate_memory) {
    const auto working_set = checked_sum(resident, disk_virtuals ? 0 : virtual_bytes);
    const auto ket = checked_sum(first_scratch + storage.eri_bytes,
        disk_half ? matrix_bytes(ao_panel_rows, checked_sum(p_mo, width)) : 0);
    const auto bra_workers = std::min<std::size_t>(threads, width);
    const auto bra_scratch = double_bytes(checked_product(bra_workers,
                                                          checked_sum(ao_square, per_worker_transform)));
    const auto bra = checked_sum(checked_sum(bra_scratch, matrix_bytes(width, p_mo)),
        checked_sum(storage.max_half_block_bytes, storage.max_virtual_block_bytes));
    const auto transform = checked_sum(transform_metadata,
        checked_sum(disk_half ? 0 : half_bytes, std::max(ket, bra)));
    storage.peak_workspace_bytes = checked_sum(working_set, std::max(transform, iteration_bytes));
  }
  return storage;
}

// Writes only the requested interval of the OO/OV/VV pair list. Tile
// adjacent first indices together to retain dense matrix products. The
// first index restarts at zero for OV, so never span that boundary.
void project_pairs(const Matrix& ao, const Matrix& c, const std::vector<AoPair>& pairs,
                   std::size_t first, std::size_t end, double* output) {
  // VV rows only need the prefix up to the current virtual orbital.
  const auto left = first ? pairs[first].first : 0;
  const auto right = pairs[end - 1].first + 1;
  // Mixed rows can cross the OO/OV boundary and need all occupied columns.
  const auto start = end == pairs.size() ? 0 : left;
  const Matrix projected = ao.selfadjointView<Eigen::Lower>() * c.middleCols(start, right - start);
  for (auto p = first; p < end;) {
    const auto i = pairs[p].first;
    auto low = pairs[p].second, high = low;
    auto q = p + 1;
    while (q < end && pairs[q].first >= pairs[q - 1].first && pairs[q].first < i + pair_tile) {
      low = std::min(low, pairs[q].second);
      high = std::max(high, pairs[q].second);
      ++q;
    }
    const Matrix block = projected.middleCols(i - start, pairs[q - 1].first - i + 1).transpose() *
                         c.middleCols(low, high - low + 1);
    for (; p < q; ++p) output[p] = block(pairs[p].first - i, pairs[p].second - low);
  }
}

// Produces AO-by-MO pair integrals in `half` or, if `files` is supplied,
// stages AO rows in a RAM panel and writes each MO-pair block to disk.
void transform_ket(const AoPairSource& source, const Matrix& coefficients,
                   const std::vector<AoPair>& mo_pairs, int threads,
                   const CcsdIntegralStorage& storage, std::vector<double>& half,
                   ScratchVolumes* files) {
  const auto& shells = source.shell_pairs();
  std::vector<double> panel;
  std::vector<double> packed;
  if (files) {
    panel.resize(checked_product(storage.ao_panel_rows, mo_pairs.size()));
    packed.resize(checked_product(storage.ao_panel_rows,
                                  storage.half_blocks.front().end));
  }
  for (std::size_t first = 0; first < shells.size();) {
    const auto begin = shells[first].begin;
    auto last = first;
    while (last < shells.size() &&
           shells[last].begin + shells[last].count - begin <= storage.ao_panel_rows)
      ++last;
    const auto rows = shells[last - 1].begin + shells[last - 1].count - begin;
    if (files) std::fill_n(panel.data(), rows * mo_pairs.size(), 0.0);
    auto* output = files ? panel.data() : half.data() + begin * mo_pairs.size();

    // Give each worker disjoint AO-pair rows. Disk writes follow the team join.
    parallel_do(threads, [&](int id, int team) {
      if (static_cast<std::size_t>(id) >= last - first) return;
      auto engine = source.make_engine();
      for (auto s = first + id; s < last; s += team) {
        const auto& shell = shells[s];
        const auto matrices = source.ket_matrices(shell, engine);
        for (std::size_t i = 0; i < matrices.size(); ++i) {
          auto* row = output + (shell.begin - begin + i) * mo_pairs.size();
          project_pairs(matrices[i], coefficients, mo_pairs, 0, mo_pairs.size(), row);
        }
      }
    });

    if (files) {
      for (const auto& block : storage.half_blocks) {
        const auto width = block.end - block.begin;
        for (std::size_t i = 0; i < rows; ++i)
          std::copy_n(output + i * mo_pairs.size() + block.begin, width,
                      packed.data() + i * width);
        files->write(block.location, double_bytes(begin * width), packed.data(), rows * width);
      }
    }
    first = last;
  }
}

// Reads the half transform from RAM or `files`, transforms the remaining AO
// pair, and fills the mixed and virtual blocks in `result`.
void transform_bra(const AoPairSource& source, const Matrix& coefficients,
                   const std::vector<AoPair>& mo_pairs, int threads,
                   const CcsdIntegralStorage& storage, const std::vector<double>& half,
                   ScratchVolumes* files, CcsdIntegrals& result) {
  const auto& ao_pairs = source.ao_pairs();
  std::vector<double> half_block(storage.max_half_block_bytes / sizeof(double));
  std::vector<double> virtual_block(storage.max_virtual_block_bytes / sizeof(double));
  Matrix output(storage.half_blocks.front().end, mo_pairs.size());
  const auto first_virtual_pair = mo_pairs.size() - storage.virtual_blocks.back().end;
  std::size_t next_virtual = 0;
  std::size_t virtual_offset = 0;

  for (std::size_t i = 0; i < storage.half_blocks.size(); ++i) {
    const auto& block = storage.half_blocks[i];
    const auto width = block.end - block.begin;
    const double* input = nullptr;
    std::size_t stride = 0;
    if (files) {
      files->read(block.location, half_block.data());
      input = half_block.data();
      stride = width;
      // Reclaim the half-transform volume as soon as its last block is in RAM.
      if (i + 1 == storage.half_blocks.size() ||
          block.location.volume != storage.half_blocks[i + 1].location.volume)
        files->release(block.location.volume);
    } else {
      input = half.data() + block.begin;
      stride = mo_pairs.size();
    }

    // Reconstruct an AO matrix from each half-transform column independently.
    parallel_do(threads, [&](int id, int team) {
      if (static_cast<std::size_t>(id) >= width) return;
      Matrix ao_pair(coefficients.rows(), coefficients.rows());
      for (std::size_t p = id; p < width; p += team) {
        for (std::size_t ab = 0; ab < ao_pairs.size(); ++ab)
          ao_pair(ao_pairs[ab].first, ao_pairs[ab].second) = input[ab * stride + p];
        const auto pair = block.begin + p;
        const bool mixed = pair < first_virtual_pair;
        project_pairs(ao_pair, coefficients, mo_pairs, mixed ? pair : first_virtual_pair,
                      mixed ? mo_pairs.size() : pair + 1, output.row(p).data());
      }
    });

    for (std::size_t p = block.begin; p < block.end; ++p) {
      const auto* row = output.data() + (p - block.begin) * mo_pairs.size();
      if (!storage.disk_virtuals || p < first_virtual_pair) {
        result.set_pair_row(p, row);
      } else {
        const auto count = p - first_virtual_pair + 1;
        std::copy_n(row + first_virtual_pair, count, virtual_block.data() + virtual_offset);
        virtual_offset += count;
        const auto& destination = storage.virtual_blocks[next_virtual];
        if (count == destination.end) {
          result.write_virtual_block(destination, virtual_block.data());
          ++next_virtual;
          virtual_offset = 0;
        }
      }
    }
  }
}

}  // namespace

std::size_t CcsdIntegralStorage::metadata_bytes() const {
  const auto volumes = checked_sum(half_layout.volume_sizes().capacity(),
                                   virtual_layout.volume_sizes().capacity());
  return checked_sum(array_bytes<std::size_t>(volumes),
      checked_sum(array_bytes<HalfTransformBlock>(half_blocks.capacity()),
                  array_bytes<VirtualIntegralBlock>(virtual_blocks.capacity())));
}

CcsdIntegrals::CcsdIntegrals(std::size_t occupied, std::size_t virtuals)
    : CcsdIntegrals(occupied, virtuals,
                    detail::virtual_blocks(triangular_size(virtuals), scratch_io_block_bytes, nullptr),
                    nullptr, false) {}

CcsdIntegrals::CcsdIntegrals(std::size_t occupied, std::size_t virtuals,
                             std::vector<VirtualIntegralBlock> blocks,
                             std::unique_ptr<ScratchDirectory> scratch, bool disk_virtuals)
    : occupied_(occupied), virtuals_(virtuals),
      mixed_offsets_(mixed_pair_count(occupied, virtuals) + 1),
      mixed_values_(mixed_size(mixed_offsets_.size() - 1, triangular_size(virtuals))),
      virtual_blocks_(std::move(blocks)),
      virtual_values_(disk_virtuals ? 0 : triangular_size(triangular_size(virtuals))),
      scratch_(std::move(scratch)),
      virtual_files_(disk_virtuals ? std::make_unique<ScratchVolumes>(*scratch_, "vvvv") : nullptr) {
  const auto count = mixed_offsets_.size() - 1 + triangular_size(virtuals_);
  for (std::size_t pair = 0; pair + 1 < mixed_offsets_.size(); ++pair)
    mixed_offsets_[pair + 1] = mixed_offsets_[pair] + count - pair;
}

void CcsdIntegrals::set_pair_row(std::size_t pair, const double* values) {
  const auto p_mixed = mixed_offsets_.size() - 1;
  if (pair < p_mixed) {
    const auto count = mixed_offsets_[pair + 1] - mixed_offsets_[pair];
    std::copy_n(values + pair, count, mixed_values_.data() + mixed_offsets_[pair]);
  } else {
    const auto row = pair - p_mixed;
    std::copy_n(values + p_mixed, row + 1, virtual_values_.data() + triangular_size(row));
  }
}

void CcsdIntegrals::write_virtual_block(const VirtualIntegralBlock& block, const double* values) {
  virtual_files_->write(block.location, 0, values, block.location.size / sizeof(double));
}

const double* CcsdIntegrals::read_virtual_block(const VirtualIntegralBlock& block,
                                               double* buffer) {
  if (!virtual_files_) return virtual_values_.data() + triangular_size(block.begin);
  virtual_files_->read(block.location, buffer);
  return buffer;
}

std::size_t CcsdIntegrals::virtual_read_buffer_size() const {
  if (!virtual_files_) return 0;
  std::size_t bytes = 0;
  for (const auto& block : virtual_blocks_) bytes = std::max(bytes, block.location.size);
  return bytes / sizeof(double);
}

ScratchIo CcsdIntegrals::virtual_io() const {
  return virtual_files_ ? virtual_files_->io() : ScratchIo{};
}

void CcsdIntegrals::release_half_transform_directory() {
  if (!virtual_files_) scratch_.reset();
}

void CcsdIntegrals::release_virtual_storage() {
  virtual_files_.reset();
  scratch_.reset();
  std::vector<VirtualIntegralBlock>().swap(virtual_blocks_);
  std::vector<double>().swap(virtual_values_);
}

std::size_t CcsdIntegrals::mixed_storage_bytes() const {
  return checked_sum(double_bytes(mixed_values_.capacity()),
                     array_bytes<std::size_t>(mixed_offsets_.capacity()));
}

CcsdIntegralStorage plan_ccsd_integrals(const AoIntegrals& integrals, std::size_t active,
                                       std::size_t occupied, std::size_t memory,
                                       CcsdIterationWorkspace iteration, std::size_t triples_workspace,
                                       CcsdStorageLimits limits, bool estimate_memory) {
  const auto start = Clock::now();
  // Block and volume counts depend on the tile width. Replan when the
  // actual metadata exceeds the reservation, which grows monotonically.
  std::size_t reserved = 0;
  for (;;) {
    auto storage = plan_storage(integrals.basis(), active, occupied, integrals.threads(),
                                memory, iteration, triples_workspace, limits, estimate_memory, reserved);
    const auto bytes = storage.metadata_bytes();
    if (bytes <= reserved) {
      storage.planning_seconds = std::chrono::duration<double>(Clock::now() - start).count();
      return storage;
    }
    reserved = bytes;
  }
}

CcsdIntegrals make_ccsd_integrals(const AoIntegrals& integrals, const Matrix& coefficients,
                                  std::size_t occupied, const CcsdOptions& options,
                                  CcsdIntegralStorage storage, const ProgressCallback& progress) {
  const auto start = Clock::now();
  const auto threads = integrals.threads();
  AoPairSource source(integrals);
  auto scratch = storage.peak_disk_bytes ? std::make_unique<ScratchDirectory>(
      options.scratch_directory, storage.peak_disk_bytes) : nullptr;
  if (progress) progress(CcsdIntegralPlan{storage.half_layout.volume_sizes().size(),
      storage.virtual_layout.volume_sizes().size(), storage.max_half_block_bytes,
      storage.max_virtual_block_bytes, storage.peak_disk_bytes});

  CcsdIntegrals result(occupied, coefficients.cols() - occupied, storage.virtual_blocks,
                       std::move(scratch), storage.disk_virtuals);
  auto half_files = storage.disk_half ? std::make_unique<ScratchVolumes>(
      *result.scratch_directory(), "half") : nullptr;
  const auto mo_pairs = mo_pair_order(occupied, coefficients.cols() - occupied);
  std::vector<double> half(storage.disk_half ? 0 :
      checked_product(source.ao_pairs().size(), mo_pairs.size()));
  source.cache_quartets(storage.eri_bytes, threads);
  transform_ket(source, coefficients, mo_pairs, threads, storage, half, half_files.get());
  source.release_cache();
  transform_bra(source, coefficients, mo_pairs, threads, storage, half, half_files.get(), result);
  const auto half_io = half_files ? half_files->io() : ScratchIo{};
  const auto virtual_io = result.virtual_io();
  half_files.reset();
  result.release_half_transform_directory();
  if (progress) progress(CcsdIntegralProgress{half_io.bytes_read,
      checked_sum(half_io.bytes_written, virtual_io.bytes_written),
      half_io.seconds + virtual_io.seconds, storage.planning_seconds +
          std::chrono::duration<double>(Clock::now() - start).count()});
  return result;
}

}  // namespace tscf::detail
