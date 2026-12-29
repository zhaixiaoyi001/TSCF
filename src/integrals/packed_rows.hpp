// Atom-aligned local RI cache. The caller owns domain selection and serializes
// block visits. Parallel contractions borrow a panel of pinned blocks.
#pragma once

#include <algorithm>
#include "common/array_size.hpp"
#include "common/scratch.hpp"
#include "common/step.hpp"
#include "tscf/dlpno.hpp"

namespace tscf::detail {

struct PackedRows {
  struct Block {
    size_t first, count;
    Matrix data;
    std::list<size_t>::iterator position;
  };

  std::vector<Block> blocks;
  std::vector<size_t> atoms, index, offsets;
  std::list<size_t> lru;
  std::unique_ptr<ScratchDirectory> directory;
  std::unique_ptr<ScratchVolumes> volumes;
  std::filesystem::path root;
  size_t volume = 0, row = 0, capacity = 0, used = 0, released = 0, metadata = 0;
  DlpnoStorageStats stats;

  // Returns the end of a generation panel, preferring complete shells.
  // Only a budget smaller than one shell can force a split.
  static size_t panel_end(const std::vector<Eigen::Index>& shells, size_t begin, size_t limit) {
    const auto end = begin + std::min(limit, size_t(shells.back()) - begin);
    const auto next = std::upper_bound(shells.begin(), shells.end(), Eigen::Index(end));
    return size_t(next[-1]) > begin ? size_t(next[-1]) : end;
  }

  // Include generated and consumed panels in the same row-count range.
  void record_panel(size_t rows) {
    if (!stats.min_panel_rows || rows < stats.min_panel_rows) stats.min_panel_rows = rows;
    stats.max_panel_rows = std::max(stats.max_panel_rows, rows);
  }

  // Count a split when the next panel must resume an unfinished shell.
  void generated_panel(size_t first, size_t end, const std::vector<Eigen::Index>& shells) {
    ++stats.generated_panels;
    record_panel(end - first);
    if (!std::binary_search(shells.begin(), shells.end(), Eigen::Index(end)))
      ++stats.split_shell_panels;
  }

  // Repartition a linear file without rewriting it. Only the index and
  // evictable read buffers change when a later stage needs smaller blocks.
  void partition(size_t limit) {
    blocks.clear();
    lru.clear();
    atoms.clear();
    index.clear();
    used = 0;
    stats.block_rows = 0;
    for (size_t i = 1; i < offsets.size(); ++i) {
      atoms.push_back(blocks.size());
      while (index.size() < offsets[i]) {
        const auto count = std::min(limit, offsets[i] - index.size());
        stats.block_rows = std::max(stats.block_rows, count);
        blocks.push_back({index.size(), count, {}, {}});
        index.insert(index.end(), count, blocks.size() - 1);
      }
    }
    atoms.push_back(blocks.size());
  }

  // Opens a fresh job-private stream with a known logical length.
  void open() {
    directory = std::make_unique<ScratchDirectory>(root, stats.logical);
    volumes = std::make_unique<ScratchVolumes>(*directory, "ao");
    stats.disk = true;
    capacity = checked_product(stats.block_rows, row);
  }

  // Visits volume fragments of a linear packed range in byte order.
  template<class Transfer>
  void fragments(const Block& block, Transfer transfer) const {
    size_t pos = checked_product(block.first, row), offset = 0;
    const auto bytes = checked_product(block.count, row);
    while (offset < bytes) {
      const auto n = std::min({volume - pos % volume, bytes - offset, scratch_io_block_bytes});
      transfer(ScratchBlock{pos / volume, pos % volume, n}, offset / sizeof(double));
      pos += n;
      offset += n;
    }
  }

  // Writes directly from either an original dense matrix or a generated block.
  void write(const Block& block, const double* data) {
    fragments(block, [&](ScratchBlock part, size_t offset) {
      volumes->write(part, 0, data + offset, part.size / sizeof(double));
    });
  }

  // Drops an LRU entry, reclaiming its entire allocation.
  void evict(size_t id) {
    auto& data = blocks[id].data;
    used -= array_bytes<double>(data.size());
    data.resize(0, 0);
    if (volumes) lru.erase(blocks[id].position);
  }

  // Borrows consecutive packed rows until the next block request.
  const Block& load(size_t id) {
    auto& block = blocks[id];
    if (!volumes) return block;
    if (block.data.size()) {
      ++stats.hits;
      lru.splice(lru.begin(), lru, block.position);
      return block;
    } else {
      ++stats.misses;
      const auto bytes = checked_product(block.count, row);
      while (capacity - used < bytes) evict(lru.back());
      block.data.resize(block.count, row / sizeof(double));
      const auto start = steady_seconds();
      fragments(block, [&](ScratchBlock part, size_t offset) {
        volumes->read(part, block.data.data() + offset);
      });
      stats.read_seconds += steady_seconds() - start;
      used += bytes;
    }
    lru.push_front(id);
    block.position = lru.begin();
    return block;
  }

  // Visits selected rows in order, borrowing the underlying storage until
  // consume returns. Each load moves its block to the front of the LRU.
  // Charging entire blocks ensures that no subsequent load within a panel
  // can evict a borrowed row, even for a partially selected block.
  template<class Consumer>
  void panels(const std::vector<Eigen::Index>& selected, Consumer consume) {
    std::vector<const double*> data;
    data.reserve(selected.size());
    size_t pinned = 0;
    for (size_t first = 0; first < selected.size();) {
      const auto id = index.at(selected[first]);
      const auto bytes = checked_product(blocks[id].count, row);
      if (volumes && bytes > capacity - pinned) {
        consume(first - data.size(), data);
        data.clear();
        pinned = 0;
      }
      const auto& block = load(id);
      pinned += bytes;
      do {
        data.push_back(block.data.row(selected[first] - block.first).data());
        ++first;
      } while (first < selected.size() && index.at(selected[first]) == id);
    }
    if (!data.empty()) consume(selected.size() - data.size(), data);
  }

  // Releases completed atoms in ascending order, including unneeded atoms.
  void release(size_t atom) {
    for (auto i = atoms.at(atom); i < atoms.at(atom + 1); ++i)
      if (blocks[i].data.size()) evict(i);
    if (volumes) {
      const auto end = atoms[atom + 1];
      const auto bytes = end == blocks.size() ? stats.logical : blocks[end].first * row;
      const auto complete = bytes / volume + (bytes == stats.logical && bytes % volume != 0);
      while (released < complete) volumes->release(released++);
    }
  }
};

}  // namespace tscf::detail
