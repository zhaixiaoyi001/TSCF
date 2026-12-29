// Byte layouts and job-owned scratch directories and volumes for
// integral storage.
#pragma once

#include <cstddef>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tscf::detail {

inline constexpr std::size_t scratch_io_block_bytes = 32 * 1024 * 1024;
inline constexpr std::size_t scratch_volume_bytes = std::size_t{4} * 1024 * 1024 * 1024;

// A byte range wholly contained in one numbered volume.
struct ScratchBlock {
  std::size_t volume;
  std::size_t offset;
  std::size_t size;
};

// Plans volume sizes and block locations without opening files.
class ScratchLayout {
 public:
  // Starts an empty layout with a per-volume limit in bytes.
  explicit ScratchLayout(std::size_t volume_limit) : volume_limit_(volume_limit) {}
  // Appends a nonempty block, opening a new logical volume if needed.
  // Throws std::invalid_argument if the block exceeds the volume limit.
  ScratchBlock append(std::size_t bytes);
  // Returns the planned byte size of each volume in volume order.
  const auto& volume_sizes() const { return volume_sizes_; }

 private:
  std::size_t volume_limit_;
  std::vector<std::size_t> volume_sizes_;
};

// Owns one private job directory under a caller-selected scratch root.
class ScratchDirectory {
 public:
  // Creates the root as needed, checks available space, and creates a unique
  // job directory. Throws if space is insufficient or directory creation fails.
  ScratchDirectory(const std::filesystem::path& root, std::size_t peak_bytes);
  // Attempts to remove the job directory and its contents during teardown.
  ~ScratchDirectory();
  // Prevents two owners from cleaning up the same directory.
  ScratchDirectory(const ScratchDirectory&) = delete;
  // Keeps ownership of the job directory exclusive.
  ScratchDirectory& operator=(const ScratchDirectory&) = delete;
  // Returns the absolute path of the owned job directory.
  const auto& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

// Cumulative successful bytes transferred. Seconds sum concurrent call times,
// including descriptor-lock waits, and are not a stage wall time.
struct ScratchIo {
  std::size_t bytes_read = 0;
  std::size_t bytes_written = 0;
  double seconds = 0.0;
};

// Concurrent positional transfers pin a descriptor until completion.
// Call release and inspect counters only after the workers have joined.
class ScratchVolumes {
 public:
  // Borrows a directory that must outlive this object and selects
  // a file prefix.
  ScratchVolumes(const ScratchDirectory& directory, std::string prefix);
  // Closes cached descriptors. The directory owner handles final cleanup.
  ~ScratchVolumes();
  // Prevents copying the owned file descriptors.
  ScratchVolumes(const ScratchVolumes&) = delete;
  // Keeps descriptor ownership exclusive.
  ScratchVolumes& operator=(const ScratchVolumes&) = delete;

  // Writes `count` doubles at a byte offset relative to the block start.
  // Throws if the write exceeds the block or I/O fails.
  void write(ScratchBlock block, std::size_t offset, const double* data, std::size_t count);
  // Reads a complete block into a caller buffer of at least `block.size` bytes.
  // Throws on I/O failure or a premature end of file.
  void read(ScratchBlock block, double* data);
  // Closes any cached descriptor and unlinks this volume. Throws
  // on unlink failure.
  void release(std::size_t volume);
  // Returns the counters for this volume set.
  const ScratchIo& io() const { return io_; }

 private:
  // A cached descriptor with its volume index and read-ahead hint state.
  struct OpenVolume {
    std::size_t index;
    std::shared_ptr<int> fd;
    bool advised_for_reads;
  };

  // Builds the path of a numbered volume under the borrowed directory.
  std::filesystem::path path(std::size_t volume) const;
  // Returns a cached or newly opened descriptor, creating the file for writes.
  // Later opens can evict the descriptor. Throws if the file cannot be opened.
  std::shared_ptr<int> open(std::size_t volume, bool writing);

  const ScratchDirectory& directory_;
  std::string prefix_;
  std::list<OpenVolume> open_volumes_;
  std::mutex descriptors_, counters_;
  ScratchIo io_;
};

}  // namespace tscf::detail
