#pragma once

#include <cstddef>
#include <filesystem>
#include <list>
#include <string>
#include <vector>

namespace tscf::detail {

inline constexpr std::size_t ccsd_io_block_bytes = 32 * 1024 * 1024;
inline constexpr std::size_t ccsd_volume_bytes = std::size_t{4} * 1024 * 1024 * 1024;

struct ScratchBlock {
  std::size_t volume;
  std::size_t offset;
  std::size_t size;
};

class ScratchLayout {
 public:
  explicit ScratchLayout(std::size_t volume_limit) : volume_limit_(volume_limit) {}
  ScratchBlock append(std::size_t bytes);
  const auto& volume_sizes() const { return volume_sizes_; }

 private:
  std::size_t volume_limit_;
  std::vector<std::size_t> volume_sizes_;
};

class ScratchDirectory {
 public:
  ScratchDirectory(const std::filesystem::path& root, std::size_t peak_bytes);
  ~ScratchDirectory();
  ScratchDirectory(const ScratchDirectory&) = delete;
  ScratchDirectory& operator=(const ScratchDirectory&) = delete;
  const auto& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

struct ScratchIo {
  std::size_t bytes_read = 0;
  std::size_t bytes_written = 0;
  double seconds = 0.0;
};

class ScratchVolumes {
 public:
  ScratchVolumes(const ScratchDirectory& directory, std::string prefix);
  ~ScratchVolumes();
  ScratchVolumes(const ScratchVolumes&) = delete;
  ScratchVolumes& operator=(const ScratchVolumes&) = delete;

  void write(ScratchBlock block, std::size_t offset, const double* data, std::size_t count);
  void read(ScratchBlock block, double* data);
  void release(std::size_t volume);
  const ScratchIo& io() const { return io_; }

 private:
  struct OpenVolume {
    std::size_t index;
    int fd;
    bool advised_for_reads;
  };

  std::filesystem::path path(std::size_t volume) const;
  int open(std::size_t volume, bool writing);

  const ScratchDirectory& directory_;
  std::string prefix_;
  std::list<OpenVolume> open_volumes_;
  ScratchIo io_;
};

}  // namespace tscf::detail
