// Implements volume layout and positional I/O with job-scoped cleanup.

#include "common/scratch.hpp"

#include "common/array_size.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace tscf::detail {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t max_open_volumes = 8;
static_assert(std::numeric_limits<off_t>::max() >= scratch_volume_bytes,
              "scratch files require 64-bit offsets");

// Throws a system error with the scratch operation and path.
[[noreturn]] void io_error(const char* action, const std::filesystem::path& file, int error) {
  throw std::system_error(error, std::generic_category(),
                          std::string(action) + " scratch path " + file.string());
}

// Completes a positional transfer despite interruptions or partial I/O.
// Advances the buffer and file offset after each successful system call.
template <typename Buffer, typename Transfer>
void transfer_all(Buffer data, std::size_t bytes, off_t offset, Transfer transfer,
                  const char* action, const std::filesystem::path& file) {
  while (bytes != 0) {
    const auto count = std::min(bytes, static_cast<std::size_t>(
                                           std::numeric_limits<ssize_t>::max()));
    const auto done = transfer(data, count, offset);
    if (done < 0 && errno == EINTR) continue;
    if (done <= 0) io_error(action, file, done == 0 ? EIO : errno);
    data += done;
    bytes -= done;
    offset += done;
  }
}

}  // namespace

ScratchBlock ScratchLayout::append(std::size_t bytes) {
  if (bytes == 0 || bytes > volume_limit_)
    throw std::invalid_argument("scratch block exceeds its volume size");
  if (volume_sizes_.empty() || bytes > volume_limit_ - volume_sizes_.back())
    volume_sizes_.push_back(0);
  const ScratchBlock block{volume_sizes_.size() - 1, volume_sizes_.back(), bytes};
  volume_sizes_.back() += bytes;
  return block;
}

ScratchDirectory::ScratchDirectory(const std::filesystem::path& root, std::size_t peak_bytes) {
  try {
    const auto directory = std::filesystem::absolute(root);
    std::filesystem::create_directories(directory);
    const auto available = std::filesystem::space(directory).available;
    if (available < peak_bytes)
      throw std::runtime_error("scratch space at " + root.string() + " requires " +
                               std::to_string(peak_bytes) + " bytes, with " +
                               std::to_string(available) + " available");
    auto pattern = (directory / "tscf-XXXXXX").string();
    if (!mkdtemp(pattern.data())) io_error("creating", root, errno);
    // mkdtemp changes only the six trailing characters. Store the actual name.
    try {
      path_.assign(pattern);
    } catch (...) {
      ::rmdir(pattern.c_str());
      throw;
    }
  } catch (const std::filesystem::filesystem_error& error) {
    throw std::runtime_error("preparing scratch directory " + root.string() + ": " +
                             error.what());
  }
}

ScratchDirectory::~ScratchDirectory() {
  std::error_code ignored;
  std::filesystem::remove_all(path_, ignored);
}

ScratchVolumes::ScratchVolumes(const ScratchDirectory& directory, std::string prefix)
    : directory_(directory), prefix_(std::move(prefix)) {}

ScratchVolumes::~ScratchVolumes() = default;

std::filesystem::path ScratchVolumes::path(std::size_t volume) const {
  return directory_.path() / (prefix_ + "-" + std::to_string(volume) + ".bin");
}

std::shared_ptr<int> ScratchVolumes::open(std::size_t volume, bool writing) {
  std::lock_guard<std::mutex> lock(descriptors_);
  // Keep recently used descriptors open across blocks and evict the oldest
  // entry when opening another volume would exceed the descriptor budget.
  const auto found = std::find_if(open_volumes_.begin(), open_volumes_.end(),
                                  [volume](const OpenVolume& entry) {
                                    return entry.index == volume;
                                  });
  if (found != open_volumes_.end()) {
    open_volumes_.splice(open_volumes_.begin(), open_volumes_, found);
  } else {
    if (open_volumes_.size() == max_open_volumes) {
      open_volumes_.pop_back();
    }
    const auto file = path(volume);
    auto descriptor = std::shared_ptr<int>(new int(-1), [](int* fd) {
      if (*fd >= 0) ::close(*fd);
      delete fd;
    });
    open_volumes_.push_front({volume, descriptor, false});
    const int fd = ::open(file.c_str(), O_RDWR | O_CLOEXEC | (writing ? O_CREAT : 0), 0600);
    if (fd < 0) {
      const int error = errno;
      open_volumes_.pop_front();
      io_error(writing ? "opening for write" : "opening for read", file, error);
    }
    *descriptor = fd;
  }
  auto& entry = open_volumes_.front();
  if (!writing && !entry.advised_for_reads) {
    ::posix_fadvise(*entry.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    entry.advised_for_reads = true;
  }
  return entry.fd;
}

void ScratchVolumes::write(ScratchBlock block, std::size_t offset, const double* data,
                           std::size_t count) {
  const auto bytes = checked_product(count, sizeof(double));
  if (offset > block.size || bytes > block.size - offset)
    throw std::out_of_range("scratch write exceeds its block");
  const auto start = Clock::now();
  const auto file = path(block.volume);
  const auto fd = open(block.volume, true);
  transfer_all(reinterpret_cast<const char*>(data), bytes, block.offset + offset,
               [fd](const char* buffer, std::size_t size, off_t position) {
                 return ::pwrite(*fd, buffer, size, position);
               }, "writing", file);
  std::lock_guard<std::mutex> lock(counters_);
  io_.bytes_written = checked_sum(io_.bytes_written, bytes);
  io_.seconds += std::chrono::duration<double>(Clock::now() - start).count();
}

void ScratchVolumes::read(ScratchBlock block, double* data) {
  const auto start = Clock::now();
  const auto file = path(block.volume);
  const auto fd = open(block.volume, false);
  transfer_all(reinterpret_cast<char*>(data), block.size, block.offset,
               [fd](char* buffer, std::size_t size, off_t position) {
                 return ::pread(*fd, buffer, size, position);
               }, "reading", file);
  std::lock_guard<std::mutex> lock(counters_);
  io_.bytes_read = checked_sum(io_.bytes_read, block.size);
  io_.seconds += std::chrono::duration<double>(Clock::now() - start).count();
}

void ScratchVolumes::release(std::size_t volume) {
  for (auto it = open_volumes_.begin(); it != open_volumes_.end(); ++it) {
    if (it->index == volume) {
      open_volumes_.erase(it);
      break;
    }
  }
  const auto file = path(volume);
  if (::unlink(file.c_str()) < 0) io_error("removing", file, errno);
}

}  // namespace tscf::detail
