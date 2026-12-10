// Applies the CLI address-space limit and estimates the
// remaining correlation budget.

#include "memory_limit.hpp"

#include <algorithm>
#include <cerrno>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>

#ifdef __linux__
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace tscf::cli {

#ifdef __linux__
namespace {

// Reads the process's total virtual size from /proc in bytes. Throws if the
// page count or page size cannot be converted safely.
std::size_t address_space() {
  std::ifstream status("/proc/self/statm");
  std::size_t pages;
  const long page_size = sysconf(_SC_PAGESIZE);
  if (!(status >> pages) || page_size <= 0 ||
      pages > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(page_size))
    throw std::runtime_error("Could not determine process address-space usage");
  return pages * static_cast<std::size_t>(page_size);
}

}  // namespace
#endif

std::size_t apply_memory_limit(std::size_t requested) {
#ifdef __linux__
  rlimit inherited;
  if (getrlimit(RLIMIT_AS, &inherited) != 0)
    throw std::system_error(errno, std::generic_category(), "Could not read process memory limit");
  const auto limit = std::min({static_cast<rlim_t>(requested), inherited.rlim_cur,
                                inherited.rlim_max});
  if (address_space() >= limit)
    throw std::runtime_error("Memory limit is too small for the current process address space");
  const rlimit limits{limit, limit};
  if (setrlimit(RLIMIT_AS, &limits) != 0)
    throw std::system_error(errno, std::generic_category(), "Could not apply %mem limit");
  return static_cast<std::size_t>(limit);
#else
  throw std::runtime_error("Enforcing %mem requires Linux RLIMIT_AS");
#endif
}

std::size_t correlation_memory_budget(std::size_t limit) {
#ifdef __linux__
  const auto used = address_space();
  if (used >= limit) return 0;
  const auto remaining = limit - used;
  // Leave room for worker scratch, allocator overhead, and the integral engines.
  return remaining - remaining / 10;
#else
  throw std::runtime_error("Measuring available %mem budget requires Linux");
#endif
}

}  // namespace tscf::cli
