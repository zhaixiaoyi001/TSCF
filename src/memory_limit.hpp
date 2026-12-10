// CLI address-space enforcement and correlation working-set budgets on Linux.
#pragma once

#include <cstddef>

namespace tscf::cli {

// Sets the process soft and hard address-space limits to the smaller of the
// requested and inherited limits. Returns the applied limit in bytes. Throws
// if enforcement is unavailable or the process already needs that much space.
std::size_t apply_memory_limit(std::size_t requested);
// Returns the bytes available for a correlation calculation after current
// address-space use and a reserve. Throws if usage cannot be measured.
std::size_t correlation_memory_budget(std::size_t limit);

}  // namespace tscf::cli
