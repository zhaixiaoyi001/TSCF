#pragma once

#include <cstddef>

namespace tscf::cli {

std::size_t apply_memory_limit(std::size_t requested);
std::size_t mp2_memory_budget(std::size_t limit);

}  // namespace tscf::cli
