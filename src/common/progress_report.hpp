// Formats typed calculation progress for callers that supply a stream.
#pragma once

#include "tscf/progress.hpp"

#include <iosfwd>
#include <string_view>

namespace tscf::detail {

// Number of bytes per GB as used by the input format and progress reports.
inline constexpr double bytes_per_gb = 1024.0 * 1024 * 1024;

// Binds the progress formatter to a stream that must outlive the callback.
// Returns an empty callback for a null stream.
// Stream API callers retain detailed output. The CLI passes its debug flag.
ProgressCallback stream_progress(std::ostream* output, bool debug = true);

// Binds the compact local triples CLI report to a stream that outlives it.
ProgressCallback local_triples_progress(std::ostream& output);

// Writes a timing in seconds and restores the stream's numeric formatting.
void write_timing(std::ostream& output, std::string_view label, double seconds);

}  // namespace tscf::detail
