// Caller-thread progress for nested local tasks. Completion is explicit so
// exceptions from user callbacks never escape a destructor.
#pragma once

#include "tscf/progress.hpp"
#include <chrono>
#include <utility>

namespace tscf::detail {

// Seconds from a monotonic origin for nested stage and worker timings.
// Some OpenMP runtimes base omp_get_wtime on the adjustable system clock.
inline double steady_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Reports the planned footprint before work and times the entire interval,
// including nested tasks. Call finish once on normal completion.
class Step {
 public:
  // Borrows the callback for the duration of the task.
  Step(const ProgressCallback& callback, std::string name, std::size_t memory,
       std::size_t disk = 0)
      : progress_(callback), event_{std::move(name), memory, disk, {}} {
    if (progress_) progress_(event_);
    start_ = Clock::now();
  }

  // Sends the wall time and returns it for the caller's summary.
  double finish(DlpnoStep::Boundary boundary = DlpnoStep::Boundary::none) {
    event_.boundary = boundary;
    event_.seconds = std::chrono::duration<double>(Clock::now() - start_).count();
    if (progress_) progress_(event_);
    return *event_.seconds;
  }

 private:
  const ProgressCallback& progress_;
  DlpnoStep event_;
  // A wall-clock adjustment must not produce negative progress intervals.
  using Clock = std::chrono::steady_clock;
  Clock::time_point start_;
};

// Counts scratch once even when some disk rows are cached in RAM.
inline std::size_t disk_bytes(const DlpnoStorageStats& s) {
  return s.disk ? s.logical : 0;
}

}  // namespace tscf::detail
