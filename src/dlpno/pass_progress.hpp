// Reports bounded-frequency progress from the serial driver of a local pass.
#pragma once

#include "tscf/progress.hpp"

#include <chrono>

namespace tscf::detail {

class PassProgress {
 public:
  // Borrows the callback for this pass. Announce nonempty work before the
  // first batch so even a slow first domain is identifiable in redirected logs.
  PassProgress(const ProgressCallback& progress, DlpnoProgress::Stage stage, std::size_t total)
      : progress_(progress), event_{stage, 0, total} {
    if (progress_ && total) progress_(event_);
  }

  // Call after each joined batch. Always report completion, but avoid a
  // synchronous flush per domain when thousands of small domains are present.
  void advance(std::size_t count = 1) {
    if (!progress_) return;
    event_.completed += count;
    const auto now = Clock::now();
    if (event_.completed == event_.total || now - last_ >= std::chrono::seconds(10)) {
      progress_(event_);
      last_ = now;
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  const ProgressCallback& progress_;
  DlpnoProgress event_;
  Clock::time_point last_ = Clock::now();
};

}  // namespace tscf::detail
