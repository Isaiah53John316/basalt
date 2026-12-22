#pragma once

#include <atomic>

namespace basalt::core {
// Updated between scheduler rounds. A missing override inherits the startup policy.
struct LivePolicy {
    std::atomic<int> spread{-1}, width{-1}, bus_percent{-1}, predict{-1};
};
inline LivePolicy& live_policy() {
    static LivePolicy policy;
    return policy;
}
}  // namespace basalt::core
