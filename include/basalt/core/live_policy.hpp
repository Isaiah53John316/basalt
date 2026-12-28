#pragma once

#include <atomic>
#include <mutex>
#include <string>

namespace basalt::core {
// Updated between scheduler rounds. A missing override inherits the startup policy.
struct LivePolicy {
    std::atomic<int> spread{-1}, width{-1}, bus_percent{-1}, predict{-1};
    // The expert profile saver's path and interval, swapped at a drained boundary. Empty /
    // negative means no live override: the startup option answers. Enabling the saver from
    // off needs a restart - the routing heat counts are allocated at load. The lock is mutable
    // so the const resolvers can take it.
    mutable std::mutex lock;
    std::string profile_save;
    double profile_min = -1;
};
inline LivePolicy& live_policy() {
    static LivePolicy policy;
    return policy;
}
}  // namespace basalt::core
