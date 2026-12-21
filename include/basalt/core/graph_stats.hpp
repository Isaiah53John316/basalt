// include/basalt/core/graph_stats.hpp - CUDA graph capture telemetry, counted where graphs are made and dropped.
#pragma once
#include <atomic>
#include <cstdint>

namespace basalt::core {
// Process-wide CapturedGraph lifetime counts. A release includes invalidation,
// replacement and teardown, so it is not necessarily a capacity eviction.
inline std::atomic<int64_t> graph_captures{0};
inline std::atomic<int64_t> graph_releases{0};
}  // namespace basalt::core
