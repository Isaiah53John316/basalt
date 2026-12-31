// Per-session memory, expert placement and runtime statistics.
#include "session.hpp"
#include "basalt/models/qwen4exp/serve/kv_line.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace basalt::models::qwen4exp::serve {
using basalt::model::Result;
using basalt::model::Status;

// Engine::slot_kv_by_card and Engine::kv_line live in slots.cpp (the fork's versions carry the host-budget
// accounting); this file keeps the Session-side facts the split added.

basalt::core::DecodeHostTiming::AdaptStats Session::decode_adapt_stats() const {
    return {e_.adapt_in_bytes.load(std::memory_order_relaxed), e_.adapt_out_bytes.load(std::memory_order_relaxed),
            e_.adapt_worker_ns.load(std::memory_order_relaxed)};
}

// ---- the engine's facts

Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string err;
    if (!e_.sleep_cache(low, expert_slots, err)) return {Status::Error, err};
    return {};
}

Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string err;
    if (!e_.vram_reserve(mib, expert_slots, err)) return {Status::Error, err};
    return {};
}

Session::ExpertCounts Session::expert_counts() const {
    const basalt::program::serve::LookupCounts c = e_.lookup_counts_now();
    ExpertCounts o;
    o.hits = c.hits;
    o.lookups = c.lookups;
    o.offloaded = c.offloaded;
    o.files = c.files;
    o.peer = c.peer;
    return o;
}

std::vector<Session::CardExperts> Session::experts_by_card() const { return e_.cards_experts(); }

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return e_.expert_map(total, homes, routed);
}

std::string Session::info_words() const { return e_.info_words(); }

}  // namespace basalt::models::qwen4exp::serve
