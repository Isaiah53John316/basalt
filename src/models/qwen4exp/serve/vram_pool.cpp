// src/models/qwen4exp/serve/vram_pool.cpp - the VRAM conversation pool: longest-prefix matching and oldest-out eviction,
// mirroring what the RAM tier does for the same request (conversation_cache.hpp best()).
#include "vram_pool.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::models::qwen4exp::serve {

size_t VramConversationPool::bytes_for(int64_t tokens) const {
    // The session is passed through the caller (Engine::vram_pool_bytes_for); here the size comes from the parked
    // images themselves when present, else 0 (Engine computes it from its own SessionState).
    return 0;
}

bool VramConversationPool::put(basalt::core::DeviceConversation&& image, size_t held, size_t& evictions) {
    evictions = 0;
    const size_t need = image.bytes();
    if (!need || need > budget_ || need + held > budget_) return false;
    // oldest first: entries_ is newest-last, so evictions run from the front
    while (!entries_.empty() && bytes_ + need + held > budget_) {
        bytes_ -= entries_.front().bytes();
        entries_.erase(entries_.begin());
        ++evictions;
    }
    entries_.push_back(std::move(image));
    bytes_ += need;
    return true;
}

VramConversationPool::Match VramConversationPool::best(const std::vector<int32_t>& prompt,
                                                       const std::vector<basalt::core::ConversationImageKey>& images,
                                                       bool cvec) const {
    Match best;
    for (size_t i = entries_.size(); i-- > 0;) {
        const basalt::core::DeviceConversation& e = entries_[i];
        if (e.cvec != cvec) continue;
        const int64_t n = basalt::core::conversation_prefix(e.live, prompt, images);
        if (n > best.tokens) best = {&e, n, true};
        for (const auto& c : e.checkpoints) {
            const int64_t m = basalt::core::conversation_prefix(c, prompt, images);
            if (m > best.tokens) best = {&e, m, false};
        }
    }
    return best;
}

size_t VramConversationPool::drop_superseded(const std::vector<int32_t>& live_ids,
                                             const std::vector<basalt::core::ConversationImageKey>& live_images) {
    size_t dropped = 0;
    for (size_t i = entries_.size(); i-- > 0;) {
        const auto& e = entries_[i];
        // an entry whose live chain the current conversation has left behind is stale: drop it
        const int64_t covered = basalt::core::conversation_prefix(e.live, live_ids, live_images);
        if (covered < (int64_t) e.live.ids.size()) {
            bytes_ -= e.bytes();
            entries_.erase(entries_.begin() + (int) i);
            ++dropped;
        }
    }
    return dropped;
}

size_t VramConversationPool::evict_for(size_t need) {
    size_t freed = 0;
    while (!entries_.empty() && freed < need) {
        freed += entries_.front().bytes();
        bytes_ -= entries_.front().bytes();
        entries_.erase(entries_.begin());
    }
    return freed;
}

}  // namespace basalt::models::qwen4exp::serve
