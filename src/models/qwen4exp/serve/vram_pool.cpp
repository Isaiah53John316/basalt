// src/models/qwen4exp/serve/vram_pool.cpp - the VRAM conversation pool: longest-prefix matching and oldest-out eviction,
// mirroring what the RAM tier does for the same request (conversation_cache.hpp best()).
#include "vram_pool.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::models::qwen4exp::serve {

const basalt::core::DeviceConversation* VramConversationPool::resolve(
    const basalt::core::ConversationCheckpoint& chain, uint64_t adapter, int64_t tokens) const {
    if (tokens <= 0) return nullptr;
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (it->adapter != adapter || it->live.ids != chain.ids || it->live.imgs != chain.imgs) continue;
        if ((int64_t) chain.ids.size() == tokens) return &*it;
        for (const auto& c : it->checkpoints)
            if (basalt::core::conversation_prefix(c, chain.ids, chain.imgs) == tokens) return &*it;
    }
    return nullptr;
}

bool VramConversationPool::put(basalt::core::DeviceConversation&& image, size_t held, size_t& evictions) {
    evictions = 0;
    const size_t need = image.bytes();
    if (!need || held > budget_ || need > budget_ - held) return false;
    // oldest first: entries_ is newest-last, so evictions run from the front
    while (!entries_.empty() && bytes_ > budget_ - held - need) {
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
                                                       uint64_t adapter) const {
    Match best;
    for (size_t i = entries_.size(); i-- > 0;) {
        const basalt::core::DeviceConversation& e = entries_[i];
        if (e.adapter != adapter) continue;
        const int64_t n = basalt::core::conversation_prefix(e.live, prompt, images);
        if (n > best.tokens || (n > 0 && n == best.tokens && !best.live)) best = {&e, n, true};
        for (const auto& c : e.checkpoints) {
            const int64_t m = basalt::core::conversation_prefix(c, prompt, images);
            if (m > best.tokens) best = {&e, m, false};
        }
    }
    return best;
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
