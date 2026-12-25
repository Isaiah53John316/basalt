// src/models/qwen4exp/serve/vram_pool.hpp - the conversations switched away from that stay in VRAM
// (--conversation-vram): a slim pool of device images, oldest out first, within a byte budget.  It is the third tier of
// a conversation leaving the live session: after its own chain's checkpoints and before the RAM and disk tiers.
#pragma once

#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The parked conversations in VRAM, newest last (put order): `best` reads longest prefixes (checkpoints included, ties
/// prefer live then newest). Eviction removes the oldest entries first.  Without --conversation-vram nothing is ever parked.
class VramConversationPool {
public:
    struct Match {
        const basalt::core::DeviceConversation* entry = nullptr;
        int64_t tokens = 0;
        bool live = false;
    };

    explicit VramConversationPool(size_t budget_bytes) : budget_(budget_bytes) {}

    /// Resolve the selected chain again before copying. A length alone cannot identify a conversation.
    const basalt::core::DeviceConversation* resolve(const basalt::core::ConversationCheckpoint& chain,
                                                     uint64_t adapter, int64_t tokens) const;

    /// Park `image`, dropping the oldest entries until its bytes fit beside `held` (the live conversation's own VRAM);
    /// false when even an empty pool cannot hold it, or its layout is wrong.  `evictions` returns how many left.
    bool put(basalt::core::DeviceConversation&& image, size_t held, size_t& evictions);

    /// The longest pooled prefix for the request's tokens and images: its entry, the tokens it covers and whether that
    /// is the conversation's live state.  `tokens` 0 when nothing qualifies.
    Match best(const std::vector<int32_t>& prompt, const std::vector<basalt::core::ConversationImageKey>& images,
               uint64_t adapter) const;

    /// Evict the oldest conversations until at least `need` bytes are free; returns what was freed.
    size_t evict_for(size_t need);

    size_t bytes() const { return bytes_; }
    size_t size() const { return entries_.size(); }
    bool empty() const { return entries_.empty(); }
    void clear() { entries_.clear(); bytes_ = 0; }
    /// The parked conversations, oldest first (put order).
    const std::vector<basalt::core::DeviceConversation>& entries() const { return entries_; }

private:
    std::vector<basalt::core::DeviceConversation> entries_;
    size_t budget_ = 0, bytes_ = 0;
};

}  // namespace basalt::models::qwen4exp::serve
