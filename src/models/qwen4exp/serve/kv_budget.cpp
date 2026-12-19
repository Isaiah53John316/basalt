// src/models/qwen4exp/serve/kv_budget.cpp - the KV budget, the room reads and the loan floors.
#include "basalt/core/gpu_mem_info.hpp"
#include "../load/split_budget.hpp"
#include "admission.hpp"
#include "engine.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace basalt::models::qwen4exp::serve {

std::optional<int64_t> Engine::repro_budget(int side) const {
    if (side <= 0) return repro_kv_budget_;
    return (size_t) side <= stage_repro_kv_budget_.size() ? stage_repro_kv_budget_[(size_t) side - 1] : std::nullopt;
}

// a prompt part's own scratch, counted in the plan of the card whose cache the part reads beside
void Engine::repro_prompt_note(const basalt::core::ExpertCache* cache, uint64_t bytes) {
    if (cache == &xcache) {
        if (repro_kv_budget_) repro_prompt_bytes_.store(bytes);
        return;
    }
    for (size_t k = 0; k < stage_repro_kv_budget_.size(); ++k)
        if (cache == &stages[k]->cache && stage_repro_kv_budget_[k]) stage_repro_prompt_bytes_[k].store(bytes);
}

int64_t Engine::tracked_kv_vram(int side) const {
    if (side > 0) {   // a layer split's stage: what its own card maps after the start (no solo sets or drafter rings there)
        const size_t k = (size_t) side;
        const auto& st = *stages[k - 1];
        uint64_t bytes = (uint64_t) st.cache.mapped_bytes() + basalt::core::session_kv_mapped_bytes(st.ss);
        if (k < bslot_ss.size())
            for (const auto& slot : bslot_ss[k])
                if (slot.get() != &st.ss) bytes += basalt::core::session_kv_mapped_bytes(*slot);
        bytes += st.ver.batch_graph_charge() + st.ver_b.batch_graph_charge();
        if (stage_repro_prompt_bytes_) bytes += stage_repro_prompt_bytes_[k - 1].load();
        return (int64_t) bytes + pool_floor_free(side);   // (a held floor's free pages are device memory too)
    }
    uint64_t bytes = (uint64_t) xcache.mapped_bytes() + basalt::core::session_kv_mapped_bytes(ss);
    if (!bslot_ss.empty())
        for (const auto& slot : bslot_ss[0])
            if (slot.get() != &ss) bytes += basalt::core::session_kv_mapped_bytes(*slot);
    bytes += (uint64_t) ver.solo_set_count() * kSoloGraphBytes + ver.batch_graph_charge();
    if (kv_budget) bytes -= kv_budget->host;
    bytes += repro_prompt_bytes_.load();
    if (df_on) {
        const uint64_t gran = std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
        const uint64_t ring_charge = (dflash2.ring_set_bytes() + gran - 1) / gran * gran;
        for (int b = 0; b < std::max(o.batch, 1); ++b)
            if (dflash2.has_rings(b)) bytes += ring_charge;
    }
    return (int64_t) bytes + pool_floor_free(0);
}

int64_t Engine::kv_vram_room(int side, int64_t live_free, int64_t reserve) const {
    if (!o.reproducible) return live_free - reserve;
    const std::optional<int64_t> budget = repro_budget(side);
    const int64_t tracked = budget ? tracked_kv_vram(side) : 0;
    const auto room = basalt::program::kv_budget_room(budget, tracked, reserve, live_free);
    if (room.usable < room.planned && !repro_kv_pressure_noted_.exchange(true, std::memory_order_relaxed)) {
        basalt::log::warn("basalt serve", "reproducible elastic KV: live room %lld bytes below plan (usable %lld bytes after reserve)",
                          (long long) (room.planned - room.usable), (long long) room.usable);
    }
    return room.usable;
}

int64_t Engine::read_kv_vram_room(int side, int64_t reserve) const {
    // a stage's side reads its own card; side 0 reads CUDA0 even when the caller is on a stage's device
    // (kv_ceiling_note runs inside a stage's kv_fit_side / kv_release_side). One card: -1, no switch.
    const basalt::core::OnDevice on(side > 0 ? stages[(size_t) side - 1]->dev : (stages.empty() ? -1 : 0));
    const size_t base_res = o.vram_reserve_mib > 0 ? ((size_t) o.vram_reserve_mib << 20) : 0;
    size_t avail_b = 0, free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info_after_reserve(base_res, &avail_b, &total_b) == cudaSuccess) {
        if (avail_b > 0) free_b = avail_b + base_res;
        else (void) basalt::core::gpu_mem_info(&free_b, &total_b);
    } else if (repro_budget(side)) {
        (void) cudaGetLastError();
        free_b = 0;
    }
    return kv_vram_room(side, (int64_t) free_b, reserve);
}

// the smallest chunk a prompt loan is planned for: 256 tokens, or an explicit --prefill below that
int64_t Engine::min_loan_chunk() const {
    return o.prefill_auto ? 256 : generate::explicit_loan_floor(chunk_full > 0 ? chunk_full : o.prefill_chunk);
}

// the expert cache never shrinks below the slots the prompt path's smallest loan needs (a chunk of min_loan_chunk(),
// and the 128 slots a loan leaves), so the next prompt can always be read
int64_t Engine::cache_floor_slots() {
    if (pf_parts.empty() || pf_parts[0].first < 0) return 0;
    return lend_floor_slots(pf_parts[0], min_loan_chunk(), xcache);
}

// the slots `cache` keeps for a prompt part `p` lending for a chunk of `chunk` tokens: the slots the chunk's buffers
// need and the 128 a loan leaves (with --prefill auto, also few enough for the lend's own share)
int64_t Engine::lend_floor_slots(const PfPart& p, int64_t chunk, const basalt::core::ExpertCache& cache) {
    const int64_t k = part_slots(p, chunk);
    int64_t f = k + 128;
    if (o.prefill_auto) f = std::max<int64_t>(f, (k * 100 + auto_lend_pct - 1) / auto_lend_pct);
    return std::min<int64_t>(f, cache.full_slots());
}

// What a read admitted beside other slots' cells needs of the cache to keep the layer split: the slots of the smallest
// chunk the split reads across (a read the cache leaves only the 256-token floor reads on CUDA0 alone, in floor chunks,
// while the other slots starve behind it).  0 without a split.
int64_t Engine::split_floor_slots() {
    if (!split_ready || pf_parts.empty() || pf_parts[0].first < 0) return 0;
    return lend_floor_slots(pf_parts[0], serve_loans::kSplitMinChunk, xcache);
}

// The same floor for side sd's own cache: its prompt part is the one whose cache is sd.cache (pf_parts[k] is side k
// in the order prompt.cpp fills it, but the match is by cache so a different order cannot mix the cards up).
int64_t Engine::cache_floor_slots_side(const KvSide& sd) {
    const PfPart* part = nullptr;
    for (const PfPart& p : pf_parts)
        if (p.cache == sd.cache) part = &p;
    int64_t floor = 0;
    if (!part) floor = cache_floor_slots();
    else if (part->first >= 0) {
        const basalt::core::OnDevice on(part->dev);
        floor = lend_floor_slots(*part, min_loan_chunk(), *sd.cache);
    }
    // The victim quota's reserved slots (CUDA0's cache only) must survive reclaim: regrow restores only
    // RAM-backed experts, so shrinking past them would lose the reserve the quota exists to keep.
    if (sd.cache == &xcache && src.complement_ready()) floor = std::max(floor, src.quota_floor_slots());
    return floor;
}
}
