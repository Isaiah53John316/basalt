// src/core/kv_block_cache.cpp - see include/basalt/core/kv_block_cache.hpp.
#include "basalt/core/kv_block_cache.hpp"

#include <cstring>

namespace basalt::core {

uint64_t kv_block_hash(const int64_t* tokens, int64_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&tokens[i]);
        for (int j = 0; j < (int) sizeof(int64_t); ++j) {
            h ^= b[j];
            h *= 0x100000001B3ull;
        }
    }
    return h;
}

KvBlockCache& KvBlockCache::instance() {
    static KvBlockCache cache;
    return cache;
}

void KvBlockCache::insert(const KvBlockKey& key, const KvBlockEntry& e) {
    const std::lock_guard<std::mutex> lk(mu_);
    // a replaced entry gives its reference back; the new entry takes one, so the source page's physical
    // allocation outlives every reference to it (kv_reservoir.hpp's refcounting)
    auto it = entries_.find(key);
    if (it != entries_.end() && it->second.src_handle != 0 && it->second.src_reservoir != nullptr)
        it->second.src_reservoir->unretain(it->second.src_handle);
    if (e.src_handle != 0 && e.src_reservoir != nullptr) e.src_reservoir->retain(e.src_handle);
    entries_[key] = e;
}

bool KvBlockCache::find(const KvBlockKey& key, int64_t cell_base, KvBlockEntry& out) const {
    const std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.cell_base != cell_base) return false;
    out = it->second;   // a copy under the lock: a concurrent replace or clear must not invalidate it
    return true;
}

void KvBlockCache::clear_provenance(uint64_t prov) {
    const std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->first.provenance != prov) {
            if (it->second.src_handle != 0 && it->second.src_reservoir != nullptr)
                it->second.src_reservoir->unretain(it->second.src_handle);
            it = entries_.erase(it);
        } else ++it;
    }
}

uint64_t kv_provenance(uint64_t model_seed, int kv_format, float rope_scale, uint64_t cvec_fingerprint) {
    uint64_t h = model_seed;
    h = h * 0x9E3779B97F4A7C15ull + (uint64_t) kv_format;
    uint32_t rs;
    std::memcpy(&rs, &rope_scale, sizeof(rs));
    h = h * 0x9E3779B97F4A7C15ull + rs;
    h = h * 0x9E3779B97F4A7C15ull + cvec_fingerprint;
    return h;
}

}  // namespace basalt::core
