// include/basalt/core/kv_block_cache.hpp - block-level prefix KV sharing (--kv-block-share).
//
// A prompt's tokens are hashed into fixed-size blocks.  When a block's content hash matches a cached
// block at the SAME absolute position, with the SAME provenance (model weights, KV quantization format,
// rope scaling, control-vector state), the cached block's K/V bytes are copied byte-for-byte into the
// new session's pool and its page-table entry rewritten.  The KV is then identical without re-running
// the projection, normalization, rope and quantization - exact reuse is bitwise.
//
// The cache is process-wide and keyed by (content hash, provenance, layer).  A cached block keeps its source
// page alive (the reservoir retains it) so its device address stays valid for as long as the cache
// references it.  That retain is the cache's pin: a page it holds has an owner count above one, so the
// reservoir's release (which frees a page only with its last owner's release) never evicts it, and an
// offload that gives pages back must not release one the cache pins (kv_reservoir.hpp's refcounting).
#pragma once

#include "basalt/core/kv_reservoir.hpp"

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace basalt::core {

/// FNV-1a 64 over the block's token bytes: same tokens, same hash.
uint64_t kv_block_hash(const int64_t* tokens, int64_t n);

/// A cache key: the block's content hash, the run's provenance hash and the layer the block belongs to.
/// The layer is part of the key: two layers' identical prefix blocks at the same position are different
/// blocks, and a key without the layer lets layer 1's insert replace layer 0's (kv_block_share_test's
/// layer-identity case).  Callers set `layer` from the layer the block was computed in.
struct KvBlockKey {
    uint64_t content = 0, provenance = 0;
    int layer = 0;
    bool operator==(const KvBlockKey& o) const {
        return content == o.content && provenance == o.provenance && layer == o.layer;
    }
};

struct KvBlockKeyHash {
    size_t operator()(const KvBlockKey& k) const {
        return (size_t) (k.content * 0x9E3779B97F4A7C15ull ^ k.provenance ^
                         ((uint64_t) k.layer * 0xD1B54A32D192ED03ull));
    }
};

/// One cached block: where its bytes live, and where in the token sequence they belong.
struct KvBlockEntry {
    uint8_t* src_addr = nullptr;          ///< the source session's pool page address (device)
    int64_t cell_base = 0;                ///< the absolute token position this block covers
    int64_t cells = 0;                    ///< block size in tokens
    uint64_t src_page_bytes = 0;          ///< bytes per pool array page
    unsigned long long src_handle = 0;    ///< reservoir handle keeping the source page alive (0: none)
    KvReservoir* src_reservoir = nullptr; ///< the reservoir `src_handle` came from: insert retains it, a replace or
                                          ///< clear_provenance unretains it, so the bytes outlive the source arena
    int source_session = -1;              ///< the session that computed this block (-1: unknown)
};

/// The process-wide block cache.  Thread-safe: prefill chunks are read on worker threads.
class KvBlockCache {
public:
    static KvBlockCache& instance();

    /// Remember a block: its source address and provenance.  Retains the source handle so the bytes
    /// outlive the source session's arena.  Replaces any older entry with the same key.
    void insert(const KvBlockKey& key, const KvBlockEntry& e);
    /// The cached block for `key` at absolute position `cell_base`, copied out under the lock; false if absent.
    /// The copy is the point: a raw pointer into the map can be invalidated by a concurrent replace of the
    /// same key or a clear_provenance before the caller reads it.
    bool find(const KvBlockKey& key, int64_t cell_base, KvBlockEntry& out) const;
    /// Drop every entry whose provenance differs from `prov` (a model switch invalidates the cache).
    void clear_provenance(uint64_t prov);

private:
    mutable std::mutex mu_;
    std::unordered_map<KvBlockKey, KvBlockEntry, KvBlockKeyHash> entries_;
};

/// The run's provenance hash: model geometry seed, KV format, rope scale and control-vector state.
/// Two runs share blocks only when all of these match.
uint64_t kv_provenance(uint64_t model_seed, int kv_format, float rope_scale, uint64_t cvec_fingerprint);

}  // namespace basalt::core
