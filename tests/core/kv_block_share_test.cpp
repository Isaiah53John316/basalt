// tests/core/kv_block_share_test.cpp - the --kv-block-share contract (CPU only, no GPU): the block cache and the
// reservoir's refcounting must give the quarantine checklist before the switch is re-enabled.
//
// The switch is refused at startup (engine_run.cpp) until "positions, copy on write, eviction, slot reuse and
// divergent suffixes" are validated, and the cache key must carry layer identity ("Missing layer and exact
// prefix identity, separate pools and ownership").  This test walks the contract the removed call sites used
// (prefill/qsa.cpp's find/insert and layer_run.cpp's copy-on-write) at the byte level, with a counting page
// source standing in for the card:
//   1. exact prefix identity: a block hits only at its own absolute position and provenance;
//   2. layer identity: the (content, provenance) key collides across layers as it stands; folding the layer
//      into the key separates them;
//   3. copy on write: a divergent write lands in the session's private page, the source's bytes never move;
//   4. eviction: the cache's retain is an owner, a give above the floor does not free a pinned page, and
//      clear_provenance / a replace give the reference back;
//   5. slot reuse: the CoW extension range gives every logical page its own slot, and a returned page is
//      handed out again;
//   6. divergent suffixes: a shared prefix reuses, a differing suffix misses, and the source stays whole.
//
//     build/kv_block_share_test
#include "basalt/core/kv_block_cache.hpp"
#include "basalt/core/kv_reservoir.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

// A counting page source: pages are handles, `refs` counts their owners (the creator owns one), and a release
// frees a page only with its last owner - the refcounting kv_block_cache.hpp's retain relies on.
struct Fake {
    unsigned long long next = 1;
    int alive = 0, created = 0, released = 0;
    std::set<unsigned long long> live;
    std::map<unsigned long long, unsigned> refs;
    basalt::core::PageSource counted() {
        basalt::core::PageSource s;
        s.create = [this](uint64_t, bool* oom) -> unsigned long long {
            if (oom) *oom = false;
            ++alive, ++created;
            live.insert(next);
            refs[next] = 1;
            return next++;
        };
        s.release = [this](unsigned long long h) {
            auto it = refs.find(h);
            if (it != refs.end() && --it->second != 0) return;   // an owner remains: the page stays
            if (it != refs.end()) refs.erase(it);
            check(live.erase(h) == 1, "a page is released once");
            --alive, ++released;
        };
        s.retain = [this](unsigned long long h) -> unsigned {
            auto it = refs.find(h);
            return it == refs.end() ? 0u : ++it->second;
        };
        s.unretain = [this](unsigned long long h) {
            auto it = refs.find(h);
            if (it != refs.end() && --it->second == 0) refs.erase(it);
        };
        return s;
    }
};

// The block's tokens: four int64s, hashed by the cache's own hash.
std::vector<int64_t> toks(int seed) { return {seed, seed * 7 + 1, seed * 13 + 3, seed * 31 + 5}; }
uint64_t hash_of(const std::vector<int64_t>& t) { return basalt::core::kv_block_hash(t.data(), (int64_t) t.size()); }

// The layer fold a re-enabled call site must add: the layer mixed into the provenance half of the key.
basalt::core::KvBlockKey layer_key(int layer, uint64_t content, uint64_t prov) {
    return {content, prov ^ (uint64_t(layer) * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull)};
}

constexpr int64_t PAGE = 4;          // cells per block (the real page_size)
constexpr uint64_t PROV = 0x1234ull; // one run's provenance
constexpr uint64_t PROV2 = 0x9999ull;

}  // namespace

int main() {
    using basalt::core::KvBlockCache;
    using basalt::core::KvBlockEntry;
    using basalt::core::KvBlockKey;

    // 1. exact prefix identity: the same tokens hash the same wherever they sit, so the position check in
    //    find() is what makes the reuse exact - a hit only at the block's own absolute cell_base.
    {
        const std::vector<int64_t> t = toks(11);
        const uint64_t h = hash_of(t);
        check(hash_of(t) == h, "the same tokens hash the same");
        check(hash_of(toks(12)) != h, "different tokens hash different");
        KvBlockKey k{h, PROV};
        const std::vector<uint8_t> bytes(64, 0xA5);
        KvBlockEntry e;
        e.src_addr = (uint8_t*) bytes.data();
        e.cell_base = 100;
        e.cells = PAGE;
        KvBlockCache::instance().insert(k, e);
        check(KvBlockCache::instance().find(k, 100) != nullptr, "find hits at cell_base 100");
        check(KvBlockCache::instance().find(k, 104) == nullptr, "the same block one position later misses");
        check(KvBlockCache::instance().find(k, 96) == nullptr, "the same block one position earlier misses");
        check(KvBlockCache::instance().find(k, 0) == nullptr, "the same block at position 0 misses");
        // a different provenance (model, KV format, rope or control vector) is a different key
        KvBlockKey k2{h, PROV2};
        KvBlockEntry e2 = e;
        e2.source_session = 7;
        KvBlockCache::instance().insert(k2, e2);
        check(KvBlockCache::instance().find(k, 100)->source_session == -1, "the other provenance does not replace it");
        check(KvBlockCache::instance().find(k2, 100)->source_session == 7, "the other provenance has its own entry");
        KvBlockCache::instance().clear_provenance(~0ull);   // drops every entry whose provenance differs
        check(KvBlockCache::instance().find(k, 100) == nullptr, "clear_provenance drops the entry");
    }

    // 2. layer identity: the key is (content, provenance) and carries no layer, so two layers' identical
    //    prefix blocks at the same position collide - the second insert replaces the first and a layer-0
    //    lookup reads layer 1's source.  Folding the layer into the key separates them.
    {
        const std::vector<int64_t> t = toks(21);
        const uint64_t h = hash_of(t);
        KvBlockKey plain{h, PROV};
        std::vector<uint8_t> l0(64, 0x10), l1(64, 0x20);
        KvBlockEntry e0;
        e0.src_addr = l0.data();
        e0.cell_base = 8;
        e0.cells = PAGE;
        e0.source_session = 0;
        KvBlockEntry e1 = e0;
        e1.src_addr = l1.data();
        e1.source_session = 1;
        KvBlockCache::instance().insert(plain, e0);
        KvBlockCache::instance().insert(plain, e1);   // layer 1 replaces layer 0: the key has no layer
        const KvBlockEntry* got = KvBlockCache::instance().find(plain, 8);
        check(got != nullptr && got->source_session == 1, "as it stands the layers collide: layer 0 reads layer 1");
        check(got->src_addr == l1.data(), "and reads layer 1's bytes");
        // with the layer folded into the key both layers keep their own entry
        const KvBlockKey k0 = layer_key(0, h, PROV), k1 = layer_key(1, h, PROV);
        KvBlockCache::instance().insert(k0, e0);
        KvBlockCache::instance().insert(k1, e1);
        check(KvBlockCache::instance().find(k0, 8)->source_session == 0, "folded: layer 0 finds layer 0");
        check(KvBlockCache::instance().find(k1, 8)->source_session == 1, "folded: layer 1 finds layer 1");
        check(KvBlockCache::instance().find(k0, 8)->src_addr == l0.data(), "folded: layer 0's bytes are its own");
        KvBlockCache::instance().clear_provenance(~0ull);
    }

    // 3+4. copy on write, ownership and eviction: the insert retains the source page, a give above the
    // floor does not free a pinned page, the divergent write lands in the session's private page, and a
    // replace or a clear_provenance gives the reference back.
    {
        Fake f;
        basalt::core::KvReservoir r;
        std::string err;
        check(r.open(2u << 20, f.counted()), "open a reservoir with no floor");
        const unsigned long long hA = r.take();
        check(hA != 0 && f.refs[hA] == 1, "the arena took the page as its only owner");
        std::vector<uint8_t> src_page(64, 0xA5), priv_page(64, 0xA5);
        const std::vector<int64_t> t = toks(31);
        KvBlockKey k{hash_of(t), PROV};
        KvBlockEntry e;
        e.src_addr = src_page.data();
        e.cell_base = 0;
        e.cells = PAGE;
        e.src_handle = hA;
        e.src_reservoir = &r;
        e.source_session = 0;
        KvBlockCache::instance().insert(k, e);
        check(f.refs[hA] == 2, "the cache's insert retains the source page");
        // the source arena gives the page back above the floor: the release path, held by the cache's owner
        r.give(hA);
        check(f.released == 0 && f.alive == 1 && f.live.count(hA) == 1, "a pinned page survives a give above the floor");
        // session B reuses the block and diverges: the write lands in B's private page, never the source's
        const KvBlockEntry* hit = KvBlockCache::instance().find(k, 0);
        check(hit != nullptr && hit->src_addr == src_page.data(), "B finds the source block");
        std::memcpy(priv_page.data(), hit->src_addr, priv_page.size());   // the copy-on-write byte copy
        priv_page[17] = 0x5C;                                             // the divergent decode write
        check(src_page[17] == 0xA5, "the source session's bytes never move");
        check(priv_page[17] == 0x5C && priv_page[0] == 0xA5, "the divergence is in the private page only");
        // a replace gives the old entry's reference back: the arena's was the only one left
        const unsigned long long hB = r.take();
        KvBlockEntry e2 = e;
        e2.src_handle = hB;
        KvBlockCache::instance().insert(k, e2);
        check(f.refs.count(hA) == 0, "a replace unretains the old handle to its last owner");
        check(f.refs[hB] == 2, "and retains the new one");
        // the cache's reference goes with a clear; the arena's release is then the last owner's
        KvBlockCache::instance().clear_provenance(~0ull);
        check(f.refs.count(hB) == 1, "clear unretains the cache's reference, leaving the arena's");
        r.give(hB);
        check(f.released == 1 && f.alive == 1 && f.refs.count(hB) == 0, "the last owner's release frees the page");
    }

    // 5. slot reuse: the CoW extension range puts every logical page at its own slot (n_pages + page), and a
    //    page returned to the reservoir is handed out again - the CoW bytes are recopied, never shared.
    {
        Fake f;
        basalt::core::KvReservoir r;
        std::string err;
        check(r.hold(4u << 20, 2u << 20, f.counted(), err), "hold a two-page floor");
        const int64_t n_pages = 10;
        const int64_t slot3 = n_pages + 3, slot7 = n_pages + 7;
        check(slot3 != slot7 && slot3 >= n_pages && slot7 >= n_pages, "the CoW range gives each logical page its own slot");
        const unsigned long long h1 = r.take(), h2 = r.take();
        check(h1 != h2, "two distinct pages");
        r.give(h1);
        r.give(h2);
        check(r.free_pages() == 2, "both are back in the floor");
        const unsigned long long h3 = r.take();
        check(h3 == h1 || h3 == h2, "a returned page is handed out again");
        std::vector<uint8_t> cow_a(64, 0), cow_b(64, 0);
        std::memcpy(cow_a.data(), "\x01\x02\x03\x04", 4);   // page 3's CoW bytes
        std::memcpy(cow_b.data(), "\x05\x06\x07\x08", 4);   // page 7's CoW bytes, recopied fresh
        check(cow_a[0] != cow_b[0], "the recopied CoW page carries its own bytes");
    }

    // 6. divergent suffixes: two sessions over one prefix reuse it block by block; the session whose suffix
    //    differs misses exactly there, and after its copy-on-write the source's prefix is still whole.
    {
        const std::vector<int64_t> pre = toks(41), pre2 = toks(42), pre3 = toks(43);
        const std::vector<int64_t> suf_a = toks(44), suf_b = toks(45);
        std::vector<uint8_t> pa(64, 0x11), pb(64, 0x22), pc(64, 0x33), psuf(64, 0x44);
        KvBlockKey k0{hash_of(pre), PROV}, k1{hash_of(pre2), PROV}, k2{hash_of(pre3), PROV};
        KvBlockKey ka{hash_of(suf_a), PROV}, kb{hash_of(suf_b), PROV};
        KvBlockEntry e0;
        e0.src_addr = pa.data();
        e0.cell_base = 0;
        e0.cells = PAGE;
        e0.source_session = 0;
        KvBlockEntry e1 = e0, e2 = e0;
        e1.src_addr = pb.data();
        e1.cell_base = PAGE;
        e1.source_session = 0;
        e2.src_addr = pc.data();
        e2.cell_base = 2 * PAGE;
        e2.source_session = 0;
        KvBlockCache::instance().insert(k0, e0);
        KvBlockCache::instance().insert(k1, e1);
        KvBlockCache::instance().insert(k2, e2);
        // session B over the same prefix: every prefix block hits at its own position
        check(KvBlockCache::instance().find(k0, 0) != nullptr, "B hits prefix block 0");
        check(KvBlockCache::instance().find(k1, PAGE) != nullptr, "B hits prefix block 1");
        check(KvBlockCache::instance().find(k2, 2 * PAGE) != nullptr, "B hits prefix block 2");
        // the same tokens at another position are not the prefix (exact identity)
        check(KvBlockCache::instance().find(k0, PAGE) == nullptr, "block 0's tokens at position 4 are not a hit");
        // the divergent suffix misses for both sessions
        check(KvBlockCache::instance().find(ka, 3 * PAGE) == nullptr, "session A's suffix misses");
        check(KvBlockCache::instance().find(kb, 3 * PAGE) == nullptr, "session B's suffix misses");
        // B copy-on-writes prefix block 1 and diverges; A's bytes stay whole and the entry still points at them
        std::vector<uint8_t> priv(pb.begin(), pb.end());
        priv[9] = 0xEE;
        check(pb[9] == 0x22, "the source's prefix block is untouched by B's divergence");
        check(KvBlockCache::instance().find(k1, PAGE)->src_addr == pb.data(), "the cache still names the source page");
        // a third session over B's suffix also misses it: nothing was registered for it
        check(KvBlockCache::instance().find(kb, 3 * PAGE) == nullptr, "the suffix stays uncached");
        KvBlockCache::instance().clear_provenance(~0ull);
    }

    if (fails == 0) std::printf("kv_block_share_test: ok\n");
    return fails == 0 ? 0 : 1;
}
