// tests/core/expert_evict_hot_test.cpp - the --exp expert_evict=1 hotness-aware admission's contract.
//
// The quarantine checklist: "Mismatched expert storage and stale residency. Verify sizes, slot identity, map
// invalidation and in-flight readers."  With set_hot_admission(true), a full cache takes over the coldest slot in
// the layer's range instead of refusing (ExpertCache::take_cold_slot).  This test checks, on caches small enough
// to force eviction:
//   - sizes:        slots()/bytes()/device_slot bounds stay consistent, and a reused slot's bytes match what was
//                   filled into it (fill_slot + verify_slot, whole and partial);
//   - slot identity: the incoming expert owns the victim slot, and the slot's device address is unchanged (an
//                   in-flight reader holding the pointer still addresses the same slot);
//   - map invalidation: the evicted expert's residency returns to kNotResident, so no later lookup hits it;
//   - the coldest-slot choice follows the slot_of touch clock (never-touched slots first, then lowest index).
// Needs a CUDA device (exits 77 without one).
#include "basalt/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
int fails = 0;
void ck(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "expert_evict_hot: FAIL %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    std::string err;
    constexpr int64_t kBlob = 1024;

    // ---- global hot admission: 4 slots, 1 layer, 8 experts.  The first four admissions fill the slots; the
    // fifth finds the cache full and must take over the coldest slot.
    constexpr int64_t kSlots = 4, kExperts = 8;
    basalt::core::ExpertCache cache;
    if (!cache.open(kSlots, 1, kExperts, kBlob, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    ck(cache.slots() == kSlots && cache.full_slots() == kSlots, "slot count");
    ck(cache.bytes() == kSlots * kBlob, "arena bytes");
    cache.set_hot_admission(true);
    ck(cache.hot_admission(), "hot admission on");

    for (int64_t e = 0; e < kSlots; ++e) {
        const int32_t s = cache.admit(0, e);
        ck(s == (int32_t) e, "first-pass admission order");
    }
    ck(cache.resident() == kSlots, "all slots resident");

    // touch the two earliest slots so the coldest choice is unambiguous: slots 2 and 3 stay never-touched
    ck(cache.slot_of(0, 0) == 0, "slot_of(0,0)");
    ck(cache.slot_of(0, 1) == 1, "slot_of(0,1)");
    const uint8_t* addr2_before = cache.device_slot(2);
    ck(addr2_before != nullptr, "device_slot(2) before eviction");

    // a fifth admission (0,4) takes the coldest owned slot: slot2 (never touched, lowest index of the two
    // untouched).  The evicted expert (0,2) leaves the map; (0,4) owns slot2.
    const int32_t got = cache.admit(0, 4);
    ck(got == 2, "eviction took the coldest slot (2)");
    ck(cache.slot_of(0, 4) == 2, "incoming expert owns the victim slot");
    ck(cache.slot_of(0, 2) == basalt::core::kNotResident, "evicted expert left the map");
    ck(cache.evictions() == 1, "eviction counter");
    // in-flight reader: the slot's device address is unchanged, so a pointer taken before the eviction still
    // addresses the same slot
    ck(cache.device_slot(2) == addr2_before, "victim slot address stable across eviction");
    // sizes still consistent after the takeover
    ck(cache.slots() == kSlots && cache.bytes() == kSlots * kBlob, "sizes after eviction");
    ck(cache.device_slot((int32_t) kSlots) == nullptr, "device_slot past the live count is null");

    // the reused slot holds the NEW expert's bytes: fill and read back, whole and partial
    std::vector<uint8_t> blobB((size_t) kBlob, 0xB0);
    std::vector<uint8_t> blobC((size_t) kBlob, 0xC0);
    ck(cache.fill_slot(2, blobB.data(), nullptr, err, 0), "fill_slot reused (whole)");
    ck(cache.verify_slot(2, blobB.data(), err, 0), "verify_slot reused (whole)");
    ck(cache.fill_slot(2, blobC.data(), nullptr, err, 256), "fill_slot reused (partial)");
    {
        std::vector<uint8_t> back((size_t) kBlob, 0);
        ck(cudaMemcpy(back.data(), cache.device_slot(2), (size_t) kBlob, cudaMemcpyDeviceToHost) == cudaSuccess,
           "read back reused slot");
        bool ok = true;
        for (int64_t i = 0; i < 256; ++i) ok = ok && back[(size_t) i] == 0xC0;
        for (int64_t i = 256; i < kBlob; ++i) ok = ok && back[(size_t) i] == 0xB0;
        ck(ok, "partial fill replaced only its prefix");
    }

    // a sixth admission (0,5) takes the next coldest: slot3 (the only untouched slot left); (0,3) leaves the map
    const int32_t got2 = cache.admit(0, 5);
    ck(got2 == 3, "second eviction took slot 3");
    ck(cache.slot_of(0, 3) == basalt::core::kNotResident, "second evicted expert left the map");
    ck(cache.evictions() == 2, "eviction counter 2");
    // the hot slots and the just-admitted ones are still resident
    ck(cache.slot_of(0, 1) == 1, "hot slot survived");
    ck(cache.slot_of(0, 4) == 2, "freshly admitted slot survived");

    cache.close();

    // ---- per-layer hot admission on a FRESH cache (layer_next_ must start clean): each layer evicts within its
    // own range, not the whole arena.  4 slots, 2 layers, 4 experts: layer 0 owns [0,2), layer 1 owns [2,4).
    basalt::core::ExpertCache plcache;
    if (!plcache.open(kSlots, 2, 4, kBlob, err)) {
        std::fprintf(stderr, "open per-layer: %s\n", err.c_str());
        return 1;
    }
    plcache.set_per_layer_admission(true);
    plcache.set_hot_admission(true);
    ck(plcache.admit(0, 0) == 0 && plcache.admit(0, 1) == 1, "per-layer fill layer 0");
    plcache.slot_of(0, 0);   // touch slot0 so slot1 is the coldest in layer 0's range
    const int32_t pl = plcache.admit(0, 2);
    ck(pl == 1, "per-layer eviction stayed in layer 0's range");
    ck(plcache.slot_of(0, 1) == basalt::core::kNotResident, "per-layer evicted expert left the map");
    ck(plcache.slot_of(0, 2) == 1, "per-layer incoming owns the victim");
    // a layer-1 admission still evicts within [2,4), never reaching into layer 0's range
    ck(plcache.admit(1, 0) == 2 && plcache.admit(1, 1) == 3, "per-layer fill layer 1");
    plcache.slot_of(1, 0);
    ck(plcache.admit(1, 2) == 3, "per-layer layer-1 eviction took its own range's coldest");
    ck(plcache.slot_of(1, 1) == basalt::core::kNotResident, "per-layer layer-1 evicted expert left the map");
    plcache.close();

    std::printf("expert_evict_hot: %d failure(s)\n", fails);
    return fails;
}
