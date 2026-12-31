// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <utility>

namespace basalt::core {

uint64_t KvBudget::host_room() const {
    const uint64_t free = platform::pinnable_memory();
    // Leave room for allocations between admission and pinning, above the configured RAM reserve.
    const uint64_t keep = std::max<uint64_t>(platform::ram_reserve(), 512ull << 20);
    const uint64_t capacity = free > keep && free - keep > (512ull << 20) ? free - keep - (512ull << 20) : 0;
    uint64_t pin = 0;
    std::string why;
    return host_pin_budget(pin, why) ? std::min(capacity, pin) : capacity;
}

std::string KvBudget::info() const {
    return "kv_vram_cap_mib=" + std::to_string(limit >> 20) + " kv_vram_used_mib=" + std::to_string(device >> 20) +
           " kv_ram_used_mib=" + std::to_string(host >> 20) +
           " kv_ram_peak_mib=" + std::to_string(peak_host >> 20) + " kv_ram_mapped_mib=" + std::to_string(host_mapped >> 20);
}

bool KvArena::bind_budget(const std::shared_ptr<KvBudget>& budget, std::string& err) {
    if (budget_ && budget_ == budget) return true;
    const uint64_t host_gran = vmm::host_granularity();
    if (!budget || budget_ || !valid() || flat_ || !host_gran || gran_ % host_gran || budget->limit % gran_) {
        err = "shared KV needs compatible device and host VMM and a cap aligned to " + std::to_string(gran_) + " bytes";
        return false;
    }
    const uint64_t base = mapped_bytes();
    if (base > budget->room()) {
        err = "the initial elastic KV allocation exceeds --kv-vram-mib";
        return false;
    }
    budget_ = budget;
    budget_->device += base;
    return true;
}

void KvArena::refund(const Extent& x) {
    if (!budget_) return;
    if (x.host) {
        budget_->host -= x.bytes;
        host_bytes_ -= x.bytes;
    } else budget_->device -= x.bytes;
}

namespace {
// the cards' reservoirs by device (set while a start makes its sessions, on its one thread)
std::vector<KvReservoir*>& card_reservoirs() {
    static std::vector<KvReservoir*> by_device;
    return by_device;
}
// --kv-block-share: whether open() reserves the CoW extension ranges (set before the sessions are made)
bool g_cow_reserve = false;

// the current card's stream for zeroing new pages (made at the first map, while nothing runs; kept for the process)
cudaStream_t zero_stream() {
    constexpr int kCards = 16;
    static std::mutex mu;
    static cudaStream_t streams[kCards] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kCards) {
        (void) cudaGetLastError();
        return nullptr;
    }
    const std::lock_guard<std::mutex> lk(mu);
    if (streams[dev] == nullptr && cudaStreamCreateWithFlags(&streams[dev], cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        streams[dev] = nullptr;
    }
    return streams[dev];
}
}  // namespace

// A shared granule's physical page, refcounted by every extent that maps it (the source and each sharer), so the
// source's eviction cannot free the granule under a destination's read-only map.  The last holder releases the
// handle.  This is the no-reservoir counterpart of the reservoir's retain/unretain; core::ElasticArray::Page
// is the same idea.  Only non-reservoir shared granules carry one (a reservoir-backed granule is kept alive by the
// reservoir's reference).
struct KvArena::Page {
    unsigned long long handle;
    explicit Page(unsigned long long h) : handle(h) {}
    ~Page() {
        if (handle) (void) vmm::release(handle);
    }
    Page(const Page&) = delete;
    Page& operator=(const Page&) = delete;
};

void KvArena::set_cow_reserve(bool on) { g_cow_reserve = on; }

void KvArena::set_card_reservoir(int device, KvReservoir* reservoir) {
    if (device < 0) return;
    std::vector<KvReservoir*>& r = card_reservoirs();
    if ((size_t) device >= r.size()) r.resize((size_t) device + 1, nullptr);
    r[(size_t) device] = reservoir;
}

namespace {
// the current device's reservoir, as set_card_reservoir left it (null: none)
KvReservoir* current_card_reservoir() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    return dev >= 0 && (size_t) dev < card_reservoirs().size() ? card_reservoirs()[(size_t) dev] : nullptr;
}
}  // namespace

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes, int64_t cow_tenants) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    flat_ = !vmm::supported() || vmm::granularity() == 0;
    gran_ = map_granularity();
    reservoir_ = current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        if (flat_) {
            void* p = nullptr;
            a.base = cudaMalloc(&p, (size_t) a.reserved) == cudaSuccess ? (uint8_t*) p : nullptr;
            if (a.base == nullptr) (void) cudaGetLastError();
        } else {
            a.base = vmm::reserve(a.reserved);
        }
        if (a.base == nullptr) {
            err = flat_ ? std::string(kKvNoVram) + " (no virtual memory management: a KV pool is allocated whole, " +
                              std::to_string(a.reserved >> 20) + " MiB)"
                        : "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        // --kv-block-share: a copy-on-write extension range right after the pool, for shared pages this session
        // must diverge from.  Mapped on first CoW, never reserved memory.  Only when the run shares blocks
        // (set_cow_reserve): without it the range is dead address space.
        // Each page's CoW slot holds that array's WHOLE page plane (page_bytes), and cuMemMap needs a
        // granule-aligned address, so a slot is round_up(page_bytes, gran) bytes and the range holds `pages` of
        // them - a slot per page, no overlap, no overrun (the old sizing packed every plane into one page_bytes
        // slot, so adjacent pages overlapped and the last overran).
        if (!flat_ && g_cow_reserve) {
            const uint64_t slot = (a.page_bytes + gran_ - 1) / gran_ * gran_;
            const uint64_t cow_bytes = slot * (uint64_t) pages * (uint64_t) (cow_tenants > 0 ? cow_tenants : 1);
            a.cow_base = cow_bytes ? vmm::reserve(cow_bytes) : nullptr;
            a.cow_slot = slot;
            a.cow_range = cow_bytes;
        }
        arrays_.push_back(a);
    }
    return true;
}

bool KvArena::open_at(const std::vector<uint8_t*>& bases, const std::vector<uint64_t>& page_bytes, int64_t pages,
                      int64_t page_cells, std::string& err) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty() || bases.size() != page_bytes.size() ||
        std::find(page_bytes.begin(), page_bytes.end(), 0ull) != page_bytes.end()) {
        err = "KvArena: empty layout";
        return false;
    }
    flat_ = false;
    gran_ = vmm::supported() ? vmm::granularity() : 0;
    if (gran_ == 0) { err = "KvArena: a borrowed range needs virtual memory management"; return false; }
    reservoir_ = current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        Array a;
        a.page_bytes = page_bytes[i];
        a.reserved = (page_bytes[i] * (uint64_t) pages + gran_ - 1) / gran_ * gran_;
        if (bases[i] == nullptr || (uint64_t) (uintptr_t) bases[i] % gran_ != 0) {
            err = "KvArena: a borrowed range does not start on a granule";
            close();
            return false;
        }
        a.base = bases[i];
        a.borrowed = true;
        arrays_.push_back(a);
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    for (Array& a : arrays_) {
        if (flat_) {
            cudaFree(a.base);
            continue;
        }
        for (size_t j = a.extents.size(); j > 0; --j) {   // from the back: a res extent's pages are the last of res_handles
            const Extent& x = a.extents[j - 1];
            bool ok;
            if (x.res) {   // the pages go back to the reservoir (to the driver when it is gone); the mappings alone are released
                ok = vmm::unmap_only(a.base + x.off, x.bytes);
                if (ok) {
                    for (uint64_t q = 0; q < x.bytes / gran_; ++q) {
                        if (a.res_handles.empty()) break;
                        const unsigned long long h = a.res_handles.back();
                        a.res_handles.pop_back();
                        if (x.owned) {
                            if (reservoir_) reservoir_->give(h);
                            else (void) vmm::release(h);
                        } else if (reservoir_) {
                            reservoir_->unretain(h);   // a shared extent only lets go of its reference
                        }
                    }
                }
            } else {
                // a shared extent maps the source's handle: release the mapping only, never the handle.  An owned
                // extent whose page a shared_ptr<Page> holds lets the Page go with the mapping instead of the handle.
                ok = (x.owned && !x.page) ? vmm::unmap(a.base + x.off, x.bytes, x.handle)
                                          : vmm::unmap_only(a.base + x.off, x.bytes);
            }
            if (ok) refund(x);
        }
        if (!a.borrowed) vmm::release_range(a.base, a.reserved);   // a borrowed range's address belongs to its owner
        if (a.cow_base != nullptr && !a.borrowed) vmm::release_range(a.cow_base, a.cow_range);
    }
    arrays_.clear();
    budget_.reset();
    host_bytes_ = 0;
    reservoir_ = nullptr;
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::map_granularity() {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    return g != 0 ? g : 2ull << 20;   // a flat arena: the same rounding as a typical VMM granularity
}

uint64_t KvArena::array_bytes(uint64_t page_bytes, uint64_t tail_bytes, int64_t pages, int64_t page_cells, int64_t margin_cells,
                              uint64_t gran, int64_t cells) {
    const auto whole = [gran](uint64_t b) { return (b + gran - 1) / gran * gran; };
    const int64_t want = cells > 0 ? cells + margin_cells : 0;
    const int64_t n = std::min<int64_t>(pages, (want + page_cells - 1) / page_cells);
    if (n == 0) return 0;
    return std::min(whole(page_bytes * (uint64_t) pages + tail_bytes), whole((uint64_t) n * page_bytes + tail_bytes));
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    return array_bytes(a.page_bytes, a.tail_bytes, pages_, page_cells_, margin_, gran_, cells);
}

bool KvArena::usable() const {
    // An array whose reserved range is gone, or whose mappings a failed share/privatization released, has uncertain
    // backing; every array open() keeps has a base and is not dead.
    for (const Array& a : arrays_)
        if (a.base == nullptr || a.dead) return false;
    return true;
}

bool KvArena::has_shareable() const {
    if (flat_ || ring_ || arrays_.empty() || page_cells_ <= 0) return false;
    for (const Array& a : arrays_)
        if (a.contents.empty() && a.base != nullptr && a.page_bytes > 0) return true;
    return false;
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
}

void KvArena::release_all_mappings() {
    if (!flat_) {
        // A queued batch window's KV copy (or any in-flight work) may still read these granules, so let the device
        // drain before unmapping - as every other elastic unmap path does (unmap, close, ElasticArray's trim,
        // release_mappings and privatize_from all synchronize first).  Unmapping under a queued copy leaves the
        // driver reading a granule that is reserved-but-unmapped, an access violation at a granule-aligned address.
        (void) cudaDeviceSynchronize();
        for (Array& a : arrays_) {
            for (size_t j = a.extents.size(); j > 0; --j) {   // from the back: a res extent's pages are the last of res_handles
                const Extent& x = a.extents[j - 1];
                bool ok;
                if (x.res) {
                    ok = vmm::unmap_only(a.base + x.off, x.bytes);
                    if (ok) {
                        for (uint64_t q = 0; q < x.bytes / gran_; ++q) {
                            if (a.res_handles.empty()) break;
                            const unsigned long long h = a.res_handles.back();
                            a.res_handles.pop_back();
                            if (x.owned) {
                                if (reservoir_) reservoir_->give(h);
                                else (void) vmm::release(h);
                            } else if (reservoir_) {
                                reservoir_->unretain(h);   // a shared extent only lets go of its reference
                            }
                        }
                    }
                } else {
                    // a shared extent maps the source's handle: release the mapping only, never the handle.  An owned
                    // extent whose page a shared_ptr<Page> holds lets the Page go with the mapping instead.
                    ok = (x.owned && !x.page) ? vmm::unmap(a.base + x.off, x.bytes, x.handle)
                                              : vmm::unmap_only(a.base + x.off, x.bytes);
                }
                if (ok) refund(x);
            }
            a.extents.clear();
            a.res_paged = false;
        }
    }
    recount();
}

uint64_t KvArena::mapped_bytes() const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.mapped();
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += need(a, cells);
    return b;
}

uint64_t KvArena::grow_bytes(int64_t cells) const {
    if (flat_) return 0;   // already backed
    uint64_t b = 0;
    for (const Array& a : arrays_) b += std::max(need(a, cells), a.mapped()) - a.mapped();
    return b;
}

bool KvArena::map(int64_t cells, std::string& err) {
    if (!usable()) {
        recount();
        err = "the KV arena's backing is uncertain";
        return false;
    }
    // new pages are zeroed on a stream of their own and only that is waited for: a wait for the whole device (or the
    // legacy stream) would wait for the queued layers of a prompt read beside the windows too
    const cudaStream_t zs = zero_stream();
    bool any = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            uint64_t end = want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
            // Split an extent exactly at the shared cap. The address range and cell format remain unchanged.
            const bool host = budget_ && !budget_->room();
            if (budget_ && !host) end = at + budget_->gpu_charge(end - at);
            // A card's reservoir backs the device pages, one granule at a time, once an array's first device extent
            // took one from it: those pages go back to the reservoir on `unmap`, not to the driver.  A host extent
            // (past the shared cap) is pinned RAM and never touches it.
            const bool from_res = !flat_ && !host && reservoir_ && reservoir_->active() && (a.extents.empty() || a.res_paged);
            if (from_res) {
                bool oom = false;
                const size_t pushed = a.extents.size();   // the extents rolled back if a granule fails to map
                for (uint64_t g = at; g < end; g += gran_) {
                    const unsigned long long p = reservoir_->take(&oom);
                    if (p == 0 || !vmm::map_handle(a.base + g, gran_, p)) {
                        if (p != 0) {
                            (void) vmm::unmap_only(a.base + g, gran_);
                            reservoir_->give(p);
                        }
                        a.extents.resize(pushed);
                        for (uint64_t g2 = at; g2 < g; g2 += gran_) (void) vmm::unmap_only(a.base + g2, gran_);
                        for (uint64_t q = 0; q < (g - at) / gran_; ++q) {
                            if (a.res_handles.empty()) break;
                            const unsigned long long h = a.res_handles.back();
                            a.res_handles.pop_back();
                            reservoir_->give(h);
                        }
                        recount();
                        (void) cudaGetLastError();
                        err = oom ? std::string(kKvNoVram) + " (the card gave no page for the KV pools)"
                                  : "the card's KV page could not be mapped";
                        return false;
                    }
                    // One extent per granule: prefix sharing maps complete granules and needs each source granule to
                    // carry its own handle, and unmap and privatize cut and swap at granule boundaries.
                    a.extents.push_back({g, gran_, p, false, true});
                    a.res_handles.push_back(p);
                }
                a.res_paged = true;
            } else if (flat_ || host) {
                const unsigned long long h = flat_ ? 1ull : vmm::map_host(a.base + at, end - at);
                if (h == 0) {
                    (void) cudaGetLastError();
                    recount();
                    if (host) {
                        err = "cannot pin " + std::to_string((end - at) >> 20) + " MiB of system RAM for elastic KV" +
                              platform::commit_headroom_note();
                        return false;
                    }
                    size_t fb = 0, tb = 0;
                    (void) basalt::core::gpu_mem_info(&fb, &tb);
                    err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                          std::to_string((end - at) >> 20) + " MiB wanted)";
                    return false;
                }
                a.extents.push_back({at, end - at, h, host});
            } else {
                const size_t pushed = a.extents.size();
                for (uint64_t g = at; g < end; g += gran_) {
                    const unsigned long long h = vmm::map(a.base + g, gran_);
                    if (h == 0) {
                        a.extents.resize(pushed);
                        for (uint64_t g2 = at; g2 < g; g2 += gran_) (void) vmm::unmap_only(a.base + g2, gran_);
                        (void) cudaGetLastError();
                        recount();
                        size_t fb = 0, tb = 0;
                        (void) basalt::core::gpu_mem_info(&fb, &tb);
                        err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                              std::to_string((end - at) >> 20) + " MiB wanted)";
                        return false;
                    }
                    a.extents.push_back({g, gran_, h, false});
                }
            }
            if (host) {
                budget_->host += end - at;
                budget_->peak_host = std::max(budget_->peak_host, budget_->host);
                budget_->host_mapped += end - at;
                host_bytes_ += end - at;
            } else if (budget_) budget_->device += end - at;
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            // the zeroing lands on the zero stream; a contents copy on the legacy stream waits for it first
            const cudaError_t z = zs != nullptr ? cudaMemsetAsync(a.base + at, 0, (size_t) (end - at), zs)
                                                : cudaMemset(a.base + at, 0, (size_t) (end - at));
            if (z != cudaSuccess ||
                (have > 0 && zs != nullptr && cudaStreamSynchronize(zs) != cudaSuccess) ||
                (have > 0 && basalt::core::device_copy(a.base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                recount();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            any = true;
        }
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (any && (zs != nullptr ? cudaStreamSynchronize(zs) : cudaDeviceSynchronize()) != cudaSuccess) {
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    bool synced = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        while (!a.extents.empty() && a.extents.back().off >= want) {
            if (!synced) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("the device failed before the KV pools shrank: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                synced = true;
            }
            const Extent x = a.extents.back();
            bool ok = true;
            if (!flat_) {
                if (x.res) {   // the pages go back to the reservoir (to the driver when it is gone); the mappings alone are released
                    ok = vmm::unmap_only(a.base + x.off, x.bytes);
                    if (ok) {
                        for (uint64_t q = 0; q < x.bytes / gran_; ++q) {
                            if (a.res_handles.empty()) break;
                            const unsigned long long h = a.res_handles.back();
                            a.res_handles.pop_back();
                            if (x.owned) {
                                if (reservoir_) reservoir_->give(h);
                                else (void) vmm::release(h);
                            } else if (reservoir_) {
                                reservoir_->unretain(h);   // a shared extent only lets go of its reference
                            }
                        }
                    }
                } else {
                    // a shared extent maps the source's handle: release the mapping only, never the handle.  An owned
                    // extent whose page a shared_ptr<Page> holds lets the Page go with the mapping instead.
                    ok = (x.owned && !x.page) ? vmm::unmap(a.base + x.off, x.bytes, x.handle)
                                              : vmm::unmap_only(a.base + x.off, x.bytes);
                }
                if (!ok) {
                    recount();
                    err = "the driver refused to release a KV pool mapping";
                    return false;
                }
            }
            refund(x);
            a.extents.pop_back();
            if (a.extents.empty()) a.res_paged = false;   // the next device extent decides again where the pages come from
        }
    }
    recount();
    return true;
}

unsigned long long KvArena::res_handle(size_t i, int64_t page) const {
    if (i >= arrays_.size() || page < 0) return 0;
    const Array& a = arrays_[i];
    const uint64_t off = (uint64_t) page * a.page_bytes;
    size_t h_at = 0;   // the reservoir handles of the extents before this one
    for (const Extent& x : a.extents) {
        if (off < x.off) break;
        if (x.res) {
            const uint64_t within = off - x.off;
            if (within < x.bytes) return a.res_handles[h_at + within / gran_];
        }
        h_at += x.res ? x.bytes / gran_ : 0;
    }
    return 0;
}

uint64_t KvArena::unmap_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the same walk as `unmap`: from the back, while a mapping starts at or above the cut
        for (auto it = a.extents.rbegin(); it != a.extents.rend() && it->off >= want; ++it) b += it->bytes;
    }
    return b;
}

uint64_t KvArena::reclaimable_bytes(int64_t cells) const {
    if (flat_) return 0;
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the same walk as `unmap`: from the back, while a mapping starts at or above the cut.  A shared granule's
        // page stays with its other owner, so only the owned extents' bytes are actually freed.
        for (auto it = a.extents.rbegin(); it != a.extents.rend() && it->off >= want; ++it)
            if (it->owned) b += it->bytes;
    }
    return b;
}

uint64_t KvArena::share_prefix_from(KvArena& src, int64_t prefix_cells, std::string& err) {
    err.clear();
    if (!usable() || !src.usable()) {
        recount();
        err = "the KV arena's backing is uncertain";
        return 0;
    }
    if (this == &src || flat_ || src.flat_ || ring_ || src.ring_ || arrays_.size() != src.arrays_.size() ||
        page_cells_ <= 0 || page_cells_ != src.page_cells_ || gran_ == 0 || gran_ != src.gran_ || prefix_cells <= 0)
        return 0;
    // The full drop below unmaps every granule this arena holds and gives its pages back; a queued window's KV copy
    // (or any in-flight work, including a prompt read mapping beside the serving thread) may still read them, so let
    // the device drain first - as unmap, close, release_all_mappings and privatize_from all do.  Unmapping under a
    // queued copy leaves the driver reading a granule that is reserved-but-unmapped, an access violation at a
    // granule-aligned address.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "cannot synchronize device before sharing KV prefix pages";
        return 0;
    }
    const int64_t immutable_pages = std::min<int64_t>(pages_, prefix_cells / page_cells_);
    uint64_t total_shared = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        Array& a = arrays_[i];
        Array& sa = src.arrays_[i];
        if (!a.contents.empty() || !sa.contents.empty() || a.page_bytes != sa.page_bytes ||
            a.tail_bytes != sa.tail_bytes || a.page_bytes == 0)
            continue;
        const uint64_t immutable_bytes = (uint64_t) immutable_pages * a.page_bytes;
        const uint64_t share_bytes = immutable_bytes / gran_ * gran_;
        const size_t share_granules = (size_t) (share_bytes / gran_);
        // Sharing maps complete physical granules.  An extent that spans several granules carries one handle for all
        // of them and cannot be shared granule by granule, so a prefix whose source extents are not one granule each
        // is not shareable (the rule core::ElasticArray::share_prefix_from applies).
        if (sa.extents.size() < share_granules) continue;
        bool granule_sized = true;
        for (size_t g = 0; g < share_granules; ++g)
            if (sa.extents[g].off != (uint64_t) g * gran_ || sa.extents[g].bytes != gran_) { granule_sized = false; break; }
        if (!granule_sized) continue;
        // The new share replaces this arena's whole backing layout: release every extent it holds - the stale shared
        // granules from an earlier share (owned=false; left in place they would over-report the shared span and block
        // the cell copy's tail writes), the owned granules inside the new shared span, and the owned tail beyond it,
        // which the caller re-backs with map() after the share.  Each releases its mapping and gives its page back (or
        // lets go of its reference); the extents and their reservoir handles are rebuilt empty and aligned.  A
        // zero-granule share still drops the stale shared prefix, leaving the arena backed by nothing it shared.
        if (!a.extents.empty()) {
            size_t h = 0;
            for (Extent& x : a.extents) {
                const uint64_t nh = x.res ? x.bytes / gran_ : 0;
                if (x.res) {
                    (void) vmm::unmap_only(a.base + x.off, x.bytes);
                    for (uint64_t q = 0; q < nh && h < a.res_handles.size(); ++q) {
                        const unsigned long long oh = a.res_handles[h++];
                        if (x.owned) {
                            if (reservoir_) reservoir_->give(oh);
                            else (void) vmm::release(oh);
                        } else if (reservoir_) {
                            reservoir_->unretain(oh);   // a shared extent only lets go of its reference
                        }
                    }
                } else if (x.owned && !x.page) {
                    (void) vmm::unmap(a.base + x.off, x.bytes, x.handle);   // it owns its handle: mapping and handle go together
                } else {
                    (void) vmm::unmap_only(a.base + x.off, x.bytes);        // shared or Page-held: the mapping goes, the handle stays
                }
                if (x.owned) refund(x);
            }
            a.extents.clear();
            a.res_handles.clear();
            a.res_paged = false;
        }
        if (share_bytes == 0) continue;
        // A reservoir-backed source granule can only be referenced by an arena that has the card's reservoir; one
        // without it would map the page with nothing keeping it alive, so it does not share that source at all.
        if (sa.extents[0].res && reservoir_ == nullptr) continue;
        std::string why;
        uint64_t retained = 0;
        for (size_t g = 0; g < share_granules; ++g) {
            const Extent& se = sa.extents[g];
            const unsigned long long h = se.res ? sa.res_handles[g] : se.handle;
            if (!vmm::map_only(a.base + (uint64_t) g * gran_, gran_, h)) {
                why = "cannot map a shared KV prefix page";
                break;
            }
            // A reservoir-backed granule is kept alive by the reservoir's reference, taken here.  A non-reservoir
            // granule is kept alive by the shared_ptr<Page> the success loop below puts on the source's and this
            // arena's extents; the source is marked shared there too, so it reports the sharing and keeps writing
            // the granule in place.
            if (se.res && reservoir_) {
                reservoir_->retain(h);
                a.res_handles.push_back(h);
                ++retained;
                a.res_paged = true;
            }
        }
        // One access change over the whole shared span makes it read-only, the way core::ElasticArray::share_prefix_from
        // does it.  Marking each granule read-only on its own leaves a long run of small access regions, and the
        // copy-on-write granule's device-to-device copy faults on some of them.
        if (why.empty() && !vmm::set_access(a.base, share_bytes, true))
            why = "cannot mark shared KV prefix pages read-only";
        if (!why.empty()) {
            while (retained > 0) {   // undo the references taken before the failure
                reservoir_->unretain(a.res_handles.back());
                a.res_handles.pop_back();
                --retained;
            }
            if (!src.usable()) src.release_all_mappings();
            release_all_mappings();
            for (Array& da : arrays_) da.dead = true;
            err = "sharing KV prefix pages failed: " + why;
            return 0;
        }
        for (size_t g = 0; g < share_granules; ++g) {
            const Extent& se = sa.extents[g];
            const bool use_res = se.res && reservoir_;
            const unsigned long long h = use_res ? sa.res_handles[g] : se.handle;
            std::shared_ptr<Page> page;
            if (!use_res) {
                // The source's granule keeps one Page for as long as it stays shared: a re-share reuses it rather than
                // replacing it.  Replacing would drop the source's own reference - and with the previous sharers gone
                // (their extents dropped by the full drop above) that is the last one, freeing the granule under the
                // source's still-live mapping and leaving the new Page to release the same handle a second time.
                if (sa.extents[g].page == nullptr) sa.extents[g].page = std::make_shared<Page>(h);
                page = sa.extents[g].page;
            }
            sa.extents[g].shared = true;
            a.extents.push_back({(uint64_t) g * gran_, gran_, h, false, use_res, /*owned=*/false, /*shared=*/false,
                                 page});
        }
        total_shared += share_bytes;
    }
    recount();
    return total_shared;
}

bool KvArena::privatize_from(int64_t cells, std::string& err, uint64_t keep_free) {
    if (!usable()) {
        recount();
        err = "the KV arena's backing is uncertain";
        return false;
    }
    if (flat_ || ring_ || page_cells_ <= 0) return true;
    if (!has_read_only()) return true;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "cannot synchronize device before privatizing shared prefix pages";
        return false;
    }
    // The granules that need a private page: the read-only ones overlapping [cells, max_cells).  A shared-but-owned
    // granule (this arena is the source) stays writable in place, so it is never privatized.
    uint64_t need_pages = 0;
    for (const Array& a : arrays_) {
        const uint64_t from = (uint64_t) (cells / page_cells_) * a.page_bytes;
        for (const Extent& x : a.extents)
            if (!x.owned && x.off + x.bytes > from) ++need_pages;
    }
    if (need_pages > 0 && keep_free > 0) {
        const uint64_t free_pages = reservoir_ && reservoir_->active() ? reservoir_->free_pages() : 0;
        const uint64_t fresh = need_pages > free_pages ? (need_pages - free_pages) * gran_ : 0;
        if (fresh > 0) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                err = std::string(kKvNoVram) + " (" + std::to_string(free_b >> 20) + " MiB free; the VRAM reserve of "
                      + std::to_string(keep_free >> 20) + " MiB stays free)";
                return false;
            }
        }
    }
    uint8_t* tmp_va = nullptr;
    struct TmpGuard {
        uint8_t*& va;
        uint64_t bytes;
        ~TmpGuard() { if (va) vmm::release_range(va, bytes); }
    } tmp_guard{tmp_va, gran_};
    bool failed = false;
    for (Array& a : arrays_) {
        if (failed) break;
        const uint64_t from = (uint64_t) (cells / page_cells_) * a.page_bytes;
        size_t h_at = 0;   // the reservoir handles of the extents before the current one
        for (size_t ei = 0; ei < a.extents.size(); ++ei) {
            Extent& x = a.extents[ei];
            const bool is_res = x.res;
            const uint64_t nh = is_res ? x.bytes / gran_ : 0;
            if (x.owned || x.off + x.bytes <= from) {
                h_at += nh;
                continue;
            }
            // A private page for this granule: the card's reservoir when one backs this arena, else the driver.
            bool oom = false;
            const bool from_res = reservoir_ && reservoir_->active();
            unsigned long long np = from_res ? reservoir_->take(&oom) : vmm::create(gran_, &oom);
            if (np == 0) {
                err = oom ? std::string(kKvNoVram) + " (the card gave no page for the copy-on-write granule)"
                          : "cannot create copy-on-write page";
                failed = true;
                break;
            }
            // Copy the granule through a scratch mapping: the shared granule is read-only and the private page is not
            // yet mapped at its address.  The whole granule is copied, including live cells before an unaligned rewind.
            if (!tmp_va && (tmp_va = vmm::reserve(gran_)) == nullptr) {
                if (from_res) reservoir_->give(np);
                else (void) vmm::release(np);
                err = "cannot reserve scratch virtual range for copy-on-write page";
                failed = true;
                break;
            }
            if (!vmm::map_only(tmp_va, gran_, np)) {
                if (from_res) reservoir_->give(np);
                else (void) vmm::release(np);
                err = "cannot map copy-on-write page into scratch range";
                failed = true;
                break;
            }
            // Copy the whole granule straight from the read-only shared mapping into the scratch page (the same
            // device-to-device copy core::ElasticArray::privatize_from makes); the private page is not yet mapped at
            // the granule's address, so the scratch range is the only place the bytes can land before the swap.
            const bool sa_ok = vmm::set_access(tmp_va, gran_, false, &oom);
            const cudaError_t ce = cudaMemcpyAsync(tmp_va, a.base + x.off, (size_t) gran_, cudaMemcpyDeviceToDevice, 0);
            const bool copied = sa_ok && ce == cudaSuccess && cudaStreamSynchronize(0) == cudaSuccess;
            if (!vmm::unmap_only(tmp_va, gran_)) {
                if (from_res) reservoir_->give(np);
                else (void) vmm::release(np);
                tmp_va = nullptr;   // the scratch range may still be mapped; the guard must not free it
                err = "cannot retire copy-on-write scratch page";
                failed = true;
                break;
            }
            if (!copied) {
                if (from_res) reservoir_->give(np);
                else (void) vmm::release(np);
                err = oom ? "out of device memory for copy-on-write page" : "cannot initialize copy-on-write page";
                failed = true;
                break;
            }
            // Swap the mapping: release the shared granule's mapping and let go of its reference, then map the
            // private page in its place and mark the extent owned.
            if (!vmm::unmap_only(a.base + x.off, gran_)) {
                if (from_res) reservoir_->give(np);
                else (void) vmm::release(np);
                err = "cannot unmap shared prefix page";
                failed = true;
                break;
            }
            if (is_res && h_at < a.res_handles.size()) {
                const unsigned long long old_h = a.res_handles[h_at];
                a.res_handles[h_at] = np;
                if (reservoir_) reservoir_->unretain(old_h);
            }
            if (!vmm::map_handle(a.base + x.off, gran_, np)) {
                if (from_res) reservoir_->give(np);
                else (void) vmm::release(np);
                err = "cannot remap copy-on-write page";
                failed = true;
                break;
            }
            x.handle = np;
            x.owned = true;
            x.res = from_res;
            x.shared = false;
            x.page.reset();   // the granule is private now: drop the reference that kept the source's page alive
            if (budget_) budget_->device += gran_;
            h_at += nh;
        }
    }
    if (failed) {
        release_all_mappings();
        for (Array& da : arrays_) da.dead = true;
        return false;
    }
    return true;
}

uint64_t KvArena::privatize_bytes(int64_t cells) const {
    if (flat_ || ring_ || page_cells_ <= 0) return 0;
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t from = (uint64_t) (cells / page_cells_) * a.page_bytes;
        for (const Extent& x : a.extents)
            if (!x.owned && x.off + x.bytes > from) b += x.bytes;
    }
    return b;
}

bool KvArena::has_read_only() const {
    if (flat_) return false;
    for (const Array& a : arrays_)
        for (const Extent& x : a.extents)
            if (!x.owned || x.shared) return true;
    return false;
}

bool KvArena::needs_privatize(int64_t cells) const {
    if (flat_ || ring_ || page_cells_ <= 0) return false;
    for (const Array& a : arrays_) {
        const uint64_t from = (uint64_t) (cells / page_cells_) * a.page_bytes;
        for (const Extent& x : a.extents)
            if (!x.owned && x.off + x.bytes > from) return true;
    }
    return false;
}

uint64_t KvArena::shared_bytes() const {
    if (flat_) return 0;
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        size_t h_at = 0;
        for (const Extent& x : a.extents) {
            const uint64_t nh = x.res ? x.bytes / gran_ : 0;
            bool shared_now = false;
            if (!x.owned) shared_now = true;
            else if (x.shared) {
                // A source's granule is shared while another arena still holds a reference to its page.
                if (x.res) {
                    if (reservoir_)
                        for (uint64_t q = 0; q < nh; ++q)
                            if (reservoir_->refs(a.res_handles[h_at + q]) > 1) { shared_now = true; break; }
                } else shared_now = true;
            }
            if (shared_now) b += x.bytes;
            h_at += nh;
        }
    }
    return b;
}

int64_t KvArena::shared_cells() const {
    if (flat_ || ring_ || arrays_.empty() || page_cells_ <= 0) return 0;
    int64_t pages = pages_;
    for (const Array& a : arrays_) {
        uint64_t shared = 0;
        for (const Extent& x : a.extents)
            if (!x.owned) shared = std::max<uint64_t>(shared, x.off + x.bytes);
        pages = std::min<int64_t>(pages, (int64_t) (shared / a.page_bytes));
    }
    return std::max<int64_t>(pages, 0) * page_cells_;
}

uint64_t KvArena::unique_mapped_bytes(std::unordered_set<unsigned long long>& seen) const {
    if (flat_) return mapped_bytes();   // a flat arena is one whole allocation with no per-granule handles
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        size_t h_at = 0;   // the reservoir handles of the extents before this one
        for (const Extent& x : a.extents) {
            if (x.res) {
                for (uint64_t q = 0; q < x.bytes / gran_; ++q) {
                    const unsigned long long h = a.res_handles[h_at + q];
                    if (seen.insert(h).second) b += gran_;
                }
                h_at += x.bytes / gran_;
            } else if (x.handle != 0 && seen.insert(x.handle).second) {
                b += x.bytes;
            }
        }
    }
    return b;
}

uint64_t KvArena::shared_prefix_for_ptr(const KvArena& other, const void* ptr, const void* other_ptr,
                                        uint64_t& ptr_offset) const {
    ptr_offset = 0;
    if (flat_ || other.flat_ || ptr == nullptr || other_ptr == nullptr || arrays_.size() != other.arrays_.size())
        return 0;
    const auto p = reinterpret_cast<uintptr_t>(ptr);
    const auto op = reinterpret_cast<uintptr_t>(other_ptr);
    for (size_t i = 0; i < arrays_.size(); ++i) {
        const Array& a = arrays_[i];
        const Array& oa = other.arrays_[i];
        if (a.base == nullptr || oa.base == nullptr) continue;
        const auto base = reinterpret_cast<uintptr_t>(a.base);
        if (p < base || p >= base + a.reserved) continue;
        const uint64_t off = (uint64_t) (p - base);
        const auto obase = reinterpret_cast<uintptr_t>(oa.base);
        if (op < obase || op >= obase + oa.reserved || (uint64_t) (op - obase) != off) return 0;
        ptr_offset = off;
        // The shared physical prefix is the destination's read-only granules: its extents marked owned=false, laid
        // down contiguously from offset 0 by share_prefix_from.  The reserved ranges only bound it; the extents carry
        // the actual shared span, so a cell copy skips just the shared pages and still copies the unshared tail
        // (returning the whole reserved range instead made the copy skip the tail too, leaving the previous slot
        // occupant's bytes there).
        uint64_t shared = 0;
        for (const Extent& x : oa.extents)
            if (!x.owned) shared = std::max<uint64_t>(shared, x.off + x.bytes);
        return std::min(shared, std::min(a.reserved, oa.reserved));
    }
    return 0;
}

}  // namespace basalt::core
