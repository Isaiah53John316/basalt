// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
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
}  // namespace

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
                // a shared extent maps the source's handle: release the mapping only, never the handle.
                ok = x.owned ? vmm::unmap(a.base + x.off, x.bytes, x.handle)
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
    // An array whose reserved range is gone has uncertain backing; every array open() keeps has a base.
    for (const Array& a : arrays_)
        if (a.base == nullptr) return false;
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
                    // a shared extent maps the source's handle: release the mapping only, never the handle.
                    ok = x.owned ? vmm::unmap(a.base + x.off, x.bytes, x.handle)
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
                unsigned long long first_h = 0;
                uint64_t done = at;   // the granules of [at, end) mapped so far
                for (uint64_t g = at; g < end; g += gran_) {
                    const unsigned long long p = reservoir_->take(&oom);
                    if (p == 0 || !vmm::map_handle(a.base + g, gran_, p)) {
                        if (p != 0) {
                            (void) vmm::unmap_only(a.base + g, gran_);
                            reservoir_->give(p);
                        }
                        for (uint64_t g2 = at; g2 < done; g2 += gran_) (void) vmm::unmap_only(a.base + g2, gran_);
                        for (uint64_t q = 0; q < (done - at) / gran_; ++q) {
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
                    if (first_h == 0) first_h = p;
                    a.res_handles.push_back(p);
                    done = g + gran_;
                }
                // one extent for the whole grid line, as the mappings without a reservoir make; its pages are
                // the granule handles just appended to res_handles
                a.extents.push_back({at, end - at, first_h, false, true});
                a.res_paged = true;
            } else {
                const unsigned long long h = flat_ ? 1ull : host ? vmm::map_host(a.base + at, end - at)
                                                                 : vmm::map(a.base + at, end - at);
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
            }
            if (host) {
                budget_->host += end - at;
                budget_->peak_host = std::max(budget_->peak_host, budget_->host);
                budget_->host_mapped += end - at;
                host_bytes_ += end - at;
            } else if (budget_) budget_->device += end - at;
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            if (cudaMemset(a.base + at, 0, (size_t) (end - at)) != cudaSuccess ||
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
    if (any && cudaDeviceSynchronize() != cudaSuccess) {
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
                    // a shared extent maps the source's handle: release the mapping only, never the handle.
                    ok = x.owned ? vmm::unmap(a.base + x.off, x.bytes, x.handle)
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
        // the same walk as `unmap`: this design releases each extent's own handle, so every byte past the cut is
        // reclaimable (no granule is shared with another arena, so none is held back).
        for (auto it = a.extents.rbegin(); it != a.extents.rend() && it->off >= want; ++it) b += it->bytes;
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
        if (share_bytes == 0) continue;
        const size_t share_granules = (size_t) (share_bytes / gran_);
        // Sharing maps complete physical granules.  An extent that spans several granules carries one handle for all
        // of them and cannot be shared granule by granule, so a prefix whose source extents are not one granule each
        // is not shareable (the rule core::ElasticArray::share_prefix_from applies).
        if (sa.extents.size() < share_granules) continue;
        bool granule_sized = true;
        for (size_t g = 0; g < share_granules; ++g)
            if (sa.extents[g].off != (uint64_t) g * gran_ || sa.extents[g].bytes != gran_) { granule_sized = false; break; }
        if (!granule_sized) continue;
        std::string why;
        uint64_t retained = 0;
        for (size_t g = 0; g < share_granules; ++g) {
            const Extent& se = sa.extents[g];
            const unsigned long long h = se.res ? sa.res_handles[g] : se.handle;
            if (!vmm::map_handle(a.base + (uint64_t) g * gran_, gran_, h, /*read_only=*/true)) {
                why = "cannot map a shared KV prefix page";
                break;
            }
            // The shared granule keeps the source's page alive: this arena holds a reference until it releases the
            // mapping, so the source's eviction cannot free the granule under this arena's read-only map.
            if (se.res && reservoir_) {
                reservoir_->retain(h);
                a.res_handles.push_back(h);
                ++retained;
            }
        }
        if (!why.empty()) {
            while (retained > 0) {   // undo the references taken before the failure
                reservoir_->unretain(a.res_handles.back());
                a.res_handles.pop_back();
                --retained;
            }
            if (!src.usable()) src.release_all_mappings();
            release_all_mappings();
            err = "sharing KV prefix pages failed: " + why;
            return 0;
        }
        // Replace this arena's backing over the shared prefix with the shared granules.
        a.extents.erase(std::remove_if(a.extents.begin(), a.extents.end(),
                                       [&](const Extent& x) { return x.off < share_bytes; }),
                        a.extents.end());
        for (size_t g = 0; g < share_granules; ++g) {
            const Extent& se = sa.extents[g];
            a.extents.push_back({(uint64_t) g * gran_, gran_, se.res ? sa.res_handles[g] : se.handle, false, se.res,
                                 /*owned=*/false});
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
    // This arena's extents carry no read-only flag, so no granule is a shared read-only prefix granule and there is
    // nothing to copy-on-write.  (core::ElasticArray tracks a read_only_end; the Array here does not.)
    (void) cells;
    (void) keep_free;
    (void) err;
    return true;
}

uint64_t KvArena::privatize_bytes(int64_t cells) const {
    if (flat_ || ring_ || page_cells_ <= 0) return 0;
    // No granule is read-only-shared (see privatize_from), so nothing would be allocated.
    (void) cells;
    return 0;
}

bool KvArena::has_read_only() const {
    if (flat_) return false;
    // No extent carries a read-only flag, so no array holds a read-only shared prefix granule.
    return false;
}

bool KvArena::needs_privatize(int64_t cells) const {
    if (flat_ || ring_ || page_cells_ <= 0) return false;
    // No granule is read-only-shared (see privatize_from), so nothing overlaps [cells, max_cells).
    (void) cells;
    return false;
}

uint64_t KvArena::shared_bytes() const {
    if (flat_) return 0;
    // No granule is shared with another arena (the Array tracks no shared state), so none is counted.
    return 0;
}

int64_t KvArena::shared_cells() const {
    if (flat_ || ring_ || arrays_.empty() || page_cells_ <= 0) return 0;
    // No granule is read-only-shared, so no cells are covered by a shared prefix.
    return 0;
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
