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

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    flat_ = !vmm::supported() || (gran_ = vmm::granularity()) == 0;
    if (flat_) gran_ = 2ull << 20;   // the same rounding as a typical VMM granularity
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
        for (const Extent& x : a.extents)
            if (vmm::unmap(a.base + x.off, x.bytes, x.handle)) refund(x);
        vmm::release_range(a.base, a.reserved);
    }
    arrays_.clear();
    budget_.reset();
    host_bytes_ = 0;
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    const int64_t want = cells > 0 ? cells + margin_ : 0;
    const int64_t pages = std::min<int64_t>(pages_, (want + page_cells_ - 1) / page_cells_);
    if (pages == 0) return 0;
    return std::min(a.reserved, ((uint64_t) pages * a.page_bytes + a.tail_bytes + gran_ - 1) / gran_ * gran_);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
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
            if (!flat_ && !vmm::unmap(a.base + x.off, x.bytes, x.handle)) {
                recount();
                err = "the driver refused to release a KV pool mapping";
                return false;
            }
            refund(x);
            a.extents.pop_back();
        }
    }
    recount();
    return true;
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

}  // namespace basalt::core
