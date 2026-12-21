// src/core/kv_reservoir.cpp - the driver as a reservoir's page source (kv_reservoir.hpp).
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"

#include <memory>
#include <mutex>
#include <unordered_map>

namespace basalt::core {
namespace {

// On WDDM, creating a physical handle alone need not lower reported free VRAM. If a
// free pool page has no mapping, admission can count it both as a pool page and as
// space for experts. Keep one unused alias for the lifetime of each owned page.
// Session mappings still point at the same physical allocation. No copy is made.
struct HeldPage {
    uint8_t* base = nullptr;
    uint64_t bytes = 0;
    unsigned long long handle = 0;

    ~HeldPage() {
        if (base && (!handle || vmm::unmap(base, bytes, handle))) vmm::release_range(base, bytes);
    }
};

struct HeldPages {
    std::mutex mu;
    std::unordered_map<unsigned long long, std::unique_ptr<HeldPage>> pages;
};

}  // namespace

PageSource vmm_page_source() {
    PageSource s;
    if (platform::gpu_memory_pages()) {
        auto held = std::make_shared<HeldPages>();
        s.create = [held](uint64_t bytes, bool* oom) -> unsigned long long {
            if (oom) *oom = false;
            auto page = std::make_unique<HeldPage>();
            page->bytes = bytes;
            page->base = vmm::reserve(bytes);
            if (!page->base) return 0;
            const auto h = page->handle = vmm::map(page->base, bytes, oom);
            if (!h) return 0;
            const std::lock_guard<std::mutex> lk(held->mu);
            return held->pages.emplace(h, std::move(page)).second ? h : 0;
        };
        s.release = [held](unsigned long long h) {
            const std::lock_guard<std::mutex> lk(held->mu);
            held->pages.erase(h);
        };
        return s;
    }
    s.create = [](uint64_t bytes, bool* oom) { return vmm::create(bytes, oom); };
    s.release = [](unsigned long long h) { vmm::release(h); };
    return s;
}

}  // namespace basalt::core
