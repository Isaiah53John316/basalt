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

// A page's owner count: shared pages (KV block reuse between sessions) are released to the driver
// only when the last owner gives them back.  Refcounting is the substrate for cross-session page
// sharing; until then every page has exactly one owner, as before.
struct PageEntry {
    std::unique_ptr<HeldPage> page;
    unsigned refs = 1;
};

struct HeldPages {
    std::mutex mu;
    std::unordered_map<unsigned long long, PageEntry> pages;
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
            PageEntry& e = held->pages[h];
            e.page = std::move(page);
            e.refs = 1;
            return h;
        };
        s.release = [held](unsigned long long h) {
            const std::lock_guard<std::mutex> lk(held->mu);
            auto it = held->pages.find(h);
            if (it == held->pages.end()) return;
            if (--it->second.refs == 0) held->pages.erase(it);   // the physical page goes with its last owner
        };
        s.retain = [held](unsigned long long h) -> unsigned {
            const std::lock_guard<std::mutex> lk(held->mu);
            auto it = held->pages.find(h);
            return it == held->pages.end() ? 0u : ++it->second.refs;
        };
        s.unretain = [held](unsigned long long h) {
            const std::lock_guard<std::mutex> lk(held->mu);
            auto it = held->pages.find(h);
            if (it != held->pages.end() && --it->second.refs == 0) held->pages.erase(it);
        };
        s.refs = [held](unsigned long long h) -> unsigned {
            const std::lock_guard<std::mutex> lk(held->mu);
            auto it = held->pages.find(h);
            return it == held->pages.end() ? 0u : it->second.refs;
        };
        return s;
    }
    s.create = [](uint64_t bytes, bool* oom) { return vmm::create(bytes, oom); };
    s.release = [](unsigned long long h) { vmm::release(h); };
    s.retain = [](unsigned long long) { return 1u; };   // flat pages have one owner; no sharing to count
    s.unretain = [](unsigned long long) {};
    s.refs = [](unsigned long long) { return 1u; };
    return s;
}

}  // namespace basalt::core
