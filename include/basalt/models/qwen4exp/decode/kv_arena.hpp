// include/basalt/models/qwen4exp/decode/kv_arena.hpp - the elastic KV pools of one QSA layer.
//
// Each pool array (K and V codes, their scales) gets an address range sized for the whole context, but only the
// pages in use are backed by VRAM or pinned RAM.  The addresses never move, so the captured graphs and every kernel argument that
// points into a pool stay valid; mapping more pages or giving the tail back changes only the backing.  The pools'
// layout is page-major ([page][kv_head][page_size][...]), so the first `n` pages of every array are a prefix of it.
//
// The arena is the layout: which bytes of each array a count of cells needs, and where a mapping starts and ends.  It maps
// and gives back the pages itself: from the driver, or with a KV floor held (--kv-pool full|N) from the card's
// core::KvReservoir.  Under a shared budget (--kv-vram-mib) the bytes past the cap are pinned system RAM instead.
#pragma once

#include "basalt/core/kv_reservoir.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace basalt::core {

/// What a failed map says first when the driver has no VRAM left (the engine then treats the request as short of room, not as an error).
inline constexpr const char* kKvNoVram = "the driver has no VRAM for the KV pools";

/// One engine's elastic arenas. The serving loop serializes growth and release.
struct KvBudget {
    explicit KvBudget(uint64_t bytes) : limit(bytes) {}
    const uint64_t limit;
    uint64_t device = 0, host = 0;
    uint64_t peak_host = 0, host_mapped = 0;   // lifetime high water and cumulative mapping volume
    // A grow may hit the live expert floor before reaching the configured cap.
    // Keep this bound local to the mapping. A later grow can use newly free VRAM.
    struct MapLimit {
        KvBudget* budget;
        uint64_t saved;
        MapLimit(KvBudget* b, uint64_t available) : budget(b), saved(b ? b->map_end : 0) {
            if (b) b->map_end = b->device + b->gpu_charge(available);
        }
        ~MapLimit() { if (budget) budget->map_end = saved; }
        MapLimit(const MapLimit&) = delete;
        MapLimit& operator=(const MapLimit&) = delete;
    };
    uint64_t map_end = UINT64_MAX;
    uint64_t room() const { return std::min(limit, map_end) - device; }
    uint64_t gpu_charge(uint64_t bytes) const { return std::min(bytes, room()); }
    uint64_t host_room() const;
    std::string info() const;
};

class KvArena {
public:
    KvArena() = default;
    ~KvArena();
    KvArena(const KvArena&) = delete;
    KvArena& operator=(const KvArena&) = delete;

    /// The reservoir of a card's KV pages (a KV floor, --kv-pool full|N): every arena opened on `device` while one is set
    /// takes its pages from it and gives them back to it, the same cells at the same cuts as without one, so the card's
    /// sessions share one floor.  Null clears it: the arenas opened from then on map their own.  The reservoir outlives
    /// the arenas opened with it.
    static void set_card_reservoir(int device, KvReservoir* reservoir);
    /// Whether arenas opened from now on reserve their --kv-block-share CoW extension ranges (off by default: the
    /// ranges are address space only, but a whole context's worth per array is not worth holding when no run shares).
    static void set_cow_reserve(bool on);

    /// Reserves one range per array, `page_bytes[i] * pages + tail_bytes[i]` bytes each (rounded up to the
    /// granularity).  The tail is a few rows past the last page that an array keeps once it has any page (the
    /// indexer's spare rows).  Nothing is backed yet.  Without the driver's virtual memory management each range is
    /// allocated whole instead (flat): `map` then only zeroes, `unmap` gives nothing back, and `grow_bytes` is 0.
    /// `cow_tenants` is how many states share this arena's copy-on-write ranges (a grouped session's layers x their
    /// planes): each array's CoW range holds `cow_tenants * pages` granule-aligned slots instead of `pages`, so no two
    /// states' (or two same-size planes of one state's) CoW of the same logical page land on one slot.  1: a private arena.
    bool open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
              const std::vector<uint64_t>& tail_bytes = {}, int64_t cow_tenants = 1);
    /// The same arrays on ranges another (not flat) arena reserved (`bases`, each `page_bytes[i] * pages` bytes rounded up
    /// to the granularity, starting on a granule): this arena backs and gives back pages there, and never releases the
    /// ranges.  The owner outlives it; no two arenas back the same bytes.
    bool open_at(const std::vector<uint8_t*>& bases, const std::vector<uint64_t>& page_bytes, int64_t pages,
                 int64_t page_cells, std::string& err);
    /// Array `i` is a table, not a cache: every byte `map` backs is filled from `bytes` (from the same offset)
    /// instead of zeroed, as far as `bytes` reaches.
    void set_contents(size_t i, std::vector<uint8_t> bytes);
    /// `map` splits each array's new backing at the grid lines of `cells` cells (0: one mapping per call), so a mapping
    /// starts on a grid line or where an earlier `map` stopped; `unmap` gives back every mapping that starts at or above
    /// its cut, however few calls backed it.
    void set_extent_cells(int64_t cells) { extent_cells_ = std::max<int64_t>(cells, 0); }
    /// The pages are a ring (page p of a sequence lives at p % pages): at most `pages` are ever backed, and once they all are,
    /// the arena covers any number of cells. `margin_cells` cells past what `map` is asked for are backed too (the writes
    /// that run ahead of a sequence's end).
    void set_ring(int64_t margin_cells) { ring_ = true; margin_ = std::max<int64_t>(margin_cells, 0); }
    void close();
    /// Charge any base pages already mapped. Called before serving starts.
    bool bind_budget(const std::shared_ptr<KvBudget>& budget, std::string& err);
    uint64_t host_bytes() const { return host_bytes_; }
    bool valid() const { return !arrays_.empty(); }
    /// False once any underlying range has uncertain backing (failed map, remap, access change, or release).
    bool usable() const;
    /// True when this arena holds VMM-backed cache arrays eligible for copy-on-write prefix sharing.
    bool has_shareable() const;
    /// The ranges are allocated whole (no virtual memory management): `unmap` gives nothing back.
    bool flat() const { return flat_; }

    uint8_t* array(size_t i) const { return i < arrays_.size() ? arrays_[i].base : nullptr; }
    int64_t page_cells() const { return page_cells_; }
    int64_t max_cells() const { return pages_ * page_cells_; }
    /// The cells every array has backed now (a whole number of pages).
    int64_t cells() const { return cells_; }
    /// What an array of `pages` pages of `page_bytes` (`page_cells` cells each) and a tail of `tail_bytes` maps to back the
    /// first `cells` cells and `margin_cells` past them: whole pages and whole granules of `gran` bytes, at most the array.
    static uint64_t array_bytes(uint64_t page_bytes, uint64_t tail_bytes, int64_t pages, int64_t page_cells, int64_t margin_cells,
                                uint64_t gran, int64_t cells);
    /// The granule an arena on the current device maps in: the VMM granularity, or 2 MiB where an arena is allocated whole.
    static uint64_t map_granularity();
    /// Total backing across tiers now, and what backing the first `cells` cells takes.
    uint64_t mapped_bytes() const;
    /// The bytes array `i` has backed now.
    uint64_t mapped_bytes(size_t i) const { return i < arrays_.size() ? arrays_[i].mapped() : 0; }
    /// The address granularity ranges are reserved and backed in.
    uint64_t granularity() const { return gran_; }
    uint64_t bytes_for(int64_t cells) const;
    /// The bytes `map(cells)` would add across tiers (0 when already covered).
    uint64_t grow_bytes(int64_t cells) const;

    /// Backs at least the first `cells` cells (whole pages, at most the context).  The new bytes are zeroed on the
    /// legacy stream before this returns, so a fresh page reads as a page a fresh session zeroed.  On failure what was
    /// mapped stays and `err` says why.
    bool map(int64_t cells, std::string& err);
    /// Gives back the backing past the first `cells` cells, as far as whole mappings allow (a mapping that also holds
    /// cells below `cells` stays).  Waits for the device first.
    bool unmap(int64_t cells, std::string& err);
    /// The bytes `unmap(cells)` would release: whole mappings only, the same cut as `unmap`. 0: it changes nothing.
    uint64_t unmap_bytes(int64_t cells) const;
    /// The card's KV reservoir (null: none): a session's CoW pages come from it.
    KvReservoir* reservoir() const { return reservoir_; }
    /// Array `i`'s copy-on-write extension range: contiguous address space right after the array's reserved
    /// range, sized for `pages` whole pages, for shared-page CoW (--kv-block-share).  Null: none.
    uint8_t* cow_base(size_t i) const { return i < arrays_.size() ? arrays_[i].cow_base : nullptr; }
    /// Bytes from one CoW slot to the next in array `i`'s range: round_up(page_bytes, granularity), so a slot
    /// holds the array's whole page plane at a granule-aligned address (cuMemMap's requirement).
    uint64_t cow_slot(size_t i) const { return i < arrays_.size() ? arrays_[i].cow_slot : 0; }
    /// The reservoir handle backing logical page `page` of array `i` (0: the page is not reservoir-backed or not
    /// mapped).  A block-share cache entry retains it so the source page's bytes outlive the source arena.
    unsigned long long res_handle(size_t i, int64_t page) const;
    /// Physical device bytes `unmap(cells)` would actually free (excludes COW-shared granules still held by another arena).
    uint64_t reclaimable_bytes(int64_t cells) const;
    /// Maps complete immutable physical prefix granules of `src` strictly within `[0, prefix_cells)` read-only at the
    /// same offsets in this arena (zero copy, zero new physical VRAM). Returns total bytes shared across arrays.
    uint64_t share_prefix_from(KvArena& src, int64_t prefix_cells, std::string& err);
    /// Ensures all backed granules overlapping `[cells, max_cells)` are privately writable (copy-on-write).
    bool privatize_from(int64_t cells, std::string& err, uint64_t keep_free = 0);
    /// Physical bytes `privatize_from(cells)` would allocate for still-shared granules (`use_count > 1`).
    uint64_t privatize_bytes(int64_t cells) const;
    /// No-sync check whether any array currently holds read-only shared prefix granules.
    bool has_read_only() const;
    /// No-sync check whether any read-only shared prefix granule overlaps `[cells, max_cells)`.
    bool needs_privatize(int64_t cells) const;
    /// Total bytes backed by physical granules currently shared with at least one other arena.
    uint64_t shared_bytes() const;
    /// Complete cells covered by read-only shared prefix granules across all cache arrays (same min-page basis as cells()).
    int64_t shared_cells() const;
    /// Physical bytes mapped by this arena not yet counted in `seen` (inserts their handles into `seen`).
    uint64_t unique_mapped_bytes(std::unordered_set<unsigned long long>& seen) const;
    /// If `ptr` lies within one of this arena's arrays and `other_ptr` lies at the same offset in `other`'s matching
    /// array, returns the shared physical byte prefix `[0, returned)` and sets `ptr_offset`; otherwise 0.
    uint64_t shared_prefix_for_ptr(const KvArena& other, const void* ptr, const void* other_ptr,
                                   uint64_t& ptr_offset) const;

private:
    // `owned`: this arena owns `handle` and must give/release it when the extent goes; a shared prefix extent maps
    // the SOURCE's handle read-only and must not give or release it (the source owns and releases it).  `shared`:
    // this granule's page is shared with another arena (set on the source's granules when they are shared, so the
    // source reports them too); a shared-but-owned granule stays writable - the source writes it in place and every
    // sharer reads the new bytes.  `page`: for a shared granule whose page is not reservoir-backed, the reference
    // that keeps the source's physical page alive while any arena still maps it - the source and every sharer hold
    // it and the last to let go releases the handle, the no-reservoir counterpart of the reservoir's retain (a
    // reservoir-backed granule is kept alive by the reservoir's reference instead, so its extent carries no page).
    struct Page;
    struct Extent { uint64_t off, bytes; unsigned long long handle; bool host = false, res = false, owned = true, shared = false;
                    std::shared_ptr<Page> page; };
    std::shared_ptr<KvBudget> budget_;
    uint64_t host_bytes_ = 0;
    void refund(const Extent& x);
    struct Array {
        uint8_t* base = nullptr;   // the reserved address range (or the whole allocation when flat)
        bool borrowed = false;     // open_at: the range is another arena's reservation; close leaves its address alone
        uint64_t page_bytes = 0;
        uint64_t tail_bytes = 0;
        uint64_t reserved = 0;
        std::vector<uint8_t> contents;
        std::vector<Extent> extents;   // back to back from offset 0
        std::vector<unsigned long long> res_handles;   // the reservoir pages behind the res extents, in order:
                                                        // a res extent of `bytes` holds bytes / gran_ of them
        bool res_paged = false;   // its device extents come from the card's reservoir until it holds none again
        bool dead = false;        // a failed share or privatization released the mappings and poisoned the arena
        uint8_t* cow_base = nullptr;   // --kv-block-share CoW extension range, right after `reserved` (null: none)
        uint64_t cow_slot = 0;         // bytes per CoW slot in that range: round_up(page_bytes, gran)
        uint64_t cow_range = 0;        // the whole CoW range reserved (cow_slot * pages * cow_tenants), for close()
        uint64_t mapped() const { return extents.empty() ? 0 : extents.back().off + extents.back().bytes; }
    };
    uint64_t need(const Array& a, int64_t cells) const;
    void recount();
    void release_all_mappings();
    std::vector<Array> arrays_;
    int64_t pages_ = 0;
    int64_t page_cells_ = 0;
    int64_t cells_ = 0;
    int64_t extent_cells_ = 0;
    bool ring_ = false;
    int64_t margin_ = 0;
    uint64_t gran_ = 0;
    bool flat_ = false;   // no virtual memory management: every range is one allocation, backed from the start
    KvReservoir* reservoir_ = nullptr;   // the card's, as set when the arena was opened
};

}  // namespace basalt::core
