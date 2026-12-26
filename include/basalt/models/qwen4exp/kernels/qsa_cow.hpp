// include/basalt/models/qwen4exp/kernels/qsa_cow.hpp - where a copy-on-write KV page's bytes live, per pool plane.
//
// --kv-block-share marks a shared logical page; the first divergent decode write copies the page's planes into a
// private slot and rewrites the page-table entry to `n_pages + page` (layer_run.cpp).  The kernels index a pool as
// `plane_base + phys * page_bytes`, so a rewritten entry only finds the copied bytes if the kernel knows the CoW
// range: this struct carries, per plane, the base of that plane's CoW range and the slot stride.  A plane's CoW
// slot for logical page p is `cow[plane] + p * stride` (one granule-aligned slot per page, sized for the whole
// page's plane).  `n_pages` is the threshold: an entry >= it names a CoW slot, an entry below it a pool page.
//
// A null `cow[plane]` means that plane has no CoW range (no --kv-block-share reserve); the kernel then reads the
// pool as before.  The struct is POD so it travels by value in a kernel argument and is capturable in a graph.
#pragma once

#include <cstdint>

namespace basalt::kernels {

struct QsaCow {
    const void* k_pool = nullptr;
    const void* v_pool = nullptr;
    const void* k_q = nullptr;
    const void* v_q = nullptr;
    const void* k_scale = nullptr;
    const void* v_scale = nullptr;
    const void* k_q4 = nullptr;
    const void* v_q4 = nullptr;
    const void* k_q80 = nullptr;
    const void* v_q51 = nullptr;
    int64_t n_pages = 0;   ///< a page-table entry >= this names a CoW slot, not a pool page
    int64_t stride = 0;    ///< bytes from one CoW slot to the next (granule-aligned; one slot per page)
};

}  // namespace basalt::kernels

#ifdef __CUDACC__
namespace basalt::kernels {
/// The base of plane `pool` for page-table entry `page`: the plane's CoW slot when the entry is a CoW slot and the
/// plane has a CoW range, else the plane's own page (`pool + page * page_bytes`).  The caller adds the offset within
/// the page (`intra * elems`), so both cases share one indexing expression.  `page_bytes` is the array's per-page
/// stride in bytes (kv_heads * page_size * bytes-per-cell).
template <class T>
__device__ __forceinline__ T* qsa_cow_base(T* pool, const void* cow, const QsaCow& c, long long page,
                                           long long page_bytes) {
    const unsigned char* base = (cow != nullptr && page >= c.n_pages)
                                    ? reinterpret_cast<const unsigned char*>(cow) + (page - c.n_pages) * (long long) c.stride
                                    : reinterpret_cast<const unsigned char*>(pool) + page * page_bytes;
    return const_cast<T*>(reinterpret_cast<const T*>(base));
}
}  // namespace basalt::kernels
#endif
