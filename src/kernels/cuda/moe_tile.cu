// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products over moe_plan's groups, FP32 accumulation. NVFP4 runs on the pipelined kernels of kernels/cuda/expert_tma.cuh
// with f16 activation rows at xh_pos; MXFP8 on expert_tile.cuh's own kernels with bf16 rows at xh_pos. An entry's bits
// do not depend on the tile shape or the pairs beside it (expert_tile.cuh), so the shapes below serve every window.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/core/diag.hpp"
#include "kernels/cuda/expert_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

constexpr int kHidden = 2048, kFf = 512;   // the widths the kernels are built for (Qwen3.6-35B-A3B)
constexpr int kMaxTileDevs = 64;

void check_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

void check(const char* what) { check_err(cudaGetLastError(), what); }

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
template<bool PDL>
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    if constexpr (PDL) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// the same pairs as one bf16 word (the MXFP8 products' activations)
__global__ void rows_bf16_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// Gate/up: up to kSmallGateUp pairs on discrete GPUs stages FP32 rows directly (32 gate + 32 up rows by 8 entries over
// 4 stages, skipping rows_kernel); above that, rows_kernel packs f16 rows first. Discrete GPUs use full-K bulk CTA copies
// (16 + 16 rows by 8 entries, 1 stage) up to kBulkGateUp pairs, 32 + 32 rows by 16 entries (KS=512, 2 stages, 4 producer
// warps) up to kMidGateUp pairs, and 64 + 64 rows by 32 entries (2 stages, 4 producer warps) above. Compact integrated
// GPUs keep the single-producer shapes: full-K bulk copies below kCompactGateUp pairs, 32 + 32 by 16 (KS=512, 2 stages)
// up to kMidGateUp pairs, and 64 + 64 by 16 (3 stages) above.
using GateUpSmall = xt::TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulk = xt::TmaCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
using GateUpMid = xt::TmaCfg<kHidden, 4, 16, 2, false, 512, 4>;
using GateUp = xt::TmaCfg<kHidden, 8, 32, 2, false, 256, 4>;
using GateUpMidCompact = xt::TmaCfg<kHidden, 4, 16, 2, false, 512>;
using GateUpCompact = xt::TmaCfg<kHidden, 8, 16, 3>;
constexpr int kSmallGateUp = 8;
constexpr int kBulkGateUp = 192;
constexpr int kCompactGateUp = 256;
constexpr int kMidGateUp = 1024;

// Down (ff == 512): discrete GPUs stream full-K weight slices via persistent bulk CTA copies with evict-first L2 hint over
// 2 stages, scaling from 64 rows by 8 entries (up to kSmallDown pairs, keeping wide SM counts filled) to 128 rows by 8
// entries (up to kMidDown pairs) and 64 rows by 16 entries above. Compact integrated GPUs use 32 rows by 8 entries
// (full-K bulk) below kCompactDown pairs and 128 rows by 16 entries from there. Tensor-parallel ff == 256 uses Down256
// below kWideDown pairs and DownWide256 from there.
using DownBulk = xt::TmaCfg<kFf, 2, 8, 2, false, kFf, 1>;
using DownBulk64 = xt::TmaCfg<kFf, 4, 8, 2, false, kFf, 1>;
using DownBulk128 = xt::TmaCfg<kFf, 8, 8, 2, false, kFf, 1>;
using DownBulk64T16 = xt::TmaCfg<kFf, 4, 16, 2, false, kFf, 1>;
using DownWide = xt::TmaCfg<kFf, 8, 16, 2>;
using Down256 = xt::TmaCfg<256, 4, 8, 2, false, 256, 1>;
using DownWide256 = xt::TmaCfg<256, 8, 16, 2>;
constexpr int kSmallDown = 16;
constexpr int kMidDown = 128;
constexpr int kCompactDown = 1024;
constexpr int kWideDown = 1024;
// The 5060 Ti class's tuned tile shapes (huimengya's turbo fork, moe_cfg 1..5; 0 keeps the shapes above): the S shapes
// carry the small windows' few experts at two or three blocks an SM, S5 with 512-value stages (288-byte bursts).
using GateUpS1 = xt::TmaCfg<kHidden, 4, 8, 2, true, 256, 4>;    // 40.0 KB -> 2 blk/SM
using GateUpS2 = xt::TmaCfg<kHidden, 4, 8, 3, false, 256, 4>;   // 40.4 KB -> 2 blk/SM (f16 act)
using GateUpS3 = xt::TmaCfg<kHidden, 4, 8, 2, false, 256, 2>;   // 26.9 KB -> 3 blk/SM (f16 act)
using GateUpS4 = xt::TmaCfg<kHidden, 2, 8, 3, false, 256, 2>;   // 26.6 KB -> 3 blk/SM, CW=2 finer tiles
using GateUpS5 = xt::TmaCfg<kHidden, 2, 8, 2, false, 512, 4>;   // 35.1 KB -> 2 blk/SM, KS=512 (288B bursts)
using DownS3 = xt::TmaCfg<kFf, 4, 8, 2, false, 256, 2>;
using DownS4 = xt::TmaCfg<kFf, 2, 8, 2, false, 256, 2>;
// Integrated GPUs up to this SM count stream full-K weight slices via persistent bulk CTA copies with evict-first L2 hint.
constexpr int kCompactSmMax = 64;

// MXFP8 (expert_tile.cuh's kernels; rows twice NVFP4's bytes): below kMxNarrow pairs 64 weight rows an item by 8 entries
// over three stages (more items: a few experts' rows still fill the card), then 128 rows by 8, 128 rows by 16 over two
// stages from kMxMid, and 64 rows by 32 from kMxWide, where most experts have more than 16 entries.
constexpr int kMxNarrow = 24, kMxMid = 128, kMxWide = 1024;
template<int K> using MxNarrow = xt::Cfg<xt::kMxfp8, K, 8, 64, 3>;
template<int K> using MxSmall = xt::Cfg<xt::kMxfp8, K, 8, 128, 3>;
template<int K> using MxMid = xt::Cfg<xt::kMxfp8, K, 16, 128, 2>;
template<int K> using MxWide = xt::Cfg<xt::kMxfp8, K, 32, 64, 2>;

// down_kernel's finish, never run here (fin is false): the pairs' rows are the call's output
struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

xt::Plan plan_of(const TilePlan& p) {
    xt::Plan x;
    x.ptr = p.ptr;
    x.start = p.start;
    x.n_groups = p.n_groups;
    x.dst = p.dst;
    x.tok = p.tok;
    return x;
}

NativeExpertLayout layout_of(const Experts& e) {
    NativeExpertLayout L;
    const bool mx = e.type == xt::kMxfp8;
    L.gu_type = L.d_type = L.up_type = mx ? xt::kMxfp8 : xt::kNvfp4;
    L.n_embd = e.hidden;
    L.n_ff = e.ff;
    L.gu_row = L.up_row = mx ? (size_t) e.hidden / 128 * 132 : (size_t) e.hidden / 64 * 36;
    L.d_row = mx ? (size_t) e.ff / 128 * 132 : (size_t) e.ff / 64 * 36;
    L.up_off = (size_t) e.ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    // NVFP4: expert_scale reads the FP32 tail (moe_ffn.hpp's tail_offset) at bytes - 16; MXFP8 has none
    L.bytes = L.down_off + (size_t) e.hidden * L.d_row + (mx ? 0 : 16);
    return L;
}

void ensure_smem(const void* kern, size_t smem) {
    if (smem <= 44 * 1024) return;
    static thread_local std::vector<std::pair<const void*, int>> set_kerns;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    for (const auto& kd : set_kerns) {
        if (kd.first == kern && kd.second == dev) return;
    }
    check_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "moe tile smem");
    set_kerns.emplace_back(kern, dev);
}

// Launches a kernel in the mode matching the PDL launch state: only the PDL instantiation emits griddepcontrol.wait /
// launch_dependents, while the plain instantiation avoids wait overhead when PDL is off.
template<typename KT, typename KF, typename... Args>
void launch_kernel_mode(bool pdl, KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    if (pdl)
        launch_pdl(kt, grid, block, smem, s, args...);
    else {
        (void) pdl_consume_plain();   // the plain launch takes one plain allowance, as launch_pdl's plain branch does
        kf<<<grid, block, smem, s>>>(args...);
    }
}

template<typename KT, typename KF, typename... Args>
void launch_tile(KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    const bool pdl = pdl_will_launch((const void*) kt);
    ensure_smem(pdl ? (const void*) kt : (const void*) kf, smem);
    launch_kernel_mode(pdl, kt, kf, grid, block, smem, s, args...);
}

void launch_rows_f16(const float* x, int rows, uint16_t* xh, cudaStream_t s) {
    const int words = rows * kHidden / 2;
    if (words <= 0) return;
    launch_tile(rows_kernel<true>, rows_kernel<false>, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x,
                words, reinterpret_cast<uint32_t*>(xh));
}

bool compact_sm() {
    static thread_local int cached_dev = -1;
    static thread_local bool cached = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cached_dev = -1;
        cached = false;
        return false;
    }
    if (cached_dev != dev) {
        int integrated = 0, sms = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess
            && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            cached = integrated != 0 && sms > 0 && sms <= kCompactSmMax;
            cached_dev = dev;
        } else {
            (void) cudaGetLastError();
            cached_dev = -1;
            cached = false;
        }
    }
    return cached;
}

template<class C>
void mx_gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS);
    launch_tile(xt::gate_up_kernel<xt::kMxfp8, kHidden, C, true>, xt::gate_up_kernel<xt::kMxfp8, kHidden, C, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<int K, class C>
void mx_down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile(xt::down_kernel<xt::kMxfp8, K, C, NoFinish, true>, xt::down_kernel<xt::kMxfp8, K, C, NoFinish, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y, NoFinish{}, false);
}

// Persistent kernel shared-memory attribute and occupancy cache, per (kernel, device).
template<class C, auto KT, auto KF>
int persistent_grid(int items, bool pdl) {
    static std::mutex mu;
    static std::atomic<bool> ready[kMaxTileDevs] = {};
    static int res_pdl[kMaxTileDevs] = {};
    static int res_plain[kMaxTileDevs] = {};
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    int resident = 0;
    if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_acquire)) {
        resident = pdl ? res_pdl[dev] : res_plain[dev];
    } else {
        std::lock_guard<std::mutex> lock(mu);
        if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_relaxed)) {
            resident = pdl ? res_pdl[dev] : res_plain[dev];
        } else {
            if (C::SMEM > 44 * 1024) {
                check_err(cudaFuncSetAttribute((const void*) KT, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
                check_err(cudaFuncSetAttribute((const void*) KF, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
            }
            int sms = 0, per_t = 0, per_f = 0;
            check_err(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "moe tile sms");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_t, (const void*) KT, C::NT, C::SMEM),
                      "moe tile occ");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_f, (const void*) KF, C::NT, C::SMEM),
                      "moe tile occ");
            const int rt = sms * (per_t > 0 ? per_t : 1);
            const int rf = sms * (per_f > 0 ? per_f : 1);
            if (dev >= 0 && dev < kMaxTileDevs) {
                res_pdl[dev] = rt;
                res_plain[dev] = rf;
                ready[dev].store(true, std::memory_order_release);
            }
            resident = pdl ? rt : rf;
        }
    }
    return items < resident ? items : resident;
}

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS); }

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kt = xt::gate_up_tma<kHidden, C, true>;
    auto* kf = xt::gate_up_tma<kHidden, C, false>;
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::gate_up_tma<kHidden, C, true>, xt::gate_up_tma<kHidden, C, false>>(
        gate_up_items<C>(e, p), pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       xh, h);
}

template<int K, class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kt = xt::down_tma<K, C, true>;
    auto* kf = xt::down_tma<K, C, false>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::down_tma<K, C, true>, xt::down_tma<K, C, false>>(items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       h, y);
}



// ---- the block-scaled decode path (--exp dec_bs=1): weights consumed raw by the sm_120a block-scaled MMA
// (mxf8f6f4.block_scale m16n8k32, the prefill moe_mxfp8.cu instruction set), activations quantized to e4m3 with ue8m0
// scales per 32 values.  NVFP4 weights' ue4m3 sub-block scales are joined into ue8m0 per 32 and the codes re-quantized
// (double quantization); MXFP8 weights are already ue8m0 + e4m3.  Numerics differ from the f16/bf16 decode path.
template<int TY, int K, class C>
__global__ void __launch_bounds__(C::NT, 1) bs_gate_up_kernel(xt::Plan P, NativeExpertLayout L, const uint8_t* __restrict__ Xc,
                                                              const uint8_t* __restrict__ Xs, uint16_t* __restrict__ H16) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int nblk = (int) L.n_ff / 32;   // one item per 32 gate columns, paired with their up columns
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    __shared__ int s_t[3];
    __shared__ int s_arow[C::TT];
    __shared__ const uint8_t* s_rowp[64];
    pdl_wait();
    pdl_launch_dependents();
    if (threadIdx.x < 32) xt::find_tile<C::TT>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2], i0 = rblk * 32;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    constexpr int ROWB = TY == xt::kNvfp4 ? K / 64 * 36 : K / 128 * 132;
    // rows 0..31: gate columns i0..i0+31; rows 32..63: the paired up columns i0+512..i0+512+31
    for (int r = threadIdx.x; r < 64; r += C::NT)
        s_rowp[r] = blob + (size_t) (i0 + (r < 32 ? r : r - 32) + (r < 32 ? 0 : L.up_off / ROWB)) * ROWB;
    if (threadIdx.x < C::TT) s_arow[threadIdx.x] = (int) threadIdx.x < n ? P.tok[e0 + threadIdx.x] : 0;
    __syncthreads();
    const auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][8][4];   // 64 output columns: 0..31 gate, 32..63 the paired up
        xt::bs_item_loop<TY, K, true, C, NB>(s_rowp, n, s_arow, Xc, Xs, acc);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int rr = 0; rr < 4; ++rr)
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    // the accumulator's four registers spread over the tile: row g + 8 * (m >> 1), column 2 * c + (m & 1)
                    const int col = 2 * (threadIdx.x & 3) + (m & 1);
                    const int tok = nb * 8 + ((threadIdx.x & 31) >> 2) + 8 * (m >> 1);
                    if (tok >= n) continue;
                    const int f = rr * 8 + col;   // gate output column 0..31
                    // the up half is tiles 4..7: the same within-tile column and token
                    const float hv = xt::swiglu(L, acc[nb][rr][m], acc[nb][rr + 4][m]);
                    H16[(size_t) (e0 + tok) * L.n_ff + i0 + f] = __float2half_rn(hv);
                }
    };
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
}

// quantizes the gate/up BS output rows (f16) to e4m3 codes + ue8m0 scales per 32 values: one block per token row,
// each warp its 32-value block (the lane's 8 values), the block's ue8m0 scale from the block's amax
__global__ void bs_h_quant_kernel(const uint16_t* __restrict__ H16, int n, int K, uint8_t* __restrict__ Hc,
                                  uint8_t* __restrict__ Hs) {
    const int t = blockIdx.x;
    if (t >= n) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;   // the block's 4 warps take blocks warp, warp + 4, ...
    const uint16_t* h = H16 + (size_t) t * K;
    uint8_t* hc = Hc + (size_t) t * K;
    uint8_t* hs = Hs + (size_t) t * (K / 32);
#pragma unroll
    for (int q = warp; q < K / 32; q += 4) {
        if (lane >= 4) continue;   // 4 lanes x 8 values = the 32-value block
        const uint4 raw = *reinterpret_cast<const uint4*>(h + q * 32 + 8 * lane);
        float v[8];
        const __half2* hh = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 p = hh[j];
            v[2 * j] = __half2float(p.x);
            v[2 * j + 1] = __half2float(p.y);
        }
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFu, amax, 2));
        const float inv = xt::ue8m0_inv(amax);
        if (lane == 0) hs[q] = (uint8_t) xt::ue8m0_encode(amax);
#pragma unroll
        for (int j = 0; j < 8; ++j) hc[q * 32 + 8 * lane + j] = (uint8_t) xt::float_to_e4m3_sat(v[j] * inv);
    }
}

template<int TY, int K, class C>
__global__ void __launch_bounds__(C::NT, 1) bs_down_kernel(xt::Plan P, NativeExpertLayout L, const uint8_t* __restrict__ Hc,
                                                           const uint8_t* __restrict__ Hs, float* __restrict__ out) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int nblk = (int) L.n_embd / C::ROWS;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    __shared__ int s_t[3];
    __shared__ int s_arow[C::TT];
    __shared__ const uint8_t* s_rowp[C::ROWS];
    if (threadIdx.x < 32) xt::find_tile<C::TT>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2], n0 = rblk * C::ROWS;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    constexpr int ROWB = TY == xt::kNvfp4 ? K / 64 * 36 : K / 128 * 132;
    for (int r = threadIdx.x; r < C::ROWS; r += C::NT) s_rowp[r] = blob + L.down_off + (size_t) (n0 + r) * ROWB;
    if (threadIdx.x < C::TT) s_arow[threadIdx.x] = e0 + threadIdx.x;
    __syncthreads();
    const float sd = xt::expert_scale<xt::kNvfp4>(blob, L, 2);
    const auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][4][4];
        xt::bs_item_loop<TY, K, false, C, NB>(s_rowp, n, s_arow, Hc, Hs, acc);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int rr = 0; rr < 4; ++rr)
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    // the accumulator's four registers spread over the tile: row g + 8 * (m >> 1), column 2 * c + (m & 1)
                    const int col = 2 * (threadIdx.x & 3) + (m & 1);
                    const int tok = nb * 8 + ((threadIdx.x & 31) >> 2) + 8 * (m >> 1);
                    if (tok >= n) continue;
                    out[(size_t) P.dst[e0 + tok] * L.n_embd + n0 + rr * 8 + col] = __fmul_rn(acc[nb][rr][m], sd);
                }
    };
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
}

// quantizes the f16 activation rows (xh_pos pair layout) to e4m3 codes + ue8m0 scales per 32 values: one warp per
// token row, each lane its 4 bytes of every 32-value block
__global__ void bs_quant_rows_kernel(const uint16_t* __restrict__ X, int rows, int K, uint8_t* __restrict__ Xc,
                                     uint8_t* __restrict__ Xs) {
    const int t = blockIdx.x;
    if (t >= rows) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* x = X + (size_t) t * K;
    uint8_t* xc = Xc + (size_t) t * K;
    uint8_t* xs = Xs + (size_t) t * (K / 32);
#pragma unroll
    for (int q = 0; q < K / 32; ++q) {
        if (lane >= 8) continue;   // 8 lanes x 4 values = the 32-value block
        const uint32_t w = *reinterpret_cast<const uint32_t*>(x + q * 32 + 4 * lane);
        const __half2 lo = *reinterpret_cast<const __half2*>(&w);
        const __half2 hi = *reinterpret_cast<const __half2*>(&w + 1);
        float v[4] = {__half2float(lo.x), __half2float(lo.y), __half2float(hi.x), __half2float(hi.y)};
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFu, amax, 2));
        const float inv = xt::ue8m0_inv(amax);
        if (lane == 0) xs[q] = (uint8_t) xt::ue8m0_encode(amax);
        const uint32_t c0 = xt::float_to_e4m3_sat(v[0] * inv), c1 = xt::float_to_e4m3_sat(v[1] * inv);
        const uint32_t c2 = xt::float_to_e4m3_sat(v[2] * inv), c3 = xt::float_to_e4m3_sat(v[3] * inv);
        xc[q * 32 + 4 * lane + 0] = (uint8_t) c0;
        xc[q * 32 + 4 * lane + 1] = (uint8_t) c1;
        xc[q * 32 + 4 * lane + 2] = (uint8_t) c2;
        xc[q * 32 + 4 * lane + 3] = (uint8_t) c3;
    }
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (e.hidden != kHidden || (e.ff != kFf && e.ff != 256) || e.n_expert <= 0 || e.n_expert > xt::kMaxGroups ||
        p.pairs > kPlanMaxPairs || (e.type != xt::kNvfp4 && e.type != xt::kMxfp8)) {
        basalt::log::error("basalt", "%s: type %d, hidden %d, width %d, %d experts, %d pairs (built for NVFP4 / MXFP8 %d x %d/256, "
                           "%d experts)", what, e.type, e.hidden, e.ff, e.n_expert, p.pairs, kHidden, kFf, xt::kMaxGroups);
        std::abort();
    }
}

}  // namespace

namespace {

// the block-scaled decode path's scratch: quantized activation rows (e4m3 codes + ue8m0 scales per 32) and the
// gate/up output's quantized planes, sized for the call's pairs (reallocated when a wider window arrives).  The
// gate/up f16 rows themselves live in the caller's h, which down_tile quantizes from.
struct BsScratch {
    uint8_t* xc = nullptr;
    uint8_t* xs = nullptr;
    uint8_t* hc = nullptr;
    uint8_t* hs = nullptr;
    int cap = 0;
    void ensure(int rows, int gu_w, int act_w) {
        if (cap >= rows) return;
        if (xc) {
            cudaFree(xc); cudaFree(xs); cudaFree(hc); cudaFree(hs);
        }
        cap = rows;
        // a null plane below would be a kernel fault with no story; say it where the scratch is made
        const bool ok = cudaMalloc(&xc, (size_t) rows * act_w) == cudaSuccess &&
                        cudaMalloc(&xs, (size_t) rows * (act_w / 32)) == cudaSuccess &&
                        cudaMalloc(&hc, (size_t) rows * gu_w) == cudaSuccess &&
                        cudaMalloc(&hs, (size_t) rows * (gu_w / 32)) == cudaSuccess;
        if (!ok) {
            basalt::log::error("basalt", "moe block-scaled scratch: %d rows of quantized activations could not be allocated", rows);
            std::abort();
        }
    }
};

// the BS kernels stage no weights (they read each weight row straight from global memory per MMA), so their shared
// memory is just the plan scratch; NT and the row tile are all they need
struct BsGuCfg {
    static constexpr int NT = 128, ROWS = 64, TT = 32, SMEM = 0;
};
struct BsDownCfg {
    static constexpr int NT = 64, ROWS = 32, TT = 32, SMEM = 0;
};

void bs_gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h16, uint8_t* xc, uint8_t* xs,
                    uint8_t* hc, uint8_t* hs, cudaStream_t s) {
    constexpr int K = kHidden;
    constexpr int ROWS = 64;
    using C = BsGuCfg;
    cudaMemsetAsync(xc, 0, (size_t) p.pairs * K, s);   // TEMP: unwritten codes/scales read as 0, not garbage
    cudaMemsetAsync(xs, 0, (size_t) p.pairs * (K / 32), s);
    bs_quant_rows_kernel<<<(unsigned) p.pairs, 32, 0, s>>>(xh, p.pairs, K, xc, xs);
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / ROWS);
    const xt::Plan pl = plan_of(p);
    const NativeExpertLayout L = layout_of(e);
    if (e.type == xt::kMxfp8)
        launch_pdl(bs_gate_up_kernel<xt::kMxfp8, K, C>, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s,
                   pl, L, xc, xs, h16);
    else
        launch_pdl(bs_gate_up_kernel<xt::kNvfp4, K, C>, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s,
                   pl, L, xc, xs, h16);
}

void bs_down_one(const Experts& e, const TilePlan& p, const uint8_t* hc, const uint8_t* hs, float* out, cudaStream_t s) {
    constexpr int ROWS = 32;
    using C = BsDownCfg;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (e.hidden / ROWS);
    const xt::Plan pl = plan_of(p);
    const NativeExpertLayout L = layout_of(e);
    // the activation row is e.ff wide: a tensor-parallel ff == 256 window quantizes 256 values per row, not the
    // built-in 512, so the kernel's K follows the window's width
    if (e.ff == 256) {
        if (e.type == xt::kMxfp8)
            launch_pdl(bs_down_kernel<xt::kMxfp8, 256, C>, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, pl, L, hc, hs, out);
        else
            launch_pdl(bs_down_kernel<xt::kNvfp4, 256, C>, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, pl, L, hc, hs, out);
    } else {
        constexpr int K = kFf;
        if (e.type == xt::kMxfp8)
            launch_pdl(bs_down_kernel<xt::kMxfp8, K, C>, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, pl, L, hc, hs, out);
        else
            launch_pdl(bs_down_kernel<xt::kNvfp4, K, C>, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, pl, L, hc, hs, out);
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if ((int) basalt::core::exp_flag("dec_bs", 0) != 0) {
        static BsScratch bs;
        bs.ensure(p.pairs, e.ff, kHidden);
        // pack the float rows into xh's f16 layout first (the bs quantizer reads xh, as the flag-off shapes do),
        // then the f16 gate/up rows go to the caller's h, the buffer down_tile quantizes (record_moe passes one
        // buffer to both)
        launch_rows_f16(x, rows, xh, s);
        bs_gate_up_one(e, p, xh, h, bs.xc, bs.xs, bs.hc, bs.hs, s);
        check("moe gate_up_tile (bs)");
        return;
    }
    if (e.type == xt::kMxfp8) {
        const int words = rows * kHidden / 2;
        launch_pdl(rows_bf16_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words,
                   reinterpret_cast<uint32_t*>(xh));
        if (p.pairs < kMxNarrow) mx_gate_up_one<MxNarrow<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxMid) mx_gate_up_one<MxSmall<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxWide) mx_gate_up_one<MxMid<kHidden>>(e, p, xh, h, s);
        else mx_gate_up_one<MxWide<kHidden>>(e, p, xh, h, s);
        check("moe gate_up_tile");
        return;
    }
    const int moe_cfg = (int) basalt::core::exp_flag("moe_cfg", 0);
    const bool small_bulk = p.pairs < kCompactGateUp && compact_sm();
    if (moe_cfg >= 1 && moe_cfg <= 5 && p.pairs < kCompactGateUp) {
        if (moe_cfg == 1) {
            gate_up_one<GateUpS1>(e, p, x, h, s);
        } else {
            launch_rows_f16(x, rows, xh, s);
            if (moe_cfg == 2) gate_up_one<GateUpS2>(e, p, xh, h, s);
            else if (moe_cfg == 3) gate_up_one<GateUpS3>(e, p, xh, h, s);
            else if (moe_cfg == 4) gate_up_one<GateUpS4>(e, p, xh, h, s);
            else gate_up_one<GateUpS5>(e, p, xh, h, s);
        }
    } else if (p.pairs < kCompactGateUp && !small_bulk) {
        gate_up_one<GateUpSmall>(e, p, x, h, s);
    } else {
        launch_rows_f16(x, rows, xh, s);
        if (p.pairs <= kBulkGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
        else if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid>(e, p, xh, h, s);
        else gate_up_one<GateUp>(e, p, xh, h, s);
    }
    check("moe gate_up_tile");
}

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if ((int) basalt::core::exp_flag("dec_bs", 0) != 0) {
        static BsScratch bs;
        bs.ensure(p.pairs, e.ff, kHidden);
        // quantize the gate/up BS output's f16 rows, then run the block-scaled down on the e4m3 planes
        cudaMemsetAsync(bs.hc, 0, (size_t) p.pairs * e.ff, s);   // TEMP: unwritten codes/scales read as 0
        cudaMemsetAsync(bs.hs, 0, (size_t) p.pairs * (e.ff / 32), s);
        bs_h_quant_kernel<<<(unsigned) p.pairs, 128, 0, s>>>(h, p.pairs, e.ff, bs.hc, bs.hs);

        bs_down_one(e, p, bs.hc, bs.hs, y, s);
        check("moe down_tile (bs)");
        return;
    }
    if (e.type == xt::kMxfp8) {
        if (e.ff == 256) {
            if (p.pairs < kMxNarrow) mx_down_one<256, MxNarrow<256>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<256, MxSmall<256>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<256, MxMid<256>>(e, p, h, y, s);
            else mx_down_one<256, MxWide<256>>(e, p, h, y, s);
        } else {
            if (p.pairs < kMxNarrow) mx_down_one<kFf, MxNarrow<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<kFf, MxSmall<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<kFf, MxMid<kFf>>(e, p, h, y, s);
            else mx_down_one<kFf, MxWide<kFf>>(e, p, h, y, s);
        }
        check("moe down_tile");
        return;
    }
    if (e.ff == 256) {
        if (p.pairs < kWideDown) down_one<256, Down256>(e, p, h, y, s);
        else down_one<256, DownWide256>(e, p, h, y, s);
    } else if (compact_sm()) {
        if (p.pairs < kCompactDown) down_one<kFf, DownBulk>(e, p, h, y, s);
        else down_one<kFf, DownWide>(e, p, h, y, s);
    } else if (p.pairs <= kSmallDown) {
        down_one<kFf, DownBulk64>(e, p, h, y, s);
    } else if (p.pairs <= kMidDown) {
        down_one<kFf, DownBulk128>(e, p, h, y, s);
    } else {
        if (p.pairs < kWideDown) {
            const int moe_cfg = (int) basalt::core::exp_flag("moe_cfg", 0);
            if (moe_cfg == 3 || moe_cfg == 5) down_one<kFf, DownS3>(e, p, h, y, s);
            else if (moe_cfg == 4) down_one<kFf, DownS4>(e, p, h, y, s);
            else if (compact_sm()) down_one<kFf, DownBulk>(e, p, h, y, s);
            else down_one<kFf, DownBulk64T16>(e, p, h, y, s);
        } else {
            down_one<kFf, DownWide>(e, p, h, y, s);
        }
    }
    check("moe down_tile");
}

// ---- the peer tier's launches: any layout tile_layout_ok accepts, the cp.async kernels of expert_tile.cuh ----------------
namespace {

// the widths the launches are built for: {hidden, expert width}
constexpr int kInkWidth = 2304, kInkFf = 1152;

// The tile shapes by the call's pairs: the fewest take shallow 8-entry tiles, a few more deeper pipelines (NVFP4 gate/up) or
// wider items (MXFP8), more 16-entry tiles, a wide batch 32-entry tiles. Every shape gives an entry the same bits.
constexpr int kLNarrow = 24, kLSmall = 128, kLWide = 1024;
template<int TY, int K> using LNarrow = xt::Cfg<TY, K, 8, 64, 3>;
template<int TY, int K> using LSmall = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, 3>;
template<int TY, int K> using LSmallGu = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, TY == xt::kNvfp4 ? 8 : 3>;
template<int TY, int K> using LMid = xt::Cfg<TY, K, 16, 128, 2>;
template<int TY, int K> using LWide = xt::Cfg<TY, K, 32, TY == xt::kNvfp4 ? 128 : 64, 2>;

template<int TY, int KH, int KF, class C>
void layout_gate_up_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                        cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (2 * KF / C::ROWS);
    launch_tile(xt::gate_up_kernel<TY, KH, C, true>, xt::gate_up_kernel<TY, KH, C, false>, dim3((unsigned) items),
                dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, xh, h);
}

template<int TY, int KH, int KF, class C>
void layout_down_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (KH / C::ROWS);
    launch_tile(xt::down_kernel<TY, KF, C, NoFinish, true>, xt::down_kernel<TY, KF, C, NoFinish, false>,
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, h, y, NoFinish{}, false);
}

template<int TY, int KH, int KF>
void layout_gate_up_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                             cudaStream_t s) {
    if (p.pairs < kLNarrow) layout_gate_up_one<TY, KH, KF, LNarrow<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLSmall) layout_gate_up_one<TY, KH, KF, LSmallGu<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLWide) layout_gate_up_one<TY, KH, KF, LMid<TY, KH>>(L, n_expert, p, xh, h, s);
    else layout_gate_up_one<TY, KH, KF, LWide<TY, KH>>(L, n_expert, p, xh, h, s);
}

template<int TY, int KH, int KF>
void layout_down_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y,
                          cudaStream_t s) {
    if (p.pairs < kLNarrow) {   // the NVFP4 down's small shape is the narrow one
        if (TY == xt::kNvfp4) layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
        else layout_down_one<TY, KH, KF, LNarrow<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLSmall) {
        layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLWide) {
        layout_down_one<TY, KH, KF, LMid<TY, KF>>(L, n_expert, p, h, y, s);
    } else {
        layout_down_one<TY, KH, KF, LWide<TY, KF>>(L, n_expert, p, h, y, s);
    }
}

// rows_kernel / rows_bf16_kernel whose blocks past `rblocks` copy `n_words` words from src to dst instead
template<bool BF>
__global__ void rows_xh_copy_kernel(const float* __restrict__ x, int words, unsigned rblocks, const uint32_t* __restrict__ src,
                                    uint32_t* __restrict__ dst, int n_words, uint32_t* __restrict__ xh) {
    if (blockIdx.x >= rblocks) {
        const int w = (int) (blockIdx.x - rblocks) * blockDim.x + threadIdx.x;
        if (w < n_words) dst[w] = src[w];
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    uint32_t v;
    if constexpr (BF) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    }
    xh[i] = v;
}

bool layout_dims_ok(const NativeExpertLayout& L) {
    return (L.n_embd == kHidden && L.n_ff == kFf) || (L.n_embd == kInkWidth && L.n_ff == kInkFf);
}

}  // namespace

bool tile_layout_ok(const NativeExpertLayout& L) {
    if ((L.gu_type != xt::kNvfp4 && L.gu_type != xt::kMxfp8) || L.up_type != L.gu_type || L.d_type != L.gu_type) return false;
    if (!layout_dims_ok(L) || L.gelu) return false;
    const bool mx = L.gu_type == xt::kMxfp8;
    const size_t gu = mx ? (size_t) L.n_embd / 128 * 132 : (size_t) L.n_embd / 64 * 36;
    const size_t d = mx ? (size_t) L.n_ff / 128 * 132 : (size_t) L.n_ff / 64 * 36;
    return L.gu_row == gu && L.up_row == gu && L.d_row == d && L.up_off == (size_t) L.n_ff * gu && L.down_off == 2 * L.up_off;
}

size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }

void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream) {
    const int words = rows * (int) L.n_embd / 2;
    const unsigned rblocks = (unsigned) ((words + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (rblocks + cblocks == 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == xt::kMxfp8)
        rows_xh_copy_kernel<true><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                    n_words, reinterpret_cast<uint32_t*>(xh));
    else
        rows_xh_copy_kernel<false><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                     n_words, reinterpret_cast<uint32_t*>(xh));
    check("moe rows_xh");
}

void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_gate_up_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, xh, h, s);
    } else {
        if (ink) layout_gate_up_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, xh, h, s);
    }
    check("moe gate_up_layout");
}

void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_down_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, h, y, s);
    } else {
        if (ink) layout_down_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, h, y, s);
    }
    check("moe down_layout");
}

void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream) {
    TilePlan w = p;
    for (const int pairs : {1, kLNarrow, kLSmall, kLWide}) {
        w.pairs = pairs;
        gate_up_layout(L, n_expert, w, xh, h, stream);
        down_layout(L, n_expert, w, h, y, stream);
    }
}

}  // namespace basalt::kernels::moe
