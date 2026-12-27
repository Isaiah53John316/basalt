// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products over moe_plan's groups, FP32 accumulation. NVFP4 runs on the pipelined kernels of kernels/cuda/expert_tma.cuh
// with f16 activation rows at xh_pos; MXFP8 on expert_tile.cuh's own kernels with bf16 rows at xh_pos. An entry's bits
// do not depend on the tile shape or the pairs beside it (expert_tile.cuh), so the shapes below serve every window.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/cuda_launch.hpp"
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

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

// the widths the kernels are built for: Qwen3.6-35B-A3B's 2048 x 512 (and its 256 tensor-parallel shard), and
// Ornith-1.5-122B's 3072 x 1024
constexpr int kHidden = 2048, kFf = 512;
constexpr int kOrnWidth = 3072, kOrnFf = 1024;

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
// GPUs keep full-K bulk copies at 2048 (16 + 16 rows by 8 entries below kCompactGateUp pairs, and 32 + 32 rows by 32
// entries with direct activation loads from there) and single-producer sliced shapes at 3072 (32 + 32 by 16 with KS=512
// over 2 stages up to kMidGateUp pairs, and 64 + 64 by 16 over 3 stages above).
// The shapes are templates on the hidden width, so one build serves both families. The full-K bulk shapes carry a whole
// weight row's stage per block, so their shared memory grows with the hidden size: at 3072 they outgrow an SM's 99 KB,
// and only the 2048 width has them.
template<int H> using GateUpSmall = xt::TmaCfg<H, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulk = xt::TmaCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
template<int H> using GateUpMid = xt::TmaCfg<H, 4, 16, 2, false, 512, 4>;
template<int H> using GateUp = xt::TmaCfg<H, 8, 32, 2, false, 256, 4>;
template<int H> using GateUpMidCompact = xt::TmaCfg<H, 4, 16, 2, false, 512>;
template<int H> using GateUpCompact = xt::TmaCfg<H, 8, 16, 3>;
using GateUpWideCompact = xt::TmaCfg<kHidden, 4, 32, 1, false, kHidden, 1, true>;
constexpr int kSmallGateUp = 8;
constexpr int kBulkGateUp = 8;
constexpr int kCompactGateUp = 256;
constexpr int kMidGateUp = 1024;

// Down (ff == 512): discrete GPUs stream full-K weight slices via persistent bulk CTA copies with evict-first L2 hint over
// 2 stages, scaling from 64 rows by 8 entries (up to kSmallDown pairs, keeping wide SM counts filled) to 128 rows by 8
// entries (up to kMidDown pairs) and 64 rows by 16 entries above. Compact integrated GPUs at ff == 512 keep full-K bulk
// copies over 2 stages throughout: 32 rows by 8 entries below kCompactDown pairs and 64 rows by 16 entries with direct
// activation loads from there; at ff == 1024 they use 32 rows by 8 entries below kWideDown pairs and 128 rows by 16
// entries from there. Tensor-parallel ff == 256 uses Down256 below kWideDown pairs and DownWide256 from there.
// The wider full-K down shapes carry a whole weight row's stage per block, so at ff 1024 they outgrow an SM's 99 KB:
// the 1024 width streams its weights in 256-value stages instead (DownChunk), and only the 512 width has them.
template<int F> using DownBulk = xt::TmaCfg<F, 2, 8, 2, false, F, 1>;
using DownBulk64 = xt::TmaCfg<kFf, 4, 8, 2, false, kFf, 1>;
using DownBulk128 = xt::TmaCfg<kFf, 8, 8, 2, false, kFf, 1>;
using DownBulk64T16 = xt::TmaCfg<kFf, 4, 16, 2, false, kFf, 1>;
template<int F> using DownWide = xt::TmaCfg<F, 8, 16, 2>;
template<int F> using DownChunk = xt::TmaCfg<F, 4, 8, 2, false, 256, 4>;
using DownWideCompact = xt::TmaCfg<kFf, 4, 16, 2, false, kFf, 1, true>;
using Down256 = xt::TmaCfg<256, 4, 8, 2, false, 256, 1>;
using DownWide256 = xt::TmaCfg<256, 8, 16, 2>;
constexpr int kSmallDown = 16;
constexpr int kMidDown = 1024;
constexpr int kCompactDown = 256;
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
    // The (kernel, device) pairs whose smem allowance is raised, in a fixed array: a model launches few distinct
    // large-smem kernels, and a full array just re-sets the attribute (idempotent) rather than growing anything.
    constexpr int kSetMax = 64;
    static thread_local const void* ks[kSetMax] = {};
    static thread_local int devs[kSetMax] = {};
    static thread_local int n = 0;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    for (int i = 0; i < n; ++i)
        if (ks[i] == kern && devs[i] == dev) return;
    check_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "moe tile smem");
    if (n < kSetMax) {
        ks[n] = kern;
        devs[n] = dev;
        ++n;
    }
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

template<auto KT, auto KF, typename... Args>
void launch_tile(dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    const bool pdl = pdl_will_launch((const void*) KT);
    check_err(pdl ? cuda_launch::ensure_dynamic_smem<KT>(smem) : cuda_launch::ensure_dynamic_smem<KF>(smem), "moe tile smem");
    launch_kernel_mode(pdl, KT, KF, grid, block, smem, s, args...);
}

void launch_rows_f16(const float* x, int rows, int hidden, uint16_t* xh, cudaStream_t s) {
    const int words = rows * hidden / 2;
    if (words <= 0) return;
    launch_tile<rows_kernel<true>, rows_kernel<false>>(dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x,
                                                       words, reinterpret_cast<uint32_t*>(xh));
}

bool compact_sm() { return cuda_launch::is_compact_integrated(-1, kCompactSmMax); }

template<class C>
void mx_gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS);
    launch_tile<xt::gate_up_kernel<xt::kMxfp8, kHidden, C, true>, xt::gate_up_kernel<xt::kMxfp8, kHidden, C, false>>(
        dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<int K, class C>
void mx_down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile<xt::down_kernel<xt::kMxfp8, K, C, NoFinish, true>, xt::down_kernel<xt::kMxfp8, K, C, NoFinish, false>>(
        dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y, NoFinish{}, false);
}

// Persistent kernel shared-memory attribute and occupancy cache, per (kernel, device).
template<class C, auto KT, auto KF>
int persistent_grid(int items, bool pdl) {
    cudaError_t err = cudaSuccess;
    const int resident = pdl ? cuda_launch::persistent_blocks<KT, C::NT, C::SMEM>(-1, &err)
                             : cuda_launch::persistent_blocks<KF, C::NT, C::SMEM>(-1, &err);
    check_err(err, "moe tile persistent");
    return items < resident ? items : resident;
}

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS); }

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    constexpr int K = C::KC * C::KS;   // the shape's own width
    auto* kt = xt::gate_up_tma<K, C, true>;
    auto* kf = xt::gate_up_tma<K, C, false>;
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::gate_up_tma<K, C, true>, xt::gate_up_tma<K, C, false>>(
        gate_up_items<C>(e, p), pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       xh, h);
}

template<int K, class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kt = xt::down_tma<K, C, true>;
    auto* kf = xt::down_tma<K, C, false>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (e.hidden / C::ROWS);
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::down_tma<K, C, true>, xt::down_tma<K, C, false>>(items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       h, y);
}



// One quad owns a 32-wide K block, eight values per lane. Share
// its power-of-two scale and leave headroom up to E4M3's finite 448.
__device__ __forceinline__ unsigned bs_pack(float (&v)[8], unsigned& lo, unsigned& hi) {
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(v[j]));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
    const int scale = max(1, int(__float_as_uint(peak) >> 23) - 7);
    const float inv = __uint_as_float((254 - scale) << 23);
    lo = hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo |= xt::float_to_e4m3_sat(v[j] * inv) << (8 * j);
        hi |= xt::float_to_e4m3_sat(v[j + 4] * inv) << (8 * j);
    }
    return scale;
}

// Each warp owns a disjoint 16-token by 8-output tile. Keep the fragments
// local to the warp so captured graphs never depend on shared scratch.
template<int TY, bool Gate>
__global__ void bs_tile(xt::Plan P, NativeExpertLayout L, const float* x, uint16_t* h,
                        const uint16_t* hidden, float* out) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ int info[3];
    const int blocks = (Gate ? L.n_ff : L.n_embd) / 32;
    if (threadIdx.x < 32) xt::find_tile<16>(P, blockIdx.x / blocks, info);
    __syncthreads();
    if (info[0] < 0) return;
    const auto* blob = reinterpret_cast<const uint8_t*>(P.ptr[info[0]]);
    const int e0 = info[1], n = info[2], k = Gate ? L.n_embd : L.n_ff;
    const int base = (blockIdx.x % blocks) * 32 + (threadIdx.x / 32) * 8;
    const int g = (threadIdx.x & 31) / 4, c = threadIdx.x & 3;
    const auto* row = blob + (Gate ? (base + g) * L.gu_row : L.down_off + (base + g) * L.d_row);
    float acc[Gate ? 2 : 1][4] = {};
    for (int i = 0; i < k; i += 32) {
        unsigned a[4], residual[4], sa = 0, sr = 0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int t = g + r * 8, entry = e0 + min(t, n - 1);
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = i + 4 * c + (j & 3) + 16 * (j >> 2);
                if constexpr (Gate) v[j] = x[(size_t) P.tok[entry] * k + col];
                else {
                    const auto bits = hidden[(size_t) entry * k + xt::xh_pos(col)];
                    if constexpr (TY == xt::kNvfp4) v[j] = __half2float(__ushort_as_half(bits));
                    else v[j] = __bfloat162float(__ushort_as_bfloat16(bits));
                }
            }
            const unsigned sf = bs_pack(v, a[r], a[r + 2]);
            if (c == r) sa = sf;
            // Preserve the small activation terms in a second E4M3 fragment.
            // Its scale is independent of the first, including for zero rows.
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned code = a[r + (j / 4) * 2] >> (8 * (j % 4));
                const float mag = __half2float(__ushort_as_half(xt::ue4m3_f16x2(code & 127)));
                v[j] -= (code & 128 ? -mag : mag) * __uint_as_float(sf << 23);
            }
            const unsigned rs = bs_pack(v, residual[r], residual[r + 2]);
            if (c == r) sr = rs;
        }
#pragma unroll
        for (int m = 0; m < (Gate ? 2 : 1); ++m) {
            const auto* w = row + m * L.up_off;
            unsigned b0, b1, sb;
            if constexpr (TY == xt::kMxfp8) {
                const auto* blk = w + (i / 128) * 132;
                const auto* codes = blk + 4 + (i % 128) + 4 * c;
                sb = blk[(i % 128) / 32];
                b0 = sb == 255 ? 0 : *reinterpret_cast<const unsigned*>(codes);
                b1 = sb == 255 ? 0 : *reinterpret_cast<const unsigned*>(codes + 16);
                if (sb == 255) sb = 127;
            } else {
                const auto* blk = w + (i / 64) * 36;
                float v[8];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int sub = (i % 64) / 16 + r;
                    const float scale = __half2float(__ushort_as_half(xt::ue4m3_f16x2(blk[sub])));
                    const auto* codes = blk + 4 + sub * 8 + 4 * (c & 1);
                    unsigned pairs[4];
                    e2m1x8_f16x2(*reinterpret_cast<const unsigned*>(codes), pairs);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        v[4 * r + j] = scale * __half2float(__ushort_as_half(pairs[j] >> (16 * (c >> 1))));
                }
                sb = bs_pack(v, b0, b1);
            }
            xt::mma_bs32<true>(acc[m], a, b0, b1, sa, sb);
            xt::mma_bs32<true>(acc[m], residual, b0, b1, sr, sb);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = g + (j / 2) * 8, col = base + 2 * c + (j & 1);
        if (t >= n) continue;
        if constexpr (Gate) {
            const float y = xt::swiglu(L, acc[0][j] * xt::expert_scale<TY>(blob, L, 0),
                                      acc[1][j] * xt::expert_scale<TY>(blob, L, 1));
            h[(size_t) (e0 + t) * L.n_ff + xt::xh_pos(col)] = TY == xt::kNvfp4
                ? __half_as_ushort(__float2half_rn(y)) : __bfloat16_as_ushort(__float2bfloat16_rn(y));
        } else {
            out[(size_t) P.dst[e0 + t] * L.n_embd + col] = acc[0][j] * xt::expert_scale<TY>(blob, L, 2);
        }
    }
}

template<bool Gate>
void launch_bs(const Experts& e, const TilePlan& p, const float* x, uint16_t* h,
               const uint16_t* hidden, float* y, cudaStream_t s) {
    static std::atomic<bool> reported{false};
    if (!reported.load(std::memory_order_relaxed) && !reported.exchange(true))
        std::fprintf(stderr, "dec_bs: block-scaled %s tile dispatched (type %d, width %d)\n",
                     Gate ? "gate/up" : "down", e.type, e.ff);
    const int items = xt::max_tiles(p.pairs, e.n_expert, 16) * ((Gate ? e.ff : e.hidden) / 32);
    auto kernel = e.type == xt::kNvfp4 ? bs_tile<xt::kNvfp4, Gate> : bs_tile<xt::kMxfp8, Gate>;
    launch_pdl(kernel, dim3(items), dim3(128), 0, s, plan_of(p), layout_of(e), x, h, hidden, y);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    const bool qwen = e.hidden == kHidden && (e.ff == kFf || e.ff == 256) && (e.type == xt::kNvfp4 || e.type == xt::kMxfp8);
    const bool ornith = e.hidden == kOrnWidth && e.ff == kOrnFf && e.type == xt::kNvfp4;
    if (!(qwen || ornith) || e.n_expert <= 0 || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs) {
        basalt::log::error("basalt", "%s: type %d, hidden %d, width %d, %d experts, %d pairs (built for NVFP4 / MXFP8 %d x %d/256, "
                           "and NVFP4 %d x %d, %d experts)", what, e.type, e.hidden, e.ff, e.n_expert, p.pairs, kHidden, kFf,
                           kOrnWidth, kOrnFf, xt::kMaxGroups);
        std::abort();
    }
}

// The gate/up and down of one width. The shapes only change how the bytes reach shared memory: the consumer's arithmetic
// is the same at every TmaCfg (the stage size shapes the copies, not the order a row's products are summed in), so an
// entry's bits do not depend on the shape or the pairs beside it. The full-K bulk shapes carry a whole weight row's stage
// per block, so they only fit the 2048 width: at 3072 the chunked shapes take their bands.
template<int H>
void gate_up_nvfp4(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h,
                   cudaStream_t s) {
    constexpr bool bulk = H == kHidden;   // the full-K bulk shapes are 2048 only
    if (compact_sm()) {
        launch_rows_f16(x, rows, H, xh, s);
        if constexpr (bulk) {
            if (p.pairs < kCompactGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
            else gate_up_one<GateUpWideCompact>(e, p, xh, h, s);
        } else if (p.pairs <= kMidGateUp) {
            gate_up_one<GateUpMidCompact<H>>(e, p, xh, h, s);
        } else {
            gate_up_one<GateUpCompact<H>>(e, p, xh, h, s);
        }
    } else if (p.pairs <= (bulk ? kSmallGateUp : kBulkGateUp)) {
        gate_up_one<GateUpSmall<H>>(e, p, x, h, s);   // 3072: the FP32-row shape takes the bulk band too
    } else {
        launch_rows_f16(x, rows, H, xh, s);
        if (bulk && p.pairs <= kBulkGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
        else if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid<H>>(e, p, xh, h, s);
        else gate_up_one<GateUp<H>>(e, p, xh, h, s);
    }
}

template<int F>
void down_nvfp4(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    if (compact_sm()) {
        if constexpr (F == kFf) {
            if (p.pairs < kCompactDown) down_one<F, DownBulk<F>>(e, p, h, y, s);
            else down_one<F, DownWideCompact>(e, p, h, y, s);
        } else {
            if (p.pairs < kWideDown) down_one<F, DownBulk<F>>(e, p, h, y, s);
            else down_one<F, DownWide<F>>(e, p, h, y, s);
        }
    } else if constexpr (F == kFf) {
        if (p.pairs <= kSmallDown) down_one<F, DownBulk64>(e, p, h, y, s);
        else if (p.pairs <= kMidDown) down_one<F, DownBulk128>(e, p, h, y, s);
        else down_one<F, DownBulk64T16>(e, p, h, y, s);
    } else {
        if (p.pairs < kWideDown) down_one<F, DownChunk<F>>(e, p, h, y, s);
        else down_one<F, DownWide<F>>(e, p, h, y, s);
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if ((int) basalt::core::exp_flag("dec_bs", 0) != 0) {
        launch_bs<true>(e, p, x, h, nullptr, nullptr, s);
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
    if (moe_cfg >= 1 && moe_cfg <= 5 && p.pairs < kCompactGateUp) {
        if (moe_cfg == 1) {
            gate_up_one<GateUpS1>(e, p, x, h, s);
        } else {
            launch_rows_f16(x, rows, kHidden, xh, s);
            if (moe_cfg == 2) gate_up_one<GateUpS2>(e, p, xh, h, s);
            else if (moe_cfg == 3) gate_up_one<GateUpS3>(e, p, xh, h, s);
            else if (moe_cfg == 4) gate_up_one<GateUpS4>(e, p, xh, h, s);
            else gate_up_one<GateUpS5>(e, p, xh, h, s);
        }
    } else if (e.hidden == kOrnWidth) gate_up_nvfp4<kOrnWidth>(e, p, x, rows, xh, h, s);
    else gate_up_nvfp4<kHidden>(e, p, x, rows, xh, h, s);
    check("moe gate_up_tile");
}

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if ((int) basalt::core::exp_flag("dec_bs", 0) != 0) {
        launch_bs<false>(e, p, nullptr, nullptr, h, y, s);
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
    } else if (e.ff == kOrnFf) {
        down_nvfp4<kOrnFf>(e, p, h, y, s);
    } else {
        const int moe_cfg = (int) basalt::core::exp_flag("moe_cfg", 0);
        if (p.pairs < kWideDown && (moe_cfg == 3 || moe_cfg == 4 || moe_cfg == 5)) {
            if (moe_cfg == 4) down_one<kFf, DownS4>(e, p, h, y, s);
            else down_one<kFf, DownS3>(e, p, h, y, s);
        } else {
            down_nvfp4<kFf>(e, p, h, y, s);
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
    launch_tile<xt::gate_up_kernel<TY, KH, C, true>, xt::gate_up_kernel<TY, KH, C, false>>(
        dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, xh, h);
}

template<int TY, int KH, int KF, class C>
void layout_down_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (KH / C::ROWS);
    launch_tile<xt::down_kernel<TY, KF, C, NoFinish, true>, xt::down_kernel<TY, KF, C, NoFinish, false>>(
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
