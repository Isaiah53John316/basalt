#pragma once
// src/kernels/cuda/expert_tile.cuh - grouped expert products (NVFP4 / MXFP8 weights) on tensor cores, the weights as the
// MMA's M side. Device code only: a model's translation unit instantiates the kernels with its own finish (see
// down_kernel) and must target the a-variant of the architecture (the E2M1 codes convert with cvt.rn.f16x2.e2m1x2).
//
// The tile design is adapted from ingine-batch's batch/moe.cu (Apache-2.0): few entries an expert, so a work item is ROWS
// weight rows (warps of 16) x one tile of up to TT entries of one expert over the whole K; each weight is decoded once a
// tile, straight from the staged codes into A fragments in registers; K streams in chunks of 128 values through NS
// shared-memory stages (cp.async, weights read once: evict-first), sized to the SM's shared memory (the C::SMEM
// static assert below).
//
// Numerics. A weight decodes exactly into the MMA's A type: NVFP4 as E2M1 times its UE4M3 sub-block scale in f16 (at
// most 5 significant bits, |w| in [2^-10, 2688]); MXFP8 as E4M3 times its UE8M0 block scale in bf16. The activations
// come as rows of f16 (NVFP4) or bf16 (MXFP8) values in the pair layout (xh_pos). An output is the sum of four fp32 MMA
// chains over K, chain m taking the m-th k16 product of every 64 values in K order, added as (c0 + c1) + (c2 + c3), then
// times the expert's FP32 scale (NVFP4). Nothing in it depends on the tile's shape, its other entries or the call's
// size, so an entry gives the same bits alone and batched, at every tile shape.
//
// K order. Thread c (lane & 3) of a quad owns values 16 c .. 16 c + 15 of every 64 (an NVFP4 sub-block); its pair j
// (j = 0..7) is values (16 c + j, 16 c + j + 8): the two nibbles of NVFP4 code byte j, and the activation row's word j
// of the group (xh_pos). k16 product m takes pairs 2 m and 2 m + 1 of every thread.

#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/ptx_async.cuh"
#include "kernels/cuda/fp4_cvt.cuh"   // e2m1x8_f16x2 / e4m3x4_f16x2, shared with the v3 prompt attention

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace basalt::kernels::xt {

constexpr int kNvfp4 = 40, kMxfp8 = 46;
constexpr int kChunk = 128;          ///< k a pipeline stage carries
constexpr int kTicketCh = 64;        ///< channels one finish ticket counts
constexpr int kMaxGroups = 256;      ///< groups (experts) a call has at most

/// The tile shape of a call: work items of ROWS weight rows x TT entries, NS stages.
template<int TY, int K, int TT_, int ROWS_, int NS_>
struct Cfg {
    static constexpr int TT = TT_, ROWS = ROWS_, NS = NS_, NT = 2 * ROWS_;
    static constexpr int ROWB = TY == kNvfp4 ? K / 64 * 36 : K / 128 * 132;   ///< bytes of a weight row
    static constexpr int CB = TY == kNvfp4 ? 72 : 132;                         ///< bytes of a row's chunk
    static constexpr int WSZ = TY == kNvfp4 ? 72 : 136;  ///< bytes staged a row a chunk: 8-byte pieces from the 8-aligned byte at or before it
    static constexpr int WP = WSZ / 8;
    static constexpr int KC = K / kChunk;
    static constexpr int AST = 2 * kChunk + 16;          ///< a staged activation chunk's stride (16 more: no bank conflicts)
    static constexpr int W_SLOT = ROWS * WSZ, A_SLOT = TT * AST, SLOT = W_SLOT + A_SLOT;
    static constexpr int SMEM = NS * SLOT;
    static_assert(K % kChunk == 0 && ROWS % 16 == 0 && TT % 8 == 0 && W_SLOT % 16 == 0, "tile shape");
    static_assert(SMEM <= 100 * 1024, "stages fit an SM's shared memory");
};

// ---- device helpers -------------------------------------------------------------------------------------------------

__device__ __forceinline__ unsigned smem_u32(const void* p) { return ptx::smem_u32(p); }

__device__ __forceinline__ uint64_t evict_first_policy() { return ptx::evict_first_policy(); }
// the epilogue stores' L2 policy: the result stream is kept (evict last) so it does not evict the hot operands
__device__ __forceinline__ uint64_t evict_last_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
// (the 8-byte copy takes no L2 cache hint: the hinted form traps on sm_120)
__device__ __forceinline__ void cp_async8(void* dst, const void* src, uint64_t pol) {
    (void) pol;
    ptx::cp_async_ca_8_l2_128(dst, src);
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) { ptx::cp_async_cg_16_l2_128(dst, src); }
__device__ __forceinline__ void cp_async16_ef(void* dst, const void* src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 ::"r"(smem_u32(dst)), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_commit() { ptx::cp_async_commit(); }
template<int N>
__device__ __forceinline__ void cp_wait() { ptx::cp_async_wait<N>(); }

template<bool BF>
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (BF)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// e2m1x8_f16x2 and e4m3x4_f16x2 live in kernels/cuda/fp4_cvt.cuh (namespace basalt::kernels, visible from xt)
// NVFP4's UE4M3 sub-block scale, whole, in both halves of an f16 pair (bit 7 ignored, 0x7F as 0): the value the other
// NVFP4 kernels use (ggml halves it and doubles the codes)
// Branch free: the byte converts in both halves, its magnitude kept (bit 7 is E4M3's sign), and 0x7F's NaN becomes 0 in
// the max with 0 (max takes the other operand of a NaN).
__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(x));
    return d;
}
// MXFP8's UE8M0 block scale (0xFF as 0, 0 as 2^-127)
__device__ __forceinline__ float ue8m0_f32(uint32_t u) {
    return u == 0xFFu ? 0.0f : u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23);
}
__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
// an f16 pair (exact E4M3 values) times a power of two, as a bf16 pair (exact)
__device__ __forceinline__ uint32_t f16x2_scaled_bf16x2(uint32_t h, float s) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * s, f.y * s);
    return *reinterpret_cast<const uint32_t*>(&b);
}

/// A thread's 8 pairs of one staged weight row for 64-value step h of the chunk: pair j as a register (f16 NVFP4, bf16
/// MXFP8). `row` is the staged row (WSZ bytes), `o` the chunk's offset in it (MXFP8: 0 or 4).
template<int TY>
__device__ __forceinline__ void decode_row(const uint8_t* row, int o, int h, int c, uint32_t (&p)[8]) {
    if constexpr (TY == kNvfp4) {   // block h of the chunk: 4 scale bytes, then 4 sub-blocks of 8 code bytes
        const uint8_t* blk = row + h * 36;
        const uint32_t s2 = ue4m3_f16x2(blk[c]);
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + 4 + 8 * c);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + 8 + 8 * c);
        uint32_t d0[4], d1[4];
        e2m1x8_f16x2(u0, d0);
        e2m1x8_f16x2(u1, d1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = hmul2_u(d0[j], s2);
            p[4 + j] = hmul2_u(d1[j], s2);
        }
    } else {   // the chunk is one block: 4 scale bytes, then 128 codes; this thread's 16 in 32-value block 2 h + c / 2
        const uint8_t* blk = row + o;
        const float s = ue8m0_f32(blk[2 * h + (c >> 1)]);
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4 + 64 * h + 16 * c);
        const uint32_t w0 = q[0], w1 = q[1], w2 = q[2], w3 = q[3];
        const uint32_t x01 = __byte_perm(w0, w2, 0x5140), x23 = __byte_perm(w0, w2, 0x7362);
        const uint32_t x45 = __byte_perm(w1, w3, 0x5140), x67 = __byte_perm(w1, w3, 0x7362);
        uint32_t h[8];
        e4m3x4_f16x2(x01, h[0], h[1]);
        e4m3x4_f16x2(x23, h[2], h[3]);
        e4m3x4_f16x2(x45, h[4], h[5]);
        e4m3x4_f16x2(x67, h[6], h[7]);
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = f16x2_scaled_bf16x2(h[j], s);
    }
}

/// The NVFP4 expert's FP32 scales {gate, up, down} at the blob's end; MXFP8: 1.
template<int TY>
__device__ __forceinline__ float expert_scale(const void* blob, const NativeExpertLayout& L, int m) {
    if constexpr (TY == kNvfp4) return reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(blob) + L.bytes - 16)[m];
    else return 1.0f;
}

/// The layout's SwiGLU (softcapped, limited or plain), the other expert kernels' arithmetic.
__device__ __forceinline__ float swiglu(const NativeExpertLayout& L, float g, float u) {
    if (L.gate_softcap > 0.0f) {
        const float cg = L.gate_softcap, cu = L.up_softcap;
        return __fmul_rn(__fmul_rn(cg * tanhf(g / cg), 1.0f / (1.0f + expf(-g))), cu * tanhf(u / cu));
    }
    if (L.swiglu_limit > 0.0f) {
        const float gl = fminf(g, L.swiglu_limit);
        const float ul = fmaxf(fminf(u, L.swiglu_limit), -L.swiglu_limit);
        return __fmul_rn(gl / (1.0f + expf(-gl)), ul);
    }
    return __fmul_rn(g / (1.0f + expf(-g)), u);
}

/// The call's plan (one group an expert on the card, its entries in row order): ptr[g] the blob, start[g]..start[g + 1]
/// its entries, dst[e] the output row of entry e (row * k + slot), tok[e] its row.
struct Plan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* tok = nullptr;
};

/// Work item `item` of a grid of tiles x nblk: its group, first entry and entries (group -1: past the call's tiles).
template<int TT>
__device__ __forceinline__ void find_tile(const Plan& P, int tile, int* s_t) {
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_t[0] = -1;
    __syncwarp();
    const int ng = *P.n_groups;
    int before = 0;
    for (int g0 = 0; g0 < ng; g0 += 32) {
        const int gi = g0 + lane;
        const int e0 = gi < ng ? P.start[gi] : 0;
        const int cnt = gi < ng ? P.start[gi + 1] - e0 : 0;
        const int nt = (cnt + TT - 1) / TT;
        int inc = nt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        const int ex = before + inc - nt;
        if (tile >= ex && tile < ex + nt) {
            const int u = tile - ex;
            s_t[0] = gi;
            s_t[1] = e0 + u * TT;
            s_t[2] = min(TT, cnt - u * TT);
        }
        before += __shfl_sync(0xffffffffu, inc, 31);
    }
}

/// The work of one item: the staged chunks' products, kept in acc. GU: smem rows [0, ROWS / 2) are gate rows i0.., the
/// rest the same up rows; the thread's A rows g and g + 8 are gate and up row i0 + 8 w + g. Down: smem row r is output
/// channel n0 + r; A rows g and g + 8 are channels n0 + 16 w + 2 g and the next.
template<int TY, int K, bool GU, class C, int NB>
__device__ __forceinline__ void item_loop(uint8_t* smem, const uint8_t* const* rowp, int n, const int* s_arow,
                                          const uint16_t* __restrict__ X, float (&acc)[NB][4][4], uint64_t pol,
                                          bool pre_issued) {
    constexpr bool BF = TY == kMxfp8;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
    const int ra = GU ? 8 * w + g : 16 * w + 2 * g;
    const int rb = GU ? C::ROWS / 2 + 8 * w + g : 16 * w + 2 * g + 1;
    // a thread's copies of every chunk, worked out once: weight piece id = tid + NT k (row id / WP, piece id % WP) at its
    // row's offset from the first row's 8-aligned start, activation piece id = tid + NT k (entry id / 16, piece id % 16)
    constexpr int WS = (C::ROWS * C::WP + C::NT - 1) / C::NT, AS = (C::TT * 16 + C::NT - 1) / C::NT;
    const uint8_t* const wbase =
        reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(rowp[0]) & ~(uintptr_t) 7);
    uint32_t woff[WS], wdst[WS];
#pragma unroll
    for (int k = 0; k < WS; ++k) {
        const int id = tid + C::NT * k, r = id / C::WP, p = id - r * C::WP;
        woff[k] = id < C::ROWS * C::WP ? (uint32_t) (rowp[r] - wbase) : 0u;
        wdst[k] = (uint32_t) (r * C::WSZ + 8 * p) | (uint32_t) (8 * p) << 16;
    }
    uint32_t aoff[AS];
#pragma unroll
    for (int k = 0; k < AS; ++k) {
        const int id = tid + C::NT * k, t = id >> 4, p = id & 15;
        aoff[k] = id < C::TT * 16 && t < n ? (uint32_t) (s_arow[t] * K + 8 * p) : ~0u;
    }
    const auto load_w = [&](int q, int s) {
        uint8_t* ws = smem + s * C::SLOT;
#pragma unroll
        for (int k = 0; k < WS; ++k) {
            if (C::ROWS * C::WP % C::NT == 0 || tid + C::NT * k < C::ROWS * C::WP)
                cp_async8(ws + (wdst[k] & 0xffffu), wbase + ((woff[k] + (uint32_t) (q * C::CB)) & ~7u) + (wdst[k] >> 16), pol);
        }
    };
    const auto load_a = [&](int q, int s) {
        uint8_t* as = smem + s * C::SLOT + C::W_SLOT;
#pragma unroll
        for (int k = 0; k < AS; ++k) {
            const int id = tid + C::NT * k;
            if (aoff[k] != ~0u) cp_async16(as + (id >> 4) * C::AST + 16 * (id & 15), X + aoff[k] + q * kChunk);
        }
    };
    // the first NS - 1 chunks: the weights may have been issued before the caller's wait (one commit group with chunk 0's
    // activations then)
#pragma unroll
    for (int q = 0; q < C::NS - 1; ++q) {
        if (!pre_issued) load_w(q, q);
        load_a(q, q);
        cp_commit();
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[nb][m][0] = acc[nb][m][1] = acc[nb][m][2] = acc[nb][m][3] = 0.0f;
    const int oa = TY == kMxfp8 ? (int) (reinterpret_cast<uintptr_t>(rowp[ra]) & 7) : 0;
    const int ob = TY == kMxfp8 ? (int) (reinterpret_cast<uintptr_t>(rowp[rb]) & 7) : 0;
#pragma unroll 1
    for (int q = 0; q < C::KC; ++q) {
        cp_wait<C::NS - 2>();
        __syncthreads();   // chunk q is in, and every thread is done with the slot chunk q + NS - 1 takes
        if (q + C::NS - 1 < C::KC) {
            load_w(q + C::NS - 1, (q + C::NS - 1) % C::NS);
            load_a(q + C::NS - 1, (q + C::NS - 1) % C::NS);
        }
        cp_commit();
        const uint8_t* W = smem + (q % C::NS) * C::SLOT;
        const uint8_t* A = W + C::W_SLOT;
        // MXFP8: the chunk's offset in a staged row (the row's start plus q blocks of 132 bytes, mod 8)
        const int qa = TY == kMxfp8 ? ((oa + 4 * q) & 7) : 0, qb = TY == kMxfp8 ? ((ob + 4 * q) & 7) : 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pa[8], pb[8];
            decode_row<TY>(W + ra * C::WSZ, qa, h, c, pa);
            decode_row<TY>(W + rb * C::WSZ, qb, h, c, pb);
            uint4 b[NB][2];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const uint8_t* ar = A + (nb * 8 + g) * C::AST + 128 * h + 32 * c;
                b[nb][0] = *reinterpret_cast<const uint4*>(ar);
                b[nb][1] = *reinterpret_cast<const uint4*>(ar + 16);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const uint4& bb = b[nb][m >> 1];
                    if (m & 1) mma16816<BF>(acc[nb][m], a, bb.z, bb.w);
                    else mma16816<BF>(acc[nb][m], a, bb.x, bb.y);
                }
            }
        }
    }
    cp_wait<0>();
}

__device__ __forceinline__ float chains(const float (&a)[4][4], int i) {
    return __fadd_rn(__fadd_rn(a[0][i], a[1][i]), __fadd_rn(a[2][i], a[3][i]));
}

// ---- block-scaled MMA (sm_120a mxf8f6f4.block_scale, the prefill moe_mxfp8.cu instruction set) -----------------------
// m16n8k32 row.col f32 accumulate: A = 16 tokens x 32 values in e4m3 codes (four registers, four values each),
// B = 8 weight rows x 32 values in e2m1 codes (two registers) or e4m3 (two registers), scale vectors ue8m0 one byte
// per 32 values per row/column.  The two .b16 immediates after the scales select the scale byte and the quad lane that
// supplies it per k group (the prefill path's proven operands: (0, k step) for e2m1 B, (0, 0) for e4m3 B).
template<bool B_E4M3>
__device__ __forceinline__ void mma_bs32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                          uint32_t sfb) {
    if constexpr (B_E4M3)
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"((unsigned short) 0), "h"((unsigned short) 0), "r"(sfb), "h"((unsigned short) 0), "h"((unsigned short) 0));
    else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"((unsigned short) 0), "h"((unsigned short) 0), "r"(sfb), "h"((unsigned short) 0), "h"((unsigned short) 0));
}

// ue4m3's bits as a float (0x7F as 0, sign ignored: the magnitude is what the block scale needs)
__device__ __forceinline__ float ue4m3_bits_f32(uint32_t u) {
    const uint32_t m = u & 0x7F;
    if (m == 0x7F) return 0.0f;
    // E4M3: bits 6..3 exponent (bias 7), bits 2..0 mantissa; 0 as denormal-free zero
    const int e = (int) ((m >> 3) & 0xF);
    const int mm = (int) (m & 0x7);
    if (e == 0) return (float) mm * 0.0078125f;   // denormals: mantissa x 2^-7
    return (float) ((8 + mm) << (e - 1));
}

// ue8m0 as a float: 0xFF as 0, else 2^(u - 127) (0 as the denormal floor, 0.0)
__device__ __forceinline__ float ue8m0_byte_f32(uint32_t u) {
    if (u == 0xFFu) return 0.0f;
    return __uint_as_float((u & 0xFF) << 23);
}

// the ue8m0 byte for a float: the exponent rounded to the NEAREST power of two (__float2int_rn, so a scale may sit
// half a step below the value it scales - the codes are e4m3/e2m1 and saturate, never clip past it),
// encoded as exponent + 127; 0 as 0
__device__ __forceinline__ uint32_t ue8m0_encode(float x) {
    if (x <= 0.0f) return 0u;
    const int e = (int) __float2int_rn(__log2f(x));   // nearest power of two
    const uint32_t b = (uint32_t) (e + 127);
    return b < 255u ? b : 254u;
}

// 1 / ue8m0(amax), or 0 when amax is 0 (the codes stay 0): the reciprocal of 2^(b - 127) is 2^(127 - b),
// exponent field 254 - b.  At b = 254 (ue8m0_encode's cap, amax >= ~2^126.5) that field is 0: 2^-127 is a
// denormal, bits 0x00400000 - not zero, which would quantize the whole 32-value block to 0.
__device__ __forceinline__ float ue8m0_inv(float amax) {
    const uint32_t b = ue8m0_encode(amax);
    if (b == 0u) return 0.0f;
    return b == 254u ? __uint_as_float(0x00400000u) : __uint_as_float((254u - b) << 23);
}

// a float to an e4m3 code, saturating at 448 (the block's scale keeps it in range)
__device__ __forceinline__ uint32_t float_to_e4m3_sat(float x) {
    return (uint32_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

// round x down to a power of two (x > 0); the ue8m0 stand-in for a ue4m3 sub-block scale.  ldexpf, not a shift:
// e is negative for any x below 1 (the ue4m3 scales reach down to 2^-9), and 1u << e is undefined there.
__device__ __forceinline__ float pow2_floor(float x) {
    const int e = (int) __float2int_rd(__log2f(x));
    return ldexpf(1.0f, e);
}

// round a non-negative float to the nearest e2m1 value {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the smaller
__device__ __forceinline__ float e2m1_round(float x) {
    return x < 0.25f ? 0.0f : x < 0.75f ? 0.5f : x < 1.25f ? 1.0f : x < 1.75f ? 1.5f
         : x < 2.5f ? 2.0f : x < 3.5f ? 3.0f : x < 5.0f ? 4.0f : 6.0f;
}

// the ue4m3 sub-block scale bytes of one row's 32-value block q as ue8m0 bytes, and the per-code scaling ratios: the
// block's ue8m0 scale is the largest sub-block scale rounded down to a power of two, each sub-block's codes scaled by
// its own ue4m3 scale over it (at most 1, so no code grows past its block's range).  Returns the ue8m0 byte; ratios0,
// ratios1 get the two sub-blocks' ratios.
__device__ __forceinline__ uint32_t ue4m3_block_to_ue8m0(const uint8_t* blk, float& ratio0, float& ratio1) {
    const float s0 = ue4m3_bits_f32(blk[0]), s1 = ue4m3_bits_f32(blk[1]);
    const float S = pow2_floor(fmaxf(s0, s1));
    ratio0 = S > 0.0f ? s0 / S : 0.0f;
    ratio1 = S > 0.0f ? s1 / S : 0.0f;
    // the ue8m0 byte of S: S is a power of two 2^e, e in [-127, 127]
    const int e = S > 0.0f ? (int) __float2int_rd(__log2f(S)) : -127;
    return (uint32_t) (e + 127);
}

// a signed e2m1 code (bit 3 sign, bits 2..0 the magnitude index) re-quantized by a ratio onto the e2m1 grid: the
// magnitude rounds to the nearest grid value, the sign is kept
__device__ __forceinline__ uint32_t e2m1_quant(uint32_t code, float ratio) {
    const uint32_t sign = (code >> 3) & 1u;
    // the e2m1 magnitude grid indexed by the code's bits 2..0
    const float mag = (code & 7u) == 0u ? 0.0f : (code & 7u) == 1u ? 0.5f : (code & 7u) == 2u ? 1.0f
                      : (code & 7u) == 3u ? 1.5f : (code & 7u) == 4u ? 2.0f : (code & 7u) == 5u ? 3.0f
                      : (code & 7u) == 6u ? 4.0f : 6.0f;
    const float r = e2m1_round(mag * ratio);
    uint32_t mi;
    if (r == 0.0f) mi = 0;
    else if (r == 0.5f) mi = 1;
    else if (r == 1.0f) mi = 2;
    else if (r == 1.5f) mi = 3;
    else if (r == 2.0f) mi = 4;
    else if (r == 3.0f) mi = 5;
    else if (r == 4.0f) mi = 6;
    else mi = 7;
    return sign << 3 | mi;
}

// One k32 block's B fragment for the NVFP4 weights of output column `g`: the native 64-value block q/2's sub-block
// q % 2, its codes re-quantized to e2m1 by the joined ue8m0 scale over the sub-block's ue4m3 scale. Returns b0, b1
// (the MMA's two .b32 registers, codes in bits 5..2) and sfb (the ue8m0 byte).
__device__ __forceinline__ void bs_nvfp4_b32(const uint8_t* wrow, int q, int g, int c, uint32_t& b0, uint32_t& b1,
                                             uint32_t& sfb) {
    const uint8_t* blk = wrow + (q >> 1) * 36;   // the native 64-value block holding values 32q..32q+31
    float ratio0, ratio1;
    sfb = ue4m3_block_to_ue8m0(blk, ratio0, ratio1);
    const float ratio = (q & 1) ? ratio1 : ratio0;   // values 32q..32q+31 live in the block's sub-block q & 1
    const uint8_t* codes = blk + 2;   // the block's 32 code bytes: value v at byte v >> 1, nibble v & 1
    // b0's codes: values 32q+4c..32q+4c+3 at bytes 2+16q+2c (low, high nibbles) and 2+16q+2c+1 (low, high)
    const uint8_t cb0 = codes[16 * q + 2 * c], cb1 = codes[16 * q + 2 * c + 1];
    const uint32_t e0 = e2m1_quant(cb0 & 0xF, ratio), e1 = e2m1_quant(cb0 >> 4, ratio);
    const uint32_t e2 = e2m1_quant(cb1 & 0xF, ratio), e3 = e2m1_quant(cb1 >> 4, ratio);
    b0 = e0 << 2 | e1 << 10 | e2 << 18 | e3 << 26;
    // b1's codes: values 32q+16+4c..32q+16+4c+3 at bytes 2+16q+8+2c and +1
    const uint8_t cb2 = codes[16 * q + 8 + 2 * c], cb3 = codes[16 * q + 8 + 2 * c + 1];
    const uint32_t e4 = e2m1_quant(cb2 & 0xF, ratio), e5 = e2m1_quant(cb2 >> 4, ratio);
    const uint32_t e6 = e2m1_quant(cb3 & 0xF, ratio), e7 = e2m1_quant(cb3 >> 4, ratio);
    b1 = e4 << 2 | e5 << 10 | e6 << 18 | e7 << 26;
}

// ---- the block-scaled item loop (--exp dec_bs): the staged weight rows are consumed raw, no per-element decode; the
// activations come as e4m3 codes with ue8m0 scales per 32 values.  NVFP4 weights: each 32-value block's ue8m0 scale is
// the largest ue4m3 sub-block scale rounded down to a power of two, the sub-block's codes re-quantized to e2m1 by that
// ratio (double quantization, the gate's known cost).  MXFP8 weights: raw ue8m0 + e4m3 blocks.  Each (nb, rr)
// accumulator chains all K/32 k32 products of its 16-token x 8-column tile; the write-back spreads its four
// registers over the tile's rows and columns (row g + 8 * (m >> 1), column 2 * c + (m & 1)).
template<int TY, int K, bool GU, class C, int NB>
__device__ __forceinline__ void bs_item_loop(const uint8_t* const* rowp, int n, const int* s_arow,
                                             const uint8_t* Xc, const uint8_t* Xs, float (&acc)[NB][C::ROWS / 8][4]) {
    constexpr bool E4M3_B = TY != kNvfp4;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, c = lane & 3;
    constexpr int KB = K / 32;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int rr = 0; rr < C::ROWS / 8; ++rr)
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) acc[nb][rr][ch] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < KB; ++q) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int t0 = nb * 8 + g, t1 = t0 + 8;
            if (nb * 8 >= n) continue;   // warp-uniform: the whole 8-token tile is past n (mma.sync needs the warp)
            // padding rows (t >= n) clamp to a valid row so the warp stays converged and the read stays in bounds;
            // the write-back drops them by token
            const int row0 = s_arow[t0 < n ? t0 : n - 1], row1 = s_arow[t1 < n ? t1 : n - 1];
            const uint8_t* a0c = Xc + (size_t) row0 * K;
            const uint8_t* a1c = Xc + (size_t) row1 * K;
            // the MMA's A fragment: a0 = row g's bytes 4c..4c+3 of this k32 block, a1 = row g+8's, a2 = row g's
            // bytes 16+4c.., a3 = row g+8's
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0c + q * 32 + 4 * c);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1c + q * 32 + 4 * c);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0c + q * 32 + 16 + 4 * c);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1c + q * 32 + 16 + 4 * c);
            const uint32_t af[4] = {a0, a1, a2, a3};
            // sfa: the hardware reads row g's scale from lane g*4+0's byte 0 and row g+8's from lane g*4+1's byte 0
            // (lanes g*4+2/3 ignored), so each lane supplies its own row's scale in byte 0
            const int tl = lane & 3;
            const uint32_t sfa = tl == 0   ? Xs[(size_t) row0 * (K / 32) + q]
                                 : tl == 1 ? Xs[(size_t) row1 * (K / 32) + q]
                                           : 0u;
#pragma unroll
            for (int rr = 0; rr < C::ROWS / 8; ++rr) {
                // the MMA's n dimension is the tile's 8 output columns and a lane supplies its quad g's weight row
                // (the prefill kernels' B fragments: row g of each 8-row tile, k values 4c..4c+3 and 16+4c..16+4c+3);
                // one MMA per (nb, rr, q) accumulates the whole 16 x 8 tile
                const uint8_t* wrow = rowp[rr * 8 + g];
                uint32_t b0, b1, sfb;
                if constexpr (E4M3_B) {   // raw ue8m0 + e4m3 blocks: sub-block q % 4 of the row's q / 4-th 128-value block
                    const uint8_t* blk = wrow + (q >> 2) * 132 + (q & 3) * 32 + 4;
                    sfb = wrow[(q >> 2) * 132 + (q & 3)];
                    b0 = *reinterpret_cast<const uint32_t*>(blk + 4 * c);
                    b1 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * c);
                } else {   // NVFP4: ue4m3 sub-blocks joined into one ue8m0 block, codes re-quantized
                    bs_nvfp4_b32(wrow, q, g, c, b0, b1, sfb);
                }
                sfb = (sfb == 0xFFu) ? 0u : sfb;   // ue8m0 0xFF is NaN; the raw MXFP8 byte can be it (prefill guards too)
                mma_bs32<E4M3_B>(acc[nb][rr], af, b0, b1, sfa, sfb);
            }
        }
    }
}

/// One work item of gate/up with the SwiGLU: tile `tile`, weight row block `rblk` (a grid of tiles x 2 n_ff / ROWS items,
/// or a persistent grid's loop over them); writes h [entry][n_ff] in the down's activation layout (f16 for an NVFP4
/// down, bf16 for MXFP8). X: the rows of the entries' tokens [row][n_embd]. `smem`: C::SMEM bytes. Every thread of the
/// block calls it; pdl: the plan comes from a programmatic dependency (without it the wait is never reached). A caller that runs items in a loop puts a
/// __syncthreads() between them.
template<int TY, int K, class C>
__device__ __forceinline__ void gate_up_item(const Plan& P, const NativeExpertLayout& L, const uint16_t* __restrict__ X,
                                             uint16_t* __restrict__ H, uint8_t* smem, int tile, int rblk, bool pdl) {
    __shared__ int s_t[3];
    __shared__ int s_arow[C::TT];
    __shared__ const uint8_t* s_rowp[C::ROWS];
    if (pdl) {
        pdl_wait();   // the plan
        pdl_launch_dependents();
    }
    if (threadIdx.x < 32) find_tile<C::TT>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2], i0 = rblk * C::ROWS / 2;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    for (int r = threadIdx.x; r < C::ROWS; r += C::NT) {
        const bool up = r >= C::ROWS / 2;
        s_rowp[r] = blob + (up ? L.up_off : 0) + (size_t) (i0 + (up ? r - C::ROWS / 2 : r)) * C::ROWB;
    }
    if (threadIdx.x < C::TT) s_arow[threadIdx.x] = (int) threadIdx.x < n ? P.tok[e0 + threadIdx.x] : 0;
    __syncthreads();
    const uint64_t pol = evict_first_policy();
    const float sg = expert_scale<TY>(blob, L, 0), su = expert_scale<TY>(blob, L, 1);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int i = i0 + 8 * w + g, pos = xh_pos(i);
    const bool hbf = L.d_type == kMxfp8;
    const auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][4][4];
        item_loop<TY, K, true, C, NB>(smem, s_rowp, n, s_arow, X, acc, pol, false);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = nb * 8 + 2 * c + p;
                if (t >= n) continue;
                const float hv = swiglu(L, __fmul_rn(chains(acc[nb], p), sg), __fmul_rn(chains(acc[nb], 2 + p), su));
                const size_t at = (size_t) (e0 + t) * L.n_ff + pos;
                if (hbf) H[at] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                else H[at] = __half_as_ushort(__float2half_rn(hv));
            }
    };
    // the n8 blocks as a template constant (a runtime bound leaves predicated MMAs in the pipe)
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
}

/// Gate/up with the SwiGLU: work item blockIdx.x = tile * (2 n_ff / ROWS) + row block.
template<int TY, int K, class C>
__global__ void __launch_bounds__(C::NT, 2) gate_up_kernel(Plan P, NativeExpertLayout L, const uint16_t* __restrict__ X,
                                                           uint16_t* __restrict__ H, bool pdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    const int nblk = 2 * (int) L.n_ff / C::ROWS;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    gate_up_item<TY, K, C>(P, L, X, H, smem, tile, rblk, pdl);
#else
    (void) P; (void) L; (void) X; (void) H; (void) pdl;
    __trap();
#endif
}

/// What down_kernel's finish reads beside the plan. F provides, on the device:
///   int seg(int row) const;              the segment (rows finished together) of a row
///   int target(int seg) const;           the pairs a segment's ticket counts: its rows x k
///   void finish(int seg, int c0, int tid, int nt) const;   its channels c0 .. c0 + kTicketCh - 1, every pair's row in
///   int* tickets;                        [segments][n_embd / kTicketCh], zero between calls
/// A ticket counts a segment's pairs done for kTicketCh channels; the block that completes it runs the finish, reading
/// the other blocks' rows (fenced before their counts), and zeroes the ticket. The sums are plain stores read back in a
/// fixed order, never atomics.
template<class F>
__device__ __forceinline__ void run_finishes(const F& f, const int* s_fin, int nfin, int tid, int nt) {
    __syncthreads();
    for (int i = 0; i < nfin; ++i) f.finish(s_fin[i] >> 8, (s_fin[i] & 255) * kTicketCh, tid, nt);
}

/// One work item of down: tile `tile`, output row block `rblk` (a grid of tiles x n_embd / ROWS items, or a persistent
/// grid's loop over them) writes rows dst[e] [n_embd] (fp32) of its entries; with `fin`, then counts them on its
/// segments' tickets and runs the finishes it completes. With pdl a programmatic dependent of gate/up: the plan and the
/// first weights before its wait; without it the caller has waited for gate/up's h. Every thread of the block calls it;
/// a caller that runs items in a loop puts a __syncthreads() between them.
template<int TY, int K, class C, class F>
// A fused finish reads out through its row view, so out may alias storage in f.
__device__ __forceinline__ void down_item(const Plan& P, const NativeExpertLayout& L, const uint16_t* __restrict__ H,
                                          float* out, const F& f, bool fin, uint8_t* smem, int tile, int rblk, bool pdl) {
    __shared__ int s_t[3];
    __shared__ int s_arow[C::TT];
    __shared__ const uint8_t* s_rowp[C::ROWS];
    __shared__ int s_fin[2 * C::TT];   // an item's runs x its tickets
    __shared__ int s_nfin;
    const int ncb = (int) L.n_embd / kTicketCh;
    const int tid = threadIdx.x;
    if (tid < 32) find_tile<C::TT>(P, tile, s_t);   // the plan came before gate/up
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2], n0 = rblk * C::ROWS;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    for (int r = tid; r < C::ROWS; r += C::NT) s_rowp[r] = blob + L.down_off + (size_t) (n0 + r) * C::ROWB;
    if (tid < C::TT) s_arow[tid] = e0 + tid;
    __syncthreads();
    const uint64_t pol = evict_first_policy();
    // the first chunks' weights before the wait (constant data)
    for (int q = 0; q < C::NS - 1; ++q) {
        uint8_t* ws = smem + q * C::SLOT;
        for (int id = tid; id < C::ROWS * C::WP; id += C::NT) {
            const int r = id / C::WP, p = id - r * C::WP;
            const uint8_t* a = s_rowp[r] + q * C::CB;
            const uint8_t* a8 = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(a) & ~(uintptr_t) 7);
            cp_async8(ws + r * C::WSZ + 8 * p, a8 + 8 * p, pol);
        }
    }
    if (pdl) {
        pdl_wait();   // gate/up's h
        pdl_launch_dependents();
    }
    const float sd = expert_scale<TY>(blob, L, 2);
    const int lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
    const int ch = n0 + 16 * w + 2 * g;
    const auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][4][4];
        item_loop<TY, K, false, C, NB>(smem, s_rowp, n, s_arow, H, acc, pol, true);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = nb * 8 + 2 * c + p;
                if (t >= n) continue;
                const float2 v = make_float2(__fmul_rn(chains(acc[nb], p), sd), __fmul_rn(chains(acc[nb], 2 + p), sd));
                *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t] * L.n_embd + ch) = v;
            }
    };
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
    if (!fin) return;
    // the tickets, a lane an entry of warp 0 (TT <= 32): the item's entries are in row order, so its segments come as
    // runs; each run's first lane counts it
    static_assert(C::TT <= 32, "an item's entries fit a warp");
    __threadfence();
    __syncthreads();
    if (tid < 32) {
        const int lane = tid;
        const int sg = lane < n ? f.seg(P.tok[e0 + lane]) : -1;
        const int before = __shfl_up_sync(0xffffffffu, sg, 1);
        const bool head = lane < n && (lane == 0 || before != sg);
        const unsigned heads = __ballot_sync(0xffffffffu, head);
        if (lane == 0) s_nfin = 0;
        __syncwarp();
        if (head) {
            const unsigned later = heads & ~((2u << lane) - 1u);
            const int m = (later ? __ffs((int) later) - 1 : n) - lane;
            const int tgt = f.target(sg);
            for (int cb = n0 / kTicketCh; cb < (n0 + C::ROWS) / kTicketCh; ++cb) {
                const int old = atomicAdd(&f.tickets[sg * ncb + cb], m);
                if (old + m == tgt) {
                    // Acquire the other runs in the lane that won this ticket.
                    __threadfence();
                    atomicExch(&f.tickets[sg * ncb + cb], 0);
                    s_fin[atomicAdd(&s_nfin, 1)] = sg << 8 | cb;
                }
            }
        }
    }
    __syncthreads();
    const int nf = s_nfin;
    if (nf) run_finishes(f, s_fin, nf, tid, C::NT);
}

/// Down: work item blockIdx.x = tile * (n_embd / ROWS) + row block.
template<int TY, int K, class C, class F>
__global__ void __launch_bounds__(C::NT, 2) down_kernel(Plan P, NativeExpertLayout L, const uint16_t* __restrict__ H,
                                                        float* out, F f, bool fin, bool pdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    const int nblk = (int) L.n_embd / C::ROWS;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    down_item<TY, K, C, F>(P, L, H, out, f, fin, smem, tile, rblk, pdl);
#else
    (void) P; (void) L; (void) H; (void) out; (void) f; (void) fin; (void) pdl;
    __trap();
#endif
}

/// Tiles a call of `pairs` entries over at most `groups` groups can have.
constexpr int max_tiles(int pairs, int groups, int tt) { return (pairs + tt - 1) / tt + (pairs < groups ? pairs : groups); }

}  // namespace basalt::kernels::xt
