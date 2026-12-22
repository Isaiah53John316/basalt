// src/kernels/cuda/route_tail_skip.cu - see basalt/kernels/route_lossy.hpp.
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

// CoPrune's safe parameters (Strata PR #9392 on the same model class): a window's tail entry is dropped when its
// expert misses every tier, appears exactly once in the window, carries a router weight under kCopwMin, and is not
// among the window's kCopcore core experts by total weight.  The remaining weights are renormalized per token to the
// exact sum they carried before the drop.  --exp coprune=1; the default path (flag off) is the unconditional tail-drop.
constexpr float kCopwMin = 0.16f;
constexpr int kCopcore = 4;
constexpr int kCopMaxExperts = 512;   // the route windows' expert bound (the parity tests' kMaxExperts)

// One block, one thread per window entry.
__global__ void __launch_bounds__(kRouteTailSkipMax) route_tail_skip_kernel(int32_t* __restrict__ ids, float* __restrict__ w,
                                                                            ResidentTabs held, int n, int k, int R,
                                                                            int n_expert, unsigned long long* counts,
                                                                            int coprune) {
    __shared__ int32_t s_ids[kRouteTailSkipMax];
    __shared__ uint8_t s_tail[kRouteTailSkipMax];     // the entry's weight rank in its token is R or lower
    __shared__ float s_w[kRouteTailSkipMax];          // the entry's weight as read (the renormalization's source)
    __shared__ uint8_t s_drop[kRouteTailSkipMax];     // the entry's drop decision (the renormalization reads its token's)
    __shared__ int s_cnt[kCopMaxExperts];             // per-expert occurrences in the window
    __shared__ float s_totw[kCopMaxExperts];          // per-expert total weight across the window
    __shared__ int32_t s_core[kCopcore];              // the window's core experts by total weight
    const int tid = threadIdx.x;
    const bool do_coprune = coprune == 1;
    const int ne = n_expert < kCopMaxExperts ? n_expert : kCopMaxExperts;
    if (do_coprune) {
        for (int e = tid; e < ne; e += kRouteTailSkipMax) {
            s_cnt[e] = 0;
            s_totw[e] = 0.0f;
        }
        if (tid < kCopcore) s_core[tid] = -1;
    }
    bool miss = false;
    if (tid < n) {
        const int32_t e = ids[tid];
        const float wt = w[tid];
        s_ids[tid] = e;
        s_w[tid] = wt;
        s_tail[tid] = route_weight_rank(w, tid, k) >= R;
        miss = e >= 0 && e < n_expert && !held.held(e);
        if (do_coprune && e >= 0 && e < ne) {
            atomicAdd(&s_cnt[e], 1);
            atomicAdd(&s_totw[e], wt);
        }
    }
    __syncthreads();
    if (do_coprune && tid == 0) {
        // the core experts: the kCopcore distinct experts with the largest total weight over the window (ties to the
        // lower id), taken one round each
        for (int ci = 0; ci < kCopcore; ++ci) {
            int32_t best = -1;
            float bv = 0.0f;
            for (int e = 0; e < ne; ++e) {
                if (s_cnt[e] < 1) continue;
                bool taken = false;
                for (int q = 0; q < ci; ++q) taken |= s_core[q] == e;
                if (!taken && s_totw[e] > bv) {
                    bv = s_totw[e];
                    best = e;
                }
            }
            s_core[ci] = best;
        }
    }
    __syncthreads();
    bool drop = false;
    if (tid < n) {
        if (do_coprune) {
            const int32_t e = s_ids[tid];
            drop = miss && s_tail[tid] != 0 && e >= 0 && e < ne && s_cnt[e] == 1 && s_w[tid] < kCopwMin;
            for (int ci = 0; ci < kCopcore && drop; ++ci)
                if (s_core[ci] == e) drop = false;
        } else {
            drop = route_tail_drop(s_ids, s_tail, n, tid, miss);
        }
    }
    s_drop[tid] = (uint8_t) drop;
    const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);
    // renormalize each token's remaining weights to the exact sum they carried before the drop (CoPrune); a token
    // nothing dropped keeps every bit (the scale is exactly 1.0f).  The unconditional tail-drop path does not
    // renormalize.
    if (do_coprune && tid < n) {
        const int base = (tid / k) * k;
        float all = 0.0f, rest = 0.0f;
        for (int j = base; j < base + k && j < n; ++j)
            if (s_ids[j] >= 0) {
                all += s_w[j];
                if (!s_drop[j]) rest += s_w[j];
            }
        if (all > 0.0f && rest > 0.0f && !drop) w[tid] = __fmul_rn(s_w[tid], all / rest);
    }
    if (drop) {
        ids[tid] = -1;
        w[tid] = 0.0f;
    }
    if (counts != nullptr && tid == 0) {
        atomicAdd(&counts[0], (unsigned long long) n);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_drop);
    }
}

}  // namespace

void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream) {
    if (rank < 1 || rank >= k || n_entries < 1 || n_entries > kRouteTailSkipMax || k < 1) return;
    const int coprune = (int) basalt::core::exp_flag("coprune", 0);   // --exp coprune=1 (Tier B #18), default off; read per call like the other kernels
    route_tail_skip_kernel<<<1, kRouteTailSkipMax, 0, (cudaStream_t) stream>>>(ids, weights, held, n_entries, k, rank,
                                                                                n_expert, counts, coprune);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_tail_skip: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
