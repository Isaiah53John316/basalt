// tests/models/qwen4exp/kernels/kv_offload_test.cpp - the --exp kv_offload prefetch contract (GPU, synthetic, no model).
//
// The switch is refused at startup (engine_run.cpp) until "in-flight operations [have] their own storage or
// serialize reuse and [cancellation is] test[ed]".  The mechanism it guards: a streamed layer's resolve also
// runs on its own prefetch stream (layer.cpp's pf_stream, ordered by pf_e1/pf_e2), stamping the pinned
// host_stamp mirror as it goes, while the next window's graph runs on the compute stream.  Both resolves drive
// the SAME KvStreamMap - one ctl, one miss_block/miss_slot pair, one epoch - so two of them in flight on two
// streams share those indices.  This test proves the checklist on the real kernels:
//   1. baseline: one resolve on one stream makes its selection resident, inverts the map, stamps host_stamp;
//   2. the quarantined race: two resolves on two streams with no ordering corrupt the shared indices (a
//      selected block left unresident, the map broken, or ctl desynchronised) - the reason is real;
//   3. serialising the reuse (the second resolve ordered behind the first by an event) keeps every invariant
//      across iterations - serialising is sufficient;
//   4. cancellation: a reset that does not wait for the in-flight prefetch can land between the resolve and
//      its copy and leave a block marked resident over stale bytes; waiting for the prefetch's event before
//      the reset makes cancel-and-reuse clean.
//
//     build/kv_offload_test
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

// The map's invariants after a resolve: every block `want` names is resident, the map inverts itself
// (slot_block and page_table), and the inter-call counters are back at zero.  Returns the violations.
struct MapState {
    std::vector<int32_t> pt, sb;
    int32_t ctl[k::kKvCtlInts];
};
int invariants(const k::KvStreamMap& m, int64_t n_blocks, int64_t n_slots, const std::vector<int32_t>& want,
               MapState& st) {
    ck(cudaMemcpy(st.pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
    ck(cudaMemcpy(st.sb.data(), m.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "sb");
    ck(cudaMemcpy(st.ctl, m.ctl, sizeof(st.ctl), cudaMemcpyDeviceToHost), "ctl");
    int bad = 0;
    for (int32_t b : want)
        if (st.pt[(size_t) b] < 0) {
            if (bad < 3) std::fprintf(stderr, "  block %d not resident (table %d)\n", b, st.pt[(size_t) b]);
            ++bad;
        }
    for (int64_t b = 0; b < n_blocks; ++b)
        if (st.pt[(size_t) b] < -1 || st.pt[(size_t) b] >= n_slots ||
            (st.pt[(size_t) b] >= 0 && st.sb[(size_t) st.pt[(size_t) b]] != (int32_t) b)) {
            if (bad < 3) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) b, st.pt[(size_t) b]);
            ++bad;
            break;
        }
    for (int64_t sl = 0; sl < n_slots; ++sl)
        if (st.sb[(size_t) sl] >= 0 && st.pt[(size_t) st.sb[(size_t) sl]] != (int32_t) sl) {
            if (bad < 3) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl);
            ++bad;
            break;
        }
    if (st.ctl[10] != 0 || st.ctl[12] != 0) {
        if (bad < 3) std::fprintf(stderr, "  resolve left ctl[10]=%d ctl[12]=%d\n", st.ctl[10], st.ctl[12]);
        ++bad;
    }
    return bad;
}

// One query's selection: `nblk` whole blocks from `b0`, ascending cells, the width the resolve reads.
void fill_query(std::vector<int32_t>& ids, std::vector<int32_t>& steps, int q, int64_t cap, int b0, int nblk) {
    for (int i = 0; i < nblk * 4; ++i) ids[(size_t) q * (size_t) cap + (size_t) i] = (int32_t) ((b0 + i / 4) * 4 + i % 4);
    steps[(size_t) q * k::kStepCount + k::kStepWidth] = nblk * 4;
}
}  // namespace

int main() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 16384, n_slots = 5000;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int NQ = 8, NBLK = 250;               // 8 queries x 250 blocks = 2000 blocks per resolve
    const int FMT = k::kKvF16;
    const size_t rows = (size_t) (s.n_head_kv * s.page_size);
    const size_t blk_bytes = rows * (size_t) s.head_dim * 2;   // fp16 K bytes per block

    // the host copy, filled with a per-block pattern so a stale slot is never mistaken for a copied one
    std::vector<uint8_t> hpat((size_t) n_blocks * blk_bytes);
    for (int64_t b = 0; b < n_blocks; ++b)
        for (size_t i = 0; i < blk_bytes; ++i) hpat[(size_t) b * blk_bytes + i] = (uint8_t) (b * 131 + i * 7);
    void* hk = nullptr;
    void* dk = nullptr;
    ck(cudaHostAlloc(&hk, hpat.size(), cudaHostAllocMapped), "hostalloc");
    ck(cudaMemcpy(hk, hpat.data(), hpat.size(), cudaMemcpyHostToDevice), "host fill");
    ck(cudaHostGetDevicePointer(&dk, hk, 0), "devptr");
    uint16_t* host_k = (uint16_t*) dk;
    uint16_t* dev_k = dalloc<uint16_t>((size_t) n_slots * rows * s.head_dim);

    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots);
    m.slot_stamp = dalloc<int32_t>(n_slots);
    m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots);
    m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    void* hstamp = nullptr;
    ck(cudaHostAlloc(&hstamp, (size_t) n_slots * 4, cudaHostAllocMapped), "hostalloc stamp");
    m.host_stamp = (int32_t*) hstamp;
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;

    cudaStream_t s1 = nullptr, s2 = nullptr, pf = nullptr, cs = nullptr;
    ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "s1");
    ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "s2");
    ck(cudaStreamCreateWithFlags(&pf, cudaStreamNonBlocking), "pf");
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cs");
    cudaEvent_t eA = nullptr, ePF = nullptr;
    ck(cudaEventCreateWithFlags(&eA, cudaEventDisableTiming), "eA");
    ck(cudaEventCreateWithFlags(&ePF, cudaEventDisableTiming), "ePF");

    k::KvHostPools hp;
    hp.k_pool = host_k;
    hp.v_pool = host_k;
    k::QsaAttnPools sp;
    sp.k_pool = dev_k;
    sp.v_pool = dev_k;
    sp.page_table = m.page_table;

    // two independent selection buffers: A takes blocks 0..1999, B blocks 2000..3999, one query each set.
    // The resolve reads ids/steps on the device, so they live in device memory.
    std::vector<int32_t> idsA((size_t) NQ * cap, 0), stA((size_t) NQ * k::kStepCount, 0);
    std::vector<int32_t> idsB((size_t) NQ * cap, 0), stB((size_t) NQ * k::kStepCount, 0);
    for (int q = 0; q < NQ; ++q) {
        fill_query(idsA, stA, q, cap, q * NBLK, NBLK);
        fill_query(idsB, stB, q, cap, 2000 + q * NBLK, NBLK);
    }
    int32_t* d_idsA = dalloc<int32_t>((size_t) NQ * cap);
    int32_t* d_stA = dalloc<int32_t>((size_t) NQ * k::kStepCount);
    int32_t* d_idsB = dalloc<int32_t>((size_t) NQ * cap);
    int32_t* d_stB = dalloc<int32_t>((size_t) NQ * k::kStepCount);
    ck(cudaMemcpy(d_idsA, idsA.data(), idsA.size() * 4, cudaMemcpyHostToDevice), "idsA");
    ck(cudaMemcpy(d_stA, stA.data(), stA.size() * 4, cudaMemcpyHostToDevice), "stA");
    ck(cudaMemcpy(d_idsB, idsB.data(), idsB.size() * 4, cudaMemcpyHostToDevice), "idsB");
    ck(cudaMemcpy(d_stB, stB.data(), stB.size() * 4, cudaMemcpyHostToDevice), "stB");
    int32_t* d_ids2 = dalloc<int32_t>((size_t) cap);
    int32_t* d_st2 = dalloc<int32_t>((size_t) k::kStepCount);
    std::vector<int32_t> wantAB;
    for (int q = 0; q < NQ; ++q)
        for (int i = 0; i < NBLK; ++i) {
            wantAB.push_back(q * NBLK + i);
            wantAB.push_back(2000 + q * NBLK + i);
        }

    MapState st;
    st.pt.resize((size_t) n_blocks);
    st.sb.resize((size_t) n_slots);
    auto reset = [&] { k::kv_stream_reset(m, cs); ck(cudaStreamSynchronize(cs), "reset"); };

    // 1. baseline: one resolve on one stream.
    reset();
    k::kv_stream_resolve(m, sp, hp, FMT, d_idsA, d_stA, NQ, cap, s, nullptr);
    ck(cudaDeviceSynchronize(), "baseline");
    {
        std::vector<int32_t> wantA;
        for (int q = 0; q < NQ; ++q)
            for (int i = 0; i < NBLK; ++i) wantA.push_back(q * NBLK + i);
        const int bad = invariants(m, n_blocks, n_slots, wantA, st);
        std::printf("baseline: %d violations\n", bad);
        g_fail += bad;
        // the host_stamp mirror names the epoch of the resolve for every slot it used
        const int32_t epoch = st.ctl[0];
        int unstamped = 0;
        for (int32_t b : wantA)
            if (st.pt[(size_t) b] >= 0 && ((int32_t*) hstamp)[st.pt[(size_t) b]] != epoch) ++unstamped;
        std::printf("baseline: host_stamp epoch %d, %d unstamped slots\n", epoch, unstamped);
        if (unstamped) ++g_fail;
    }

    // 2. the quarantined race: two resolves, two streams, no ordering, disjoint selections.  The shared ctl,
    //    miss lists and epoch are driven by both at once; the invariants must break.
    int race_bad = 0;
    constexpr int ITERS_RACE = 100;
    for (int it = 0; it < ITERS_RACE; ++it) {
        reset();
        k::kv_stream_resolve(m, sp, hp, FMT, d_idsA, d_stA, NQ, cap, s, s1);
        k::kv_stream_resolve(m, sp, hp, FMT, d_idsB, d_stB, NQ, cap, s, s2);
        ck(cudaDeviceSynchronize(), "race");
        race_bad += invariants(m, n_blocks, n_slots, wantAB, st);
    }
    std::printf("race: %d iterations, %d violation(s) - the shared indices are real\n", ITERS_RACE, race_bad);
    if (race_bad == 0) ++g_fail;   // the quarantine reason must be demonstrable

    // 3. serialising the reuse: the second resolve ordered behind the first by an event.  Every invariant holds.
    int ser_bad = 0;
    constexpr int ITERS_SER = 50;
    for (int it = 0; it < ITERS_SER; ++it) {
        reset();
        k::kv_stream_resolve(m, sp, hp, FMT, d_idsA, d_stA, NQ, cap, s, s1);
        ck(cudaEventRecord(eA, s1), "record");
        ck(cudaStreamWaitEvent(s2, eA, 0), "wait");
        k::kv_stream_resolve(m, sp, hp, FMT, d_idsB, d_stB, NQ, cap, s, s2);
        ck(cudaDeviceSynchronize(), "ser");
        ser_bad += invariants(m, n_blocks, n_slots, wantAB, st);
    }
    std::printf("serialised: %d iterations, %d violation(s)\n", ITERS_SER, ser_bad);
    g_fail += ser_bad;

    // 4. cancellation.  Unsafe: the reset does not wait for the in-flight prefetch, so it can land between
    //    the resolve and its copy and leave a block marked resident over stale (zero) bytes.  Safe: the host
    //    waits for the prefetch's event before the reset, and cancel-and-reuse is clean.
    auto cancel_round = [&](bool safe) {
        reset();
        k::kv_stream_resolve(m, sp, hp, FMT, d_idsA, d_stA, NQ, cap, s, pf);
        if (safe) {
            ck(cudaEventRecord(ePF, pf), "record pf");
            ck(cudaEventSynchronize(ePF), "wait pf");
        }
        k::kv_stream_reset(m, cs);   // the cancel: the slot is reused without waiting for the prefetch
        ck(cudaStreamSynchronize(cs), "reset cs");
        // the next window's small selection, on the prefetch stream again
        std::vector<int32_t> ids2((size_t) cap, 0), st2((size_t) k::kStepCount, 0);
        fill_query(ids2, st2, 0, cap, 4000, 100);
        ck(cudaMemcpy(d_ids2, ids2.data(), ids2.size() * 4, cudaMemcpyHostToDevice), "ids2");
        ck(cudaMemcpy(d_st2, st2.data(), st2.size() * 4, cudaMemcpyHostToDevice), "st2");
        std::vector<int32_t> want2;
        for (int i = 0; i < 100; ++i) want2.push_back(4000 + i);
        k::kv_stream_resolve(m, sp, hp, FMT, d_ids2, d_st2, 1, cap, s, pf);
        ck(cudaDeviceSynchronize(), "cancel");
        int bad = invariants(m, n_blocks, n_slots, want2, st);
        // and the small selection's blocks must hold their host copy's bytes, not stale ones
        for (int32_t b : want2) {
            const int32_t sl = st.pt[(size_t) b];
            if (sl < 0) continue;
            std::vector<uint8_t> got(blk_bytes);
            ck(cudaMemcpy(got.data(), dev_k + (size_t) sl * rows * s.head_dim, blk_bytes, cudaMemcpyDeviceToHost), "slot");
            if (std::memcmp(got.data(), hpat.data() + (size_t) b * blk_bytes, blk_bytes) != 0) {
                if (bad < 3) std::fprintf(stderr, "  block %d resident over stale bytes\n", b);
                ++bad;
            }
        }
        return bad;
    };
    int cancel_bad = 0;
    constexpr int ITERS_CANCEL = 200;
    for (int it = 0; it < ITERS_CANCEL; ++it) cancel_bad += cancel_round(false);
    std::printf("cancel unsafe: %d iterations, %d violation(s)\n", ITERS_CANCEL, cancel_bad);
    int safe_bad = 0;
    constexpr int ITERS_SAFE = 50;
    for (int it = 0; it < ITERS_SAFE; ++it) safe_bad += cancel_round(true);
    std::printf("cancel safe: %d iterations, %d violation(s)\n", ITERS_SAFE, safe_bad);
    g_fail += safe_bad;

    std::printf("kv_offload_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
