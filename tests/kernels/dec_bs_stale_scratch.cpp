// tests/kernels/dec_bs_stale_scratch.cpp - the --exp dec_bs=1 block-scaled decode path's scratch-reuse check.
//
// The quarantine checklist: "Scratch keyed only by shape could reuse old input and write the wrong destination.
// Compare different consecutive requests at the same shape to the reference."  The bs path's scratch is a
// function-local static sized only by `pairs` (BsScratch::ensure keeps the first allocation that fits), so two
// consecutive requests at the SAME shape share one scratch.  This test runs the decode path twice at the same
// shape with DIFFERENT input data and compares each result to its own flag-off reference: a stale-scratch bleed
// (request B computed from request A's scratch) or a wrong destination (the gate/up output never reaching down)
// shows up as a mismatch against the reference.  It also pre-fills the destination with a sentinel to prove every
// destination element is written.
//
// Mirrors tests/kernels/dec_bs_parity.cpp's geometry (hidden 2048, expert width 512, 256 experts, 8 used) and
// weight blobs (NVFP4 type 40 and MXFP8 type 46).
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/core/diag.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace moe = basalt::kernels::moe;

namespace {
constexpr int H = 2048, F = 512, E = 256, K = 8;
std::mt19937 rng(23);
int fails = 0;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

template <class T> T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> down_(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// max abs difference over entries where BOTH are finite; counts entries where finiteness disagrees.
double cmp(const std::vector<float>& a, const std::vector<float>& b, size_t& nan_mismatch) {
    double max_abs = 0;
    nan_mismatch = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const bool fa = std::isfinite(a[i]), fb = std::isfinite(b[i]);
        if (fa != fb) { ++nan_mismatch; continue; }
        if (!fa) continue;
        max_abs = std::max(max_abs, std::fabs((double) a[i] - b[i]));
    }
    return max_abs;
}

// one decode request at the test's shape: gate/up then down, returning the down output.  `sentinel` pre-fills the
// destination so a destination element the path never writes is caught.
std::vector<float> run_decode(const moe::Experts& ex, const moe::TilePlan& tp, const float* d_x, uint16_t* xh,
                              uint16_t* th, float* ty, int n, float sentinel) {
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    if (sentinel != 0.0f) {
        const std::vector<float> s((size_t) n * K * H, sentinel);
        CK(cudaMemcpy(ty, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    }
    moe::gate_up_tile(ex, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    return down_(ty, (size_t) n * K * H);
}

// the two-input, same-shape, back-to-back check for one weight type.  Returns the number of failed assertions.
int check_type(const moe::Experts& ex, const moe::TilePlan& tp, const float* d_xA, const float* d_xB, uint16_t* xh,
               uint16_t* th, float* ty, int n, const char* tag) {
    int bad = 0;
    // references: the flag-off path, one request per input
    basalt::core::diagnostics().exp["dec_bs"] = 0;
    const std::vector<float> refA = run_decode(ex, tp, d_xA, xh, th, ty, n, 0.0f);
    const std::vector<float> refB = run_decode(ex, tp, d_xB, xh, th, ty, n, 0.0f);

    // the bs path: request A, then request B at the SAME shape back-to-back (the shared static scratch is reused),
    // each compared to its own reference.  A sentinel destination catches an unwritten element.
    basalt::core::diagnostics().exp["dec_bs"] = 1;
    const std::vector<float> bsA = run_decode(ex, tp, d_xA, xh, th, ty, n, 777.0f);
    const std::vector<float> bsB = run_decode(ex, tp, d_xB, xh, th, ty, n, 777.0f);
    basalt::core::diagnostics().exp["dec_bs"] = 0;
    size_t nmA = 0, nmB = 0;
    const double dA = cmp(bsA, refA, nmA);
    const double dB = cmp(bsB, refB, nmB);
    std::printf("dec_bs stale-scratch (%s): A vs ref max abs %.3e (nan mismatch %zu), B vs ref max abs %.3e "
                "(nan mismatch %zu)\n", tag, dA, nmA, dB, nmB);
    if (dA > 0.5) { std::printf("dec_bs_stale_scratch: FAIL %s A, max abs %.3e above 0.5\n", tag, dA); ++bad; }
    if (dB > 0.5) { std::printf("dec_bs_stale_scratch: FAIL %s B, max abs %.3e above 0.5\n", tag, dB); ++bad; }
    if (nmA || nmB) { std::printf("dec_bs_stale_scratch: FAIL %s, finiteness mismatch A %zu B %zu\n", tag, nmA, nmB); ++bad; }

    // the destination was fully written: no sentinel survives in either bs result
    size_t sent = 0;
    for (float v : bsA) if (v == 777.0f) ++sent;
    for (float v : bsB) if (v == 777.0f) ++sent;
    if (sent) { std::printf("dec_bs_stale_scratch: FAIL %s, %zu destination elements kept the sentinel\n", tag, sent); ++bad; }

    // the two requests really produced different outputs (the inputs differ; identical results would mean a bleed
    // or a path that ignores its input)
    size_t nmD = 0;
    const double dAB = cmp(bsA, bsB, nmD);
    if (dAB <= 0.5 && nmD == 0) { std::printf("dec_bs_stale_scratch: FAIL %s, A and B outputs identical\n", tag); ++bad; }
    return bad;
}

int dec_bs_stale_scratch() {
    std::printf("dec_bs_stale_scratch: starting\n");
    std::fflush(stdout);
    // the kernels' blob layout, as in dec_bs_parity.cpp
    constexpr size_t kGuRowB = (size_t) (H / 64) * 36;
    constexpr size_t kDownRowB = (size_t) (F / 64) * 36;
    constexpr size_t kExpertBlob = 2 * (size_t) F * kGuRowB + (size_t) H * kDownRowB + 16;
    std::vector<uint8_t> blob((size_t) E * kExpertBlob);
    for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) rng();
    for (int e = 0; e < E; ++e) {
        float* tail = reinterpret_cast<float*>(&blob[(size_t) e * kExpertBlob + kExpertBlob - 16]);
        tail[0] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[1] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[2] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[3] = 0.0f;
    }
    uint8_t* dexp = nullptr;
    CK(cudaMalloc(&dexp, blob.size()));
    for (size_t off = 0; off < blob.size(); off += 65536) {
        const size_t n = std::min<size_t>(65536, blob.size() - off);
        CK(cudaMemcpy(dexp + off, blob.data() + off, n, cudaMemcpyHostToDevice));
    }

    const int n = 16;
    std::vector<int32_t> gi((size_t) n * K);
    for (int t = 0; t < n; ++t) {
        std::vector<int> all(E);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.begin() + 64, rng);
        for (int k = 0; k < K; ++k) gi[(size_t) t * K + k] = all[k];
    }
    // two DIFFERENT activation sets at the SAME shape: A small-magnitude, B large-magnitude and sign-flipped, so a
    // bleed of A's scratch into B cannot accidentally look like B.
    std::vector<float> xA((size_t) n * H), xB((size_t) n * H);
    for (float& v : xA) v = (rng() % 2001) / 40000.0f - 0.025f;          // ~[-0.025, 0.025]
    for (float& v : xB) v = -((rng() % 20001) / 2000.0f) + 5.0f;         // ~[-5, 5], mostly negative
    float* d_xA = up(xA);
    float* d_xB = up(xB);
    uint16_t *xh, *th; float* ty;
    CK(cudaMalloc(&xh, (size_t) n * H * 2));
    CK(cudaMalloc(&th, (size_t) n * K * F * 2));
    CK(cudaMalloc(&ty, (size_t) n * K * H * 4));
    unsigned long long* tptr; int32_t *tst, *tng, *tdst, *ttok;
    CK(cudaMalloc(&tptr, (size_t) E * 8));   // ptr[0..n_expert)
    CK(cudaMalloc(&tst, (size_t) (E + 2) * 4));   // start[0..n_expert+1)
    CK(cudaMalloc(&tng, 4));
    CK(cudaMalloc(&tdst, (size_t) n * K * 4));
    CK(cudaMalloc(&ttok, (size_t) n * K * 4));
    int32_t* dgi = up(gi);
    // moe_plan's blobs arg is a per-expert pointer table (blob base + e * blob bytes), not the blob itself
    std::vector<unsigned long long> tab((size_t) E);
    for (int e = 0; e < E; ++e) tab[e] = (unsigned long long) ((uintptr_t) dexp + (size_t) e * kExpertBlob);
    unsigned long long* dtab = up(tab);
    basalt::kernels::moe_plan(dgi, n, K, E, dtab, tptr, tst, tng, tdst, ttok, nullptr);
    const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, n * K};

    // NVFP4 weights (type 40)
    const moe::Experts ex{dexp, kExpertBlob, E, H, F, 40};
    fails += check_type(ex, tp, d_xA, d_xB, xh, th, ty, n, "NVFP4");
    // MXFP8 weights (type 46): the same comparison on the 132-byte/128-value block layout
    constexpr size_t kBlob8 = 2 * (size_t) F * ((size_t) (H / 128) * 132) + (size_t) H * ((size_t) (F / 128) * 132) + 16;
    std::vector<uint8_t> blob8((size_t) E * kBlob8);
    for (size_t i = 0; i < blob8.size(); ++i) blob8[i] = (uint8_t) rng();
    for (int e = 0; e < E; ++e) {
        float* tail = reinterpret_cast<float*>(&blob8[(size_t) e * kBlob8 + kBlob8 - 16]);
        tail[0] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[1] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[2] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[3] = 0.0f;
    }
    uint8_t* dexp8 = nullptr;
    CK(cudaMalloc(&dexp8, blob8.size()));
    for (size_t off = 0; off < blob8.size(); off += 65536)
        CK(cudaMemcpy(dexp8 + off, blob8.data() + off, std::min<size_t>(65536, blob8.size() - off), cudaMemcpyHostToDevice));
    const moe::Experts ex8{dexp8, kBlob8, E, H, F, 46};
    fails += check_type(ex8, tp, d_xA, d_xB, xh, th, ty, n, "MXFP8");

    std::printf("dec_bs_stale_scratch: %d failure(s)\n", fails);
    return fails;
}

}  // namespace

int main() {
    const int rc = dec_bs_stale_scratch();
    std::printf("dec_bs_stale_scratch end, rc %d\n", rc);
    return rc;
}
