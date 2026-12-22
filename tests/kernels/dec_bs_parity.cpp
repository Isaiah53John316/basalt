// tests/kernels/dec_bs_parity.cpp - the block-scaled decode path (--exp dec_bs=1) against the default f16 tensor-core path,
// at the Qwen3.6-35B-A3B geometry (hidden 2048, expert width 512, 256 experts, 8 used) on random weights and activations.
// The block path quantizes the f16 activations to e4m3 (ue8m0 scales per 32) and re-quantizes NVFP4 weights' ue4m3 sub-block
// scales into ue8m0 with e2m1 codes; the difference from the default path is bounded by those two quantizations.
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
std::mt19937 rng(11);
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

double ue4m3(unsigned c) {
    const unsigned e = c >> 3, m = c & 7;
    return e == 0 ? m / 512.0 : (8 + m) * std::ldexp(1.0, (int) e - 10);
}
const double kE2m1[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};

// the block path's value at (r, c) for the test's NVFP4 weights: the ue4m3 code byte's e2m1 value times the joined
// ue8m0 block scale (the largest ue4m3 sub-block scale rounded down to a power of two), the code re-quantized to the
// e2m1 grid by the ratio ue8 / ue4m3_subblock, sign kept
double bs_at(const std::vector<uint8_t>& bytes, int r, int c) {
    const size_t row = (size_t) r * ((H / 128) * 132);
    const size_t blk128 = (size_t) (c / 128) * 132;
    const uint8_t* blk = &bytes[row + blk128];
    const uint32_t ue8 = blk[c / 32];   // the ue8m0 block scale for this k32 block
    const int sub = (c % 64) / 16, j = c % 16;
    const double ue8v = ue8 == 0xFF ? 0.0 : std::ldexp(1.0, (int) ue8 - 127);
    // the ue4m3 sub-block scale for this k16 sub-block (bytes 4..35 of the block, one byte per 16 values)
    const uint32_t ue4 = blk[4 + sub];
    const double ue4v = ue4m3(ue4);
    const uint8_t b = blk[4 + 32 + (c % 32)];   // the e2m1 code byte for value c (nibbles: low = even, high = odd)
    const double e0 = kE2m1[(c % 2) ? b >> 4 : b & 15];
    const double ratio = ue8v / std::max(ue4v, 1e-30);
    return e0 * ratio * ue8v;
}

int dec_bs_parity() {
    std::printf("dec_bs_parity: starting\n");
    std::fflush(stdout);
    // the kernels' blob layout: gate (F rows x H/128 blocks of 132 bytes), up (same), down (H rows x F/128 blocks of
    // 132 bytes), then the FP32 {gate, up, down} scales at the blob's end - expert_scale reads them at bytes - 16
    constexpr size_t kGuRowB = (size_t) (H / 64) * 36;
    constexpr size_t kDownRowB = (size_t) (F / 64) * 36;
    constexpr size_t kExpertBlob = 2 * (size_t) F * kGuRowB + (size_t) H * kDownRowB + 16;
    std::vector<uint8_t> blob((size_t) E * kExpertBlob);
    std::printf("blob sized %zu\n", blob.size());
    std::fflush(stdout);
    for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) rng();
    // the FP32 {gate, up, down} scales at each expert's blob end (expert_scale reads bytes - 16)
    for (int e = 0; e < E; ++e) {
        float* tail = reinterpret_cast<float*>(&blob[(size_t) e * kExpertBlob + kExpertBlob - 16]);
        tail[0] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[1] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[2] = 1e-3f * (0.5f + (rng() % 1000) / 1000.0f);
        tail[3] = 0.0f;
    }
    std::printf("blob filled\n");
    std::fflush(stdout);
    uint8_t* dexp = nullptr;
    CK(cudaMalloc(&dexp, blob.size()));
    std::printf("dexp allocated\n");
    std::fflush(stdout);
    // chunked copy: a single 589824-byte cudaMemcpy H2D crashes the driver's staging buffer on this machine
    for (size_t off = 0; off < blob.size(); off += 65536) {
        const size_t n = std::min<size_t>(65536, blob.size() - off);
        CK(cudaMemcpy(dexp + off, blob.data() + off, n, cudaMemcpyHostToDevice));
    }
    std::printf("blob copied to device\n");
    std::fflush(stdout);

    const int n = 16;
    std::vector<int32_t> gi((size_t) n * K);
    for (int t = 0; t < n; ++t) {
        std::vector<int> all(E);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.begin() + 64, rng);
        for (int k = 0; k < K; ++k) gi[(size_t) t * K + k] = all[k];
    }
    std::vector<float> x((size_t) n * H);
    for (float& v : x) v = rng() / 4096.0f - 0.001f;
    float* d_x = up(x);
    uint16_t *xh, *th; float* ty;
    unsigned long long* tptr; int32_t *tst, *tng, *tdst, *ttok;
    CK(cudaMalloc(&xh, (size_t) n * H * 2));
    CK(cudaMalloc(&th, (size_t) n * K * F * 2));
    CK(cudaMalloc(&ty, (size_t) n * K * H * 4));
    std::printf("dec_bs_parity: buffers allocated\n");
    CK(cudaMalloc(&tptr, (size_t) E * 8));   // ptr[0..n_expert)
    CK(cudaMalloc(&tst, (size_t) (E + 2) * 4));   // start[0..n_expert+1]
    CK(cudaMalloc(&tng, 4));
    CK(cudaMalloc(&tdst, (size_t) n * K * 4));
    CK(cudaMalloc(&ttok, (size_t) n * K * 4));
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    int32_t* dgi = up(gi);
    // moe_plan's blobs arg is a per-expert pointer table (blob base + e * blob bytes), not the blob itself
    std::vector<unsigned long long> tab((size_t) E);
    for (int e = 0; e < E; ++e) tab[e] = (unsigned long long) ((uintptr_t) dexp + (size_t) e * kExpertBlob);
    unsigned long long* dtab = up(tab);
    std::printf("plan inputs uploaded\n");
    std::fflush(stdout);
    basalt::kernels::moe_plan(dgi, n, K, E, dtab, tptr, tst, tng, tdst, ttok, nullptr);
    std::printf("moe_plan done\n");
    std::fflush(stdout);
    const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, n * K};
    const moe::Experts ex{dexp, kExpertBlob, E, H, F, 40};   // NVFP4 type

    // run the default path, then the block path with the same plan and inputs
    moe::gate_up_tile(ex, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y_def = down_(ty, (size_t) n * K * H);

    basalt::core::diagnostics().exp["dec_bs"] = 1;
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    moe::gate_up_tile(ex, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y_bs = down_(ty, (size_t) n * K * H);

    double max_abs = 0, sum_sq = 0;
    for (size_t i = 0; i < y_def.size(); ++i) {
        const double d = std::fabs((double) y_def[i] - y_bs[i]);
        max_abs = std::max(max_abs, d);
        sum_sq += d * d;
    }
    const double rms = std::sqrt(sum_sq / y_def.size());
    std::printf("dec_bs vs default (NVFP4, %d rows): max abs %.3e, rms %.3e\n", n, max_abs, rms);
    if (max_abs > 0.5) { std::printf("dec_bs_parity: FAIL, max abs %.3e above 0.5\n", max_abs); fails++; }

    // MXFP8 weights (type 46): the same dec_bs-vs-default comparison on the 132-byte/128-value block layout.
    basalt::core::diagnostics().exp["dec_bs"] = 0;
    constexpr size_t kGuRowB8 = (size_t) (H / 128) * 132;
    constexpr size_t kDownRowB8 = (size_t) (F / 128) * 132;
    constexpr size_t kBlob8 = 2 * (size_t) F * kGuRowB8 + (size_t) H * kDownRowB8 + 16;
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
    const moe::Experts ex8{dexp8, kBlob8, E, H, F, 46};   // MXFP8
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    moe::gate_up_tile(ex8, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex8, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y_def8 = down_(ty, (size_t) n * K * H);
    basalt::core::diagnostics().exp["dec_bs"] = 1;
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    moe::gate_up_tile(ex8, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex8, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y_bs8 = down_(ty, (size_t) n * K * H);
    double mx8 = 0, sq8 = 0;
    for (size_t i = 0; i < y_def8.size(); ++i) {
        const double d = std::fabs((double) y_def8[i] - y_bs8[i]);
        mx8 = std::max(mx8, d); sq8 += d * d;
    }
    std::printf("dec_bs vs default (MXFP8, %d rows): max abs %.3e, rms %.3e\n", n, mx8, std::sqrt(sq8 / y_def8.size()));
    if (mx8 > 0.5) { std::printf("dec_bs_parity: FAIL MXFP8, max abs %.3e above 0.5\n", mx8); fails++; }
    basalt::core::diagnostics().exp["dec_bs"] = 0;   // leave the flag off for any later test in the process
    return fails;
}

int dec_bs_parity_main() { return dec_bs_parity(); }

}  // namespace

int main() {
    std::printf("dec_bs_parity main start\n");
    std::fflush(stdout);
    int rc = dec_bs_parity_main();
    std::printf("dec_bs_parity main end, rc %d\n", rc);
    return rc;
}