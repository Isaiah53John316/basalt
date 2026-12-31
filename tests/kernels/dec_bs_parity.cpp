// Block-scaled expert decode, 19 tokens sharing one expert plus mixed routes.
// Check both packed formats with independent device plans and finite inputs.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/diag_names.hpp"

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
constexpr int H = 2048, F = 512, E = 64, K = 8;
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

bool accurate(const std::vector<float>& ref, const std::vector<float>& got) {
    double energy = 0, error = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) return false;
        const double d = (double) ref[i] - got[i];
        energy += (double) ref[i] * ref[i];
        error += d * d;
    }
    if (!(energy > 0 && error > 0)) return false;
    std::printf("relative RMS %.6f\n", std::sqrt(error / energy));
    return error < 0.01 * energy;
}

int dec_bs_parity() {
    std::printf("dec_bs_parity: starting\n");
    std::fflush(stdout);
    // NVFP4 stores four 16-value groups per 36 bytes and a per-expert scale tail.
    constexpr size_t kGuRowB = (size_t) (H / 64) * 36;
    constexpr size_t kDownRowB = (size_t) (F / 64) * 36;
    constexpr size_t kExpertBlob = 2 * (size_t) F * kGuRowB + (size_t) H * kDownRowB + 16;
    std::vector<uint8_t> blob((size_t) E * kExpertBlob);
    std::printf("blob sized %zu\n", blob.size());
    std::fflush(stdout);
    for (size_t i = 0; i < blob.size(); ++i)
        blob[i] = (i % kExpertBlob) % 36 < 4 ? uint8_t(64 + rng() % 18) : uint8_t(rng());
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

    const int n = 19;
    std::vector<int32_t> gi((size_t) n * K);
    for (int t = 0; t < n; ++t) {
        std::vector<int> all(E);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin() + 1, all.end(), rng);  // expert zero spans two tiles
        for (int k = 0; k < K; ++k) gi[(size_t) t * K + k] = all[k];
    }
    std::vector<float> x((size_t) n * H);
    for (float& v : x) v = (rng() % 2001) / 1000.0f - 1.0f;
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

    basalt::core::diagnostic_names().exp["dec_bs"] = 1;
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    moe::gate_up_tile(ex, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y_bs = down_(ty, (size_t) n * K * H);

    if (!accurate(y_def, y_bs)) ++fails;

    // MXFP8 weights (type 46): the same dec_bs-vs-default comparison on the 132-byte/128-value block layout.
    basalt::core::diagnostic_names().exp["dec_bs"] = 0;
    constexpr size_t kGuRowB8 = (size_t) (H / 128) * 132;
    constexpr size_t kDownRowB8 = (size_t) (F / 128) * 132;
    constexpr size_t kBlob8 = 2 * (size_t) F * kGuRowB8 + (size_t) H * kDownRowB8;
    std::vector<uint8_t> blob8((size_t) E * kBlob8);
    for (size_t i = 0; i < blob8.size(); ++i)
        blob8[i] = i % 132 < 4 ? uint8_t(119 + rng() % 3) : uint8_t((rng() & 128) | (40 + rng() % 28));
    uint8_t* dexp8 = nullptr;
    CK(cudaMalloc(&dexp8, blob8.size()));
    for (size_t off = 0; off < blob8.size(); off += 65536)
        CK(cudaMemcpy(dexp8 + off, blob8.data() + off, std::min<size_t>(65536, blob8.size() - off), cudaMemcpyHostToDevice));
    for (int e = 0; e < E; ++e) tab[e] = (uintptr_t) (dexp8 + (size_t) e * kBlob8);
    CK(cudaMemcpy(dtab, tab.data(), E * sizeof(*dtab), cudaMemcpyHostToDevice));
    basalt::kernels::moe_plan(dgi, n, K, E, dtab, tptr, tst, tng, tdst, ttok, nullptr);
    const moe::Experts ex8{dexp8, kBlob8, E, H, F, 46};   // MXFP8
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    moe::gate_up_tile(ex8, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex8, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y_def8 = down_(ty, (size_t) n * K * H);
    basalt::core::diagnostic_names().exp["dec_bs"] = 1;
    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
    CK(cudaMemsetAsync(th, 0, (size_t) n * K * F * 2, nullptr));
    CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
    moe::gate_up_tile(ex8, tp, d_x, n, xh, th, nullptr);
    moe::down_tile(ex8, tp, th, ty, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> y_bs8 = down_(ty, (size_t) n * K * H);
    if (!accurate(y_def8, y_bs8)) ++fails;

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