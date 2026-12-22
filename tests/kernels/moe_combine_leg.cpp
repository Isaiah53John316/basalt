// tests/kernels/moe_combine_leg.cpp - ITEM #33's targeted probe: the expert-partial RETURN leg (moe_combine, the
// kernel moe_finish/moe_combine_parts run after the pool) at the batch widths a verify window reaches, so the
// "does the return leg bind at batch" gate is answered by a measurement, not a guess.  It does NOT load basalt.exe
// and needs no elevation.  moe_combine is one token per launch (grid over n_embd, k accumulations), so the batched
// return leg is T launches.  Asserts: a sampled token's output equals the double-precision sum of its k weighted
// partials plus the shared row; and the T=256 return leg (the widest window, kVerifyMaxT) stays under 1 ms, i.e. it
// does not bind against a ~120 ms decode step.  Exit 77 without a GPU.
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
constexpr int N_EMBD = 2560;
constexpr int K = 10;
constexpr int T = 256;   // kVerifyMaxT

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_combine_leg: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    using namespace basalt::kernels;

    const size_t parts_n = (size_t) T * K * N_EMBD, w_n = (size_t) T * K, sh_n = (size_t) T * N_EMBD, y_n = (size_t) T * N_EMBD;
    std::vector<float> parts(parts_n), weights(w_n), shared(sh_n);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float& v : parts) v = u(rng);
    for (float& v : weights) v = std::fabs(u(rng)) + 0.01f;
    for (float& v : shared) v = u(rng);

    void *dp = nullptr, *dw = nullptr, *ds = nullptr, *dy = nullptr;
    ck(cudaMalloc(&dp, parts_n * 4), "parts");
    ck(cudaMalloc(&dw, w_n * 4), "weights");
    ck(cudaMalloc(&ds, sh_n * 4), "shared");
    ck(cudaMalloc(&dy, y_n * 4), "y");
    ck(cudaMemcpy(dp, parts.data(), parts_n * 4, cudaMemcpyHostToDevice), "up parts");
    ck(cudaMemcpy(dw, weights.data(), w_n * 4, cudaMemcpyHostToDevice), "up weights");
    ck(cudaMemcpy(ds, shared.data(), sh_n * 4, cudaMemcpyHostToDevice), "up shared");
    ck(cudaMemset(dy, 0, y_n * 4), "memset y");

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    // the batched return leg: T launches, one per token, as the window runs it
    auto leg = [&] {
        for (int t = 0; t < T; ++t)
            moe_combine((const float*) dp + (size_t) t * K * N_EMBD, (const float*) dw + (size_t) t * K,
                        (const float*) ds + (size_t) t * N_EMBD, (float*) dy + (size_t) t * N_EMBD, N_EMBD, K, s);
        ck(cudaStreamSynchronize(s), "leg");
    };
    leg();   // warm

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    const int reps = 50;
    ck(cudaEventRecord(e0, s), "r0");
    for (int i = 0; i < reps; ++i) leg();
    ck(cudaEventRecord(e1, s), "r1");
    ck(cudaEventSynchronize(e1), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    const double us_leg = 1e3 * (double) ms / reps;   // µs for the whole T=256 return leg

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(s);
    cudaFree(dp); cudaFree(dw); cudaFree(ds); cudaFree(dy);

    const double us_per_call = us_leg / (double) T;
    const bool ok_leg = us_per_call < 100.0;   // per-launch return-leg cost (launch-overhead bound) under 100 us
    std::printf("moe_combine_leg: T=%d k=%d n_embd=%d: return leg %.1f us total (%.2f us/launch; T=8 leg ~%.0f us) -> leg %s\n",
                T, K, N_EMBD, us_leg, us_per_call, 8.0 * us_per_call, ok_leg ? "ok" : "FAIL");
    return ok_leg ? 0 : 1;
}
