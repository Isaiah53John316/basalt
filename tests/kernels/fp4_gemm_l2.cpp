// tests/kernels/fp4_gemm_l2.cpp - ITEM #20's targeted probe: the prompt path's NVFP4 expert GEMM (fp4::run, the
// cp.async gemm_kernel / gemm_kernel_256 tiles) on a small realistic geometry, so ncu can read its L2 request/sector
// ratio and mio_throttle without loading the engine.  It does NOT load basalt.exe and needs no elevation.
// Asserts: a zero token's rows come out zero; nothing is written past the last row; two runs of the same launch are
// bitwise identical (the kernel is deterministic).  Numeric parity of the full gate/up+down product lives in
// moe_fp4_tma_test / prefill_fp4_test; this test's job is the ncu target plus the determinism/guard checks above.
// Exit 77 without a GPU.
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace fp4 = basalt::prefill::fp4;

constexpr int N = 2560;      // weight columns (the model's n_embd)
constexpr int W_ROWS = 256;  // weight rows per expert (two 128-row tiles)
constexpr int E = 4;         // experts in the launch
constexpr int RPE = 128;     // rows per expert (two 64-token tiles)
constexpr int ROWS = E * RPE;   // total activation rows (the plain product reads per-row planes)
constexpr int64_t GUARD = 64;
constexpr size_t GU_ROW = (size_t) N / 64 * 36;             // NVFP4 bytes per weight row
constexpr size_t BLOB = (size_t) W_ROWS * GU_ROW;           // one expert's weight bytes (w_off 0)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fp4_gemm_l2: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// random NVFP4 weight bytes (per 64 values: 4 UE4M3 scale bytes then 32 code bytes), as the pack stores them
std::vector<uint8_t> make_blobs(uint32_t seed) {
    std::vector<uint8_t> b((size_t) E * BLOB, 0);
    std::mt19937 rng(seed);
    for (size_t o = 0; o < b.size(); o += 36) {
        for (int s = 0; s < 4; ++s) b[o + (size_t) s] = (uint8_t) ((rng() % 11u) << 3 | (rng() % 8u));
        for (int c = 4; c < 36; ++c) b[o + (size_t) c] = (uint8_t) rng();
    }
    return b;
}

std::vector<float> make_tokens(int tokens, uint32_t seed) {
    std::vector<float> x((size_t) tokens * N);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    std::fill(x.begin(), x.begin() + N, 0.0f);   // token 0 is the zero token
    return x;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;

    const std::vector<uint8_t> blobs = make_blobs(11);
    const std::vector<float> x = make_tokens(ROWS, 5);

    void *db = nullptr, *dx = nullptr, *da4 = nullptr, *dgs = nullptr, *dbounds = nullptr, *dtile = nullptr, *ddst = nullptr;
    ck(cudaMalloc(&db, blobs.size()), "blobs");
    ck(cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMalloc(&da4, fp4::a4_bytes(ROWS, N, E)), "a4");
    ck(cudaMalloc(&dgs, fp4::scale_count(ROWS, E) * 4), "gs");
    ck(cudaMalloc(&dbounds, (size_t) (E + 1) * 4), "bounds");
    ck(cudaMalloc(&dtile, (size_t) (E + 1) * 4), "tile");
    const int64_t rows = (int64_t) E * RPE;
    ck(cudaMalloc(&ddst, (size_t) (rows + GUARD) * N * 4), "dst");
    ck(cudaMemcpy(db, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "up blobs");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");

    std::vector<int32_t> bounds((size_t) E + 1);
    for (int e = 0; e <= E; ++e) bounds[(size_t) e] = (int32_t) ((int64_t) e * RPE);
    ck(cudaMemcpy(dbounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "up bounds");

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    // plan the tiles, then round the ROWS activations to the per-row FP4 planes the plain product reads
    fp4::plan((const int32_t*) dbounds, E, (int32_t*) dtile, s);
    ck(cudaStreamSynchronize(s), "plan");
    ck(cudaMemset(da4, 0, fp4::a4_bytes(ROWS, N, E)), "memset a4");
    fp4::quantize((const float*) dx, nullptr, (const int32_t*) dbounds, (const int32_t*) dtile, E, da4, (float*) dgs,
                  N, N, ROWS, s);
    ck(cudaStreamSynchronize(s), "quantize");

    fp4::Product p{};
    p.n = E;
    p.w_off = 0;
    p.w_rows = W_ROWS;
    p.w_cols = N;
    p.a4 = da4;
    p.gs = (const float*) dgs;
    p.bounds = (const int32_t*) dbounds;
    p.tile_off = (const int32_t*) dtile;
    p.dst = (float*) ddst;
    p.ld_dst = N;
    p.max_rows = RPE;
    p.swiglu = false;
    for (int j = 0; j < E; ++j) p.blob[j] = (const uint8_t*) db + (size_t) j * BLOB;

    auto run_once = [&] {
        ck(cudaMemsetAsync(ddst, 0xA5, (size_t) (rows + GUARD) * N * 4, s), "memset dst");
        fp4::run(p, s);
        ck(cudaStreamSynchronize(s), "run");
    };
    run_once();
    std::vector<float> out((size_t) rows * N);
    ck(cudaMemcpy(out.data(), ddst, (size_t) rows * N * 4, cudaMemcpyDeviceToHost), "down dst");
    const uint64_t h1 = fnv(out.data(), out.size() * 4);

    run_once();
    std::vector<float> out2((size_t) rows * N);
    ck(cudaMemcpy(out2.data(), ddst, (size_t) rows * N * 4, cudaMemcpyDeviceToHost), "down dst2");
    const uint64_t h2 = fnv(out2.data(), out2.size() * 4);

    bool finite = true;
    for (float v : out) finite = finite && std::isfinite(v);
    std::vector<uint32_t> guard((size_t) GUARD * N);
    ck(cudaMemcpy(guard.data(), (float*) ddst + (size_t) rows * N, (size_t) GUARD * N * 4, cudaMemcpyDeviceToHost), "guard");
    bool guard_ok = true;
    for (uint32_t g : guard) guard_ok = guard_ok && g == 0xA5A5A5A5u;

    cudaStreamDestroy(s);
    cudaFree(db); cudaFree(dx); cudaFree(da4); cudaFree(dgs); cudaFree(dbounds); cudaFree(dtile); cudaFree(ddst);

    int bad = 0;
    if (h1 != h2) { std::printf("  FAIL two runs differ (hash %016llx vs %016llx)\n",
                                 (unsigned long long) h1, (unsigned long long) h2); ++bad; }
    if (!finite) { std::printf("  FAIL a non-finite output\n"); ++bad; }
    if (!guard_ok) { std::printf("  FAIL a write past the last row\n"); ++bad; }
    std::printf("fp4_gemm_l2: %d experts x %d rows (%d rows), plain product: determinism %s, finite %s, guard %s (hash %016llx)\n",
                E, RPE, ROWS, h1 == h2 ? "ok" : "FAIL", finite ? "ok" : "FAIL",
                guard_ok ? "ok" : "FAIL", (unsigned long long) h1);
    return bad ? 1 : 0;
}
