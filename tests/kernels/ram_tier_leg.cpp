// tests/kernels/ram_tier_leg.cpp - ITEM #32's targeted probe: the RAM-tier transfer leg itself.  A cache miss that
// goes to the GPU is filled by copying the expert blob from page-locked RAM into its VRAM slot (ExpertCache's
// fill_slot is a cudaMemcpyAsync H2D); that copy is the "PCIe/RAM transfer" the green-context gate asks about.  The
// leg is a copy, not a kernel, so this probe times the copy directly rather than linking a kernel.  It does NOT load
// basalt.exe and needs no elevation.  Asserts: the H2D leg sustains a PCIe-class bandwidth and one expert blob's
// copy is a small fixed cost (tens of µs), i.e. the leg is fast enough that overlapping it (green context) only pays
// if it is on the critical path - which the engine's decode stats answer separately (pcie experts 0.00/layer).
// Exit 77 without a GPU.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr size_t BLOB = (size_t) 84 * 1024;   // one expert blob, ~0.84 MB as the RAM tier holds them
constexpr int REPS = 200;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ram_tier_leg: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;

    void* host = nullptr;
    ck(cudaHostAlloc(&host, BLOB, cudaHostAllocDefault), "host alloc");   // page-locked, as the RAM tier pins
    std::vector<uint8_t> src(BLOB, 0x5a);
    ck(cudaMemcpy(host, src.data(), BLOB, cudaMemcpyHostToDevice), "fill host");
    void* dev = nullptr;
    ck(cudaMalloc(&dev, BLOB), "dev");

    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    // warm
    for (int i = 0; i < 8; ++i) ck(cudaMemcpyAsync(dev, host, BLOB, cudaMemcpyHostToDevice, s), "warm");
    ck(cudaStreamSynchronize(s), "warm sync");

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    ck(cudaEventRecord(e0, s), "r0");
    for (int i = 0; i < REPS; ++i) ck(cudaMemcpyAsync(dev, host, BLOB, cudaMemcpyHostToDevice, s), "copy");
    ck(cudaEventRecord(e1, s), "r1");
    ck(cudaEventSynchronize(e1), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");

    const double us_per_blob = 1e3 * (double) ms / REPS;
    const double gbps = (double) BLOB * REPS / ((double) ms * 1e-3) / 1e9;

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(s);
    cudaFreeHost(host); cudaFree(dev);

    const bool ok_bw = gbps > 3.0;          // a PCIe-class leg, not a stutter (84 KiB copies are latency-bound)
    const bool ok_us = us_per_blob < 500.0; // one blob's fill is a small fixed cost
    std::printf("ram_tier_leg: H2D expert-blob fill leg: %.1f GB/s, %.1f us per %.0f KiB blob -> bw %s, per-blob %s\n",
                gbps, us_per_blob, (double) BLOB / 1024.0, ok_bw ? "ok" : "FAIL", ok_us ? "ok" : "FAIL");
    return (ok_bw && ok_us) ? 0 : 1;
}
