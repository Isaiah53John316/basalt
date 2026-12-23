// tests/kernels/ue8m0_inv_test.cu - ue8m0_inv's boundaries (expert_tile.cuh, the dec_bs block-scale path): the
// reciprocal of the ue8m0 block scale 2^(b - 127).  At the top of the range (b = 254, ue8m0_encode's cap,
// amax >= ~2^126.5) the exponent field 254 - b is 0: 2^-127 is a denormal (bits 0x00400000), not zero -
// zero would quantize a whole 32-value block to 0.
#include "kernels/cuda/expert_tile.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
int fails = 0;

void ck(float got, float want, const char* what) {
    uint32_t g, w;
    std::memcpy(&g, &got, 4);
    std::memcpy(&w, &want, 4);
    if (g != w) {
        std::printf("ue8m0_inv: FAIL %s: got %.9g (0x%08x), want %.9g (0x%08x)\n",
                    what, (double) got, g, (double) want, w);
        ++fails;
    }
}

__global__ void inv_kernel(const float* amax, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = basalt::kernels::xt::ue8m0_inv(amax[i]);
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    // 0, 1, 2^126, 2^127 (b caps at 254), 2^-126, and a value whose encode rounds to 255 (capped to 254)
    const float amax[6] = {0.0f, 1.0f, std::ldexp(1.0f, 126), std::ldexp(1.0f, 127), std::ldexp(1.0f, -126), 3.0e38f};
    const float want[6] = {0.0f, 1.0f, std::ldexp(1.0f, -126), std::ldexp(1.0f, -127), std::ldexp(1.0f, 126),
                           std::ldexp(1.0f, -127)};
    const char* names[6] = {"amax 0", "amax 1", "amax 2^126", "amax 2^127 (b = 254)", "amax 2^-126",
                            "amax 3e38 (b capped at 254)"};
    float *da = nullptr, *dout = nullptr;
    if (cudaMalloc(&da, sizeof(amax)) != cudaSuccess ||
        cudaMemcpy(da, amax, sizeof(amax), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc(&dout, sizeof(want)) != cudaSuccess) {
        std::puts("ue8m0_inv: CUDA allocation failed");
        return 1;
    }
    inv_kernel<<<1, 6>>>(da, dout, 6);
    float got[6] = {};
    if (cudaMemcpy(got, dout, sizeof(got), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::puts("ue8m0_inv: CUDA copy back failed");
        return 1;
    }
    cudaFree(da);
    cudaFree(dout);
    for (int i = 0; i < 6; ++i) ck(got[i], want[i], names[i]);
    std::printf("ue8m0_inv: %d failure(s)\n", fails);
    return fails;
}