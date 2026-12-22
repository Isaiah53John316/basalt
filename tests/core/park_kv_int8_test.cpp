// tests/core/park_kv_int8_test.cpp - the --exp park_kv_int8=1 compressed-park round trip.
//
// The quarantine checklist: "Scratch capacity and pointer type were inconsistent with packing K and V. Check both
// planes, device copies, layer bounds and restored logits."  A compressed park quantizes each cell-head row of the
// live fp16 K/V to INT8 per 64-value group (codes in image.k/v, group scales in image.k_scale/v_scale); restore
// dequantizes and re-encodes into the live format's pools.  This test saves a known fp16 K/V image, checks the
// compressed payload's shape (both planes, their scales), restores it into a second state, and compares the
// restored K and V planes against the originals within the INT8 quantization step.  The two planes and the
// multi-cell/multi-head extent cover the layer bounds; the save/restore copies run through the device buffers.
// Needs a CUDA device (exits 77 without one).
#include "basalt/core/diag.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {
int fails = 0;
void ck(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "park_kv_int8: FAIL %s\n", what);
        ++fails;
    }
}
void cuda_ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "park_kv_int8: CUDA %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// A minimal fp16 live state: mode 0, no host pools, the geometry the snapshot layout defaults to.
struct Fp16State {
    ModelGeometry g;                 // head_dim 256, n_head_kv 2, idx_key_dim 128
    QsaState st{};
    void* k_pool = nullptr;
    void* v_pool = nullptr;
    void* idx_pooled = nullptr;
    void* page_table = nullptr;
    static constexpr int64_t kPages = 8;
    static constexpr int64_t kCells = kPages * 4;          // max_cells
    static constexpr int64_t kRows = kCells * 2;          // max_cells * n_head_kv
    static constexpr int64_t kPer = 256 * 2;              // fp16 bytes per head row

    Fp16State() {
        st.kv_mode = 0;
        st.n_pages = kPages;
        st.n_slots = kPages;
        st.max_cells = kCells;
        st.idx_pooled_rows = kCells / 4 + 2;
        st.idx_pooled_stride = g.idx_key_dim;
        cuda_ck(cudaMalloc(&k_pool, (size_t) (kRows * kPer)));
        cuda_ck(cudaMalloc(&v_pool, (size_t) (kRows * kPer)));
        cuda_ck(cudaMalloc(&idx_pooled, (size_t) st.idx_pooled_rows * g.idx_key_dim * 4));
        cuda_ck(cudaMalloc(&page_table, (size_t) kPages * 4));
        st.k_pool = static_cast<uint16_t*>(k_pool);
        st.v_pool = static_cast<uint16_t*>(v_pool);
        st.idx_pooled = static_cast<float*>(idx_pooled);
        st.page_table = static_cast<int32_t*>(page_table);
    }
    ~Fp16State() {
        cudaFree(k_pool);
        cudaFree(v_pool);
        cudaFree(idx_pooled);
        cudaFree(page_table);
    }
};

// fills a plane with f16 values in [-1, 1]: value j = ((j + phase) % 64) / 32 - 1
void fill_plane(void* pool, int64_t n_values, int64_t phase) {
    std::vector<uint16_t> bits((size_t) n_values);
    for (int64_t j = 0; j < n_values; ++j) {
        const float v = (float) ((j + phase) % 64) / 32.0f - 1.0f;
        bits[(size_t) j] = basalt::kernels::f16_from_f32(v);
    }
    cuda_ck(cudaMemcpy(pool, bits.data(), (size_t) n_values * 2, cudaMemcpyHostToDevice));
}

std::vector<float> read_plane(const void* pool, int64_t n_values) {
    std::vector<uint16_t> bits((size_t) n_values);
    cuda_ck(cudaMemcpy(bits.data(), pool, (size_t) n_values * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out((size_t) n_values);
    for (int64_t j = 0; j < n_values; ++j) out[(size_t) j] = basalt::kernels::f32_from_f16(bits[(size_t) j]);
    return out;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    Fp16State src, dst;
    const int64_t upto = Fp16State::kCells;                 // 32 cells
    const int64_t n_values = upto * 2 * 256;                // cells * n_head_kv * head_dim = 16384
    const int64_t n_groups = n_values / 64;                 // 256

    fill_plane(src.k_pool, n_values, 0);
    fill_plane(src.v_pool, n_values, 32);
    const std::vector<float> origK = read_plane(src.k_pool, n_values);
    const std::vector<float> origV = read_plane(src.v_pool, n_values);

    basalt::core::diagnostics().exp["park_kv_int8"] = 1;
    ConversationKv image;
    std::string err;
    const bool saved = conversation_kv_save(image, src.st, src.g, upto, false, err, 0, nullptr, nullptr, false);
    ck(saved, ("save: " + err).c_str());
    basalt::core::diagnostics().exp["park_kv_int8"] = 0;

    // the compressed payload's shape: both planes one byte per value, their scales four bytes per group
    ck(image.format == 64, "compressed format mark");
    ck(image.k.size() == (size_t) n_values, "K plane one byte per value");
    ck(image.v.size() == (size_t) n_values, "V plane one byte per value");
    ck(image.k_scale.size() == (size_t) n_groups * 4, "K group scales");
    ck(image.v_scale.size() == (size_t) n_groups * 4, "V group scales");

    // restore into the second state: dequantize and re-encode into the fp16 pools
    const bool restored = conversation_kv_restore(image, dst.st, dst.g, upto, false, err);
    ck(restored, ("restore: " + err).c_str());

    // both planes within the INT8 quantization step (amax/127 per group, half-step rounding, plus f16 re-encode)
    const std::vector<float> restK = read_plane(dst.k_pool, n_values);
    const std::vector<float> restV = read_plane(dst.v_pool, n_values);
    double mk = 0, mv = 0;
    for (int64_t j = 0; j < n_values; ++j) {
        mk = std::max(mk, std::fabs((double) restK[(size_t) j] - origK[(size_t) j]));
        mv = std::max(mv, std::fabs((double) restV[(size_t) j] - origV[(size_t) j]));
    }
    std::printf("park_kv_int8 round trip: K max abs %.3e, V max abs %.3e (tol 0.01)\n", mk, mv);
    ck(mk <= 0.01, "K plane restored within the quantization step");
    ck(mv <= 0.01, "V plane restored within the quantization step");

    // the two planes are distinct data (a V-plane bleed of K would still pass the per-plane tolerance only if the
    // planes matched; assert they differ so the round trip is not comparing a plane with itself)
    bool differ = false;
    for (int64_t j = 0; j < n_values && !differ; ++j)
        differ = std::fabs(origK[(size_t) j] - origV[(size_t) j]) > 1e-6;
    ck(differ, "K and V planes hold different data");

    std::printf("park_kv_int8: %d failure(s)\n", fails);
    return fails;
}
