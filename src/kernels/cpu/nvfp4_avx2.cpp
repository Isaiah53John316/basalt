// src/kernels/cpu/nvfp4_avx2.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes (nvfp4_avx2_rows.inc), and the choice between this file's rows and the AVX-VNNI-INT8 build of the same code.
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

#define BASALT_NVFP4_VNNI_INT8 0
#define BASALT_NVFP4_VNNI 0
#define BASALT_NVFP4_EXPORT(name) name##_base
#include "nvfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool nvfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    static const bool vnni8 = cpu_avxvnni_int8_ok();
    static const bool vnni = !vnni8 && cpu_avxvnni_ok();
    if (vnni8) nvfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, sg, su, glu, act, nt, ff, r0, r1);
    else if (vnni) nvfp4_256_gu_rows_dpbusd(blob, gu_row, up_off, n, sg, su, glu, act, nt, ff, r0, r1);
    else nvfp4_256_gu_rows_base(blob, gu_row, up_off, n, sg, su, glu, act, nt, ff, r0, r1);
}

void nvfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    static const bool vnni8 = cpu_avxvnni_int8_ok();
    static const bool vnni = !vnni8 && cpu_avxvnni_ok();
    if (vnni8) nvfp4_256_down_rows_vnni(w, row_bytes, n, sd, act, nt, out, r0, r1);
    else if (vnni) nvfp4_256_down_rows_dpbusd(w, row_bytes, n, sd, act, nt, out, r0, r1);
    else nvfp4_256_down_rows_base(w, row_bytes, n, sd, act, nt, out, r0, r1);
}

// Prepare this expert's Q8 activation into the pool's per-expert buffer once, so every row slice reads it through
// g_act_prepped instead of repacking the same tokens.  The result is ISA-independent.
void nvfp4_256_prep_act(const void* const* act, int nt, int n, void* buf) {
    if (nt <= 0) return;
    const int nb = n / QK_NVFP4;
    const block_q8_0* const* y = (const block_q8_0* const*) act;
    TokBuf* tb = (TokBuf*) buf;
    switch (nt) {
        case 1: prep_tokens<1>(y, nb, tb); break;
        case 2: prep_tokens<2>(y, nb, tb); break;
        case 3: prep_tokens<3>(y, nb, tb); break;
        case 4: prep_tokens<4>(y, nb, tb); break;
        case 5: prep_tokens<5>(y, nb, tb); break;
        case 6: prep_tokens<6>(y, nb, tb); break;
        case 7: prep_tokens<7>(y, nb, tb); break;
        default: prep_tokens<8>(y, nb, tb); break;
    }
}

}  // namespace basalt::kernels::cpu
