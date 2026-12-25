// src/kernels/cpu/act_prep.hpp - the pool prepares a row-sliced expert's Q8 activation once and publishes it here; the
// row kernels read it instead of repacking the same tokens for every slice.  Never cache across drains.
#pragma once

namespace basalt::kernels::cpu {

/// When non-null, the MXFP4 / NVFP4 row kernels read their prepared activation from here instead of prepping into their
/// thread-local buffer.  Set by the pool around one expert's gate/up or down rows.
inline thread_local const void* g_act_prepped = nullptr;

/// Largest prepared activation any of these kernels writes (their TokBuf at kMaxN, kMaxT).
inline constexpr size_t kActPrepBufBytes = 320 * 1024;

}  // namespace basalt::kernels::cpu
