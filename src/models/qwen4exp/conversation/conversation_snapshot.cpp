#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "conversation_checked.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = basalt::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8 || st.kv_k8v5)) {
        error = "conversation snapshot: hybrid K8V4 requires an identity layout and distinct format flags";
        return false;
    }
    if (st.kv_k8v5 && (st.kv_mode != 0 || st.kv_q4 || st.kv_int8 || st.kv_hybrid)) {
        error = "conversation snapshot: K8V5 requires an identity layout and distinct format flags";
        return false;
    }
    const auto s = basalt::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (st.kv_q4 && g.head_dim % 32) || (st.kv_k8v5 && g.head_dim % 32) ||
        (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_k8v5 ? (size_t) basalt::kernels::kv_k8v5_key_bytes_per_head(g.head_dim)
                      : st.kv_q4 ? (size_t) basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                 : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V
    // (KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (NVFP4 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid && !st.kv_k8v5 ? 16 : 0;
    l = {(st.kv_k8v5 ? 5 : st.kv_hybrid ? 3 : st.kv_fp4 ? 4 : qsa_kv_format(st)) + rotated,
         cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, sizeof(float)})) {
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    } else if (st.kv_k8v5) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   basalt::kernels::kv_k8v5_value_bytes_per_head(g.head_dim)})) {
            error = "conversation snapshot: K8V5 V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident;
    if (st.kv_hybrid) return {st.k_q, st.v_q4, st.k_scale, nullptr, st.idx_pooled};
    if (st.kv_k8v5)
        return {host ? st.host.k_q80 : st.k_q80, host ? st.host.v_q51 : st.v_q51, nullptr, nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

// ---- --exp park_kv_int8: parked K/V compressed to INT8 per 64-value group (HiQCache-style, ~1.78x more
// conversations per RAM byte at equal budget). The bit below 64 in an image's format marks a compressed park
// (kParkInt8Bit, conversation_snapshot.hpp); restore dequantizes and re-encodes into the live format's pools.

bool park_int8_on() {
    const auto it = basalt::core::diagnostics().exp.find("park_kv_int8");
    return it != basalt::core::diagnostics().exp.end() && it->second >= 0.5;
}

// Only the fp16 formats compress: 0 plain, 16 rotated.  Every other live format is already compressed
// (int8 1, Q4/NVFP4 2/4, hybrid K8V4 3, K8V5 5), and rotated INT8 (17) is INT8 codes under a rotation:
// its restore path writes fp16 bytes, so compressing it would write 2 bytes per value into a 1-byte pool.
bool park_compresses(int live_format) {
    return live_format == 0 || live_format == 16;
}

// One cell-head row of `n` floats quantized to INT8 per 64-value group: codes and scales written into `codes`
// (1 byte per value) and `scales` (4 bytes per group).
void park_quantize_row(const float* src, size_t n, uint8_t* codes, float* scales) {
    const size_t groups = n / 64;
    for (size_t g = 0; g < groups; ++g) {
        const float* row = src + g * 64;
        float amax = 0.0f;
        for (size_t i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(row[i]));
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        scales[g] = scale;
        for (size_t i = 0; i < 64; ++i) {
            const float q = scale > 0.0f ? std::round(row[i] / scale) : 0.0f;
            const int qc = q < -127.0f ? -127 : (q > 127.0f ? 127 : (int) q);
            codes[g * 64 + i] = (uint8_t) (int8_t) qc;
        }
    }
}

// Decodes an E4M3 byte to its value (sign, exponent and mantissa per the IEEE-like E4M3 layout).
float e4m3_decode_byte(uint8_t b) {
    const int sign = (b >> 7) & 1, exp = (b >> 3) & 0xF, man = b & 7;
    const float mag = exp == 0 ? (float) man / 8.0f * 0.015625f
                               : (1.0f + man / 8.0f) * std::pow(2.0f, (float) (exp - 7));
    return sign ? -mag : mag;
}

// The E2M1 code's value against a scale (mirrors kv4_e2m1_code's boundaries: 0 .5 1 1.5 2 3 4 6).
float e2m1_value(uint32_t c) {
    static constexpr float vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return vals[c & 7u] * ((c & 8u) ? -1.0f : 1.0f);
}

// Decodes a live-format row of `bytes` bytes into `out` floats (fp16 little-endian pairs, INT8 codes times their
// scale, NVFP4 nibbles times their E4M3 scale).
void live_decode_row(int base_format, const uint8_t* bytes, size_t n_values, const float* scales, float* out) {
    if (base_format == 0 || base_format == 16) {   // fp16, plain or rotated
        for (size_t i = 0; i < n_values; ++i)
            out[i] = basalt::kernels::f32_from_f16((uint16_t) (bytes[2 * i] | (bytes[2 * i + 1] << 8)));
    } else if (base_format == 1) {   // INT8: codes times the group scales
        for (size_t i = 0; i < n_values; ++i)
            out[i] = (float) (int8_t) bytes[i] * scales[i / 64];
    } else {   // Q4/NVFP4 (formats 2, 4, and their rotated variants 18, 20)
        const size_t blocks = n_values / 32;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = bytes + b * 18;
            const float s0 = e4m3_decode_byte(blk[16]) * 16384.0f;
            const float s1 = e4m3_decode_byte(blk[17]) * 16384.0f;
            for (size_t j = 0; j < 32; ++j) {
                const uint8_t byte = blk[j < 16 ? j : j - 16];
                const uint32_t code = j < 16 ? (byte & 0xFu) : (byte >> 4);
                const float scale = j < 16 ? s0 : s1;
                out[b * 32 + j] = e2m1_value(code) * scale;
            }
        }
    }
}

bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (st.kv_disk != nullptr) {
        error = "conversation snapshot: disk-backed KV (--kv-disk) does not support conversation parking/restoration";
        return false;
    }
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && st.n_slots < st.n_pages) ||
        l.pooled_rows > st.idx_pooled_rows || (st.kv_mode != 0 && !st.host.present())) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_k8v5 ? !st.k_q80 || !st.v_q51
                     : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                  : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// An elastic state backs only a prefix of its cells; a copy past it would fault inside the driver.
bool backed(const QsaState& st, const Layout& l, std::string& error) {
    int64_t have = st.kv_arena ? st.kv_arena->cells() : l.cells;
    if (st.kv_group) have = std::min(have, st.kv_group->cells());
    if (have >= l.cells) return true;
    error = "conversation snapshot: " + std::to_string((long long) l.cells) + " cells to copy, " +
            std::to_string((long long) have) + " backed";
    return false;
}

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = basalt::core::device_copy(dst, src, n, cudaMemcpyDefault);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

// An array of a session's shared range (QsaState::page_mul > 1) has its pages `stride` bytes apart; the image holds them end to
// end. Bytes [at, at + n) of the image side against the array's pages (to_dev: the image is the source).
bool paged_transfer(bool to_dev, void* dev, size_t page, size_t stride, void* image, size_t n, size_t at, std::string& error) {
    if (!n) return true;
    if (!to_dev) map_copy_target(image, n);
    if (stride == page || page == 0) return to_dev ? transfer(static_cast<uint8_t*>(dev) + at, image, n, error)
                                                   : transfer(image, static_cast<const uint8_t*>(dev) + at, n, error);
    if (!dev || !image) { error = "conversation snapshot: missing state buffer"; return false; }
    const auto copy2d = [&](size_t first, size_t offset, size_t width, size_t height, size_t done) {
        uint8_t* d = static_cast<uint8_t*>(dev) + first * stride + offset;
        uint8_t* h = static_cast<uint8_t*>(image) + done;
        const cudaError_t e = to_dev ? cudaMemcpy2D(d, stride, h, page, width, height, cudaMemcpyDefault)
                                     : cudaMemcpy2D(h, page, d, stride, width, height, cudaMemcpyDefault);
        if (e == cudaSuccess) return true;
        error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
        return false;
    };
    size_t done = 0;
    while (done < n) {
        const size_t pos = at + done, pg = pos / page, off = pos % page;
        if (off != 0 || n - done < page) {   // a partial page
            const size_t w = std::min(page - off, n - done);
            if (!copy2d(pg, off, w, 1, done)) return false;
            done += w;
        } else {                              // whole pages
            const size_t h = (n - done) / page;
            if (!copy2d(pg, 0, page, h, done)) return false;
            done += h * page;
        }
    }
    return true;
}

// The pool array i (K, V, their scales: 0..3; 4 the pooled indexer keys) of `st` holding `bytes` of image: its page bytes
// (a pooled row for 4) and its pages' stride.
void page_span(const QsaState& st, const Layout& l, size_t bytes, size_t i, size_t& page, size_t& stride) {
    if (i == 4) {
        page = l.pooled_rows > 0 && bytes ? bytes / (size_t) l.pooled_rows : 0;
        stride = page != 0 ? (size_t) st.idx_pooled_stride * sizeof(float) : 0;
        return;
    }
    page = l.cells > 0 && bytes ? bytes / (size_t) (l.cells / l.page_size) : 0;
    stride = i < 4 && st.page_mul > 1 && st.kv_group != nullptr ? page * (size_t) st.page_mul : page;
}
} // namespace

static bool capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, size_t& bytes, std::string& error, size_t* full_segments,
                          bool compact_growth = false, std::vector<size_t>* segments = nullptr) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    if (park_int8_on() && park_compresses(l.format)) {
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        sizes[0] = n_values;
        sizes[2] = n_values / 64 * sizeof(float);
        sizes[1] = n_values;
        sizes[3] = n_values / 64 * sizeof(float);
    }
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i], compact_growth);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    if (segments)
        for (const size_t n : sizes) ConversationBuffer::append_prefault_sizes(*segments, n);
    if (full_segments)
        for (const size_t n : sizes) *full_segments += n / ConversationBuffer::segment_bytes;
    return true;
}

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error, bool compact_growth) {
    return capture_bytes(image, st, g, upto, index, bytes, error, nullptr, compact_growth);
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, size_t* full_segments, std::vector<size_t>* segments) {
    size_t bytes = 0;
    std::string error;
    return capture_bytes({}, st, g, upto, index, bytes, error, full_segments, false, segments) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes, ConversationSegmentPool* pool, bool compact_growth) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error) || !backed(st, l, error)) return false;
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    const int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    const bool compress = park_int8_on() && park_compresses(l.format);
    image.format = compress ? l.format + kParkInt8Bit : l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    image.held_from = -1;   // a draft store's save sets it
    const auto src = pools(st);
    std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    // A compressed park copies every cell fresh: a retained prefix would mix encodings.
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
        const size_t keep = compress ? 0
                                  : i == 4 ? (index ? size_t(unchanged_tokens / basalt::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * 4 : 0)
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
        dst[i]->resize_for_overwrite(sizes[i], pool, compact_growth);   // every new byte is copied in below
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                if (!paged_transfer(false, src[i], page, stride, p, n, at, error)) return false;
                progress_beat();   // a long conversation can take longer than the watchdog interval to park
                return true;
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    if (compress) {
        // INT8 per 64-value group, per cell and head: codes in image.k/v (1 byte per value), group scales in
        // image.k_scale/v_scale (4 bytes per group). The pooled indexer keys stay full precision.
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        const size_t n_groups = n_values / 64;
        // The live row's bytes: park_compresses admits only the fp16 formats (0, 16), 2 bytes per value.
        const size_t row_bytes = size_t(g.head_dim) * 2;
        // The scratch holds BOTH planes: decoded K in [0, n_values), decoded V in [n_values, 2 * n_values).
        std::vector<float> kv(2 * n_values);
        for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
            for (int64_t c = 0; c < l.cells; ++c) {
                const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                const size_t row_off = base * row_bytes;
                const uint8_t* krow = nullptr;
                const uint8_t* vrow = nullptr;
                image.k.visit(row_off, row_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                    krow = p + (at - row_off);
                    return true;
                });
                image.v.visit(row_off, row_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                    vrow = p + (at - row_off);
                    return true;
                });
                live_decode_row(l.format, krow, size_t(g.head_dim), nullptr, kv.data() + base * size_t(g.head_dim));
                live_decode_row(l.format, vrow, size_t(g.head_dim), nullptr,
                               kv.data() + n_values + base * size_t(g.head_dim));
            }
        }
        image.k.resize_for_overwrite(n_values, pool, compact_growth);
        image.k_scale.resize_for_overwrite(n_groups * sizeof(float), pool, compact_growth);
        image.v.resize_for_overwrite(n_values, pool, compact_growth);
        image.v_scale.resize_for_overwrite(n_groups * sizeof(float), pool, compact_growth);
        for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
            for (int64_t c = 0; c < l.cells; ++c) {
                const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                const size_t goff = base * size_t(g.head_dim);
                const size_t ks_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t vs_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const uint8_t* k_ptr = nullptr;
                const uint8_t* v_ptr = nullptr;
                const float* ks_ptr = nullptr;
                const float* vs_ptr = nullptr;
                image.k.visit(goff, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    k_ptr = p + (at - goff);
                    return true;
                });
                image.v.visit(goff, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    v_ptr = p + (at - goff);
                    return true;
                });
                image.k_scale.visit(ks_off, sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                    ks_ptr = reinterpret_cast<const float*>(p + (at - ks_off));
                    return true;
                });
                image.v_scale.visit(vs_off, sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                    vs_ptr = reinterpret_cast<const float*>(p + (at - vs_off));
                    return true;
                });
                park_quantize_row(kv.data() + goff, size_t(g.head_dim), const_cast<uint8_t*>(k_ptr),
                                  const_cast<float*>(ks_ptr));
                park_quantize_row(kv.data() + n_values + goff, size_t(g.head_dim), const_cast<uint8_t*>(v_ptr),
                                  const_cast<float*>(vs_ptr));
            }
        }
        sizes[0] = n_values;
        sizes[2] = n_groups * sizeof(float);
        sizes[1] = n_values;
        sizes[3] = n_groups * sizeof(float);
    }
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    return conversation_kv_validate(image, {image.k.size(), image.v.size(), image.k_scale.size(), image.v_scale.size(),
                                            image.pooled.size()}, st, g, upto, index, error);
}

bool conversation_kv_validate(const ConversationKv& image, const std::array<uint64_t, 5>& payload, const QsaState& st,
                              const ModelGeometry& g, int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
    const bool compressed = image.format >= kParkInt8Bit;
    const int base_format = compressed ? image.format - kParkInt8Bit : image.format;
    std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    if (base_format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    if (compressed && !park_compresses(l.format)) {
        error = "conversation snapshot: a compressed park needs an uncompressed live format";
        return false;
    }
    if (compressed) {
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        const size_t n_groups = n_values / 64;
        sizes[0] = n_values;
        sizes[2] = n_groups * sizeof(float);
        sizes[1] = n_values;
        sizes[3] = n_groups * sizeof(float);
    }
    for (size_t i = 0; i < sizes.size(); ++i)
        if (payload[i] != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    // A compressed park's group scales live in the image only (restore dequantizes into scratch); the state's
    // fp16 pools carry no scale buffers, so the scale slots are not required targets.
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && !dst[i] && !(compressed && (i == 2 || i == 3))) {
            error = "conversation snapshot: missing target state buffer";
            return false;
        }
    return true;
}

bool conversation_kv_source(ConversationKvSource& out, const QsaState& st, const ModelGeometry& g, int64_t upto,
                            bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error) || !backed(st, l, error)) return false;
    out.format = l.format;
    out.cells = l.cells;
    out.heads = g.n_head_kv;
    out.head_dim = g.head_dim;
    out.page_size = l.page_size;
    out.pooled_rows = l.pooled_rows;
    out.idx_dim = g.idx_key_dim;
    out.held_from = -1;   // a draft store's source sets it
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] && !src[i]) { error = "conversation snapshot: missing state buffer"; return false; }
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        void* p = src[i];
        out.parts[i].size = sizes[i];
        out.parts[i].view = nullptr;
        out.parts[i].read = [p, page, stride](uint64_t o, uint8_t* d, uint64_t n) {
            std::string e;   // a reader reports a failed copy alone
            return paged_transfer(false, p, page, stride, d, n, o, e);
        };
    }
    return true;
}

ConversationBytes conversation_bytes_over_ring(ConversationBytes base, const void* ring, uint64_t page_bytes,
                                               uint64_t pitch, int64_t ring_pages, int64_t first, int64_t last) {
    const uint8_t* r = static_cast<const uint8_t*>(ring);
    const uint64_t lo = (uint64_t) std::max<int64_t>(first, 0) * page_bytes;
    const uint64_t hi = std::min<uint64_t>((uint64_t) std::max<int64_t>(last, 0) * page_bytes, base.size);
    if (r == nullptr || page_bytes == 0 || ring_pages <= 0 || lo >= hi) return base;
    ConversationBytes b;
    b.size = base.size;
    b.read = [read = std::move(base.read), r, lo, hi, page_bytes, pitch, ring_pages](uint64_t o, uint8_t* d, uint64_t n) {
        if ((o < lo || o + n > hi) && !read(o, d, n)) return false;   // what the ring does not cover
        for (uint64_t at = std::max(o, lo), end = std::min(o + n, hi); at < end;) {
            const uint64_t page = at / page_bytes, in = at % page_bytes, c = std::min(end - at, page_bytes - in);
            const uint8_t* from = r + (page % (uint64_t) ring_pages) * pitch + in;
            if (device_copy(d + (at - o), from, c, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            at += c;
        }
        return true;
    };
    return b;
}

namespace {
// After the authoritative pools are written: the resident copies refill from them before any attention reads.
bool settle_resident(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    // VRAM slots still contain the outgoing conversation. Resolve must refill
    // them from the restored authoritative pools before any attention reads.
    // --exp kv_offload: an in-flight prefetch must land before the reset reuses the map's slots (the cancel-safe
    // form qsa_state_zero uses); an unrecorded event waits on nothing.
    if (st.kv_mode == 1) {
        if (st.pf_stream != nullptr) cudaStreamWaitEvent(nullptr, (cudaEvent_t) st.pf_e2, 0);
        basalt::kernels::kv_stream_reset(st.map, nullptr);
    }
    if (st.kv_mode == 2 && upto > 0) {
        auto shapes = basalt::kernels::qsa_real_shapes();
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        basalt::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                        std::max<int64_t>(0, end - st.n_slots), end, st.n_slots, shapes, nullptr);
    }
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}
}  // namespace

bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !backed(st, l, error)) return false;
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    if (image.format >= kParkInt8Bit && park_compresses(l.format)) {
        // Dequantize the parked INT8 groups, then re-encode into the live format's pools at the same positions.
        // park_compresses admits only the fp16 formats (0, 16), so the re-encode is the fp16 pool write.
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        // The scratch holds BOTH planes: dequantized K in [0, n_values), V in [n_values, 2 * n_values).
        std::vector<float> kv(2 * n_values);
        for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
            for (int64_t c = 0; c < l.cells; ++c) {
                const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                const size_t goff = base * size_t(g.head_dim);
                const size_t ks_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t vs_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const float* ks = nullptr;
                const float* vs = nullptr;
                const uint8_t* k_ptr = nullptr;
                const uint8_t* v_ptr = nullptr;
                image.k_scale.visit(ks_off, size_t(g.head_dim) / 64 * sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                    ks = reinterpret_cast<const float*>(p + (at - ks_off));
                    return true;
                });
                image.v_scale.visit(vs_off, size_t(g.head_dim) / 64 * sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                    vs = reinterpret_cast<const float*>(p + (at - vs_off));
                    return true;
                });
                image.k.visit(goff, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    k_ptr = p + (at - goff);
                    return true;
                });
                image.v.visit(goff, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    v_ptr = p + (at - goff);
                    return true;
                });
                for (size_t g2 = 0; g2 < size_t(g.head_dim) / 64; ++g2) {
                    const float scale = ks[g2];
                    for (size_t i = 0; i < 64; ++i)
                        kv[goff + g2 * 64 + i] = (float) (int8_t) k_ptr[g2 * 64 + i] * scale;
                }
                for (size_t g2 = 0; g2 < size_t(g.head_dim) / 64; ++g2) {
                    const float scale = vs[g2];
                    for (size_t i = 0; i < 64; ++i)
                        kv[n_values + goff + g2 * 64 + i] = (float) (int8_t) v_ptr[g2 * 64 + i] * scale;
                }
            }
        }
        // fp16 pools: write the f16 of the dequantized values.  dst[0]/dst[1] are the pools' device pointers, so
        // the planes go back by a device copy of the re-encoded f16 bytes.
        std::vector<uint16_t> kbits(n_values), vbits(n_values);
        for (size_t i = 0; i < n_values; ++i) {
            kbits[i] = basalt::kernels::f16_from_f32(kv[i]);
            vbits[i] = basalt::kernels::f16_from_f32(kv[n_values + i]);
        }
        if (cudaMemcpy(dst[0], kbits.data(), n_values * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(dst[1], vbits.data(), n_values * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            error = "conversation snapshot: compressed park re-encode copy failed";
            return false;
        }
        // The pooled indexer keys stay full precision: copy them raw (when an index was saved).
        if (src[4]->size()) {
            size_t page = 0, stride = 0;
            page_span(st, l, src[4]->size(), 4, page, stride);
            if (!src[4]->visit(0, src[4]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                    if (!paged_transfer(true, dst[4], page, stride, const_cast<uint8_t*>(p), n, at, error)) return false;
                    progress_beat();
                    return true;
                })) return false;
        }
    } else {
        for (size_t i = 0; i < src.size(); ++i) {
            size_t page = 0, stride = 0;
            page_span(st, l, src[i]->size(), i, page, stride);
            if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                    if (!paged_transfer(true, dst[i], page, stride, const_cast<uint8_t*>(p), n, at, error)) return false;
                    progress_beat();
                    return true;
                })) return false;
        }
    }
    return settle_resident(st, g, upto, error);
}

bool conversation_kv_restore(ConversationKvRead& kv, const std::vector<ConversationKvTarget>& targets,
                             const ModelGeometry& g, int64_t upto, std::string& error) {
    const size_t n = targets.size();
    if (kv.layers() != n) { error = "conversation snapshot: invalid K/V layer count"; return false; }
    std::vector<std::array<void*, 5>> dst(n);
    std::vector<std::array<size_t, 5>> sizes(n), page(n), stride(n);
    for (size_t j = 0; j < n; ++j) {
        const QsaState& st = *targets[j].state;
        Layout l{};
        if (!layout(st, g, upto, targets[j].include_index, l, error) || !valid(st, l, upto, error) ||
            !backed(st, l, error))
            return false;
        dst[j] = pools(st);
        sizes[j] = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
        for (size_t i = 0; i < sizes[j].size(); ++i) {
            if (kv.bytes(j, (int) i) != sizes[j][i]) {
                error = "conversation snapshot: invalid K/V payload size";
                return false;
            }
            if (sizes[j][i] && !dst[j][i]) {
                error = "conversation snapshot: missing target state buffer";
                return false;
            }
            page_span(st, l, sizes[j][i], i, page[j][i], stride[j][i]);
        }
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { error = "conversation snapshot: no current device"; return false; }
    const ConversationKvSink sink = [&](size_t layer, int part, uint64_t offset, const uint8_t* src, uint64_t bytes) {
        if (layer >= n || part < 0 || part >= 5) return false;
        const size_t size = sizes[layer][(size_t) part];
        if (offset > size || bytes > size - offset) return false;
        progress_beat();   // the serve watchdog: a long conversation's K/V is still arriving
        // the read's threads copy into this device's buffers
        std::string e;   // the sink reports a failed copy alone
        const size_t p = (size_t) part;
        return cudaSetDevice(device) == cudaSuccess &&
               paged_transfer(true, dst[layer][p], page[layer][p], stride[layer][p], const_cast<uint8_t*>(src), bytes,
                              offset, e);
    };
    if (!kv.read(sink, error)) return false;
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
        return false;
    }
    for (size_t j = 0; j < n; ++j)
        if (!settle_resident(*targets[j].state, g, upto, error)) return false;
    return true;
}

bool conversation_kv_regions(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                             std::vector<std::pair<void*, size_t>>& out, bool check, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || (check && (!valid(st, l, upto, error) || !backed(st, l, error))))
        return false;
    const auto p = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (check && sizes[i] && !p[i]) { error = "conversation snapshot: missing state buffer"; return false; }
        out.emplace_back(p[i], sizes[i]);
    }
    return true;
}

bool conversation_kv_settle(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    return settle_resident(st, g, upto, error);
}

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, bool index,
                          std::string& error) {
    Layout a{}, b{};
    if (!layout(from, g, upto, index, a, error) || !valid(from, a, upto, error) || !backed(from, a, error) ||
        !layout(to, g, upto, index, b, error) || !valid(to, b, upto, error) || !backed(to, b, error))
        return false;
    if (a.format != b.format || a.cells != b.cells || a.pooled_rows != b.pooled_rows || a.page_size != b.page_size ||
        a.data != b.data || a.scales != b.scales || a.pooled != b.pooled || a.value_data != b.value_data ||
        a.value_scales != b.value_scales) {
        error = "conversation snapshot: the two sessions' K/V layouts differ";
        return false;
    }
    const auto src = pools(from);
    const auto dst = pools(to);
    const std::array<size_t,5> sizes = {a.data, a.value_data, a.scales, a.value_scales, a.pooled};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
        if (!sizes[i]) continue;
        size_t page = 0, from_stride = 0, to_stride = 0;
        page_span(from, a, sizes[i], i, page, from_stride);
        page_span(to, b, sizes[i], i, page, to_stride);
        // Skip bytes already backed by identical COW-shared physical granules (which are mapped read-only).
        uint64_t shared = 0, ptr_off = 0;
        if (from.kv_group != nullptr && to.kv_group != nullptr)
            shared = from.kv_group->shared_prefix_for_ptr(*to.kv_group, src[i], dst[i], ptr_off);
        if (shared == 0 && from.kv_arena != nullptr && to.kv_arena != nullptr)
            shared = from.kv_arena->shared_prefix_for_ptr(*to.kv_arena, src[i], dst[i], ptr_off);
        const size_t n_pages = page > 0 ? sizes[i] / page : 0;
        size_t start_page = 0;
        if (shared > 0 && page > 0 && from_stride == to_stride) {
            while (start_page < n_pages && ptr_off + (uint64_t) start_page * from_stride + page <= shared) ++start_page;
            if (start_page < n_pages && ptr_off + (uint64_t) start_page * from_stride < shared) {
                const uint64_t p_off = ptr_off + (uint64_t) start_page * from_stride;
                const size_t skip = (size_t) (shared - p_off);
                const size_t rem = page - skip;
                if (!transfer(static_cast<uint8_t*>(dst[i]) + start_page * to_stride + skip,
                              static_cast<const uint8_t*>(src[i]) + start_page * from_stride + skip, rem, error))
                    return false;
                ++start_page;
            }
        }
        if (start_page >= n_pages) continue;
        const size_t rem_pages = n_pages - start_page;
        uint8_t* const d_at = static_cast<uint8_t*>(dst[i]) + start_page * to_stride;
        const uint8_t* const s_at = static_cast<const uint8_t*>(src[i]) + start_page * from_stride;
        if (from_stride == page && to_stride == page) {
            if (!transfer(d_at, s_at, rem_pages * page, error)) return false;
        } else {   // pages of the shared ranges are apart: the pages copy as one 2-D copy
            const cudaError_t e = cudaMemcpy2D(d_at, to_stride, s_at, from_stride, page, rem_pages, cudaMemcpyDefault);
            if (e != cudaSuccess) { error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e); return false; }
        }
    }
    return settle_resident(to, g, upto, error);
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash, size_t page = 0,
                       size_t stride = 0, size_t base = 0) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!paged_transfer(false, const_cast<void*>(device), page, stride, buffer.data(), n, base + offset, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto authoritative = pools(st);
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (image.format >= kParkInt8Bit && park_compresses(l.format)) {
        // Approximate verify: each 64-value group's live values against its parked dequantization, within one step.
        // A compressed image's part0 holds n_values INT8 codes while the authoritative pool is fp16 (2 bytes per
        // value), so an exact byte compare would fail (or read the wrong span); the codes dequantize to the
        // pool's values within the quantization step instead.
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        // park_compresses admits only the fp16 formats (0, 16): the live row is 2 bytes per value.
        const size_t row_bytes = size_t(g.head_dim) * 2;
        // The live pools are device memory: copy both planes to the host once, then decode row by row.
        std::vector<uint8_t> kbytes(n_values * 2), vbytes(n_values * 2);
        if (cudaMemcpy(kbytes.data(), authoritative[0], n_values * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(vbytes.data(), authoritative[1], n_values * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            error = "conversation snapshot: compressed verify could not read the live pools";
            return false;
        }
        // both planes: K in [0, n_values), V in [n_values, 2 * n_values)
        std::vector<float> live(2 * n_values), park(2 * n_values);
        for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
            for (int64_t c = 0; c < l.cells; ++c) {
                const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                const size_t goff = base * size_t(g.head_dim);
                live_decode_row(l.format, kbytes.data() + base * row_bytes, size_t(g.head_dim), nullptr, live.data() + goff);
                const size_t ks_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t k_off = goff;
                const float* ks = nullptr;
                const uint8_t* k_ptr = nullptr;
                image.k_scale.visit(ks_off, size_t(g.head_dim) / 64 * sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                    ks = reinterpret_cast<const float*>(p + (at - ks_off));
                    return true;
                });
                image.k.visit(k_off, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    k_ptr = p + (at - k_off);
                    return true;
                });
                for (size_t g2 = 0; g2 < size_t(g.head_dim) / 64; ++g2)
                    for (size_t i = 0; i < 64; ++i)
                        park[goff + g2 * 64 + i] = (float) (int8_t) k_ptr[g2 * 64 + i] * ks[g2];
                live_decode_row(l.format, vbytes.data() + base * row_bytes, size_t(g.head_dim), nullptr, live.data() + goff + n_values);
                const size_t vs_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t v_off = goff;   // image.v holds the V codes at the same row offset as image.k's K codes
                const float* vs = nullptr;
                const uint8_t* v_ptr = nullptr;
                image.v_scale.visit(vs_off, size_t(g.head_dim) / 64 * sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                    vs = reinterpret_cast<const float*>(p + (at - vs_off));
                    return true;
                });
                image.v.visit(v_off, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    v_ptr = p + (at - v_off);
                    return true;
                });
                for (size_t g2 = 0; g2 < size_t(g.head_dim) / 64; ++g2)
                    for (size_t i = 0; i < 64; ++i)
                        park[goff + n_values + g2 * 64 + i] = (float) (int8_t) v_ptr[g2 * 64 + i] * vs[g2];
            }
        }
        const size_t ks_total = size_t(g.n_head_kv) * (size_t(g.head_dim) / 64) * sizeof(float);
        const size_t vs_total = size_t(g.n_head_kv) * (size_t(g.head_dim) / 64) * sizeof(float);
        const float* ks_all = nullptr;
        const float* vs_all = nullptr;
        image.k_scale.visit(0, ks_total, [&](const uint8_t* p, size_t n, size_t at) {
            ks_all = reinterpret_cast<const float*>(p);
            return true;
        });
        image.v_scale.visit(0, vs_total, [&](const uint8_t* p, size_t n, size_t at) {
            vs_all = reinterpret_cast<const float*>(p);
            return true;
        });
        for (size_t i = 0; i < n_values * 2; ++i) {
            // the group scales sit one per row-group in order, so the global group index IS the scale index
            const size_t idx = (i % n_values) / 64;
            const float scale = i < n_values ? ks_all[idx] : vs_all[idx];
            if (std::fabs(live[i] - park[i]) > scale * 1.5f) {
                error = "conversation snapshot: restored K/V outside the parked quantization step";
                return false;
            }
        }
        if (index && image.pooled.size()) {
            size_t page = 0, stride = 0;
            page_span(st, l, image.pooled.size(), 4, page, stride);
            if (!image.pooled.visit(0, image.pooled.size(), [&](const uint8_t* p, size_t n, size_t at) {
                    return compare(authoritative[4], p, n, true, page, stride, at);
                })) return false;
        }
        fingerprint = 1469598103934665603ull;
        return true;
    }
    for (size_t i = 0; i < saved.size(); ++i) {
        size_t page = 0, stride = 0;
        page_span(st, l, saved[i]->size(), i, page, stride);
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(authoritative[i], p, n, true, page, stride, at);
            })) return false;
    }
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
    }
    fingerprint = hash;
    return true;
}

} // namespace basalt::core
