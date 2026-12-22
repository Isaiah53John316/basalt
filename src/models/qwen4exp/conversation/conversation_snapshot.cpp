#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/conversation_buffer.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "conversation_checked.hpp"
#include <cuda_runtime.h>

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

// The live formats that park compressed already (int8, Q4/NVFP4, hybrid K8V4, K8V5): no further compression.
bool park_compresses(int live_format) {
    return live_format != 1 && live_format != 2 && live_format != 3 && live_format != 4 && live_format != 5;
}

// The nearest E4M3 magnitude code's value, from a sorted magnitude table built once.
const std::vector<float>& e4m3_magnitudes() {
    static const std::vector<float> table = [] {
        std::vector<float> m(128);
        for (int i = 0; i < 128; ++i) {
            const int exp = (i >> 3) & 0xF, man = i & 7;
            m[(size_t) i] = exp == 0 ? (double) man / 8.0 * 0.015625 : (1.0 + man / 8.0) * std::pow(2.0, (double) (exp - 7));
        }
        std::sort(m.begin(), m.end());
        return m;
    }();
    return table;
}

float e4m3_nearest(float v) {
    const float a = std::min(std::fabs(v), 448.0f);
    const auto& t = e4m3_magnitudes();
    const size_t lo = (size_t) (std::lower_bound(t.begin(), t.end(), a) - t.begin());
    if (lo == 0) return t[0];
    if (lo >= t.size()) return t.back();
    return (a - t[lo - 1]) <= (t[lo] - a) ? t[lo - 1] : t[lo];
}

// The E2M1 code's value against a scale (mirrors kv4_e2m1_code's boundaries: 0 .5 1 1.5 2 3 4 6).
float e2m1_value(uint32_t c) {
    static constexpr float vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return vals[c & 7u] * ((c & 8u) ? -1.0f : 1.0f);
}

uint32_t e2m1_code(float v) {
    const float a = std::fabs(v);
    uint32_t m = 7;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    return m | ((std::signbit(v) ? 1u : 0u) << 3);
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
        for (size_t n : sizes)
            while (n) {
                const size_t take = std::min(n, ConversationBuffer::segment_bytes);
                segments->push_back(take);
                n -= take;
            }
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
    const int64_t whole_cells = std::min<int64_t>((unchanged_tokens / l.page_size) * l.page_size, l.cells);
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
    size_t keep0 = 0, keep1 = 0, keep2 = 0, keep3 = 0;
    if (!compress) {
        const size_t cells = size_t(l.cells);
        keep0 = cells ? (sizes[0] / cells) * size_t(whole_cells) : 0;
        keep1 = cells ? (sizes[1] / cells) * size_t(whole_cells) : 0;
        keep2 = cells ? (sizes[2] / cells) * size_t(whole_cells) : 0;
        keep3 = cells ? (sizes[3] / cells) * size_t(whole_cells) : 0;
    }
    for (size_t i = 0; i < 4; ++i) {
        const size_t keep = i == 0 ? keep0 : i == 1 ? keep1 : i == 2 ? keep2 : keep3;
        if (keep > dst[i]->size()) {
            error = "conversation snapshot: missing reusable prefix"; return false;
        }
        dst[i]->resize_for_overwrite(sizes[i], pool, compact_growth);   // every new byte is copied in below
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                return paged_transfer(false, src[i], page, stride, p, n, at, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    if (compress) {
        // INT8 per 64-value group, per cell and head: codes in image.k/v (1 byte per value), group scales in
        // image.k_scale/v_scale (4 bytes per group). The pooled indexer keys stay full precision.
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        const size_t n_groups = n_values / 64;
        // The live row's bytes: fp16 (plain or rotated) is 2 per value, Q4/NVFP4 is an 18-byte block per 32
        // values.  The compress path reads each row at the live format's own stride, not a fixed fp16 one.
        const size_t row_bytes = (l.format == 0 || l.format == 16) ? size_t(g.head_dim) * 2
                                                                   : size_t(g.head_dim) / 32 * 18;
        std::vector<float> kv(n_values);
        for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
            for (int64_t c = 0; c < l.cells; ++c) {
                const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                const size_t k_off = base * row_bytes;
                const size_t v_off = base * row_bytes;
                const uint8_t* krow = nullptr;
                const uint8_t* vrow = nullptr;
                image.k.visit(k_off, row_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                    krow = p + (at - k_off);
                    return true;
                });
                image.v.visit(v_off, row_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                    vrow = p + (at - v_off);
                    return true;
                });
                live_decode_row(l.format, krow, size_t(g.head_dim), nullptr, kv.data() + base * size_t(g.head_dim));
                live_decode_row(l.format, vrow, size_t(g.head_dim), nullptr, kv.data() + (base + size_t(l.cells) * size_t(g.n_head_kv)) * size_t(g.head_dim));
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
                const size_t k_off = goff;
                const size_t v_off = goff + size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
                const size_t ks_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t vs_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const uint8_t* k_ptr = nullptr;
                const uint8_t* v_ptr = nullptr;
                const float* ks_ptr = nullptr;
                const float* vs_ptr = nullptr;
                image.k.visit(k_off, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    k_ptr = p + (at - k_off);
                    return true;
                });
                image.v.visit(v_off, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    v_ptr = p + (at - v_off);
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
                park_quantize_row(kv.data() + goff, size_t(g.head_dim), const_cast<uint8_t*>(k_ptr), const_cast<float*>(ks_ptr));
                park_quantize_row(kv.data() + v_off, size_t(g.head_dim), const_cast<uint8_t*>(v_ptr), const_cast<float*>(vs_ptr));
            }
        }
        sizes[0] = n_values;
        sizes[2] = n_groups * sizeof(float);
        sizes[1] = n_values;
        sizes[3] = n_groups * sizeof(float);
    }
    if (index && l.pooled) {
        const size_t keep4 = unchanged_tokens / basalt::kernels::qsa_real_shapes().idx_block * size_t(g.idx_key_dim) * 4;
        const size_t cap = size_t(l.pooled_rows) * size_t(g.idx_key_dim) * 4;
        const size_t keep = std::min(keep4, cap);
        dst[4]->resize_for_overwrite(sizes[4], pool, compact_growth);
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[4], 4, page, stride);
        if (!dst[4]->visit(keep, sizes[4] - keep, [&](uint8_t* p, size_t n, size_t at) {
                return paged_transfer(false, src[4], page, stride, p, n, at, error);
            })) return false;
        if (reused_bytes) *reused_bytes += keep;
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
    std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const bool compressed = image.format >= kParkInt8Bit;
    const int base_format = compressed ? image.format - kParkInt8Bit : image.format;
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
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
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
    std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const bool compress = park_int8_on() && park_compresses(l.format);
    if (compress) {
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        const size_t n_groups = n_values / 64;
        sizes[0] = n_values;
        sizes[2] = n_groups * sizeof(float);
        sizes[1] = n_values;
        sizes[3] = n_groups * sizeof(float);
    }
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] && !src[i]) { error = "conversation snapshot: missing state buffer"; return false; }
        size_t page = 0, stride = 0;
        page_span(st, l, sizes[i], i, page, stride);
        void* p = src[i];
        out.parts[i].size = sizes[i];
        out.parts[i].view = nullptr;
        if (compress && (i == 0 || i == 1)) {
            // Emit INT8 codes per 64-value group: read the live row, quantize, return the requested code bytes.
            out.parts[i].read = [p](uint64_t o, uint8_t* d, uint64_t n) {
                const size_t first = (size_t) o;
                const size_t last = first + (size_t) n;
                for (size_t at = first; at < last;) {
                    const size_t group = at / 64;
                    const size_t goff = group * 64;
                    std::vector<float> row(64);
                    live_decode_row(0, static_cast<const uint8_t*>(p) + goff * 2, 64, nullptr, row.data());
                    float amax = 0.0f;
                    for (size_t j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(row[j]));
                    const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
                    uint8_t codes[64];
                    for (size_t j = 0; j < 64; ++j) {
                        const float q = scale > 0.0f ? std::round(row[j] / scale) : 0.0f;
                        const int qc = q < -127.0f ? -127 : (q > 127.0f ? 127 : (int) q);
                        codes[j] = (uint8_t) (int8_t) qc;
                    }
                    const size_t take = std::min(last - at, 64 - at % 64);
                    std::memcpy(d + (at - first), codes + at % 64, take);
                    at += take;
                }
                return true;
            };
        } else if (compress && (i == 2 || i == 3)) {
            // Emit the group scales as floats.
            out.parts[i].read = [p](uint64_t o, uint8_t* d, uint64_t n) {
                std::memcpy(d, static_cast<const uint8_t*>(p) + o, n);
                return true;
            };
        } else {
            out.parts[i].read = [p, page, stride](uint64_t o, uint8_t* d, uint64_t n) {
                std::string e;   // a reader reports a failed copy alone
                return paged_transfer(false, p, page, stride, d, n, o, e);
            };
        }
    }
    out.format = compress ? l.format + kParkInt8Bit : l.format;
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
    if (st.kv_mode == 1) basalt::kernels::kv_stream_reset(st.map, nullptr);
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
    const auto dst = pools(st);
    if (image.format >= kParkInt8Bit && park_compresses(l.format)) {
        // Dequantize the parked INT8 groups, then re-encode into the live format's pools at the same positions.
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        const size_t n_groups = n_values / 64;
        std::vector<float> kv(n_values);
        for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
            for (int64_t c = 0; c < l.cells; ++c) {
                const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                const size_t goff = base * size_t(g.head_dim);
                const size_t ks_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t vs_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t k_off = goff;
                const size_t v_off = goff + size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
                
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
                image.k.visit(k_off, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    k_ptr = p + (at - k_off);
                    return true;
                });
                image.v.visit(v_off, size_t(g.head_dim), [&](const uint8_t* p, size_t n, size_t at) {
                    v_ptr = p + (at - v_off);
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
                        kv[v_off + g2 * 64 + i] = (float) (int8_t) v_ptr[g2 * 64 + i] * scale;
                }
            }
        }
        if (l.format == 0 || l.format == 16) {   // fp16 pools: write f16 of the dequantized values
            auto* kpool = static_cast<ConversationBuffer*>(dst[0]);
            auto* vpool = static_cast<ConversationBuffer*>(dst[1]);
            for (size_t i = 0; i < n_values; ++i) {
                const uint16_t bits = basalt::kernels::f16_from_f32(kv[i]);
                const size_t off = i * 2;
                kpool->visit(off, 2, [&](uint8_t* p, size_t n, size_t at) {
                    p[at - off] = (uint8_t) (bits & 0xFF);
                    p[at - off + 1] = (uint8_t) (bits >> 8);
                    return true;
                });
            }
            for (size_t i = 0; i < n_values; ++i) {
                const uint16_t bits = basalt::kernels::f16_from_f32(kv[n_values + i]);
                const size_t off = i * 2;
                vpool->visit(off, 2, [&](uint8_t* p, size_t n, size_t at) {
                    p[at - off] = (uint8_t) (bits & 0xFF);
                    p[at - off + 1] = (uint8_t) (bits >> 8);
                    return true;
                });
            }
        } else if (l.format == 1) {   // INT8 pools: codes against the live group scales
            auto* kpool = static_cast<ConversationBuffer*>(dst[0]);
            auto* vpool = static_cast<ConversationBuffer*>(dst[1]);
            const float* ks = nullptr;
            const float* vs = nullptr;
            static_cast<ConversationBuffer*>(dst[2])->visit(0, n_groups * sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                ks = reinterpret_cast<const float*>(p);
                return true;
            });
            static_cast<ConversationBuffer*>(dst[3])->visit(0, n_groups * sizeof(float), [&](const uint8_t* p, size_t n, size_t at) {
                vs = reinterpret_cast<const float*>(p);
                return true;
            });
            for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
                for (int64_t c = 0; c < l.cells; ++c) {
                    const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                    for (size_t g2 = 0; g2 < size_t(g.head_dim) / 64; ++g2) {
                        const float scale = ks[base * (size_t(g.head_dim) / 64) + g2];
                        for (size_t i = 0; i < 64; ++i) {
                            const float q = scale > 0.0f ? std::round(kv[base * size_t(g.head_dim) + g2 * 64 + i] / scale) : 0.0f;
                            const int qc = q < -127.0f ? -127 : (q > 127.0f ? 127 : (int) q);
                            const size_t off = base * size_t(g.head_dim) + g2 * 64 + i;
                            kpool->visit(off, 1, [&](uint8_t* p, size_t n, size_t at) {
                                p[at - off] = (uint8_t) (int8_t) qc;
                                return true;
                            });
                        }
                        const float vscale = vs[base * (size_t(g.head_dim) / 64) + g2];
                        for (size_t i = 0; i < 64; ++i) {
                            const float q = vscale > 0.0f ? std::round(kv[base * size_t(g.head_dim) + size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim) + g2 * 64 + i] / vscale) : 0.0f;
                            const int qc = q < -127.0f ? -127 : (q > 127.0f ? 127 : (int) q);
                            const size_t off = base * size_t(g.head_dim) + g2 * 64 + i;
                            vpool->visit(off, 1, [&](uint8_t* p, size_t n, size_t at) {
                                p[at - off] = (uint8_t) (int8_t) qc;
                                return true;
                            });
                        }
                    }
                }
            }
        } else {   // Q4/NVFP4 pools: E4M3 group scales and E2M1 codes in 18-byte block_q4_0 slots
            auto* kpool = static_cast<ConversationBuffer*>(dst[0]);
            auto* vpool = static_cast<ConversationBuffer*>(dst[1]);
            const auto& table = e4m3_magnitudes();
            for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
                for (int64_t c = 0; c < l.cells; ++c) {
                    const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                    const size_t row = base * size_t(g.head_dim);
                    for (size_t b = 0; b < size_t(g.head_dim) / 32; ++b) {
                        const float* kvals = kv.data() + row + b * 32;
                        const float* vvals = kv.data() + row + size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim) + b * 32;
                        const size_t k_off = base * (size_t(g.head_dim) / 32) * 18 + b * 18;
                        const size_t v_off = base * (size_t(g.head_dim) / 32) * 18 + b * 18;
                        uint8_t* kslot = nullptr;
                        uint8_t* vslot = nullptr;
                        kpool->visit(k_off, 18, [&](uint8_t* p, size_t n, size_t at) {
                            kslot = p + (at - k_off);
                            return true;
                        });
                        vpool->visit(v_off, 18, [&](uint8_t* p, size_t n, size_t at) {
                            vslot = p + (at - v_off);
                            return true;
                        });
                        for (int half = 0; half < 2; ++half) {
                            const float* vals = half == 0 ? kvals : vvals;
                            uint8_t* slot = half == 0 ? kslot : vslot;
                            float amax = 0.0f;
                            for (size_t i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(vals[i]));
                            // The group scale: nearest E4M3 to max(amax, floor)/6; its table index is the scale byte.
                            const float target = std::max(amax, 0.01171875f) / 6.0f;
                            size_t lo = (size_t) (std::lower_bound(table.begin(), table.end(), target) - table.begin());
                            if (lo >= table.size()) lo = table.size() - 1;
                            slot[16 + half] = (uint8_t) lo;
                            const float scale = table[lo];
                            for (size_t i = 0; i < 16; ++i) {
                                const uint32_t c1 = e2m1_code(std::min(std::max(vals[i] / (scale > 0.0f ? scale : 1.0f), -6.0f), 6.0f));
                                const uint32_t c2 = e2m1_code(std::min(std::max(vals[i + 16] / (scale > 0.0f ? scale : 1.0f), -6.0f), 6.0f));
                                slot[i] = (uint8_t) (c1 | (c2 << 4));
                            }
                        }
                    }
                }
            }
        }
        if (index && l.pooled) {
            size_t page = 0, stride = 0;
            page_span(st, l, l.pooled, 4, page, stride);
            if (!image.pooled.visit(0, image.pooled.size(), [&](const uint8_t* p, size_t n, size_t at) {
                    return paged_transfer(true, dst[4], page, stride, const_cast<uint8_t*>(p), n, at, error);
                })) return false;
        }
        return settle_resident(st, g, upto, error);
    }
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < src.size(); ++i) {
        size_t page = 0, stride = 0;
        page_span(st, l, src[i]->size(), i, page, stride);
        if (!src[i]->visit(0, src[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return paged_transfer(true, dst[i], page, stride, const_cast<uint8_t*>(p), n, at, error);
            })) return false;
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
    if (!const_cast<ConversationKvRead&>(kv).read(sink, error)) return false;
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
        return false;
    }
    for (size_t j = 0; j < n; ++j)
        if (!settle_resident(*targets[j].state, g, upto, error)) return false;
    return true;
}

// Decompresses a compressed conversation snapshot (INT8 park) into live-format ConversationKv images, one per
// layer: K and V codes dequantized against their group scales, then re-encoded into the live format's bytes.
bool conversation_kv_decompress(const ConversationKvRead& kv, int live_format, const ModelGeometry& g,
                                std::vector<ConversationKv>& out, std::string& error) {
    const size_t layers = kv.layers();
    out.assign(layers, ConversationKv{});
    for (size_t j = 0; j < layers; ++j) {
        ConversationKv& image = out[j];
        // The compressed layer's byte sizes (K=part0, V=part1, scales=part2/3, pooled=part4).  INT8 park: K codes
        // are 1 byte per value, so cells*heads*head_dim = k_bytes; the geometry is the run's, not a guess.
        const uint64_t k_bytes = kv.bytes(j, 0);
        const size_t head_dim = size_t(g.head_dim);
        const size_t heads = size_t(g.n_head_kv);
        const size_t total_values = (size_t) k_bytes;
        image.format = live_format;
        image.cells = total_values / (head_dim * heads);
        image.heads = heads;
        image.head_dim = head_dim;
        image.page_size = basalt::kernels::qsa_real_shapes().page_size;
        image.pooled_rows = size_t(kv.bytes(j, 4)) / (size_t(g.idx_key_dim) * 4);
        image.idx_dim = g.idx_key_dim;
        image.held_from = -1;   // a draft store's decompress sets it
        const size_t n_values = size_t(image.cells) * size_t(image.heads) * size_t(image.head_dim);
        const size_t groups_per_head = size_t(image.head_dim) / 64;
        std::vector<float> kvf(n_values * 2);
        // K codes and scales - read via callback
        std::vector<uint8_t> kcodes_buf(n_values);
        std::vector<float> kscales_buf(groups_per_head * size_t(image.heads) * size_t(image.cells));
        const_cast<ConversationKvRead&>(kv).read([&](size_t layer, int part, uint64_t offset, const uint8_t* src, uint64_t bytes) {
            if (layer != j) return true;
            if (part == 0) {
                std::memcpy(kcodes_buf.data() + offset, src, bytes);
            } else if (part == 2) {
                std::memcpy(kscales_buf.data() + offset, src, bytes);
            }
            return true;
        }, error);
        const uint8_t* kcodes = kcodes_buf.data();
        const float* kscales = kscales_buf.data();
        for (size_t h = 0; h < size_t(image.heads); ++h) {
            for (int64_t c = 0; c < image.cells; ++c) {
                const size_t base = size_t(c) * size_t(image.heads) + h;
                const size_t goff = base * size_t(image.head_dim);
                for (size_t g2 = 0; g2 < groups_per_head; ++g2) {
                    const float scale = kscales[base * groups_per_head + g2];
                    for (size_t i = 0; i < 64; ++i)
                        kvf[goff + g2 * 64 + i] = (float) (int8_t) kcodes[goff + g2 * 64 + i] * scale;
                }
            }
        }
        // V codes and scales - read via callback
        std::vector<uint8_t> vcodes_buf(n_values);
        std::vector<float> vscales_buf(groups_per_head * size_t(image.heads) * size_t(image.cells));
        const_cast<ConversationKvRead&>(kv).read([&](size_t layer, int part, uint64_t offset, const uint8_t* src, uint64_t bytes) {
            if (layer != j) return true;
            if (part == 1) {
                std::memcpy(vcodes_buf.data() + offset, src, bytes);
            } else if (part == 3) {
                std::memcpy(vscales_buf.data() + offset, src, bytes);
            }
            return true;
        }, error);
        const uint8_t* vcodes = vcodes_buf.data();
        const float* vscales = vscales_buf.data();
        for (size_t h = 0; h < size_t(image.heads); ++h) {
            for (int64_t c = 0; c < image.cells; ++c) {
                const size_t base = size_t(c) * size_t(image.heads) + h;
                const size_t goff = base * size_t(image.head_dim);
                for (size_t g2 = 0; g2 < groups_per_head; ++g2) {
                    const float scale = vscales[base * groups_per_head + g2];
                    for (size_t i = 0; i < 64; ++i)
                        kvf[n_values + goff + g2 * 64 + i] = (float) (int8_t) vcodes[goff + g2 * 64 + i] * scale;
                }
            }
        }
        // Re-encode into the live format's bytes.
        const int base = live_format;
        image.k.resize_for_overwrite(n_values * (base == 0 || base == 16 ? 2 : base == 1 ? 1 : 18 * size_t(image.head_dim) / 32));
        image.v.resize_for_overwrite(image.k.size());
        image.k_scale.resize_for_overwrite(0);
        image.v_scale.resize_for_overwrite(0);
        for (size_t h = 0; h < size_t(image.heads); ++h) {
            for (int64_t c = 0; c < image.cells; ++c) {
                const size_t base_i = size_t(c) * size_t(image.heads) + h;
                const size_t goff = base_i * size_t(image.head_dim);
                if (base == 0 || base == 16) {
                    const size_t k_off = goff * 2;
                    const size_t v_off = goff * 2;
                    for (size_t i = 0; i < size_t(image.head_dim); ++i) {
                        const uint16_t kb = basalt::kernels::f16_from_f32(kvf[goff + i]);
                        const uint16_t vb = basalt::kernels::f16_from_f32(kvf[n_values + goff + i]);
                        const size_t off = k_off + i * 2;
                        image.k.visit(off, 2, [&](uint8_t* p, size_t n, size_t at) {
                            p[at - off] = (uint8_t) (kb & 0xFF);
                            p[at - off + 1] = (uint8_t) (kb >> 8);
                            return true;
                        });
                        const size_t voff = v_off + i * 2;
                        image.v.visit(voff, 2, [&](uint8_t* p, size_t n, size_t at) {
                            p[at - voff] = (uint8_t) (vb & 0xFF);
                            p[at - voff + 1] = (uint8_t) (vb >> 8);
                            return true;
                        });
                    }
                } else if (base == 1) {
                    const size_t k_off = goff;
                    const size_t v_off = goff;
                    for (size_t i = 0; i < size_t(image.head_dim); ++i) {
                        const size_t off = k_off + i;
                        image.k.visit(off, 1, [&](uint8_t* p, size_t n, size_t at) {
                            p[at - off] = (uint8_t) (int8_t) std::lround(std::min(std::max(kvf[goff + i], -127.0f), 127.0f));
                            return true;
                        });
                        const size_t voff = v_off + i;
                        image.v.visit(voff, 1, [&](uint8_t* p, size_t n, size_t at) {
                            p[at - voff] = (uint8_t) (int8_t) std::lround(std::min(std::max(kvf[n_values + goff + i], -127.0f), 127.0f));
                            return true;
                        });
                    }
                } else {
                    const auto& table = e4m3_magnitudes();
                    for (size_t b = 0; b < size_t(image.head_dim) / 32; ++b) {
                        const size_t k_off = base_i * (size_t(image.head_dim) / 32) * 18 + b * 18;
                        const size_t v_off = base_i * (size_t(image.head_dim) / 32) * 18 + b * 18;
                        uint8_t* kslot = nullptr;
                        uint8_t* vslot = nullptr;
                        image.k.visit(k_off, 18, [&](uint8_t* p, size_t n, size_t at) {
                            kslot = p + (at - k_off);
                            return true;
                        });
                        image.v.visit(v_off, 18, [&](uint8_t* p, size_t n, size_t at) {
                            vslot = p + (at - v_off);
                            return true;
                        });
                        for (int half = 0; half < 2; ++half) {
                            const float* vals = kvf.data() + (half == 0 ? goff : n_values + goff) + b * 32;
                            uint8_t* slot = half == 0 ? kslot : vslot;
                            float amax = 0.0f;
                            for (size_t i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(vals[i]));
                            const float target = std::max(amax, 0.01171875f) / 6.0f;
                            size_t lo = (size_t) (std::lower_bound(table.begin(), table.end(), target) - table.begin());
                            if (lo >= table.size()) lo = table.size() - 1;
                            slot[16 + half] = (uint8_t) lo;
                            const float scale = table[lo];
                            for (size_t i = 0; i < 16; ++i) {
                                const uint32_t c1 = e2m1_code(std::min(std::max(vals[i] / (scale > 0.0f ? scale : 1.0f), -6.0f), 6.0f));
                                const uint32_t c2 = e2m1_code(std::min(std::max(vals[i + 16] / (scale > 0.0f ? scale : 1.0f), -6.0f), 6.0f));
                                slot[i] = (uint8_t) (c1 | (c2 << 4));
                            }
                        }
                    }
                }
            }
        }
        // The pooled indexer keys pass through unchanged.
        const size_t pooled_bytes = kv.bytes(j, 4);
        std::vector<uint8_t> pooled_buf(pooled_bytes);
        const_cast<ConversationKvRead&>(kv).read([&](size_t layer, int part, uint64_t offset, const uint8_t* src, uint64_t bytes) {
            if (layer != j || part != 4) return true;
            std::memcpy(pooled_buf.data() + offset, src, bytes);
            return true;
        }, error);
        image.pooled.resize_for_overwrite(pooled_bytes);
        if (pooled_bytes) {
            const size_t off = 0;
            image.pooled.visit(off, pooled_bytes, [&](uint8_t* p, size_t n, size_t at) {
                std::memcpy(p + (at - off), pooled_buf.data() + at, n);
                return true;
            });
        }
    }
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
        size_t page = 0, from_stride = 0, to_stride = 0;
        page_span(from, a, sizes[i], i, page, from_stride);
        page_span(to, b, sizes[i], i, page, to_stride);
        if (from_stride == page && to_stride == page) {
            if (!transfer(dst[i], src[i], sizes[i], error)) return false;
        } else if (sizes[i]) {   // pages of the shared ranges are apart: the pages copy as one 2-D copy
            const cudaError_t e = cudaMemcpy2D(dst[i], to_stride, src[i], from_stride, page, sizes[i] / page, cudaMemcpyDefault);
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
        const size_t n_values = size_t(l.cells) * size_t(g.n_head_kv) * size_t(g.head_dim);
        const size_t n_groups = n_values / 64;
        // the live row's bytes at the live format's own stride (fp16: 2 per value, Q4/NVFP4: 18 per 32 values)
        const size_t row_bytes = (l.format == 0 || l.format == 16) ? size_t(g.head_dim) * 2
                                                                   : size_t(g.head_dim) / 32 * 18;
        std::vector<float> live(n_values), park(n_values);
        for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
            for (int64_t c = 0; c < l.cells; ++c) {
                const size_t base = size_t(c) * size_t(g.n_head_kv) + h;
                const size_t goff = base * size_t(g.head_dim);
                const uint8_t* klive = static_cast<const uint8_t*>(authoritative[0]) + goff * row_bytes;
                live_decode_row(l.format, klive, size_t(g.head_dim), nullptr, live.data() + goff);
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
                const uint8_t* vlive = static_cast<const uint8_t*>(authoritative[1]) + goff * row_bytes;
                live_decode_row(l.format, vlive, size_t(g.head_dim), nullptr, live.data() + goff + n_values);
                const size_t vs_off = base * (size_t(g.head_dim) / 64) * sizeof(float);
                const size_t v_off = goff + n_values;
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
