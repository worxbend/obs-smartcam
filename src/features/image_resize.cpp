#include "features/image_resize.hpp"

#include "features/format_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#ifdef __SSE2__
#include <emmintrin.h>
#endif

namespace ofe {

namespace {

struct BilinearTapX {
    size_t o0;
    size_t o1;
    int fx;
};

// Horizontal pass of crop_and_resize_rgb. `last_o1` is the offset of the last pixel in the row.
void scale_row(const uint8_t* src, size_t last_o1, const std::vector<BilinearTapX>& taps, uint16_t* out) {
    size_t i = 0;
#ifdef __SSE2__
    const __m128i zero = _mm_setzero_si128();
    const auto read4 = [](const void* at) {
        int32_t v;
        std::memcpy(&v, at, sizeof(v));
        return _mm_cvtsi32_si128(v);
    };
    // Two pixels, each with the byte after it, widened to 16 bits.
    const auto load = [&](size_t a, size_t b) {
        return _mm_unpacklo_epi8(_mm_unpacklo_epi32(read4(src + a), read4(src + b)), zero);
    };
    // Reads and writes a fourth value per pixel, so stop before the last pixel of either row.
    for (; i + 2 < taps.size() && taps[i + 1].o1 < last_o1; i += 2, out += 6) {
        const BilinearTapX& p = taps[i];
        const BilinearTapX& q = taps[i + 1];
        const __m128i fx = _mm_shuffle_epi32(_mm_shufflelo_epi16(_mm_cvtsi32_si128(p.fx | q.fx << 16), 0x50), 0x50);
        const __m128i left = load(p.o0, q.o0);
        // left * 256 + (right - left) * fx: the same sum with one multiplication; wrapping cancels out.
        const __m128i sum = _mm_add_epi16(_mm_slli_epi16(left, 8), _mm_mullo_epi16(_mm_sub_epi16(load(p.o1, q.o1), left), fx));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out), sum);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 3), _mm_srli_si128(sum, 8));
    }
#else
    (void)last_o1;
#endif
    for (; i < taps.size(); ++i) {
        const BilinearTapX& tap = taps[i];
        for (size_t c = 0; c < 3; ++c) {
            *out++ = static_cast<uint16_t>(src[tap.o0 + c] * (256 - tap.fx) + src[tap.o1 + c] * tap.fx);
        }
    }
}

// Vertical pass: mixes two scaled rows; `fy` (0..256) is the weight of `bottom`.
void mix_rows(const uint16_t* top, const uint16_t* bottom, uint32_t fy, uint8_t* dst, size_t count) {
    const uint32_t ify = 256 - fy;
    size_t i = 0;
#ifdef __SSE2__
    // SSE2 has no fast 32-bit multiplication, but the two halves of a 16-bit one.
    const __m128i wt = _mm_set1_epi16(static_cast<short>(ify)), wb = _mm_set1_epi16(static_cast<short>(fy));
    const __m128i half = _mm_set1_epi32(32768);
    const auto mix8 = [&](size_t at) {
        const __m128i t = _mm_loadu_si128(reinterpret_cast<const __m128i*>(top + at));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bottom + at));
        const __m128i t_lo = _mm_mullo_epi16(t, wt), t_hi = _mm_mulhi_epu16(t, wt);
        const __m128i b_lo = _mm_mullo_epi16(b, wb), b_hi = _mm_mulhi_epu16(b, wb);
        const __m128i lo = _mm_add_epi32(_mm_unpacklo_epi16(t_lo, t_hi), _mm_unpacklo_epi16(b_lo, b_hi));
        const __m128i hi = _mm_add_epi32(_mm_unpackhi_epi16(t_lo, t_hi), _mm_unpackhi_epi16(b_lo, b_hi));
        return _mm_packs_epi32(_mm_srli_epi32(_mm_add_epi32(lo, half), 16), _mm_srli_epi32(_mm_add_epi32(hi, half), 16));
    };
    for (; i + 16 <= count; i += 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi16(mix8(i), mix8(i + 8)));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = static_cast<uint8_t>((top[i] * ify + bottom[i] * fy + 32768u) >> 16);
    }
}

} // namespace

void crop_and_resize_rgb(const uint8_t* src_rgb, int src_w, int src_h,
                         const CropRect& crop,
                         uint8_t* dst_rgb, int dst_w, int dst_h) {
    if (!src_rgb || !dst_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }

    const float sw_f = static_cast<float>(src_w);
    const float sh_f = static_cast<float>(src_h);
    const float cw = clamp_finite(crop.w, 1.0f, sw_f, sw_f);
    const float ch = clamp_finite(crop.h, 1.0f, sh_f, sh_f);
    const float cx = clamp_finite(crop.x, 0.0f, std::max(0.0f, sw_f - cw), 0.0f);
    const float cy = clamp_finite(crop.y, 0.0f, std::max(0.0f, sh_f - ch), 0.0f);

    if (dst_w == src_w && dst_h == src_h &&
        std::abs(cx) < 1e-3f && std::abs(cy) < 1e-3f &&
        std::abs(cw - sw_f) < 1e-3f &&
        std::abs(ch - sh_f) < 1e-3f) {
        std::memcpy(dst_rgb, src_rgb, static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3);
        return;
    }

    const float scale_x = cw / static_cast<float>(dst_w);
    const float scale_y = ch / static_cast<float>(dst_h);
    const float max_sx = static_cast<float>(src_w - 1);
    const float max_sy = static_cast<float>(src_h - 1);

    const size_t dst_w_sz = static_cast<size_t>(dst_w);
    thread_local std::vector<BilinearTapX> x_taps;
    if (x_taps.size() != dst_w_sz) {
        x_taps.resize(dst_w_sz);
    }
    for (int ox = 0; ox < dst_w; ++ox) {
        const float sx = std::clamp(cx + (static_cast<float>(ox) + 0.5f) * scale_x - 0.5f, 0.0f, max_sx);
        const int x0 = static_cast<int>(sx);
        const int x1 = std::min(x0 + 1, src_w - 1);
        const int fx = std::clamp(static_cast<int>((sx - static_cast<float>(x0)) * 256.0f + 0.5f), 0, 256);
        x_taps[static_cast<size_t>(ox)] = BilinearTapX{
            static_cast<size_t>(x0) * 3,
            static_cast<size_t>(x1) * 3,
            fx,
        };
    }

    const size_t src_stride = static_cast<size_t>(src_w) * 3;
    const size_t dst_stride = dst_w_sz * 3;

    // Horizontal pass, cached per source row: when zoomed in, neighbouring output rows share source
    // rows. Values are at most 255 * 256, so they fit 16 bits without losing precision.
    thread_local std::array<std::vector<uint16_t>, 2> rows;
    std::array<int, 2> cached_y{-1, -1};
    for (auto& row : rows) {
        row.resize(dst_stride);
    }
    const auto scaled_row = [&](int y, int keep_y) -> size_t {
        for (size_t slot = 0; slot < rows.size(); ++slot) {
            if (cached_y[slot] == y) return slot;
        }
        const size_t slot = (cached_y[0] == keep_y) ? 1 : 0;
        scale_row(src_rgb + static_cast<size_t>(y) * src_stride, src_stride - 3, x_taps, rows[slot].data());
        cached_y[slot] = y;
        return slot;
    };

    for (int oy = 0; oy < dst_h; ++oy) {
        const float sy = std::clamp(cy + (static_cast<float>(oy) + 0.5f) * scale_y - 0.5f, 0.0f, max_sy);
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const uint32_t fy = static_cast<uint32_t>(
            std::clamp(static_cast<int>((sy - static_cast<float>(y0)) * 256.0f + 0.5f), 0, 256));

        const uint16_t* top = rows[scaled_row(y0, y1)].data();
        const uint16_t* bottom = rows[scaled_row(y1, y0)].data();
        mix_rows(top, bottom, fy, dst_rgb + static_cast<size_t>(oy) * dst_stride, dst_stride);
    }
}

} // namespace ofe
