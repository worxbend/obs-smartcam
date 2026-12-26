#include "features/sharpen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ofe {
namespace {

constexpr size_t kBlock = 64; // pixels sharpened at once; local arrays let the compiler vectorize the loop

// One picture row as separate red, green and blue floats, with the edge pixels repeated on both sides.
struct PlanarRow {
    std::array<std::vector<float>, 3> channel;

    void load(const uint8_t* rgb, size_t width) {
        constexpr float kInv = 1.0f / 255.0f;
        for (size_t c = 0; c < 3; ++c) {
            channel[c].resize(width + 2);
            float* v = channel[c].data();
            for (size_t x = 0; x < width; ++x) v[x + 1] = rgb[x * 3 + c] * kInv;
            v[0] = v[1];
            v[width + 1] = v[width];
        }
    }
};

// Keep the maths identical to kShader in src/vision/frame_sharpener.cpp; a test compares them.
void sharpen_block(const PlanarRow& above, const PlanarRow& row, const PlanarRow& below, size_t start, size_t count,
                   float strength, uint8_t* out) {
    constexpr float kMaxLobe = 0.1875f;
    constexpr float kEps = 1e-5f;
    constexpr float kLuma[3] = {0.5f, 1.0f, 0.5f};
    float center[3][kBlock], ring[3][kBlock], lobe[kBlock];
    float luma_c[kBlock] = {}, luma_ring[kBlock] = {}, luma[4][kBlock] = {};
    std::fill_n(lobe, kBlock, -kMaxLobe);
    for (size_t c = 0; c < 3; ++c) {
        const float* up = &above.channel[c][start + 1];
        const float* mid = &row.channel[c][start + 1];
        const float* down = &below.channel[c][start + 1];
        for (size_t x = 0; x < count; ++x) {
            const float n0 = up[x], n1 = mid[x - 1], n2 = mid[x + 1], n3 = down[x], e = mid[x];
            const float lo = std::min(std::min(n0, n1), std::min(n2, n3));
            const float hi = std::max(std::max(n0, n1), std::max(n2, n3));
            const float hit_min = std::min(lo, e) / std::max(4.0f * hi, kEps);
            const float hit_max = (1.0f - std::max(hi, e)) / std::max(4.0f - 4.0f * lo, kEps);
            lobe[x] = std::max(lobe[x], -std::min(hit_min, hit_max));
            center[c][x] = e;
            ring[c][x] = n0 + n1 + n2 + n3;
            luma_c[x] += kLuma[c] * e;
            luma_ring[x] += kLuma[c] * ring[c][x];
            luma[0][x] += kLuma[c] * n0;
            luma[1][x] += kLuma[c] * n1;
            luma[2][x] += kLuma[c] * n2;
            luma[3][x] += kLuma[c] * n3;
        }
    }
    int32_t result[3][kBlock];
    for (size_t x = 0; x < count; ++x) {
        const float luma_lo = std::min(luma_c[x], std::min(std::min(luma[0][x], luma[1][x]), std::min(luma[2][x], luma[3][x])));
        const float luma_hi = std::max(luma_c[x], std::max(std::max(luma[0][x], luma[1][x]), std::max(luma[2][x], luma[3][x])));
        const float noise = std::min(1.0f, std::abs(0.25f * luma_ring[x] - luma_c[x]) / std::max(luma_hi - luma_lo, kEps));
        const float amount = lobe[x] * (strength * (1.0f - 0.5f * noise));
        const float norm = 1.0f / (4.0f * amount + 1.0f);
        for (size_t c = 0; c < 3; ++c) {
            const float v = std::min(std::max((amount * ring[c][x] + center[c][x]) * norm, 0.0f), 1.0f);
            result[c][x] = static_cast<int32_t>(v * 255.0f + 0.5f);
        }
    }
    for (size_t x = 0; x < count; ++x) {
        for (size_t c = 0; c < 3; ++c) out[x * 3 + c] = static_cast<uint8_t>(result[c][x]);
    }
}

} // namespace

void sharpen_rgb(const uint8_t* src, int width, int height, float strength, uint8_t* dst) {
    if (!src || !dst || width <= 0 || height <= 0) {
        return;
    }
    const auto w = static_cast<size_t>(width), h = static_cast<size_t>(height);
    const size_t stride = w * 3;
    std::array<PlanarRow, 3> rows; // row y is kept in rows[y % 3]
    rows[0].load(src, w);
    for (size_t y = 0; y < h; ++y) {
        const size_t next = std::min(y + 1, h - 1);
        if (next > y) rows[next % 3].load(src + next * stride, w);
        for (size_t x = 0; x < w; x += kBlock) {
            sharpen_block(rows[(y > 0 ? y - 1 : 0) % 3], rows[y % 3], rows[next % 3], x, std::min(kBlock, w - x),
                          strength, dst + y * stride + x * 3);
        }
    }
}

} // namespace ofe
