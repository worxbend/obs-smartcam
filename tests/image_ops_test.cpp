#include "features/background.hpp"
#include "features/image_resize.hpp"
#include "features/sharpen.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

namespace {

using namespace ofe;

// The crop shows only the area it covers
void test_crop_stays_inside() {
    const int sw = 100, sh = 80;
    std::vector<uint8_t> src(sw * sh * 3, 0);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            uint8_t* p = &src[(y * sw + x) * 3];
            if (x >= 50 && y >= 40) {
                p[0] = 220;
                p[1] = 80;
                p[2] = 40;
            } else {
                p[0] = 10;
                p[1] = 20;
                p[2] = 30;
            }
        }
    }
    std::vector<uint8_t> dst(64 * 64 * 3, 0);
    crop_and_resize_rgb(src.data(), sw, sh, CropRect{52.0f, 42.0f, 46.0f, 36.0f}, dst.data(), 64, 64);
    for (int i = 0; i < 64 * 64; ++i) {
        CHECK(dst[i * 3 + 0] == 220);
        CHECK(dst[i * 3 + 1] == 80);
        CHECK(dst[i * 3 + 2] == 40);
    }
}

void test_crop_with_bad_input() {
    std::vector<uint8_t> srgb(64 * 48 * 3, 77);
    std::vector<uint8_t> drgb(64 * 48 * 3, 0);
    crop_and_resize_rgb(nullptr, 64, 48, CropRect{0, 0, 64, 48}, drgb.data(), 64, 48);
    crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{0, 0, 64, 48}, nullptr, 64, 48);
    crop_and_resize_rgb(srgb.data(), 0, 48, CropRect{0, 0, 64, 48}, drgb.data(), 64, 48);
    crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{0, 0, 64, 48}, drgb.data(), 64, 0);
    CHECK(drgb[0] == 0);

    for (size_t i = 0; i < srgb.size(); ++i) srgb[i] = static_cast<uint8_t>(i & 0xFF);
    crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{0.0f, 0.0f, 64.0f, 48.0f}, drgb.data(), 64, 48);
    CHECK(drgb == srgb);

    std::vector<uint8_t> small_out(16 * 16 * 3, 0);
    std::fill(srgb.begin(), srgb.end(), 123);
    crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{-100.0f, -50.0f, 0.0f, -10.0f}, small_out.data(), 16, 16);
    CHECK(small_out[0] == 123);
    crop_and_resize_rgb(srgb.data(), 64, 48, CropRect{999.0f, 999.0f, 5000.0f, 5000.0f}, small_out.data(), 16, 16);
    CHECK(small_out[0] == 123);
}

// Bilinear midpoint, gradient, fractional crop, upscale/downscale, and 1x1
void test_bilinear_crop() {
    const uint8_t img2x2[2 * 2 * 3] = {
        0,   40,  100,
        200, 80,  100,
        0,   120, 200,
        200, 160, 200,
    };
    uint8_t mid1x1[3] = {0, 0, 0};
    crop_and_resize_rgb(img2x2, 2, 2, CropRect{0.0f, 0.0f, 2.0f, 2.0f}, mid1x1, 1, 1);
    CHECK(mid1x1[0] == 100 && mid1x1[1] == 100 && mid1x1[2] == 150);

    const uint8_t px1[3] = {42, 137, 219};
    uint8_t out1[3] = {0, 0, 0};
    crop_and_resize_rgb(px1, 1, 1, CropRect{0.0f, 0.0f, 1.0f, 1.0f}, out1, 1, 1);
    CHECK(out1[0] == 42 && out1[1] == 137 && out1[2] == 219);

    std::vector<uint8_t> out8x8(8 * 8 * 3, 0);
    crop_and_resize_rgb(px1, 1, 1, CropRect{0.0f, 0.0f, 1.0f, 1.0f}, out8x8.data(), 8, 8);
    for (int i = 0; i < 64; ++i) {
        CHECK(out8x8[i * 3 + 0] == 42 && out8x8[i * 3 + 1] == 137 && out8x8[i * 3 + 2] == 219);
    }

    std::vector<uint8_t> grad8(8 * 8 * 3, 0);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            uint8_t* p = &grad8[(y * 8 + x) * 3];
            p[0] = static_cast<uint8_t>(x * 32);
            p[1] = static_cast<uint8_t>(y * 32);
            p[2] = 180;
        }
    }
    uint8_t center1[3] = {0, 0, 0};
    crop_and_resize_rgb(grad8.data(), 8, 8, CropRect{0.0f, 0.0f, 8.0f, 8.0f}, center1, 1, 1);
    CHECK(std::abs(static_cast<int>(center1[0]) - 112) <= 1);
    CHECK(std::abs(static_cast<int>(center1[1]) - 112) <= 1);
    CHECK(center1[2] == 180);

    std::vector<uint8_t> ramp4(4 * 4 * 3, 0);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            uint8_t* p = &ramp4[(y * 4 + x) * 3];
            p[0] = static_cast<uint8_t>(x * 80);
            p[1] = static_cast<uint8_t>(y * 80);
            p[2] = 64;
        }
    }
    std::vector<uint8_t> frac_out(2 * 2 * 3, 0);
    crop_and_resize_rgb(ramp4.data(), 4, 4, CropRect{0.5f, 0.5f, 2.0f, 2.0f}, frac_out.data(), 2, 2);
    CHECK(std::abs(static_cast<int>(frac_out[0]) - 40) <= 1 &&
          std::abs(static_cast<int>(frac_out[1]) - 40) <= 1 && frac_out[2] == 64);
    CHECK(std::abs(static_cast<int>(frac_out[3]) - 120) <= 1 &&
          std::abs(static_cast<int>(frac_out[4]) - 40) <= 1);
    CHECK(std::abs(static_cast<int>(frac_out[6]) - 40) <= 1 &&
          std::abs(static_cast<int>(frac_out[7]) - 120) <= 1);
    CHECK(std::abs(static_cast<int>(frac_out[9]) - 120) <= 1 &&
          std::abs(static_cast<int>(frac_out[10]) - 120) <= 1);

    std::vector<uint8_t> up16(16 * 16 * 3, 0);
    crop_and_resize_rgb(ramp4.data(), 4, 4, CropRect{0.0f, 0.0f, 4.0f, 4.0f}, up16.data(), 16, 16);
    for (int y = 0; y < 16; ++y) {
        for (int x = 1; x < 16; ++x) {
            CHECK(up16[(y * 16 + x) * 3 + 0] >= up16[(y * 16 + (x - 1)) * 3 + 0]);
        }
    }
    for (int y = 1; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            CHECK(up16[(y * 16 + x) * 3 + 1] >= up16[((y - 1) * 16 + x) * 3 + 1]);
        }
    }
    CHECK(up16[0] == 0 && up16[(15 * 16 + 15) * 3 + 0] == 240);

    std::vector<uint8_t> down4(4 * 4 * 3, 0);
    crop_and_resize_rgb(up16.data(), 16, 16, CropRect{0.0f, 0.0f, 16.0f, 16.0f}, down4.data(), 4, 4);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            const uint8_t* orig = &ramp4[(y * 4 + x) * 3];
            const uint8_t* rt = &down4[(y * 4 + x) * 3];
            const int tol = (x == 0 || x == 3 || y == 0 || y == 3) ? 6 : 2;
            CHECK(std::abs(static_cast<int>(rt[0]) - static_cast<int>(orig[0])) <= tol);
            CHECK(std::abs(static_cast<int>(rt[1]) - static_cast<int>(orig[1])) <= tol);
            CHECK(rt[2] == 64);
        }
    }

    std::vector<uint8_t> grad16(16 * 16 * 3, 0);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            uint8_t* p = &grad16[(y * 16 + x) * 3];
            p[0] = static_cast<uint8_t>(x * 16);
            p[1] = static_cast<uint8_t>(y * 16);
            p[2] = 99;
        }
    }
    crop_and_resize_rgb(grad16.data(), 16, 16, CropRect{0.0f, 0.0f, 16.0f, 16.0f}, down4.data(), 4, 4);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            const int exp_r = 64 * x + 24;
            const int exp_g = 64 * y + 24;
            const uint8_t* p = &down4[(y * 4 + x) * 3];
            CHECK(std::abs(static_cast<int>(p[0]) - exp_r) <= 1);
            CHECK(std::abs(static_cast<int>(p[1]) - exp_g) <= 1);
            CHECK(p[2] == 99);
        }
    }
}

// The fast paths of crop_and_resize_rgb give exactly the bytes of the plain bilinear formula
void test_crop_fast_paths() {
    constexpr int kSw = 37, kSh = 23;
    std::vector<uint8_t> src(kSw * kSh * 3); // exact size, so that ASan sees any read past the end
    for (size_t i = 0; i < src.size(); ++i) src[i] = i % 5 == 0 ? 255 : static_cast<uint8_t>(i * 73 + i / 111 * 29);
    const auto tap = [](float start, float size, int out, int out_size, int in_size) {
        const float at = std::clamp(start + (static_cast<float>(out) + 0.5f) * (size / static_cast<float>(out_size)) - 0.5f, 0.0f,
                                    static_cast<float>(in_size - 1));
        const int a = static_cast<int>(at);
        return std::array<int, 3>{a, std::min(a + 1, in_size - 1), static_cast<int>((at - static_cast<float>(a)) * 256.0f + 0.5f)};
    };
    for (const CropRect& crop : {CropRect{0.0f, 0.0f, 37.0f, 23.0f}, CropRect{7.3f, 2.6f, 29.7f, 20.4f}, CropRect{3.0f, 4.0f, 5.5f, 3.1f}}) {
        for (const auto& [dw, dh] : {std::pair{37, 22}, {24, 15}, {90, 61}, {6, 5}, {1, 1}}) {
            std::vector<uint8_t> out(static_cast<size_t>(dw * dh * 3));
            crop_and_resize_rgb(src.data(), kSw, kSh, crop, out.data(), dw, dh);
            for (int i = 0; i < dw * dh * 3; ++i) {
                const auto [x0, x1, fx] = tap(crop.x, crop.w, i / 3 % dw, dw, kSw);
                const auto [y0, y1, fy] = tap(crop.y, crop.h, i / 3 / dw, dh, kSh);
                const auto at = [&, c = i % 3](int x, int y) { return int{src[static_cast<size_t>((y * kSw + x) * 3 + c)]}; };
                const int top = at(x0, y0) * (256 - fx) + at(x1, y0) * fx, bottom = at(x0, y1) * (256 - fx) + at(x1, y1) * fx;
                CHECK(out[static_cast<size_t>(i)] == (top * (256 - fy) + bottom * fy + 32768) >> 16);
            }
        }
    }
}

// thread_local BilinearTapX buffer across repeated & changing dst_w
void test_crop_to_changing_widths() {
    const int src_w = 64;
    const int src_h = 36;
    std::vector<uint8_t> src(static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3);
    for (int y = 0; y < src_h; ++y) {
        for (int x = 0; x < src_w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(src_w) + static_cast<size_t>(x)) * 3;
            src[idx + 0] = static_cast<uint8_t>(x * 4);
            src[idx + 1] = static_cast<uint8_t>(y * 7);
            src[idx + 2] = 128;
        }
    }
    const int widths[] = {32, 96, 96, 48, 128, 32};
    for (int dw : widths) {
        const int dh = 24;
        std::vector<uint8_t> dst(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3, 0);
        CropRect crop{8.0f, 4.0f, 48.0f, 28.0f};
        crop_and_resize_rgb(src.data(), src_w, src_h, crop, dst.data(), dw, dh);
        CHECK(dst[0] < dst[(static_cast<size_t>(dw) - 1) * 3]);
        for (int ox = 0; ox < dw; ++ox) {
            CHECK(dst[static_cast<size_t>(ox) * 3 + 2] == 128);
        }
    }
}

// The row cache must not change a single output byte versus blending four pixels directly.
void test_resize_matches_reference() {
    constexpr int kW = 97, kH = 61;
    std::vector<uint8_t> src(static_cast<size_t>(kW * kH * 3));
    uint32_t seed = 1;
    for (uint8_t& v : src) {
        seed = seed * 1664525u + 1013904223u;
        v = static_cast<uint8_t>(seed >> 24);
    }
    const CropRect crops[] = {{0, 0, kW, kH}, {10.3f, 7.7f, 41.9f, 26.2f}, {60.5f, 40.25f, 36.5f, 20.75f}, {3, 5, 1, 1}};
    const int sizes[][2] = {{97, 61}, {200, 130}, {40, 22}, {7, 90}, {1, 1}};
    for (const CropRect& crop : crops) {
        for (const auto& [dw, dh] : sizes) {
            std::vector<uint8_t> out(static_cast<size_t>(dw * dh * 3));
            crop_and_resize_rgb(src.data(), kW, kH, crop, out.data(), dw, dh);
            const auto tap = [](float origin, float scale, int i, int n) {
                const float s = std::clamp(origin + (static_cast<float>(i) + 0.5f) * scale - 0.5f, 0.0f, static_cast<float>(n - 1));
                const int lo = static_cast<int>(s);
                return std::array<int, 3>{lo, std::min(lo + 1, n - 1), static_cast<int>((s - static_cast<float>(lo)) * 256.0f + 0.5f)};
            };
            for (int y = 0; y < dh; ++y) {
                const auto [y0, y1, fy] = tap(crop.y, crop.h / static_cast<float>(dh), y, kH);
                for (int x = 0; x < dw; ++x) {
                    const auto [x0, x1, fx] = tap(crop.x, crop.w / static_cast<float>(dw), x, kW);
                    for (int c = 0; c < 3; ++c) {
                        const auto px = [&](int sx, int sy) { return int{src[static_cast<size_t>((sy * kW + sx) * 3 + c)]}; };
                        const int want = (px(x0, y0) * (256 - fx) * (256 - fy) + px(x1, y0) * fx * (256 - fy) +
                                          px(x0, y1) * (256 - fx) * fy + px(x1, y1) * fx * fy + 32768) >> 16;
                        CHECK(out[static_cast<size_t>((y * dw + x) * 3 + c)] == want);
                    }
                }
            }
        }
    }
}

// The person must not smear into the blurred background, on either side, when the mask is coarser than the blur.
void test_blur_leaves_out_the_person_on_both_sides() {
    constexpr int kW = 320, kH = 48, kMaskW = 32;
    PersonMask mask{kMaskW, 1, std::vector<uint8_t>(kMaskW, 0)};
    std::fill(mask.data.begin() + 9, mask.data.begin() + 23, uint8_t{255});
    std::vector<uint8_t> src(static_cast<size_t>(kW * kH * 3)), dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) src[i] = mask.data[i / 3 % kW / (kW / kMaskW)] != 0 ? 0 : 200;
    BackgroundStyle style;
    style.kind = BackgroundKind::Blur;
    BackgroundPainter(style).paint(src.data(), kW, kH, mask, dst.data());
    for (size_t i = 0; i < dst.size(); ++i) {
        const size_t x = i / 3 % kW;
        if (x < 85 || x >= 235) CHECK(dst[i] >= 198);
    }
}

// A pixel depends only on its neighbours, so cutting off the first column and row must not change the rest.
// This catches mistakes where one block of pixels ends and the next begins.
void test_sharpen_does_not_depend_on_position() {
    constexpr size_t kW = 200, kH = 9;
    std::vector<uint8_t> src(kW * kH * 3), cut;
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 37 + i / 600 * 91) ^ (i >> 5));
    for (size_t i = kW * 3; i < src.size(); ++i) {
        if (i % (kW * 3) >= 3) cut.push_back(src[i]);
    }
    std::vector<uint8_t> whole(src.size()), part(cut.size());
    sharpen_rgb(src.data(), kW, kH, 0.8f, whole.data());
    sharpen_rgb(cut.data(), kW - 1, kH - 1, 0.8f, part.data());
    CHECK(whole != src);
    for (size_t y = 1; y < kH - 1; ++y) {
        for (size_t i = 3; i < (kW - 1) * 3; ++i) CHECK(part[y * (kW - 1) * 3 + i] == whole[((y + 1) * kW + 1) * 3 + i]);
    }
}

} // namespace

int main() {
    test_crop_stays_inside();
    test_crop_with_bad_input();
    test_bilinear_crop();
    test_crop_fast_paths();
    test_crop_to_changing_widths();
    test_resize_matches_reference();
    test_blur_leaves_out_the_person_on_both_sides();
    test_sharpen_does_not_depend_on_position();

    std::cout << "All image tests passed!\n";
    return 0;
}
