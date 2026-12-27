#include "features/background.hpp"

#include "features/image_resize.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <span>
#include <utility>

namespace ofe {
namespace {

struct Tap {
    size_t a, b; // neighbouring samples
    int f;       // weight of b, 0..256
};

Tap tap_at(int out, int out_size, int in_size) {
    const float at = std::clamp((static_cast<float>(out) + 0.5f) * static_cast<float>(in_size) / static_cast<float>(out_size) - 0.5f,
                                0.0f, static_cast<float>(in_size - 1));
    const int a = static_cast<int>(at);
    return {static_cast<size_t>(a), static_cast<size_t>(std::min(a + 1, in_size - 1)),
            static_cast<int>((at - static_cast<float>(a)) * 256.0f + 0.5f)};
}

bool usable(const PersonMask& m) {
    return m.width > 0 && m.height > 0 &&
           m.data.size() >= static_cast<size_t>(m.width) * static_cast<size_t>(m.height);
}

size_t rgb_bytes(int width, int height) {
    return static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
}

void fill_color(const std::array<uint8_t, 3>& color, std::span<uint8_t> rgb) {
    for (size_t i = 0; i + 2 < rgb.size(); i += 3) std::copy_n(color.data(), 3, &rgb[i]);
}

// The mask sample below the middle of blur cell `cell`.
int mask_at_cell(int cell, int cells, int mask_size) { return (2 * cell + 1) * mask_size / (2 * cells); }

constexpr int kBlurCell = 8;
constexpr size_t kChannels = 4; // red, green, blue, weight

// Box blur along one axis: `count` cells, `step` floats apart, repeated for `lines` lines.
void box_blur(const std::vector<float>& in, std::vector<float>& out, int count, size_t step, int lines, size_t line_step, int radius) {
    const auto cells = static_cast<float>(2 * radius + 1);
    for (int line = 0; line < lines; ++line) {
        const size_t base = static_cast<size_t>(line) * line_step;
        const auto at = [&](int i) { return &in[base + static_cast<size_t>(std::clamp(i, 0, count - 1)) * step]; };
        std::array<float, kChannels> sum{};
        for (int i = -radius; i <= radius; ++i) {
            const float* cell = at(i);
            for (size_t c = 0; c < kChannels; ++c) sum[c] += cell[c];
        }
        for (int i = 0; i < count; ++i) {
            const float* next = at(i + radius + 1);
            const float* old = at(i - radius);
            float* cell = &out[base + static_cast<size_t>(i) * step];
            for (size_t c = 0; c < kChannels; ++c) {
                cell[c] = sum[c] / cells;
                sum[c] += next[c] - old[c];
            }
        }
    }
}

} // namespace

bool parse_background(const std::string& text, BackgroundStyle& out, std::string& err) {
    BackgroundStyle style;
    if (text == "blur") {
        style.kind = BackgroundKind::Blur;
    } else if (text.starts_with('#')) {
        if (text.size() != 7 || !std::all_of(text.begin() + 1, text.end(), [](unsigned char c) { return std::isxdigit(c) != 0; })) {
            err = "Invalid --background color (expected #rrggbb): '" + text + "'";
            return false;
        }
        for (size_t i = 0; i < 3; ++i) {
            style.color[i] = static_cast<uint8_t>(std::stoi(text.substr(1 + i * 2, 2), nullptr, 16));
        }
    } else if (text.find_first_of("./") != std::string::npos) {
        style.kind = BackgroundKind::Image;
        style.image_path = text;
    } else if (text != "green") {
        err = "Invalid --background (expected green, blur, #rrggbb or a JPEG file): '" + text + "'";
        return false;
    }
    out = std::move(style);
    return true;
}

void BackgroundPainter::set_image(std::vector<uint8_t> rgb, int width, int height) {
    if (width <= 0 || height <= 0 || rgb.size() < rgb_bytes(width, height)) return;
    image_ = std::move(rgb);
    image_w_ = width;
    image_h_ = height;
    backdrop_w_ = 0;
}

void BackgroundPainter::prepare_image(int width, int height) {
    if (backdrop_w_ == width && backdrop_h_ == height) return;
    // Fill the frame, cutting off what does not fit.
    const float scale = std::min(static_cast<float>(image_w_) / static_cast<float>(width),
                                 static_cast<float>(image_h_) / static_cast<float>(height));
    CropRect crop;
    crop.w = static_cast<float>(width) * scale;
    crop.h = static_cast<float>(height) * scale;
    crop.x = (static_cast<float>(image_w_) - crop.w) / 2.0f;
    crop.y = (static_cast<float>(image_h_) - crop.h) / 2.0f;
    backdrop_.resize(rgb_bytes(width, height));
    crop_and_resize_rgb(image_.data(), image_w_, image_h_, crop, backdrop_.data(), width, height);
    backdrop_w_ = width;
    backdrop_h_ = height;
}

void BackgroundPainter::prepare_blur(const uint8_t* src, int width, int height, const PersonMask& mask) {
    // Average the background in small cells, leaving out the person so that they do not smear into it.
    const int sw = (width + kBlurCell - 1) / kBlurCell, sh = (height + kBlurCell - 1) / kBlurCell;
    const size_t row = static_cast<size_t>(sw) * kChannels;
    small_.assign(row * static_cast<size_t>(sh), 0.0f);
    small_tmp_.resize(small_.size());
    for (int y = 0; y < sh; ++y) {
        const int my = mask_at_cell(y, sh, mask.height);
        for (int x = 0; x < sw; ++x) {
            const int mx = mask_at_cell(x, sw, mask.width);
            const uint8_t person = mask.data[static_cast<size_t>(my) * static_cast<size_t>(mask.width) + static_cast<size_t>(mx)];
            const float weight = static_cast<float>(255 - person) / 255.0f + 1e-4f;
            int sum[3] = {}, n = 0;
            for (int py = y * kBlurCell; py < std::min((y + 1) * kBlurCell, height); py += 2) {
                for (int px = x * kBlurCell; px < std::min((x + 1) * kBlurCell, width); px += 2, ++n) {
                    const uint8_t* p = src + (static_cast<size_t>(py) * static_cast<size_t>(width) + static_cast<size_t>(px)) * 3;
                    for (int c = 0; c < 3; ++c) sum[c] += p[c];
                }
            }
            float* cell = &small_[static_cast<size_t>(y) * row + static_cast<size_t>(x) * kChannels];
            for (int c = 0; c < 3; ++c) cell[c] = weight * static_cast<float>(sum[c]) / static_cast<float>(n);
            cell[3] = weight;
        }
    }
    const int radius = std::max(1, sh / 30);
    for (int pass = 0; pass < 3; ++pass) { // three box blurs look like a smooth Gaussian one
        box_blur(small_, small_tmp_, sw, kChannels, sh, row, radius);
        box_blur(small_tmp_, small_, sh, row, sw, kChannels, radius);
    }
    small_rgb_.resize(rgb_bytes(sw, sh));
    for (size_t i = 0; i < small_rgb_.size() / 3; ++i) {
        const float* cell = &small_[i * kChannels];
        for (size_t c = 0; c < 3; ++c) {
            small_rgb_[i * 3 + c] = static_cast<uint8_t>(std::clamp(cell[c] / std::max(cell[3], 1e-5f) + 0.5f, 0.0f, 255.0f));
        }
    }
    backdrop_.resize(rgb_bytes(width, height));
    CropRect all;
    all.x = all.y = 0.0f;
    all.w = static_cast<float>(sw);
    all.h = static_cast<float>(sh);
    crop_and_resize_rgb(small_rgb_.data(), sw, sh, all, backdrop_.data(), width, height);
}

void BackgroundPainter::paint(const uint8_t* src, int width, int height, const PersonMask& mask, uint8_t* dst) {
    if (!usable(mask)) {
        paint_empty(width, height, dst);
        return;
    }
    const bool plain = style_.kind == BackgroundKind::Color || (style_.kind == BackgroundKind::Image && image_.empty());
    if (style_.kind == BackgroundKind::Blur) {
        prepare_blur(src, width, height, mask);
    } else if (!plain) {
        prepare_image(width, height);
    }

    std::vector<uint8_t> plain_row;
    if (plain) {
        plain_row.resize(rgb_bytes(width, 1));
        fill_color(style_.color, plain_row);
    }
    const auto mask_w = static_cast<size_t>(mask.width);
    std::vector<Tap> taps(static_cast<size_t>(width));
    std::vector<int> first_x(mask_w, width); // first output column that starts at or after a mask column
    for (int x = width - 1; x >= 0; --x) {
        const Tap& tap = taps[static_cast<size_t>(x)] = tap_at(x, width, mask.width);
        first_x[tap.a] = x;
    }
    for (size_t i = mask_w - 1; i > 0; --i) first_x[i - 1] = std::min(first_x[i - 1], first_x[i]);

    for (int y = 0; y < height; ++y) {
        const Tap v = tap_at(y, height, mask.height);
        const uint8_t* top = &mask.data[v.a * mask_w];
        const uint8_t* bottom = &mask.data[v.b * mask_w];
        const size_t start = static_cast<size_t>(y) * static_cast<size_t>(width) * 3;
        const uint8_t* s = src + start;
        const uint8_t* b = plain ? plain_row.data() : backdrop_.data() + start;
        uint8_t* d = dst + start;
        for (int x = 0; x < width;) {
            const Tap& h = taps[static_cast<size_t>(x)];
            const uint8_t level = top[h.a];
            const auto same = [&](size_t i) { return top[i] == level && bottom[i] == level; };
            if ((level == 0 || level == 255) && same(h.a) && same(h.b)) {
                // Most of the picture is only person or only background: copy it up to the next change.
                size_t last = h.b;
                while (last + 1 < mask_w && same(last + 1)) ++last;
                const int end = last + 1 == mask_w ? width : first_x[last];
                const size_t at = static_cast<size_t>(x) * 3;
                std::copy_n((level == 0 ? b : s) + at, static_cast<size_t>(end - x) * 3, d + at);
                x = end;
                continue;
            }
            const int upper = top[h.a] * (256 - h.f) + top[h.b] * h.f;
            const int lower = bottom[h.a] * (256 - h.f) + bottom[h.b] * h.f;
            const int mixed = (upper * (256 - v.f) + lower * v.f) >> 8; // 0..65280
            const auto a = static_cast<uint32_t>(mixed + (mixed >> 8));  // 0..65535
            for (size_t i = static_cast<size_t>(x) * 3, end = i + 3; i < end; ++i) {
                d[i] = static_cast<uint8_t>((s[i] * a + b[i] * (65535 - a) + 32768) >> 16);
            }
            ++x;
        }
    }
}

void BackgroundPainter::paint_empty(int width, int height, uint8_t* dst) {
    const size_t bytes = rgb_bytes(width, height);
    if (style_.kind == BackgroundKind::Image && !image_.empty()) {
        prepare_image(width, height);
        std::copy_n(backdrop_.data(), bytes, dst);
        return;
    }
    fill_color(style_.color, {dst, bytes});
}

} // namespace ofe
