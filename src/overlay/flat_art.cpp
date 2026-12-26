#include "overlay/flat_art.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>

namespace ofe {

namespace {

// Adds one polygon edge to a signed-area buffer. A running sum along each row then gives the exact
// coverage of every pixel. `stride` is the row width plus two.
// `touched` collects the first and last changed column of each row.
void add_edge(std::vector<float>& acc, std::vector<std::pair<int, int>>& touched, int bw, int bh, ArtPoint a, ArtPoint b) {
    if (a.y == b.y) return;
    const double dir = a.y < b.y ? 1.0 : -1.0;
    if (a.y > b.y) std::swap(a, b);
    if (b.y <= 0.0 || a.y >= bh) return;
    const double slope = (b.x - a.x) / (b.y - a.y);
    double x = a.x + (a.y < 0.0 ? -a.y * slope : 0.0);
    const double y0 = std::max(0.0, a.y), y1 = std::min(static_cast<double>(bh), b.y);
    const size_t stride = static_cast<size_t>(bw) + 2;
    for (int y = static_cast<int>(y0); y < bh && y < y1; ++y) {
        const double dy = std::min(y + 1.0, y1) - std::max(static_cast<double>(y), y0);
        const double next = x + slope * dy;
        const double d = dy * dir;
        const double xa = std::clamp(std::min(x, next), 0.0, static_cast<double>(bw));
        const double xb = std::clamp(std::max(x, next), 0.0, static_cast<double>(bw));
        x = next;
        float* row = acc.data() + static_cast<size_t>(y) * stride;
        const int first = static_cast<int>(xa), last = static_cast<int>(std::ceil(xb));
        auto& [row_first, row_last] = touched[static_cast<size_t>(y)];
        row_first = std::min(row_first, first);
        row_last = std::max(row_last, std::max(first + 1, last));
        const auto add = [&](int i, double v) { row[i] += static_cast<float>(v); };
        if (last <= first + 1) {
            const double mid = 0.5 * (xa + xb) - first;
            add(first, d - d * mid);
            add(first + 1, d * mid);
            continue;
        }
        const double s = 1.0 / (xb - xa), fa = xa - first, fb = xb - last + 1.0;
        const double head = 0.5 * s * (1.0 - fa) * (1.0 - fa), tail = 0.5 * s * fb * fb;
        add(first, d * head);
        if (last == first + 2) {
            add(first + 1, d * (1.0 - head - tail));
        } else {
            const double second = s * (1.5 - fa);
            add(first + 1, d * (second - head));
            for (int i = first + 2; i < last - 1; ++i) add(i, d * s);
            add(last - 1, d * (1.0 - second - (last - first - 3) * s - tail));
        }
        add(last, d * tail);
    }
}

struct Canvas {
    uint8_t* rgb;
    int width, height;
    double scale, ox, oy;
};

// Extent of a set of points in the picture, and the pixels it touches.
struct Bounds {
    double lx = 1e9, ly = 1e9, hx = -1e9, hy = -1e9;

    void add(const Canvas& c, const std::vector<ArtPoint>& points) {
        for (const ArtPoint& p : points) {
            lx = std::min(lx, c.ox + p.x * c.scale);
            hx = std::max(hx, c.ox + p.x * c.scale);
            ly = std::min(ly, c.oy + p.y * c.scale);
            hy = std::max(hy, c.oy + p.y * c.scale);
        }
    }
    struct Pixels {
        int x0, y0, x1, y1; // x1 and y1 are one past the last
        bool empty() const { return x1 <= x0 || y1 <= y0; }
    };
    Pixels pixels(const Canvas& c) const {
        const auto clip = [](double v, int max) { return static_cast<int>(std::clamp(v, 0.0, static_cast<double>(max))); };
        return {clip(std::floor(lx), c.width), clip(std::floor(ly), c.height), clip(std::ceil(hx), c.width), clip(std::ceil(hy), c.height)};
    }
};

struct Scratch {
    std::vector<float> acc; // all zero between shapes
    std::vector<std::pair<int, int>> touched;
};

// First column from `x` to `last` whose value is not zero, or last + 1. Checking blocks of 16 first lets
// the compiler use vector instructions; full-screen shapes have rows that are almost entirely zero.
int next_change(const float* row, int x, int last) {
    constexpr int kBlock = 16;
    for (; last - x >= kBlock; x += kBlock) {
        std::array<uint32_t, kBlock> bits;
        std::memcpy(bits.data(), row + x, sizeof(bits));
        uint32_t any = 0;
        for (const uint32_t b : bits) any |= b;
        if (any != 0) break;
    }
    while (x <= last && row[x] == 0.0f) ++x;
    return x;
}

// Mixes one color into `count` pixels. Four pixels at a time let the compiler use vector instructions.
void blend_span(uint8_t* px, int count, const float (&color)[4], float a) {
    const auto mix = [a](uint8_t old, float to) {
        return static_cast<uint8_t>(static_cast<float>(old) + (to - static_cast<float>(old)) * a + 0.5f);
    };
    if (count >= 8) {
        float colors[12];
        for (size_t i = 0; i < 12; ++i) colors[i] = color[i % 3];
        for (; count >= 4; count -= 4, px += 12) {
            for (size_t i = 0; i < 12; ++i) px[i] = mix(px[i], colors[i]);
        }
    }
    for (; count > 0; --count, px += 3) {
        for (size_t c = 0; c < 3; ++c) px[c] = mix(px[c], color[c]);
    }
}

void fill_shape(const Canvas& canvas, const ArtShape& s, Scratch& scratch) {
    const auto& [rgb, width, height, scale, ox, oy] = canvas;
    auto& [acc, touched] = scratch;
    if (s.points.size() < 3 || ((s.argb | s.bottom) >> 24) == 0) return;
    Bounds bounds;
    bounds.add(canvas, s.points);
    const Bounds::Pixels box = bounds.pixels(canvas);
    if (box.empty()) return;
    const int x0 = box.x0, y0 = box.y0, bw = box.x1 - x0, bh = box.y1 - y0;

    const size_t stride = static_cast<size_t>(bw) + 2;
    if (acc.size() < stride * static_cast<size_t>(bh)) acc.resize(stride * static_cast<size_t>(bh), 0.0f);
    touched.assign(static_cast<size_t>(bh), {bw + 1, 0});
    const auto local = [&](const ArtPoint& p) { return ArtPoint{ox + p.x * scale - x0, oy + p.y * scale - y0}; };
    for (size_t i = 0; i < s.points.size(); ++i) {
        add_edge(acc, touched, bw, bh, local(s.points[i]), local(s.points[(i + 1) % s.points.size()]));
    }
    for (int y = 0; y < bh; ++y) {
        const auto [first, last] = touched[static_cast<size_t>(y)];
        if (first > last) continue;
        const float down = s.bottom == s.argb ? 0.0f : static_cast<float>(std::clamp((y0 + y + 0.5 - bounds.ly) / (bounds.hy - bounds.ly), 0.0, 1.0));
        float color[4]; // R, G, B, A
        for (int c = 0; c < 4; ++c) {
            const int shift = c == 3 ? 24 : 16 - 8 * c;
            const float a = static_cast<float>((s.argb >> shift) & 255u), b = static_cast<float>((s.bottom >> shift) & 255u);
            color[c] = a + (b - a) * down;
        }
        float* row = acc.data() + static_cast<size_t>(y) * stride;
        uint8_t* px = rgb + (static_cast<size_t>(y0 + y) * static_cast<size_t>(width) + static_cast<size_t>(x0 + first)) * 3;
        float sum = 0.0f;
        for (int x = first; x <= last;) {
            sum += row[x];
            row[x] = 0.0f;
            // Coverage only changes at edges, so everything up to the next one is blended together.
            const int end = next_change(row, x + 1, last);
            const int count = std::min(end, bw) - x;
            const float a = std::min(1.0f, std::abs(sum)) * color[3] / 255.0f;
            if (count > 0 && a >= 0.002f) blend_span(px, count, color, a);
            px += static_cast<ptrdiff_t>(end - x) * 3;
            x = end;
        }
    }
}

} // namespace

double art_noise(uint32_t slot, uint32_t item, uint32_t channel) {
    uint32_t h = slot * 0x9E3779B1u ^ (item + 1u) * 0x85EBCA77u ^ (channel + 1u) * 0xC2B2AE3Du;
    h = (h ^ (h >> 15)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h ^= h >> 16;
    return static_cast<double>(h) / 4294967296.0;
}

void fill_shapes(uint8_t* rgb, int width, int height, const ArtShapes& shapes, double scale, double ox, double oy) {
    const Canvas canvas{rgb, width, height, scale, ox, oy};
    thread_local Scratch scratch; // up to 8 MB for a full HD frame, so not cleared again for every call
    std::vector<uint8_t> before;
    for (size_t i = 0; i < shapes.size();) {
        size_t end = i + 1;
        while (shapes[i].group != 0 && end < shapes.size() && shapes[end].group == shapes[i].group) ++end;
        const double opacity = shapes[i].opacity;
        if (opacity >= 1.0) {
            for (; i < end; ++i) fill_shape(canvas, shapes[i], scratch);
            continue;
        }
        // Draw the group solid, then mix with what was there before.
        Bounds bounds;
        for (size_t k = i; k < end; ++k) bounds.add(canvas, shapes[k].points);
        const auto [x0, y0, x1, y1] = bounds.pixels(canvas);
        if (x1 <= x0 || y1 <= y0 || opacity <= 0.0) {
            i = end;
            continue;
        }
        const size_t row = static_cast<size_t>(x1 - x0) * 3;
        const auto line = [&](int y) { return rgb + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x0)) * 3; };
        before.clear();
        for (int y = y0; y < y1; ++y) before.insert(before.end(), line(y), line(y) + row);
        for (; i < end; ++i) fill_shape(canvas, shapes[i], scratch);
        const uint8_t* old = before.data();
        for (int y = y0; y < y1; ++y) {
            uint8_t* px = line(y);
            for (size_t k = 0; k < row; ++k, ++old) px[k] = static_cast<uint8_t>(*old + (px[k] - *old) * opacity + 0.5);
        }
    }
}

} // namespace ofe
