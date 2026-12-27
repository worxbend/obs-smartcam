#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// Shared by the face and hand detectors. A box has float members x1, y1, x2 and y2.
namespace ofe {

// Intersection over union. `extra` is added to every width and height.
template <typename Box>
float box_iou(const Box& a, const Box& b, double extra) {
    const double xx1 = std::max(static_cast<double>(a.x1), static_cast<double>(b.x1));
    const double yy1 = std::max(static_cast<double>(a.y1), static_cast<double>(b.y1));
    const double xx2 = std::min(static_cast<double>(a.x2), static_cast<double>(b.x2));
    const double yy2 = std::min(static_cast<double>(a.y2), static_cast<double>(b.y2));
    const double w = xx2 - xx1 + extra;
    const double h = yy2 - yy1 + extra;
    if (!(w > 0.0) || !(h > 0.0)) {
        return 0.0f;
    }
    const double inter = w * h;
    const auto area = [extra](const Box& box) {
        return std::max(0.0, static_cast<double>(box.x2) - static_cast<double>(box.x1) + extra) *
               std::max(0.0, static_cast<double>(box.y2) - static_cast<double>(box.y1) + extra);
    };
    const double denom = area(a) + area(b) - inter;
    if (!std::isfinite(inter) || !std::isfinite(denom) || !(denom > 0.0)) {
        return 0.0f;
    }
    return static_cast<float>(inter / denom);
}

// The two models were tuned with different rules: face boxes are in pixels and include their last one,
// palm boxes are fractions of the picture. Do not unify the 1, or the > and >=.
template <typename Box>
bool faces_overlap(const Box& a, const Box& b, float threshold) {
    return box_iou(a, b, 1.0) > threshold;
}
template <typename Box>
bool palms_overlap(const Box& a, const Box& b) {
    return box_iou(a, b, 0.0) >= 0.45f;
}

// Non-maximum suppression: keeps up to `max_count` boxes, each only if it does not overlap one kept before.
// `boxes` must be sorted, best first.
template <typename Box, typename OverlapFn>
std::vector<Box> keep_separate_boxes(const std::vector<Box>& boxes, size_t max_count, OverlapFn&& overlap) {
    std::vector<Box> kept;
    kept.reserve(std::min({boxes.size(), max_count, size_t{32}}));
    for (const Box& box : boxes) {
        if (kept.size() >= max_count) break;
        if (std::none_of(kept.begin(), kept.end(), [&](const Box& k) { return overlap(box, k); })) {
            kept.push_back(box);
        }
    }
    return kept;
}

struct FittedSize {
    int width;
    int height;
    float scale;
};

// Scales a picture so that its longer side becomes `target`.
inline FittedSize fit_long_side(int width, int height, int target) {
    if (width > height) {
        const float scale = static_cast<float>(target) / static_cast<float>(width);
        return {target, std::max(1, static_cast<int>(height * scale)), scale};
    }
    const float scale = static_cast<float>(target) / static_cast<float>(height);
    return {std::max(1, static_cast<int>(width * scale)), target, scale};
}

} // namespace ofe
