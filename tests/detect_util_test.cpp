#include "vision/detect_util.hpp"
#include "test_macros.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace ofe;

namespace {

struct Box {
    float x1, y1, x2, y2;
};

} // namespace

int main() {
    // Faces count the last pixel as part of the box, palms do not.
    {
        const Box a{0, 0, 9, 9}, b{0, 0, 9, 4};
        CHECK(box_iou(a, b, 1.0) == 0.5f);                                   // 50 / 100
        CHECK(box_iou(a, b, 0.0) == static_cast<float>(36.0 / 81.0));
        const Box beside{10, 0, 19, 9}, touching{9, 0, 18, 9};
        CHECK(box_iou(a, beside, 1.0) == 0.0f && box_iou(a, touching, 1.0) > 0.0f);
        CHECK(box_iou(a, touching, 0.0) == 0.0f);
        const Box point{3, 3, 3, 3};
        CHECK(box_iou(point, point, 1.0) == 1.0f && box_iou(point, point, 0.0) == 0.0f);
        const float inf = std::numeric_limits<float>::infinity();
        CHECK(box_iou(a, Box{0, 0, inf, inf}, 1.0) == 0.0f);
        CHECK(box_iou(Box{-inf, 0, inf, 9}, Box{-inf, 0, inf, 9}, 0.0) == 0.0f);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        CHECK(box_iou(Box{nan, nan, nan, nan}, a, 0.0) == 0.0f);
    }

    // Exactly at the threshold, faces are two but palms are one.
    {
        const Box a{0, 0, 9, 9}, b{0, 0, 9, 4};
        CHECK(!faces_overlap(a, b, 0.5f));
        CHECK(faces_overlap(a, b, std::nextafter(0.5f, 0.0f)));
        const Box wide{0, 0, 20, 1}, at_limit{0, 0, 9, 1}, below{0, 0, 8.99f, 1};
        CHECK(box_iou(wide, at_limit, 0.0) == 0.45f);
        CHECK(palms_overlap(wide, at_limit) && !palms_overlap(wide, below));
    }

    // The best box of each group stays, up to the limit.
    {
        const std::vector<Box> boxes{{0, 0, 10, 10}, {1, 0, 11, 10}, {50, 0, 60, 10}, {90, 0, 100, 10}, {51, 0, 61, 10}};
        const auto overlap = [](const Box& a, const Box& b) { return palms_overlap(a, b); };
        const auto all = keep_separate_boxes(boxes, boxes.size(), overlap);
        CHECK(all.size() == 3 && all[0].x1 == 0 && all[1].x1 == 50 && all[2].x1 == 90);
        const auto two = keep_separate_boxes(boxes, 2, overlap);
        CHECK(two.size() == 2 && two[0].x1 == 0 && two[1].x1 == 50);
        CHECK(keep_separate_boxes(boxes, 0, overlap).empty());
        CHECK(keep_separate_boxes(std::vector<Box>{}, 2, overlap).empty());
    }

    {
        const FittedSize landscape = fit_long_side(1280, 720, 480);
        CHECK(landscape.width == 480 && landscape.height == 270 && landscape.scale == 0.375f);
        const FittedSize portrait = fit_long_side(720, 1280, 192);
        CHECK(portrait.width == 108 && portrait.height == 192);
        const FittedSize square = fit_long_side(96, 96, 192);
        CHECK(square.width == 192 && square.height == 192 && square.scale == 2.0f);
        const FittedSize thin = fit_long_side(5000, 9, 192);
        CHECK(thin.width == 192 && thin.height == 1); // never empty
    }

    std::cout << "All detector helper tests passed!\n";
    return 0;
}
