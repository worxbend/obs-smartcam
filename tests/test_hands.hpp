#pragma once

#include "features/vision_types.hpp"

namespace ofe {

// Helper to construct a realistic synthetic hand centered at (cx, cy) with palm size ~100px.
inline HandLandmarks make_base_hand(float cx, float cy) {
    HandLandmarks h{};
    h.palm_score = 0.95f;
    h.landmark_score = 0.95f;
    h.cx = cx;
    h.cy = cy;
    h.size = 180.0f;
    h.points[0] = {cx, cy + 50.0f, 0.0f}; // wrist
    // MCPs
    h.points[5] = {cx - 28.0f, cy - 45.0f, 0.0f};
    h.points[9] = {cx - 6.0f, cy - 50.0f, 0.0f};
    h.points[13] = {cx + 16.0f, cy - 45.0f, 0.0f};
    h.points[17] = {cx + 36.0f, cy - 34.0f, 0.0f};
    // Default curled fingers
    for (int f = 0; f < 4; ++f) {
        const int mcp = 5 + f * 4;
        const float mx = h.points[mcp].x;
        const float my = h.points[mcp].y;
        h.points[mcp + 1] = {mx, my - 18.0f, 0.0f};
        h.points[mcp + 2] = {mx, my + 5.0f, 0.0f};
        h.points[mcp + 3] = {mx, my + 24.0f, 0.0f};
    }
    // Neutral thumb
    h.points[1] = {cx - 26.0f, cy + 28.0f, 0.0f};
    h.points[2] = {cx - 42.0f, cy + 4.0f, 0.0f};
    h.points[3] = {cx - 48.0f, cy - 12.0f, 0.0f};
    h.points[4] = {cx - 40.0f, cy - 16.0f, 0.0f};
    return h;
}

inline HandLandmarks make_thumbs_up(float cx, float cy) {
    HandLandmarks h = make_base_hand(cx, cy);
    // Thumb pointing straight UP above knuckles
    h.points[1] = {cx - 18.0f, cy + 12.0f, 0.0f};
    h.points[2] = {cx - 22.0f, cy - 22.0f, 0.0f};
    h.points[3] = {cx - 24.0f, cy - 62.0f, 0.0f};
    h.points[4] = {cx - 24.0f, cy - 102.0f, 0.0f};
    return h;
}

} // namespace ofe
