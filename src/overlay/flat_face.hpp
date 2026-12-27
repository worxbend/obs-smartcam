#pragma once

#include "overlay/flat_art.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ofe {

// Animated flat emotion faces: a colored rounded square with simple dark features. The art lives in
// flat_face.cpp. One face covers 0..100 in both directions; tears, steam and jumps stay inside
// -kFaceMargin..100 + kFaceMargin.
inline constexpr double kFaceMargin = 20.0;

// Random but repeatable animation: the same arguments always give the same picture, so no state is
// kept. Every few seconds the face morphs into a randomly picked expression and back; it also blinks,
// looks around and moves. `since_switch_ms` is the time since this face appeared; it pops in at first.
// Keep in step with faceShapes() in src/server/web/emotion.html, which does the same in the browser.
ArtShapes face_shapes(int emotion_index, int64_t t_ms, int64_t since_switch_ms);

// Shared outlines, centered on (0, 0) and 100 units large.
enum class Sprite { Body, Dot, Heart, Drop, Zed };
const std::vector<ArtPoint>& sprite(Sprite s);

// Standalone SVG with a blink. Unknown names give an empty, transparent SVG.
std::string_view emotion_svg(std::string_view emotion);

// All art and face animation data, for the browser pages.
std::string_view flat_art_json();

} // namespace ofe
