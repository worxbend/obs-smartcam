#pragma once

#include <string_view>

// The overlay pages in src/server/web/*.html, embedded at build time by cmake/embed_web.cmake.
namespace ofe {

// Preview of the camera with the emotion and reaction overlays on top (/all), for a normal browser tab.
// It runs no script: the /camera page inside sets --ratio to the picture's own, so that nothing is cropped
// and the overlays line up.
std::string_view all_page_html();

// Dedicated OBS Browser Source page for face-tracking & auto-framed camera output (/camera, /frame).
// Supports built-in shapes:
//   ?shape=circle|rounded|fluid|flame|fireball
// Movement-reactive fluid, flame, and fireball masks clip the live auto-framed video AND render
// a 60 FPS GPU-smooth glowing liquid/fire/ember aura directly around the contour (?border=0 to disable aura).
std::string_view camera_page_html();

// Emotion overlay page (/emotion, /): animated flat faces drawn on a canvas.
// The art comes from /emoji/art.json. Supports ?track=1&framed=1&mirror=1, ?label=1, ?style=unicode, ?debug=1.
std::string_view emotion_page_html();

// Dedicated OBS Browser Source page for movement-reactive masks & glowing camera frames (/mask).
// Supports:
//   ?style=fluid|flame|fireball  (default: fluid)
//   ?mode=mask|ring|fire         (default: mask for fluid; fire for flame/fireball)
//   ?palette=fire|blue|plasma|emerald|void
//   ?motion=1                    (default: 1 — reacts to live face & body movement via /api/framing/events)
//   ?reactive=1                  (optional — also modulates energy with live emotions via /api/emotion/events)
//   ?mirror=1                    (flips horizontal motion vector to match mirrored camera)
//   ?speed=1.0&wobble=0.065&radius=0.41&intensity=1.0&feather=0&preview=1&debug=1
std::string_view mask_page_html();

// Hand gesture reactions page (/reactions): flat animated shapes on a transparent canvas, idle when
// nothing plays. The art comes from /emoji/art.json. Supports ?framed=1 (over /camera), ?mirror=1, ?debug=1.
std::string_view reactions_page_html();

} // namespace ofe
