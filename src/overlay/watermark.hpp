#pragma once

#include "overlay/flat_art.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace ofe {

// The --watermark mark: the Linux logo beside "Linux camera" and the name of the distribution.
// Everything is a filled outline, so the browser and the virtual camera show the same without a font.
struct Watermark {
    ArtShapes shapes; // 100 units tall and `width` units wide; empty = no watermark
    double width = 0.0;
};

// Characters outside printable ASCII become '?'; a long name is cut.
Watermark make_watermark(std::string_view distribution);

// "" for an empty mark.
std::string watermark_svg(const Watermark& mark);

// Draws the mark in the bottom right corner of an RGB frame. Keep the size and margin in step with
// placeWatermark() in src/server/web/camera.html.
void draw_watermark(uint8_t* rgb, int width, int height, const Watermark& mark);

// PRETTY_NAME, else NAME, from the text of an os-release file, without control characters; "" if there is none.
std::string parse_os_release(std::string_view text);

// The name of the running distribution; "Linux" if unknown.
std::string distribution_name();

} // namespace ofe
