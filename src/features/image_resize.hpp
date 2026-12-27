#pragma once

#include "features/auto_framer.hpp"

#include <cstdint>

namespace ofe {

// Sub-pixel bilinear crop and resize from RGB24 source into pre-allocated RGB24 destination.
void crop_and_resize_rgb(const uint8_t* src_rgb, int src_w, int src_h,
                         const CropRect& crop,
                         uint8_t* dst_rgb, int dst_w, int dst_h);

} // namespace ofe
