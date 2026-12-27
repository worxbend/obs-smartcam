#pragma once

#include "features/frame.hpp"

#include <cstdint>
#include <memory>
#include <vector>

// A frame as the capture loop hands it to the worker threads.
inline std::shared_ptr<const ofe::FrameRGB> shared_frame(const std::vector<uint8_t>& rgb, int width, int height) {
    return std::make_shared<const ofe::FrameRGB>(ofe::FrameRGB{width, height, rgb});
}
