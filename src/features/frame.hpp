#pragma once

#include <cstdint>
#include <vector>

namespace ofe {

struct FrameRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data; // RGB24, width * height * 3 bytes
};

} // namespace ofe
