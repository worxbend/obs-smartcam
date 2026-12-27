#pragma once

#include "features/frame.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ofe {

// Decode a JPEG image file from disk into RGB24 (useful for offline --image testing).
bool load_jpeg_file(const std::string& path, FrameRGB& out, std::string& err);

// Decode an MJPEG/JPEG byte buffer into RGB24.
// - If tj_handle is null, a temporary TurboJPEG decompressor is created for this call.
// - If expected_w > 0 and expected_h > 0, rejects frames whose decoded dimensions differ.
// - If expected_w == 0 and expected_h == 0, accepts any valid dimensions in 1..8192.
// - On failure, `out` is left completely untouched.
bool decode_mjpeg_frame(void* tj_handle, const uint8_t* src, size_t len,
                        int expected_w, int expected_h, FrameRGB& out, std::string& err);

// The same, decoding into `scratch` and swapping it with the picture in `out`, so that a camera reuses
// both buffers.
bool decode_mjpeg_into_scratch(void* tj_handle, const uint8_t* src, size_t len,
                               int expected_w, int expected_h,
                               std::vector<uint8_t>& scratch,
                               FrameRGB& out, std::string& err);

// Decode a packed YUYV 4:2:2 frame with explicit row stride (bytesperline) into RGB24.
// Returns false if dimensions are invalid or len < height * max(bytesperline, width * 2).
bool decode_yuyv_frame(const uint8_t* src, size_t len, int width, int height,
                       size_t bytesperline, FrameRGB& out);

} // namespace ofe
