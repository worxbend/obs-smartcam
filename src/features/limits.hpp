#pragma once

#include <cstddef>

namespace ofe {

// Limits that more than one module checks.

inline constexpr int kMinFrameDim = 64;
inline constexpr int kMaxFrameDim = 8192; // of captured, encoded and virtual camera frames
inline constexpr int kMaxOutputWidth = 3840;
inline constexpr int kMaxOutputHeight = 2160;
inline constexpr float kMinAspect = 0.2f; // width / height
inline constexpr float kMaxAspect = 5.0f;

// The v4l2loopback driver stores device names in a 32-byte field.
inline constexpr size_t kMaxVirtualCameraName = 31;

} // namespace ofe
