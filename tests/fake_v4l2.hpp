#pragma once

#include <cstdint>
#include <functional>
#include <linux/videodev2.h>
#include <map>
#include <optional>
#include <vector>

// A camera behind /dev/null, for tests linked with fake_v4l2.cpp and
// -Wl,--wrap=ioctl,--wrap=mmap,--wrap=poll. Calls on any other file go to the real functions.
namespace fake_v4l2 {

inline constexpr const char* kDevice = "/dev/null";

struct Settings {
    uint32_t caps = V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING;
    std::vector<uint32_t> formats = {V4L2_PIX_FMT_MJPEG}; // what S_FMT accepts and ENUM_FMT lists
    uint32_t other_format = V4L2_PIX_FMT_H264;            // what the driver picks otherwise
    uint32_t width = 64;
    uint32_t height = 48;
    uint32_t bytesperline = 0;
    v4l2_fract frame_time = {1, 30};
    uint32_t buffer_count = 4;
    uint32_t buffer_length = 64 * 1024;
    std::map<unsigned long, int> errors; // ioctl request -> errno
    int mmap_error = 0;
    int poll_error = 0;
    std::optional<short> poll_events; // instead of POLLIN when a frame is ready
    std::vector<uint8_t> stream;      // when set, this picture arrives every 5 ms
};

// Unplugs the old camera and plugs in one with default settings.
void reset();
// Changes the camera; safe while another thread captures.
void change(const std::function<void(Settings&)>& edit);

struct Frame {
    std::vector<uint8_t> bytes;
    uint32_t flags = 0;
    std::optional<uint32_t> index{};     // reported instead of the real buffer index
    std::optional<uint32_t> bytesused{}; // reported instead of the real size
};
// Fills the next queued buffer. False if the camera does not stream or no buffer is queued.
bool push(const Frame& frame);

// Buffers the driver holds, waiting for a picture or filled.
size_t buffers_in_driver();
int pictures_taken(); // by DQBUF
bool streaming();
int times_started();

} // namespace fake_v4l2
