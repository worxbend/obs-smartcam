#pragma once

#include "capture/mjpeg_replay.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct v4l2_buffer;

namespace ofe {

struct VideoDeviceInfo {
    int index = 0;
    std::string path;
    std::string name;
    std::string driver;
    std::string bus_info;
    std::vector<std::string> formats;
};

struct FrameRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data; // RGB24, width * height * 3 bytes
};

// Enumerate Linux V4L2 video capture devices (skips metadata-only nodes).
std::vector<VideoDeviceInfo> list_video_devices(const std::string& dev_dir = "/dev");

// Decode a JPEG image file from disk into RGB24 (useful for offline --image testing).
bool load_jpeg_file(const std::string& path, FrameRGB& out, std::string& err);

// Decode an MJPEG/JPEG byte buffer into RGB24.
// - If tj_handle is null, a temporary TurboJPEG decompressor is created for this call.
// - If expected_w > 0 and expected_h > 0, rejects frames whose decoded dimensions differ.
// - If expected_w == 0 and expected_h == 0, accepts any valid dimensions in 1..8192.
// - On failure, `out` is left completely untouched.
bool decode_mjpeg_frame(void* tj_handle, const uint8_t* src, size_t len,
                        int expected_w, int expected_h, FrameRGB& out, std::string& err);

// Decode a packed YUYV 4:2:2 frame with explicit row stride (bytesperline) into RGB24.
// Returns false if dimensions are invalid or len < height * max(bytesperline, width * 2).
bool decode_yuyv_frame(const uint8_t* src, size_t len, int width, int height,
                       size_t bytesperline, FrameRGB& out);

class V4L2Camera {
public:
    V4L2Camera() = default;
    ~V4L2Camera();

    V4L2Camera(const V4L2Camera&) = delete;
    V4L2Camera& operator=(const V4L2Camera&) = delete;

    bool open(const std::string& device_path, int req_width, int req_height, int req_fps, std::string& err);
    // Use a looping MJPEG file instead of a device (developer option --replay).
    bool open_replay(const std::string& path, int fps, std::string& err);
    void close();

    // Grab the latest frame (blocking up to timeout_ms) and decode to RGB24.
    bool grab_rgb(FrameRGB& out, int timeout_ms, std::string& err);

    int width() const { return width_; }
    int height() const { return height_; }
    int fps() const { return fps_; }
    size_t bytesperline() const { return bytesperline_; }
    bool disconnected() const { return disconnected_; }
    std::string pixel_format() const { return pixfmt_str_; }
    const MjpegReplay* replay() const { return replay_.get(); }

private:
    struct MmapBuffer {
        void* start = nullptr;
        size_t length = 0;
    };

    // RAII guard that requeues a held V4L2 buffer on scope exit unless released,
    // marking disconnected_ if the fallback requeue fails.
    struct RequeueGuard {
        V4L2Camera* cam = nullptr;
        uint32_t index = 0;
        bool armed = false;

        explicit RequeueGuard(V4L2Camera* camera) noexcept : cam(camera) {}
        RequeueGuard(V4L2Camera* camera, uint32_t idx) noexcept
            : cam(camera), index(idx), armed(camera != nullptr) {}
        ~RequeueGuard();

        RequeueGuard(const RequeueGuard&) = delete;
        RequeueGuard& operator=(const RequeueGuard&) = delete;

        void hold(uint32_t idx) noexcept {
            index = idx;
            armed = (cam != nullptr);
        }
        void release() noexcept {
            armed = false;
        }
    };

    bool negotiate_format(const std::string& device_path, int req_width, int req_height, std::string& err);
    void negotiate_fps(int req_fps);
    bool map_capture_buffers(std::string& err);
    bool decode_mjpeg(const uint8_t* src, size_t len, FrameRGB& out, std::string& err);
    bool decode_yuyv(const uint8_t* src, size_t len, FrameRGB& out) const;
    bool wait_for_frame(int timeout_ms, std::string& err);
    bool drain_latest_buffer(v4l2_buffer& out_latest, std::string& err);
    bool requeue_buffer(uint32_t index, int* out_errno = nullptr);

    int fd_ = -1;
    int width_ = 0;
    int height_ = 0;
    int fps_ = 30;
    uint32_t pixfmt_ = 0;
    std::string pixfmt_str_;
    size_t bytesperline_ = 0;
    bool streaming_ = false;
    bool disconnected_ = false;
    std::vector<MmapBuffer> buffers_;
    void* tj_handle_ = nullptr;
    std::vector<uint8_t> decode_scratch_;
    std::unique_ptr<MjpegReplay> replay_;
};

} // namespace ofe
