#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ofe {

class OverlayRenderer;

// Convert RGB24 to packed YUYV 4:2:2 (BT.601 limited range, the V4L2 default for YUYV).
// `width` must be even; `dst` rows are `dst_stride` bytes apart.
void rgb_to_yuyv(const uint8_t* rgb, int width, int height, uint8_t* dst, size_t dst_stride);

struct VideoOutputFormat {
    int width = 0;
    int height = 0;
    size_t stride = 0; // bytes per YUYV row
};

enum class VideoWriteStatus {
    Ok,
    Dropped, // transient: skip this frame, keep the device open
    Failed,  // close and reopen
};

// Raw YUYV frame output. Abstracted so the recovery logic is testable without a kernel module.
class VideoOutputDevice {
public:
    virtual ~VideoOutputDevice() = default;
    // `granted` may differ from the request when another app has already pinned the format.
    virtual bool open(int width, int height, int fps, VideoOutputFormat& granted, std::string& err) = 0;
    // New frame rate for the open device; advisory, so errors are ignored.
    virtual void set_fps(int fps) = 0;
    virtual VideoWriteStatus write(const uint8_t* data, size_t len, std::string& err) = 0;
    virtual void close() = 0;
    virtual std::string label() const = 0;
};

// The driver stores device names in a 32-byte field.
inline constexpr size_t kMaxVirtualCameraName = 31;

// "Worxbend Camera (<input device>)", shortening the input's name to fit kMaxVirtualCameraName.
std::string default_virtual_camera_name(const std::string& input_card);

// Name the driver reports for a V4L2 device, or empty if it cannot be read.
std::string v4l2_card_name(const std::string& device_path);

struct V4l2OutputOptions {
    std::string device_path; // empty = auto
    std::string input_path;  // physical camera in use; never written to
    std::string name;        // preferred device name
};

// v4l2loopback device. In auto mode: reuse a free device called `name`, else create one (needs
// access to /dev/v4l2loopback), else use any other free device, preferring ones not labelled for
// OBS. A device in use by another app is never taken over. A created device is left in place so
// that apps keep their camera selection across restarts.
std::unique_ptr<VideoOutputDevice> make_v4l2_output_device(V4l2OutputOptions options);

// Best-effort virtual camera: failures are logged and retried with backoff, never propagated.
// start() must finish before write_rgb() is first called; write_rgb() is for one thread at a time.
// wants_frame(), active() and set_fps() are safe from any thread.
class VirtualCamera {
public:
    static constexpr int64_t kRetryMinMs = 1000;
    static constexpr int64_t kRetryMaxMs = 10000;

    // `overlay` is optional and must outlive this object.
    VirtualCamera(std::unique_ptr<VideoOutputDevice> device, int fps, OverlayRenderer* overlay = nullptr);
    ~VirtualCamera();

    VirtualCamera(const VirtualCamera&) = delete;
    VirtualCamera& operator=(const VirtualCamera&) = delete;

    bool start(int width, int height, int64_t now_ms);
    // True while connected, or when a reconnect attempt is due.
    bool wants_frame(int64_t now_ms) const;
    // True while connected with an overlay on screen, i.e. repeating a frame would show new animation.
    bool animating(int64_t now_ms) const;
    void write_rgb(const uint8_t* rgb, int width, int height, int64_t now_ms);
    // The input's frame rate changed; the device is told with the next frame.
    void set_fps(int fps) { fps_.store(fps, std::memory_order_relaxed); }

    bool active() const { return active_.load(std::memory_order_acquire); }
    // Not synchronized with write_rgb(); call before the video worker starts.
    std::string label() const { return device_->label(); }

private:
    bool try_open(int width, int height, int64_t now_ms);
    void fail(const std::string& reason, int64_t now_ms) noexcept;
    void render(const uint8_t* rgb, int width, int height);

    std::unique_ptr<VideoOutputDevice> device_;
    std::atomic<int> fps_;
    int device_fps_ = 0; // last one given to the device
    OverlayRenderer* overlay_ = nullptr;
    VideoOutputFormat format_{};
    std::vector<uint8_t> overlay_rgb_;
    std::vector<uint8_t> scaled_rgb_;
    std::vector<uint8_t> yuyv_;
    std::string last_error_;
    int64_t backoff_ms_ = kRetryMinMs;
    std::atomic<bool> active_{false};
    std::atomic<int64_t> next_retry_ms_{0};
};

} // namespace ofe
