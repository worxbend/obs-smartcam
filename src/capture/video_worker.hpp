#pragma once

#include "capture/jpeg_encoder.hpp"
#include "capture/v4l2_camera.hpp"
#include "features/image_resize.hpp"
#include "features/limits.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace ofe {

class ObsServer;
class VirtualCamera;

// Single-slot latest-frame async crop + resize + JPEG encoder thread, optionally also feeding a
// virtual camera (which must outlive this worker).
// Keeps V4L2 capture & face detection at rock-steady camera FPS with zero queue latency.
class AsyncVideoWorker {
public:
    AsyncVideoWorker() = default;
    ~AsyncVideoWorker() { stop(); }

    AsyncVideoWorker(const AsyncVideoWorker&) = delete;
    AsyncVideoWorker& operator=(const AsyncVideoWorker&) = delete;

    static constexpr int kMaxFrameDim = ofe::kMaxFrameDim;

    // Filters a framed RGB24 image from src into dst (same size, not overlapping) on the worker thread.
    using FrameFilter = std::function<void(const uint8_t* src, int w, int h, uint8_t* dst)>;

    // Kept across start()/stop(); call only while stopped.
    void set_filter(FrameFilter filter) { filter_ = std::move(filter); }

    bool start(ObsServer* server, int out_w, int out_h, int jpeg_quality,
               VirtualCamera* virtual_cam = nullptr);
    void stop();

    bool is_running() const { return running_.load(std::memory_order_acquire); }
    uint64_t encode_error_count() const { return encode_error_count_.load(std::memory_order_relaxed); }

    // Submit the latest RGB frame + crop rect; overwrites any unconsumed previous slot immediately.
    // The frame is shared, not copied: nobody may change it afterwards. Thread-safe.
    void submit(std::shared_ptr<const FrameRGB> frame, const CropRect& crop);

private:
    void loop();
    bool is_identity_full_frame(int sw, int sh, const CropRect& crop) const;
    // The cropped and filtered output picture, in `work` or in one of the buffers below. Only this one
    // may be sent anywhere: the filter can be there to hide the room.
    const uint8_t* render(const FrameRGB& work, const CropRect& crop);
    void encode_and_publish(const uint8_t* rgb);
    void record_encode_error(const char* detail);

    ObsServer* server_ = nullptr;
    VirtualCamera* virtual_cam_ = nullptr;
    int out_w_ = 0;
    int out_h_ = 0;
    int quality_ = 85;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> encode_error_count_{0};
    std::optional<std::chrono::steady_clock::time_point> last_err_log_; // worker thread only

    std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<const FrameRGB> pending_frame_;
    CropRect pending_crop_{};

    FrameFilter filter_;
    std::vector<uint8_t> framed_rgb_;
    std::vector<uint8_t> filtered_rgb_;
    JpegEncoder encoder_;
    std::thread worker_;
};

} // namespace ofe
