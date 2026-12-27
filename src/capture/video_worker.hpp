#pragma once

#include "capture/jpeg_encoder.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/virtual_camera.hpp"
#include "features/image_resize.hpp"
#include "features/limits.hpp"
#include "server/obs_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ofe {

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
               VirtualCamera* virtual_cam = nullptr) {
        stop();
        if (!server || out_w <= 0 || out_h <= 0 ||
            out_w > kMaxFrameDim || out_h > kMaxFrameDim) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            server_ = server;
            out_w_ = out_w;
            out_h_ = out_h;
            quality_ = jpeg_quality;
            virtual_cam_ = virtual_cam;
            encode_error_count_.store(0, std::memory_order_relaxed);
            last_err_log_.reset();
            try {
                worker_ = std::thread(&AsyncVideoWorker::loop, this);
            } catch (...) {
                return false;
            }
            running_.store(true, std::memory_order_release);
        }
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            running_.store(false, std::memory_order_release);
            pending_frame_.reset();
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        std::vector<uint8_t>{}.swap(framed_rgb_);
        std::vector<uint8_t>{}.swap(filtered_rgb_);
        encoder_.reset();
    }

    bool is_running() const { return running_.load(std::memory_order_acquire); }
    uint64_t encode_error_count() const { return encode_error_count_.load(std::memory_order_relaxed); }

    // Submit the latest RGB frame + crop rect; overwrites any unconsumed previous slot immediately.
    // The frame is shared, not copied: nobody may change it afterwards. Thread-safe.
    void submit(std::shared_ptr<const FrameRGB> frame, const CropRect& crop) {
        if (!frame || !running_.load(std::memory_order_acquire)) return;
        const int src_w = frame->width, src_h = frame->height;
        if (src_w <= 0 || src_h <= 0 ||
            src_w > kMaxFrameDim || src_h > kMaxFrameDim) return;
        if (frame->data.size() < static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3) return;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_.load(std::memory_order_relaxed)) return;
            pending_frame_.swap(frame);
            pending_crop_ = crop;
        }
        cv_.notify_one();
    }

private:
    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    bool is_identity_full_frame(int sw, int sh, const CropRect& crop) const {
        if (sw != out_w_ || sh != out_h_) {
            return false;
        }
        if (!std::isfinite(crop.x) || !std::isfinite(crop.y) ||
            !std::isfinite(crop.w) || !std::isfinite(crop.h)) {
            return false;
        }
        return std::abs(crop.x) < 1e-3f &&
               std::abs(crop.y) < 1e-3f &&
               std::abs(crop.w - static_cast<float>(sw)) < 1e-3f &&
               std::abs(crop.h - static_cast<float>(sh)) < 1e-3f;
    }

    void record_encode_error(const char* detail) {
        const uint64_t errs = encode_error_count_.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto now = std::chrono::steady_clock::now();
        if (last_err_log_ && now - *last_err_log_ < kErrLogInterval) return;
        last_err_log_ = now;
        std::fprintf(stderr, "AsyncVideoWorker: video frame failed (#%llu): %s\n",
                     static_cast<unsigned long long>(errs), detail);
    }

    void loop() {
        ::pthread_setname_np(::pthread_self(), "video"); // shown by top -H and scripts/bench.py
        std::shared_ptr<const FrameRGB> work;
        const uint8_t* last_src = nullptr; // latest output image, in one of the buffers below or in work
        int64_t last_frame_ms = 0;
        int64_t last_write_ms = 0;
        for (;;) {
            CropRect crop{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                const auto wake = [&] { return !running_.load(std::memory_order_acquire) || pending_frame_; };
                // Webcams often drop to ~15 FPS in dim light. While an overlay is on screen, redraw it
                // over the latest frame so animations stay smooth; stop if the camera stalls.
                const int64_t now = now_ms();
                if (last_src && now - last_frame_ms < kRepeatLimitMs && virtual_cam_->animating(now)) {
                    const int64_t wait_ms = std::max<int64_t>(0, last_write_ms + kRepeatIntervalMs - now);
                    if (!cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), wake)) {
                        lk.unlock();
                        last_write_ms = now_ms();
                        virtual_cam_->write_rgb(last_src, out_w_, out_h_, last_write_ms);
                        continue;
                    }
                } else {
                    cv_.wait(lk, wake);
                }
                if (!running_.load(std::memory_order_acquire)) break;
                last_src = nullptr;
                work = std::exchange(pending_frame_, nullptr); // submit() has checked its size
                crop = pending_crop_;
            }
            const int sw = work->width, sh = work->height;

            try {
                const uint8_t* encode_src = nullptr;
                if (is_identity_full_frame(sw, sh, crop)) {
                    encode_src = work->data.data();
                } else {
                    const size_t framed_bytes =
                        static_cast<size_t>(out_w_) * static_cast<size_t>(out_h_) * 3;
                    if (framed_rgb_.size() != framed_bytes) {
                        framed_rgb_.resize(framed_bytes);
                    }
                    crop_and_resize_rgb(work->data.data(), sw, sh, crop, framed_rgb_.data(), out_w_, out_h_);
                    encode_src = framed_rgb_.data();
                }
                if (filter_) {
                    filtered_rgb_.resize(static_cast<size_t>(out_w_) * static_cast<size_t>(out_h_) * 3);
                    filter_(encode_src, out_w_, out_h_, filtered_rgb_.data());
                    encode_src = filtered_rgb_.data();
                }
                if (!running_.load(std::memory_order_acquire)) break;
                if (virtual_cam_) {
                    last_src = encode_src;
                    last_frame_ms = last_write_ms = now_ms();
                    virtual_cam_->write_rgb(encode_src, out_w_, out_h_, last_write_ms);
                    // The virtual camera needs every frame; skip JPEG work when no web client does.
                    if (!server_->wants_video_frame()) continue;
                }
                std::vector<uint8_t> jpeg_bytes;
                std::string jerr;
                if (encoder_.encode_rgb(encode_src, out_w_, out_h_, quality_, jpeg_bytes, jerr)) {
                    if (!running_.load(std::memory_order_acquire)) break;
                    server_->publish_video(std::move(jpeg_bytes));
                } else {
                    record_encode_error(jerr.c_str());
                }
            } catch (const std::exception& e) {
                record_encode_error(e.what());
            }
        }
    }

    static constexpr int64_t kRepeatIntervalMs = 33;
    static constexpr int64_t kRepeatLimitMs = 500;
    static constexpr std::chrono::seconds kErrLogInterval{5};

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
