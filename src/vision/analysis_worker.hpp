#pragma once

#include "features/frame.hpp"
#include "features/vision_types.hpp"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <thread>
#include <utility>
#include <vector>

namespace ofe {

// What to run on one frame. Emotion needs a face region, so it is skipped without one.
struct AnalysisRequest {
    std::optional<PixelRoi> emotion_roi;
    bool hands = false;
};

struct AnalysisResult {
    std::optional<EmotionPrediction> emotion;
    std::optional<std::vector<HandLandmarks>> hands;
    double emotion_ms = 0.0;
    double hands_ms = 0.0;
};

// Runs emotion and hand inference off the capture thread, one frame at a time, so slow models never
// hold up the video. Only pure inference happens here: triggers and publishing stay on the caller's
// thread, which submits when ready() and collects with take_result().
class AnalysisWorker {
public:
    using AnalyzeFn = std::function<AnalysisResult(const FrameRGB&, const AnalysisRequest&)>;

    // Caps inference at ~15 Hz: every frame of a 15 FPS camera (with room for jitter), every second
    // frame at 30 FPS. That is plenty for gestures held for 750 ms, and leaves GPU time for
    // face tracking (and OBS); running flat out makes face detection spike past a frame interval.
    static constexpr int64_t kMinIntervalMs = 50;

    explicit AnalysisWorker(AnalyzeFn analyze) : analyze_(std::move(analyze)) {
        thread_ = std::thread(&AnalysisWorker::loop, this);
    }

    ~AnalysisWorker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    AnalysisWorker(const AnalysisWorker&) = delete;
    AnalysisWorker& operator=(const AnalysisWorker&) = delete;

    // True when idle, the previous result was collected, and the rate cap allows another run.
    bool ready(int64_t now_ms) const {
        std::lock_guard<std::mutex> lk(mu_);
        return !busy_ && !result_ && (!has_submitted_ || now_ms - last_submit_ms_ >= kMinIntervalMs);
    }

    // The frame is shared, not copied: nobody may change it afterwards. Call only when ready().
    void submit(std::shared_ptr<const FrameRGB> frame, const AnalysisRequest& request, int64_t now_ms) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (busy_) return;
            frame_ = std::move(frame);
            request_ = request;
            result_.reset();
            discard_ = false;
            busy_ = true;
            has_submitted_ = true;
            last_submit_ms_ = now_ms;
        }
        cv_.notify_all();
    }

    std::optional<AnalysisResult> take_result() {
        std::lock_guard<std::mutex> lk(mu_);
        return std::exchange(result_, std::nullopt);
    }

    // Drop any pending or in-flight result, e.g. after losing the camera.
    void discard() {
        std::lock_guard<std::mutex> lk(mu_);
        result_.reset();
        discard_ = busy_;
    }

private:
    void loop() {
        ::pthread_setname_np(::pthread_self(), "analysis"); // shown by top -H and scripts/bench.py
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stopping_ || busy_; });
            if (stopping_) return;
            // frame_ and request_ belong to this thread while busy_ is set.
            lk.unlock();
            std::optional<AnalysisResult> result;
            try {
                result = analyze_(*frame_, request_);
            } catch (const std::exception& e) {
                if (!std::exchange(warned_, true)) {
                    std::fprintf(stderr, "\nWarning: emotion/hand analysis failed (%s); skipping frame\n", e.what());
                }
            }
            frame_.reset();
            lk.lock();
            if (!discard_) result_ = std::move(result);
            busy_ = false;
        }
    }

    AnalyzeFn analyze_;
    bool warned_ = false; // worker thread only

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<const FrameRGB> frame_;
    AnalysisRequest request_;
    std::optional<AnalysisResult> result_;
    int64_t last_submit_ms_ = 0;
    bool has_submitted_ = false;
    bool busy_ = false;
    bool discard_ = false;
    bool stopping_ = false;
    std::thread thread_; // last: starts after everything it uses is constructed
};

} // namespace ofe
