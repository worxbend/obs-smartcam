#pragma once

#include "vision/background_remover.hpp"
#include "vision/emotion.hpp"
#include "vision/face_detector.hpp"
#include "vision/hand_detector.hpp"

#include <memory>
#include <signal.h>

namespace ofe {

void install_signal_handlers();

bool stop_requested();

// Temporarily mask SIGINT/SIGTERM while spawning worker threads so newly created
// threads inherit the blocked mask and stop signals deterministically wake the
// main thread's V4L2 poll().
class ScopedStopSignalMask {
public:
    ScopedStopSignalMask() {
        sigset_t mask;
        sigemptyset(&mask);
        sigaddset(&mask, SIGINT);
        sigaddset(&mask, SIGTERM);
        if (::pthread_sigmask(SIG_BLOCK, &mask, &prev_mask_) == 0) {
            active_ = true;
        }
    }

    ~ScopedStopSignalMask() {
        if (active_) {
            ::pthread_sigmask(SIG_SETMASK, &prev_mask_, nullptr);
        }
    }

    ScopedStopSignalMask(const ScopedStopSignalMask&) = delete;
    ScopedStopSignalMask& operator=(const ScopedStopSignalMask&) = delete;

private:
    sigset_t prev_mask_{};
    bool active_ = false;
};

struct LoadedModels {
    std::unique_ptr<FaceDetector> detector;
    std::unique_ptr<EmotionClassifier> classifier;
    std::unique_ptr<HandDetector> hand_detector;
    std::unique_ptr<BackgroundRemover> background_remover;
    bool reactions_active = false;
};

bool is_scrfd_detector(const FaceDetector& detector);

} // namespace ofe
