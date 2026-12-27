#pragma once

#include "features/auto_framer.hpp"
#include "features/emotion_trigger.hpp"

#include <cstdint>
#include <optional>

namespace ofe {

// The emotion that overlays show during a session: the trigger plus the neutral calibration, which hides it.
// Publishing state() after a change is up to the caller.
class EmotionSession {
public:
    EmotionSession(const TriggerConfig& trigger, int64_t calibrate_ms, float neutral_bias);

    void start_calibration(int64_t now_ms);
    void reset_calibration(int64_t now_ms);

    // Call for every frame. `prediction` is there only when the model has just finished, `failed` tells that
    // it could not, and `tracked` is the framing of the followed face or null without one.
    // Returns true when this prediction completed the calibration.
    bool update(const std::optional<EmotionPrediction>& prediction, bool failed,
                const FramingState* tracked, int64_t now_ms);

    // No frames arrive: nobody is in view. Returns whether overlays have to know.
    bool settle_capture_loss(int64_t now_ms);

    // The session ends: hides the emotion. Returns whether overlays have to know.
    bool stop(int64_t now_ms);

    const EmotionState& state() const { return state_; }
    const NeutralCalibrator& calibrator() const { return calibrator_; }
    const TriggerConfig& config() const { return trigger_.config(); }

private:
    EmotionTrigger trigger_;
    NeutralCalibrator calibrator_;
    EmotionState state_{};
};

} // namespace ofe
