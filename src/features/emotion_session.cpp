#include "features/emotion_session.hpp"

namespace ofe {
namespace {

bool looks_different(const EmotionState& prev, const EmotionState& next) {
    return prev.enabled != next.enabled ||
           prev.visible != next.visible ||
           prev.calibrating != next.calibrating ||
           prev.emotion_index != next.emotion_index ||
           prev.emotion != next.emotion ||
           prev.emoji != next.emoji ||
           prev.confidence != next.confidence ||
           prev.has_va != next.has_va ||
           prev.valence != next.valence ||
           prev.arousal != next.arousal ||
           prev.face_box.valid != next.face_box.valid ||
           prev.framed_box.valid != next.framed_box.valid;
}

} // namespace

EmotionSession::EmotionSession(const TriggerConfig& trigger, int64_t calibrate_ms, float neutral_bias)
    : trigger_(trigger), calibrator_(calibrate_ms, neutral_bias) {}

void EmotionSession::start_calibration(int64_t now_ms) {
    trigger_.clear_active();
    calibrator_.start(now_ms);
    state_ = trigger_.update_no_face(now_ms);
    state_.calibrating = true;
}

void EmotionSession::reset_calibration(int64_t now_ms) {
    calibrator_.reset();
    trigger_.clear_active();
    state_ = trigger_.update_no_face(now_ms);
    state_.calibrating = false;
}

bool EmotionSession::update(const std::optional<EmotionPrediction>& prediction, bool failed,
                            const FramingState* tracked, int64_t now_ms) {
    bool calibration_finished = false;
    // While the model fails, the last emotion fades like without a face instead of staying forever.
    if (!tracked || failed) {
        state_ = trigger_.update_no_face(now_ms);
        state_.calibrating = calibrator_.is_calibrating();
    } else if (prediction && calibrator_.is_calibrating()) {
        calibration_finished = calibrator_.feed_sample(*prediction, now_ms);
        state_ = trigger_.update_no_face(now_ms);
        state_.calibrating = !calibration_finished;
    } else if (prediction) {
        const EmotionPrediction pred = calibrator_.is_calibrated() ? calibrator_.apply(*prediction) : *prediction;
        state_ = trigger_.update(pred, tracked->face, now_ms);
        state_.calibrating = false;
    }
    if (tracked) {
        // The face moves between predictions, so overlays need its position on every frame.
        state_.face_box = tracked->face;
        state_.framed_box = tracked->face_rel;
    }
    if (state_.calibrating) {
        state_.visible = false;
    }
    return calibration_finished;
}

bool EmotionSession::settle_capture_loss(int64_t now_ms) {
    const EmotionState prev = state_;
    state_ = trigger_.update_no_face(now_ms);
    state_.calibrating = calibrator_.is_calibrating();
    if (state_.calibrating) {
        state_.visible = false;
    }
    return looks_different(prev, state_);
}

bool EmotionSession::stop(int64_t now_ms) {
    if (!state_.visible && !state_.calibrating) {
        return false;
    }
    reset_calibration(now_ms);
    return true;
}

} // namespace ofe
