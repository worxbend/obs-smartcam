#pragma once

#include "features/geometry.hpp"
#include "features/vision_types.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace ofe {

struct TriggerConfig {
    static constexpr float kMinThreshold = 0.01f;
    static constexpr float kMaxThreshold = 0.99f; // the model hardly ever reports a full 1
    static constexpr float kMaxHysteresisShare = 0.9f; // of the threshold

    float threshold = 0.65f;
    float hysteresis = 0.10f;
    float smooth_alpha = 0.45f; // 0 = no smoothing, 0.8 = heavy smoothing
    int64_t hold_ms = 1500;
    std::array<bool, kNumEmotions> enabled = {
        true,  // Anger
        true,  // Contempt
        true,  // Disgust
        true,  // Fear
        true,  // Happiness
        false, // Neutral (off by default for stream emoji popups)
        true,  // Sadness
        true,  // Surprise
    };
};

struct EmotionState {
    bool enabled = true;
    bool visible = false;
    bool calibrating = false;
    int emotion_index = kNeutralEmotionIndex;
    std::string emotion = "Neutral";
    std::string emoji = "😐";
    float confidence = 0.0f;
    bool has_va = false;
    float valence = 0.0f;
    float arousal = 0.0f;
    NormalizedBox face_box{};   // face box in full camera sensor coordinates [0, 1]
    NormalizedBox framed_box{}; // face box in auto-framed /camera coordinates [0, 1]
    int64_t timestamp_ms = 0;
    uint64_t seq = 0;
};

class NeutralCalibrator {
public:
    static constexpr int64_t kMinDurationMs = 200;

    explicit NeutralCalibrator(int64_t duration_ms = 2500, float neutral_bias = 2.5f);

    void start(int64_t now_ms);
    void reset();

    bool is_calibrating() const { return calibrating_; }
    bool is_calibrated() const { return calibrated_; }
    int sample_count() const { return samples_; }
    int64_t duration_ms() const { return duration_ms_; }
    float neutral_bias() const { return neutral_bias_; }
    const std::array<float, kNumEmotions>& baseline() const { return baseline_; }

    // Accumulate a resting-face sample while calibrating; returns true on the exact frame calibration finishes.
    bool feed_sample(const EmotionPrediction& pred, int64_t now_ms);

    // Return a copy of pred with resting logit bias subtracted and neutral prior re-centered.
    EmotionPrediction apply(const EmotionPrediction& pred) const;

private:
    int64_t duration_ms_ = 2500;
    float neutral_bias_ = 2.5f;
    bool calibrating_ = false;
    bool calibrated_ = false;
    int64_t start_ms_ = 0;
    int samples_ = 0;
    std::array<double, kNumEmotions> sum_{};
    std::array<float, kNumEmotions> baseline_{};
};

class EmotionTrigger {
public:
    explicit EmotionTrigger(const TriggerConfig& cfg);

    // Feed a new prediction at monotonic timestamp now_ms; returns updated EmotionState.
    EmotionState update(const EmotionPrediction& pred, const NormalizedBox& box, int64_t now_ms);

    // Feed a frame where no face was detected.
    EmotionState update_no_face(int64_t now_ms);

    // Clear active emotion, hold window, and EMA history while preserving monotonic state_.seq and timestamp watermark.
    void clear_active();

    const EmotionState& state() const { return state_; }
    const TriggerConfig& config() const { return cfg_; }

private:
    TriggerConfig cfg_;
    bool has_ema_ = false;
    std::array<float, kNumEmotions> ema_probs_{};
    float ema_valence_ = 0.0f;
    float ema_arousal_ = 0.0f;
    int64_t hold_until_ms_ = 0;
    bool has_last_ms_ = false;
    int64_t last_ms_ = 0;
    EmotionState state_{};
};

// Serialize EmotionState to a compact single-line JSON string (safe for SSE data: lines).
std::string emotion_state_to_json(const EmotionState& st);

// Parse comma-separated emotion names (case-insensitive) into an enabled bitmask.
bool parse_emotion_list(const std::string& csv, std::array<bool, kNumEmotions>& out, std::string& err);

// Normalize SCRFD face box into an MTCNN/RetinaFace-compatible ROI for EmotiEffLib emotion models
// (prevents SCRFD's narrower/lower box from clipping eyebrows or horizontally stretching 224x224 input).
void compute_emotion_roi(const FaceBox& f, bool is_scrfd, int frame_w, int frame_h,
                         int& rx1, int& ry1, int& rx2, int& ry2);

} // namespace ofe
