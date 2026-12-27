#pragma once

#include "features/geometry.hpp"
#include "features/vision_types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ofe {

struct AutoFrameConfig {
    static constexpr float kMinSmoothTauSec = 0.05f; // the spring divides by it

    bool enabled = true;           // true = dynamic face-tracking crop/zoom; false = full aspect-fitted crop
    float target_aspect = 0.0f;    // <= 0 means match source camera aspect ratio
    float face_fill = 0.34f;       // desired face height fraction of framed output (0.12..0.85)
    float headroom = 0.42f;        // desired face center Y fraction from top (0.18..0.65)
    float min_zoom = 1.0f;         // minimum digital zoom relative to max fitted crop
    float max_zoom = 2.4f;         // maximum digital zoom relative to max fitted crop
    float smooth_tau_sec = 0.45f;  // critically-damped pan spring time constant (seconds; zoom uses 2.2x)
    float deadzone = 0.045f;       // normalized soft pan deadzone radius (zoom deadzone = 2.2x)
    int64_t lost_hold_ms = 2000;   // hold last framing for this long after face disappears
};

struct FramingState {
    bool camera_enabled = true;
    bool auto_frame = true;
    bool tracking = false;
    bool holding = false;
    float x = 0.0f; // normalized [0, 1] top-left X
    float y = 0.0f; // normalized [0, 1] top-left Y
    float w = 1.0f; // normalized (0, 1] width
    float h = 1.0f; // normalized (0, 1] height
    float zoom = 1.0f;
    float motion_vx = 0.0f;     // smoothed horizontal motion velocity [-1, 1] (sensor space)
    float motion_vy = 0.0f;     // smoothed vertical motion velocity [-1, 1] (sensor space)
    float motion_energy = 0.0f; // normalized movement intensity [0, 1] (face + frame motion)
    NormalizedBox face{};     // tracked face in full sensor coordinates [0, 1]
    NormalizedBox face_rel{}; // tracked face in cropped frame coordinates [0, 1]
    int64_t timestamp_ms = 0;
    uint64_t seq = 0;
};

struct FramingResult {
    int tracked_face_index = -1;
    CropRect crop_px{};
    FramingState state{};
};

// Numbers the framing states of a session, always rising. Overlays keep the last one, so an outage has to
// take back its face and movement.
class FramingSequence {
public:
    const FramingState& next(const FramingState& state);

    // The last state without face and movement; once per outage, then nothing until next().
    std::optional<FramingState> settle(bool camera_enabled, bool auto_frame, int64_t now_ms);

private:
    FramingState last_{};
    bool settled_ = false;
};

// Adaptive 1-Euro low-pass filter (Casiez et al.): ultra-steady at rest, zero lag during fast motion.
class OneEuroFilter {
public:
    OneEuroFilter(float min_cutoff = 0.55f, float beta = 2.5f, float d_cutoff = 1.0f);

    void reset() {
        initialized_ = false;
        x_hat_ = 0.0f;
        dx_hat_ = 0.0f;
    }
    bool initialized() const { return initialized_; }
    float value() const { return x_hat_; }

    float filter(float x, float dt);

private:
    float min_cutoff_ = 0.55f;
    float beta_ = 2.5f;
    float d_cutoff_ = 1.0f;
    bool initialized_ = false;
    float x_hat_ = 0.0f;
    float dx_hat_ = 0.0f;
};

class AutoFramer {
public:
    explicit AutoFramer(const AutoFrameConfig& cfg = AutoFrameConfig{});

    // Update face tracker, 1-Euro landmark-stabilized filter, and critically-damped gimbal spring.
    FramingResult update(const std::vector<FaceBox>& faces, int src_w, int src_h, int64_t now_ms);

    // Smoothly unlock deadzones and re-acquire/recenter framing on next update.
    void reset();

    const AutoFrameConfig& config() const { return cfg_; }

private:
    struct FramingTarget {
        float cx = 0.0f;
        float cy = 0.0f;
        float h = 0.0f;
        bool holding = false;
        bool bypass_deadzone = false;
    };

    struct FaceMotionTracker {
        bool has_update = false;
        int64_t last_update_ms = 0;
        bool has_prev = false;
        float prev_x = 0.5f;
        float prev_y = 0.5f;
        float prev_h = 0.25f;
        int64_t prev_face_ms = 0;
        float vx = 0.0f;
        float vy = 0.0f;
        float energy = 0.0f;

        void reset() { *this = FaceMotionTracker{}; }
        void update(bool has_face, float nx, float ny, float nh, int64_t now_ms, FramingState& state);
    };

    int select_face(const std::vector<FaceBox>& faces, int src_w, int src_h, int64_t now_ms) const;
    FramingResult update_disabled(const std::vector<FaceBox>& faces, int tracked_idx,
                                  float sw, float sh, float max_w, float max_h, int64_t now_ms);
    FramingTarget compute_face_target(const std::vector<FaceBox>& faces, int tracked_idx,
                                      float sw, float sh, float ar,
                                      float min_crop_h, float max_crop_h,
                                      int64_t now_ms, bool backwards_ts);
    void step_gimbal(const FramingTarget& target, float sw, float max_h, float ar,
                     float dt, int64_t now_ms, bool backwards_ts);
    CropRect clamp_and_build_crop(float sw, float sh, float ar,
                                  float min_crop_h, float max_crop_h);

    AutoFrameConfig cfg_;
    bool initialized_ = false;
    bool force_recenter_ = false;
    bool face_lost_expired_ = false;
    int last_src_w_ = 0;
    int last_src_h_ = 0;
    bool has_last_ms_ = false;
    int64_t last_ms_ = 0;
    uint64_t seq_ = 0;

    // 1-Euro pre-filters on normalized face anchor (x, y) and geometric scale
    OneEuroFilter face_x_filter_{0.55f, 2.5f, 1.0f};
    OneEuroFilter face_y_filter_{0.50f, 2.2f, 1.0f};
    OneEuroFilter face_scale_filter_{0.22f, 0.8f, 1.0f};

    // 2nd-order critically damped gimbal spring state (pixels and pixels/sec)
    float cur_cx_ = 0.0f;
    float cur_cy_ = 0.0f;
    float cur_h_ = 0.0f;
    float vel_cx_ = 0.0f;
    float vel_cy_ = 0.0f;
    float vel_h_ = 0.0f;

    // Smooth continuous deadzone engagement [0, 1] (eliminates binary snap/stop glitches)
    bool pan_latched_ = false;
    bool zoom_latched_ = false;
    float pan_engage_ = 0.0f;
    float zoom_engage_ = 0.0f;

    // Last tracked face continuity
    bool has_last_face_ = false;
    float last_face_cx_ = 0.0f;
    float last_face_cy_ = 0.0f;
    int64_t last_face_ms_ = 0;

    // Movement telemetry (drives fluid/flame/fireball reactive masks)
    FaceMotionTracker motion_{};
};

// Serialize FramingState to compact single-line JSON (for /api/framing/state and /api/framing/events).
std::string framing_state_to_json(const FramingState& st);

// Parse aspect ratio string ("auto", "16:9", "4:3", "1:1", "9:16", or positive float like "1.5").
bool parse_aspect_ratio(const std::string& spec, float& out_aspect, std::string& err);

// The accepted output sizes as text, for error messages.
std::string output_size_range();

// Parse frame output size string ("auto" or "WxH", e.g. "1280x720", "720x720").
bool parse_frame_size(const std::string& spec, int& out_w, int& out_h, std::string& err);

// Compute even output dimensions matching the desired aspect ratio and optional explicit size.
void compute_output_dimensions(int src_w, int src_h, float target_aspect,
                               int req_w, int req_h, int& out_w, int& out_h);

} // namespace ofe
