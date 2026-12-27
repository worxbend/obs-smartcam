#pragma once

#include <array>
#include <cstdint>

namespace ofe {

struct FramingState;

struct FrameMotionSample {
    float energy = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
};

float smoothstep01(float edge0, float edge1, float x);

// Mixes the motion of the whole picture into the motion of the face in `state`.
void blend_frame_motion(FramingState& state, const FrameMotionSample& body);

// Lightweight 32x18 grid frame-motion meter (detects hand waves, body movement, nods
// in <0.05 ms/frame to drive reactive fluid/flame/fireball masks even when face is still).
class FrameMotionMeter {
public:
    static constexpr int kGW = 32;
    static constexpr int kGH = 18;

    void reset() {
        prev_.fill(0.0f);
        initialized_ = false;
        last_w_ = 0;
        last_h_ = 0;
        smooth_energy_ = 0.0f;
        prev_cx_ = 0.5f;
        prev_cy_ = 0.5f;
        prev_centroid_ms_ = 0;
        has_centroid_ = false;
        smooth_vx_ = 0.0f;
        smooth_vy_ = 0.0f;
        last_ms_ = 0;
    }

    FrameMotionSample update(const uint8_t* rgb, int w, int h, int64_t now_ms);

private:
    FrameMotionSample current_sample();

    std::array<float, kGW * kGH> prev_{};
    bool initialized_ = false;
    int last_w_ = 0;
    int last_h_ = 0;
    float smooth_energy_ = 0.0f;
    float prev_cx_ = 0.5f;
    float prev_cy_ = 0.5f;
    int64_t prev_centroid_ms_ = 0;
    bool has_centroid_ = false;
    float smooth_vx_ = 0.0f;
    float smooth_vy_ = 0.0f;
    int64_t last_ms_ = 0;
};

} // namespace ofe
