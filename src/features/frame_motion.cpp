#include "features/frame_motion.hpp"

#include "features/auto_framer.hpp"
#include "features/format_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace ofe {

float smoothstep01(float edge0, float edge1, float x) {
    if (!std::isfinite(edge0) || !std::isfinite(edge1) || !std::isfinite(x)) {
        return 0.0f;
    }
    const float span = edge1 - edge0;
    if (!(span > 0.0f)) {
        return (x >= edge1) ? 1.0f : 0.0f;
    }
    const float t = clamp_finite((x - edge0) / span, 0.0f, 1.0f, 0.0f);
    return t * t * (3.0f - 2.0f * t);
}

void blend_frame_motion(FramingState& state, const FrameMotionSample& body) {
    const float face_e = clamp_finite(state.motion_energy, 0.0f, 1.0f, 0.0f);
    const float face_vx = clamp_finite(state.motion_vx, -1.0f, 1.0f, 0.0f);
    const float face_vy = clamp_finite(state.motion_vy, -1.0f, 1.0f, 0.0f);

    const float body_e = clamp_finite(body.energy, 0.0f, 1.0f, 0.0f);
    const float body_vx_raw = clamp_finite(body.vx, -1.0f, 1.0f, 0.0f);
    const float body_vy_raw = clamp_finite(body.vy, -1.0f, 1.0f, 0.0f);

    state.motion_energy = clamp_finite(std::max(face_e, body_e), 0.0f, 1.0f, 0.0f);

    const float face_speed = std::hypot(face_vx, face_vy);
    const float face_dom = smoothstep01(0.04f, 0.24f, face_speed);
    const float body_dom = smoothstep01(0.05f, 0.20f, body_e);
    const float w_body = (1.0f - face_dom) * body_dom;

    const float body_vx = body_vx_raw * body_e;
    const float body_vy = body_vy_raw * body_e;
    state.motion_vx = clamp_finite(face_vx + (body_vx - face_vx) * w_body, -1.0f, 1.0f, 0.0f);
    state.motion_vy = clamp_finite(face_vy + (body_vy - face_vy) * w_body, -1.0f, 1.0f, 0.0f);
}

FrameMotionSample FrameMotionMeter::update(const uint8_t* rgb, int w, int h, int64_t now_ms) {
    if (!rgb || w < kGW || h < kGH) {
        reset();
        return FrameMotionSample{};
    }

    if (initialized_ && (w != last_w_ || h != last_h_)) {
        reset();
    }

    const bool was_initialized = initialized_;
    if (was_initialized && now_ms <= last_ms_) {
        // Backwards or duplicate timestamp: clear centroid without mutating prev_ or last_ms_.
        has_centroid_ = false;
        return current_sample();
    }

    const double raw_dt = was_initialized
                              ? (static_cast<double>(saturating_sub_i64(now_ms, last_ms_)) * 0.001)
                              : 0.0;

    float cx_num = 0.0f;
    float cy_num = 0.0f;
    float w_sum = 0.0f;
    const size_t sw = static_cast<size_t>(w);
    const size_t sh = static_cast<size_t>(h);
    constexpr size_t kGWSz = static_cast<size_t>(kGW);
    constexpr size_t kGHSz = static_cast<size_t>(kGH);
    for (int gy = 0; gy < kGH; ++gy) {
        const size_t sy = (static_cast<size_t>(gy) * sh + sh / 2) / kGHSz;
        const uint8_t* row = rgb + sy * sw * 3;
        for (int gx = 0; gx < kGW; ++gx) {
            const size_t sx = (static_cast<size_t>(gx) * sw + sw / 2) / kGWSz;
            const uint8_t* p = row + sx * 3;
            const float luma = (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) * (1.0f / 255.0f);
            const int idx = gy * kGW + gx;
            if (was_initialized) {
                const float d = std::abs(luma - prev_[idx]);
                // Gate out low-level webcam sensor noise
                const float gated = std::max(0.0f, d - 0.038f);
                if (gated > 0.0f) {
                    cx_num += (static_cast<float>(gx) + 0.5f) / static_cast<float>(kGW) * gated;
                    cy_num += (static_cast<float>(gy) + 0.5f) / static_cast<float>(kGH) * gated;
                    w_sum += gated;
                }
            }
            prev_[idx] = luma;
        }
    }

    initialized_ = true;
    last_w_ = w;
    last_h_ = h;
    last_ms_ = now_ms;

    if (!was_initialized) {
        return FrameMotionSample{};
    }

    if (raw_dt > 0.35) {
        // Large gap / stall: clear centroid and decay smoothly without emitting spikes.
        has_centroid_ = false;
        const float decay_dt = static_cast<float>(std::clamp(raw_dt, 0.0, 5.0));
        smooth_energy_ *= std::exp(-decay_dt / 0.26f);
        const float dec = std::exp(-decay_dt / 0.20f);
        smooth_vx_ *= dec;
        smooth_vy_ *= dec;
        return current_sample();
    }

    const float dt = static_cast<float>(raw_dt);
    const float mean_diff = w_sum / static_cast<float>(kGW * kGH);
    const float raw_e = std::clamp(std::tanh(mean_diff * 24.0f), 0.0f, 1.0f);
    const float a_e = 1.0f - std::exp(-dt / (raw_e > smooth_energy_ ? 0.055f : 0.26f));
    smooth_energy_ += (raw_e - smooth_energy_) * a_e;

    if (w_sum > 0.15f) {
        const float cx = cx_num / w_sum;
        const float cy = cy_num / w_sum;
        if (!has_centroid_) {
            prev_cx_ = cx;
            prev_cy_ = cy;
            prev_centroid_ms_ = now_ms;
            has_centroid_ = true;
        } else {
            const float centroid_dt =
                static_cast<float>(saturating_sub_i64(now_ms, prev_centroid_ms_)) * 0.001f;
            if (centroid_dt >= 0.004f) {
                const float rvx = std::tanh(((cx - prev_cx_) / centroid_dt) * 0.9f);
                const float rvy = std::tanh(((cy - prev_cy_) / centroid_dt) * 0.9f);
                const float av = 1.0f - std::exp(-centroid_dt / 0.10f);
                smooth_vx_ += (rvx - smooth_vx_) * av;
                smooth_vy_ += (rvy - smooth_vy_) * av;
                prev_cx_ = cx;
                prev_cy_ = cy;
                prev_centroid_ms_ = now_ms;
            }
        }
    } else {
        const float dec = std::exp(-dt / 0.20f);
        smooth_vx_ *= dec;
        smooth_vy_ *= dec;
        has_centroid_ = false;
    }

    return current_sample();
}

FrameMotionSample FrameMotionMeter::current_sample() {
    if (std::abs(smooth_vx_) < 1e-4f) smooth_vx_ = 0.0f;
    if (std::abs(smooth_vy_) < 1e-4f) smooth_vy_ = 0.0f;
    if (smooth_energy_ < 1e-4f) smooth_energy_ = 0.0f;
    return FrameMotionSample{
        std::clamp(smooth_energy_, 0.0f, 1.0f),
        std::clamp(smooth_vx_, -1.0f, 1.0f),
        std::clamp(smooth_vy_, -1.0f, 1.0f),
    };
}

} // namespace ofe
