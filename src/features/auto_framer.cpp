#include "features/auto_framer.hpp"

#include "features/format_utils.hpp"
#include "features/limits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <sstream>

#ifdef __SSE2__
#include <emmintrin.h>
#endif

namespace ofe {

namespace {

constexpr float kTwoPi = 6.28318530718f;
constexpr float kMaxScaleNorm = 10.0f;

struct BilinearTapX {
    size_t o0;
    size_t o1;
    int fx;
};

// Horizontal pass of crop_and_resize_rgb. `last_o1` is the offset of the last pixel in the row.
void scale_row(const uint8_t* src, size_t last_o1, const std::vector<BilinearTapX>& taps, uint16_t* out) {
    size_t i = 0;
#ifdef __SSE2__
    const __m128i zero = _mm_setzero_si128();
    const auto read4 = [](const void* at) {
        int32_t v;
        std::memcpy(&v, at, sizeof(v));
        return _mm_cvtsi32_si128(v);
    };
    // Two pixels, each with the byte after it, widened to 16 bits.
    const auto load = [&](size_t a, size_t b) {
        return _mm_unpacklo_epi8(_mm_unpacklo_epi32(read4(src + a), read4(src + b)), zero);
    };
    // Reads and writes a fourth value per pixel, so stop before the last pixel of either row.
    for (; i + 2 < taps.size() && taps[i + 1].o1 < last_o1; i += 2, out += 6) {
        const BilinearTapX& p = taps[i];
        const BilinearTapX& q = taps[i + 1];
        const __m128i fx = _mm_shuffle_epi32(_mm_shufflelo_epi16(_mm_cvtsi32_si128(p.fx | q.fx << 16), 0x50), 0x50);
        const __m128i left = load(p.o0, q.o0);
        // left * 256 + (right - left) * fx: the same sum with one multiplication; wrapping cancels out.
        const __m128i sum = _mm_add_epi16(_mm_slli_epi16(left, 8), _mm_mullo_epi16(_mm_sub_epi16(load(p.o1, q.o1), left), fx));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out), sum);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 3), _mm_srli_si128(sum, 8));
    }
#else
    (void)last_o1;
#endif
    for (; i < taps.size(); ++i) {
        const BilinearTapX& tap = taps[i];
        for (size_t c = 0; c < 3; ++c) {
            *out++ = static_cast<uint16_t>(src[tap.o0 + c] * (256 - tap.fx) + src[tap.o1 + c] * tap.fx);
        }
    }
}

// Vertical pass: mixes two scaled rows; `fy` (0..256) is the weight of `bottom`.
void mix_rows(const uint16_t* top, const uint16_t* bottom, uint32_t fy, uint8_t* dst, size_t count) {
    const uint32_t ify = 256 - fy;
    size_t i = 0;
#ifdef __SSE2__
    // SSE2 has no fast 32-bit multiplication, but the two halves of a 16-bit one.
    const __m128i wt = _mm_set1_epi16(static_cast<short>(ify)), wb = _mm_set1_epi16(static_cast<short>(fy));
    const __m128i half = _mm_set1_epi32(32768);
    const auto mix8 = [&](size_t at) {
        const __m128i t = _mm_loadu_si128(reinterpret_cast<const __m128i*>(top + at));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bottom + at));
        const __m128i t_lo = _mm_mullo_epi16(t, wt), t_hi = _mm_mulhi_epu16(t, wt);
        const __m128i b_lo = _mm_mullo_epi16(b, wb), b_hi = _mm_mulhi_epu16(b, wb);
        const __m128i lo = _mm_add_epi32(_mm_unpacklo_epi16(t_lo, t_hi), _mm_unpacklo_epi16(b_lo, b_hi));
        const __m128i hi = _mm_add_epi32(_mm_unpackhi_epi16(t_lo, t_hi), _mm_unpackhi_epi16(b_lo, b_hi));
        return _mm_packs_epi32(_mm_srli_epi32(_mm_add_epi32(lo, half), 16), _mm_srli_epi32(_mm_add_epi32(hi, half), 16));
    };
    for (; i + 16 <= count; i += 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi16(mix8(i), mix8(i + 8)));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = static_cast<uint8_t>((top[i] * ify + bottom[i] * fy + 32768u) >> 16);
    }
}

float one_euro_alpha(float cutoff_hz, float dt) {
    if (!(dt > 0.0f) || !(cutoff_hz > 0.0f)) return 1.0f;
    const float tau = 1.0f / (kTwoPi * cutoff_hz);
    return 1.0f / (1.0f + tau / dt);
}

// Analytic critically-damped 2nd-order spring: C1 continuous velocity, zero overshoot, unconditionally stable.
void step_critically_damped_spring(float& pos, float& vel, float target,
                                   float omega, float max_vel, float dt) {
    if (dt <= 0.0f) return;
    const float x0 = pos - target;
    const float e = std::exp(-omega * dt);
    const float c2 = vel + omega * x0;
    pos = target + (x0 + c2 * dt) * e;
    vel = (vel - omega * c2 * dt) * e;
    if (max_vel > 0.0f) {
        vel = std::clamp(vel, -max_vel, max_vel);
    }
}

void compute_max_crop(int src_w, int src_h, float aspect, float& max_w, float& max_h) {
    const float sw = static_cast<float>(std::max(1, src_w));
    const float sh = static_cast<float>(std::max(1, src_h));
    if (!(std::isfinite(aspect) && aspect > 0.0f)) {
        max_w = sw;
        max_h = sh;
        return;
    }
    const float src_ar = sw / sh;
    const float ar = std::clamp(aspect, kMinAspect, kMaxAspect);
    if (src_ar >= ar) {
        max_h = sh;
        max_w = std::min(sw, sh * ar);
    } else {
        max_w = sw;
        max_h = std::min(sh, sw / ar);
    }
}

void populate_face_boxes(const std::vector<FaceBox>& faces, int tracked_idx,
                         float sw, float sh, const CropRect& crop_px, FramingState& state) {
    if (tracked_idx < 0) return;
    const auto& f = faces[static_cast<size_t>(tracked_idx)];
    const float face_cx = 0.5f * f.x1 + 0.5f * f.x2;
    const float face_cy = 0.5f * f.y1 + 0.5f * f.y2;
    state.face.valid = true;
    state.face.x = clamp_finite(face_cx / sw, 0.0f, 1.0f, 0.5f);
    state.face.y = clamp_finite(face_cy / sh, 0.0f, 1.0f, 0.5f);
    state.face.w = clamp_finite((f.x2 - f.x1) / sw, 0.0f, 1.0f, 0.0f);
    state.face.h = clamp_finite((f.y2 - f.y1) / sh, 0.0f, 1.0f, 0.0f);

    state.face_rel.valid = true;
    state.face_rel.x = clamp_finite((face_cx - crop_px.x) / std::max(1.0f, crop_px.w), 0.0f, 1.0f, 0.5f);
    state.face_rel.y = clamp_finite((face_cy - crop_px.y) / std::max(1.0f, crop_px.h), 0.0f, 1.0f, 0.5f);
    state.face_rel.w = clamp_finite((f.x2 - f.x1) / std::max(1.0f, crop_px.w), 0.0f, 1.0f, 0.0f);
    state.face_rel.h = clamp_finite((f.y2 - f.y1) / std::max(1.0f, crop_px.h), 0.0f, 1.0f, 0.0f);
}

bool has_finite_landmarks(const FaceBox& f) {
    for (const auto& lm : f.landmarks) {
        if (!std::isfinite(lm.x) || !std::isfinite(lm.y)) {
            return false;
        }
    }
    return true;
}

bool is_valid_face_box(const FaceBox& f) {
    if (!std::isfinite(f.x1) || !std::isfinite(f.y1) ||
        !std::isfinite(f.x2) || !std::isfinite(f.y2) ||
        !std::isfinite(f.score)) {
        return false;
    }
    if (f.x2 <= f.x1 || f.y2 <= f.y1 || f.score < 0.0f) {
        return false;
    }
    if (f.has_landmarks && !has_finite_landmarks(f)) {
        return false;
    }
    return true;
}

} // namespace

OneEuroFilter::OneEuroFilter(float min_cutoff, float beta, float d_cutoff)
    : min_cutoff_((std::isfinite(min_cutoff) && min_cutoff > 0.0f)
                      ? std::clamp(min_cutoff, 1e-4f, 1e4f)
                      : 0.55f),
      beta_(clamp_finite(beta, 0.0f, 1e4f, 2.5f)),
      d_cutoff_((std::isfinite(d_cutoff) && d_cutoff > 0.0f)
                    ? std::clamp(d_cutoff, 1e-4f, 1e4f)
                    : 1.0f) {}

float OneEuroFilter::filter(float x, float dt) {
    if (!std::isfinite(x)) {
        return initialized_ ? x_hat_ : 0.0f;
    }
    if (!initialized_) {
        initialized_ = true;
        x_hat_ = x;
        dx_hat_ = 0.0f;
        return x_hat_;
    }
    if (!std::isfinite(dt) || dt <= 1e-5f) {
        return x_hat_;
    }
    const float dx = (x - x_hat_) / dt;
    if (!std::isfinite(dx)) {
        x_hat_ = x;
        dx_hat_ = 0.0f;
        return x_hat_;
    }
    const float a_d = one_euro_alpha(d_cutoff_, dt);
    const float next_dx = a_d * dx + (1.0f - a_d) * dx_hat_;
    if (!std::isfinite(next_dx)) {
        x_hat_ = x;
        dx_hat_ = 0.0f;
        return x_hat_;
    }
    dx_hat_ = next_dx;

    const float cutoff = min_cutoff_ + beta_ * std::abs(dx_hat_);
    const float a = std::isfinite(cutoff) ? one_euro_alpha(cutoff, dt) : 1.0f;
    const float next_x = a * x + (1.0f - a) * x_hat_;
    x_hat_ = std::isfinite(next_x) ? next_x : x;
    return x_hat_;
}

AutoFramer::AutoFramer(const AutoFrameConfig& cfg) : cfg_(cfg) {
    if (!std::isfinite(cfg_.target_aspect) || cfg_.target_aspect <= 0.0f) {
        cfg_.target_aspect = 0.0f;
    } else {
        cfg_.target_aspect = std::clamp(cfg_.target_aspect, kMinAspect, kMaxAspect);
    }
    cfg_.face_fill = clamp_finite(cfg_.face_fill, 0.12f, 0.85f, 0.34f);
    cfg_.headroom = clamp_finite(cfg_.headroom, 0.18f, 0.65f, 0.42f);
    cfg_.min_zoom = clamp_finite(cfg_.min_zoom, 1.0f, 6.0f, 1.0f);
    cfg_.max_zoom = clamp_finite(cfg_.max_zoom, cfg_.min_zoom, 6.0f, std::max(cfg_.min_zoom, 2.4f));
    cfg_.smooth_tau_sec = clamp_finite(cfg_.smooth_tau_sec, AutoFrameConfig::kMinSmoothTauSec, 3.0f, 0.45f);
    cfg_.deadzone = clamp_finite(cfg_.deadzone, 0.0f, 0.35f, 0.045f);
    cfg_.lost_hold_ms = std::clamp<int64_t>(cfg_.lost_hold_ms, 0, 600000);
}

void AutoFramer::reset() {
    force_recenter_ = true;
    face_lost_expired_ = false;
    pan_latched_ = true;
    zoom_latched_ = true;
    has_last_face_ = false;
    face_x_filter_.reset();
    face_y_filter_.reset();
    face_scale_filter_.reset();
    motion_.reset();
}

void AutoFramer::FaceMotionTracker::update(bool has_face, float nx, float ny, float nh,
                                           int64_t now_ms, FramingState& state) {
    const auto report = [&] {
        state.motion_vx = clamp_finite(vx, -1.0f, 1.0f, 0.0f);
        state.motion_vy = clamp_finite(vy, -1.0f, 1.0f, 0.0f);
        state.motion_energy = clamp_finite(energy, 0.0f, 1.0f, 0.0f);
    };
    if (has_face && (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nh))) {
        has_face = false;
    }

    if (has_update && now_ms < last_update_ms) {
        report();
        return;
    }

    const int64_t face_dt_ms = has_prev
                                   ? saturating_sub_i64(now_ms, prev_face_ms)
                                   : -1;
    if (has_face && has_prev && face_dt_ms < 4) {
        report();
        return;
    }

    const int64_t decay_dt_ms = has_update
                                    ? saturating_sub_i64(now_ms, last_update_ms)
                                    : 0;
    const float decay_dt = (decay_dt_ms > 0)
                               ? std::clamp(static_cast<float>(decay_dt_ms) * 0.001f, 0.0f, 5.0f)
                               : 0.0f;
    const float face_dt = (face_dt_ms > 0) ? (static_cast<float>(face_dt_ms) * 0.001f) : 0.0f;

    if (has_face && has_prev && face_dt_ms >= 4 && face_dt_ms < 350) {
        auto deadband = [](float v, float db) {
            if (std::abs(v) <= db) return 0.0f;
            return (v > 0.0f) ? (v - db) : (v + db);
        };
        const float rvx = deadband((nx - prev_x) / face_dt, 0.03f);
        const float rvy = deadband((ny - prev_y) / face_dt, 0.03f);
        const float rvz = deadband((nh - prev_h) / face_dt, 0.025f);

        const float goal_vx = std::tanh(rvx * 1.45f);
        const float goal_vy = std::tanh(rvy * 1.45f);
        const float raw_speed = std::hypot(rvx, rvy) * 1.25f + std::abs(rvz) * 2.2f;
        const float goal_energy = std::clamp(std::tanh(raw_speed * 0.95f), 0.0f, 1.0f);

        const float a_vel = 1.0f - std::exp(-face_dt / 0.08f);
        const float a_e = 1.0f - std::exp(-face_dt / (goal_energy > energy ? 0.06f : 0.28f));
        vx += (goal_vx - vx) * a_vel;
        vy += (goal_vy - vy) * a_vel;
        energy += (goal_energy - energy) * a_e;
    } else if (decay_dt > 0.0f) {
        const float decay = std::exp(-decay_dt / 0.22f);
        vx *= decay;
        vy *= decay;
        energy *= decay;
    }

    if (has_face) {
        if (!has_prev || face_dt_ms >= 4) {
            prev_x = nx;
            prev_y = ny;
            prev_h = nh;
            prev_face_ms = now_ms;
            has_prev = true;
        }
    } else if (has_prev && saturating_sub_i64(now_ms, prev_face_ms) >= 350) {
        has_prev = false;
    }
    last_update_ms = now_ms;
    has_update = true;

    if (std::abs(vx) < 1e-4f) vx = 0.0f;
    if (std::abs(vy) < 1e-4f) vy = 0.0f;
    if (energy < 1e-4f) energy = 0.0f;

    report();
}

int AutoFramer::select_face(const std::vector<FaceBox>& faces, int src_w, int src_h, int64_t now_ms) const {
    if (faces.empty()) return -1;

    const float sw = static_cast<float>(std::max(1, src_w));
    const float sh = static_cast<float>(std::max(1, src_h));
    const float inv_area = 1.0f / (sw * sh);
    const bool use_continuity =
        has_last_face_ &&
        saturating_sub_i64(now_ms, last_face_ms_) <= std::max<int64_t>(1500, cfg_.lost_hold_ms);

    int best_idx = -1;
    float best_rank = -1.0f;
    for (size_t i = 0; i < faces.size(); ++i) {
        const auto& f = faces[i];
        if (!is_valid_face_box(f)) {
            continue;
        }
        const float bw = std::max(1.0f, f.x2 - f.x1);
        const float bh = std::max(1.0f, f.y2 - f.y1);
        const float area_norm = bw * bh * inv_area;
        const float size_weight = 0.25f + std::sqrt(std::max(0.0f, area_norm));

        float rank = f.score * size_weight;
        if (use_continuity) {
            const float cx = 0.5f * f.x1 + 0.5f * f.x2;
            const float cy = 0.5f * f.y1 + 0.5f * f.y2;
            const float dx = (cx - last_face_cx_) / sw;
            const float dy = (cy - last_face_cy_) / sh;
            const float dist = std::hypot(dx, dy);
            const float prox = std::exp(-dist * 5.0f);
            rank *= (0.35f + 0.65f * prox);
        }
        if (std::isfinite(rank) && rank > best_rank) {
            best_rank = rank;
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}

FramingResult AutoFramer::update_disabled(const std::vector<FaceBox>& faces, int tracked_idx,
                                          float sw, float sh, float max_w, float max_h, int64_t now_ms) {
    FramingResult res{};
    res.tracked_face_index = tracked_idx;
    const bool has_face = (tracked_idx >= 0);
    const bool backwards_ts = has_last_ms_ && (now_ms < last_ms_);
    if (!backwards_ts) {
        has_last_ms_ = true;
        last_ms_ = now_ms;
    }

    if (has_face && !backwards_ts && (!has_last_face_ || now_ms >= last_face_ms_)) {
        const auto& f = faces[static_cast<size_t>(tracked_idx)];
        has_last_face_ = true;
        last_face_cx_ = 0.5f * f.x1 + 0.5f * f.x2;
        last_face_cy_ = 0.5f * f.y1 + 0.5f * f.y2;
        last_face_ms_ = now_ms;
    }

    const float crop_w = std::min(sw, max_w);
    const float crop_h = std::min(sh, max_h);
    const float cx = sw * 0.5f;
    const float cy = sh * 0.5f;
    res.crop_px = {
        std::clamp(cx - crop_w * 0.5f, 0.0f, std::max(0.0f, sw - crop_w)),
        std::clamp(cy - crop_h * 0.5f, 0.0f, std::max(0.0f, sh - crop_h)),
        crop_w,
        crop_h,
    };
    res.state.camera_enabled = true;
    res.state.auto_frame = false;
    res.state.tracking = has_face;
    res.state.holding = false;
    res.state.x = res.crop_px.x / sw;
    res.state.y = res.crop_px.y / sh;
    res.state.w = res.crop_px.w / sw;
    res.state.h = res.crop_px.h / sh;
    res.state.zoom = 1.0f;
    res.state.timestamp_ms = backwards_ts ? last_ms_ : now_ms;
    res.state.seq = ++seq_;
    populate_face_boxes(faces, tracked_idx, sw, sh, res.crop_px, res.state);
    const bool motion_has_face = has_face && !backwards_ts;
    motion_.update(motion_has_face, res.state.face.x, res.state.face.y, res.state.face.h, now_ms, res.state);
    return res;
}

AutoFramer::FramingTarget AutoFramer::compute_face_target(const std::vector<FaceBox>& faces, int tracked_idx,
                                                          float sw, float sh, float ar,
                                                          float min_crop_h, float max_crop_h,
                                                          int64_t now_ms, bool backwards_ts) {
    FramingTarget target{sw * 0.5f, sh * 0.5f, max_crop_h, false, false};

    if (tracked_idx >= 0) {
        if (!backwards_ts && (!has_last_face_ || now_ms >= last_face_ms_)) {
            const auto& f = faces[static_cast<size_t>(tracked_idx)];
            const float box_cx = 0.5f * f.x1 + 0.5f * f.x2;
            const float box_cy = 0.5f * f.y1 + 0.5f * f.y2;
            const float box_w = std::max(1.0f, f.x2 - f.x1);
            const float box_h = std::max(1.0f, f.y2 - f.y1);

            // Landmark-stabilized anchor & geometric-mean face scale:
            // immune to jaw/mouth opening while talking and detector stride jumps.
            float raw_cx = box_cx;
            float raw_cy = box_cy;
            if (f.has_landmarks && has_finite_landmarks(f)) {
                const float eye_mid_x = 0.5f * f.landmarks[0].x + 0.5f * f.landmarks[1].x;
                const float eye_mid_y = 0.5f * f.landmarks[0].y + 0.5f * f.landmarks[1].y;
                const float nose_x = f.landmarks[2].x;
                const float cand_cx = 0.50f * box_cx + 0.35f * eye_mid_x + 0.15f * nose_x;
                const float cand_cy = 0.55f * (eye_mid_y + 0.16f * box_h) + 0.45f * box_cy;
                if (std::isfinite(cand_cx) && std::isfinite(cand_cy)) {
                    raw_cx = cand_cx;
                    raw_cy = cand_cy;
                }
            }
            const float box_w_norm = box_w / sh;
            const float box_h_norm = box_h / sh;
            const float geo_h_norm = 1.18f * std::sqrt(box_w_norm) * std::sqrt(box_h_norm);
            const float raw_h_norm = 0.65f * geo_h_norm + 0.35f * box_h_norm;
            // Incorporate portrait/square width constraint BEFORE outlier clamping and 1-Euro filtering
            // so portrait crops get full spike rejection and smoothing.
            const float width_constrained_h_norm =
                (box_w_norm / std::min(0.85f, cfg_.face_fill * 1.45f)) * (cfg_.face_fill / ar);
            float raw_scale_norm = clamp_finite(
                std::max(raw_h_norm, width_constrained_h_norm),
                0.0f, kMaxScaleNorm, kMaxScaleNorm);

            const int64_t face_dt_ms = has_last_face_
                                           ? saturating_sub_i64(now_ms, last_face_ms_)
                                           : 0;

            // If returning after post-hold zoom-out or a long disappearance, reset pre-filters cleanly
            // BEFORE the ±18% outlier clamp so the returning face isn't clamped to stale scale.
            if (face_lost_expired_ ||
                (has_last_face_ && face_dt_ms > std::max<int64_t>(500, cfg_.lost_hold_ms))) {
                face_x_filter_.reset();
                face_y_filter_.reset();
                face_scale_filter_.reset();
            }
            face_lost_expired_ = false;

            const float face_dt = (has_last_face_ && face_dt_ms > 0)
                                      ? std::clamp(static_cast<float>(face_dt_ms) * 0.001f, 0.0f, 1.0f)
                                      : 0.0f;

            // Clamp single-frame outlier spikes in face scale (>18%) before 1-Euro filtering
            if (face_scale_filter_.initialized() && face_dt > 0.0f && face_dt < 0.15f) {
                const float prev_s = face_scale_filter_.value();
                const float max_step = prev_s * 0.18f;
                raw_scale_norm = std::clamp(raw_scale_norm, prev_s - max_step, prev_s + max_step);
            }

            const float filt_cx = face_x_filter_.filter(raw_cx / sw, face_dt) * sw;
            const float filt_cy = face_y_filter_.filter(raw_cy / sh, face_dt) * sh;
            const float filt_h = face_scale_filter_.filter(raw_scale_norm, face_dt) * sh;

            has_last_face_ = true;
            last_face_cx_ = filt_cx;
            last_face_cy_ = filt_cy;
            last_face_ms_ = now_ms;

            const float desired_h = filt_h / cfg_.face_fill;
            const float clamped_h = std::clamp(desired_h, min_crop_h, max_crop_h);
            const float target_w = std::min(sw, clamped_h * ar);
            const float clamped_target_h = std::min(sh, clamped_h);
            target.h = clamped_target_h;

            const float half_tw = target_w * 0.5f;
            const float half_th = clamped_target_h * 0.5f;
            target.cx = std::clamp(filt_cx, half_tw, std::max(half_tw, sw - half_tw));
            target.cy = std::clamp(filt_cy + (0.5f - cfg_.headroom) * clamped_target_h,
                                   half_th, std::max(half_th, sh - half_th));
        } else {
            target.cx = cur_cx_;
            target.cy = cur_cy_;
            target.h = cur_h_;
        }
    } else if (initialized_) {
        if (backwards_ts) {
            target.holding = has_last_face_ && !face_lost_expired_ &&
                             saturating_sub_i64(last_ms_, last_face_ms_) <= cfg_.lost_hold_ms;
            target.cx = cur_cx_;
            target.cy = cur_cy_;
            target.h = cur_h_;
        } else if (has_last_face_ &&
                   saturating_sub_i64(now_ms, last_face_ms_) <= cfg_.lost_hold_ms) {
            target.holding = true;
            target.cx = cur_cx_;
            target.cy = cur_cy_;
            target.h = cur_h_;
        } else {
            // Smoothly return all the way to centered full frame (bypass deadzone so zoom reaches 1.00x)
            face_lost_expired_ = true;
            target.cx = sw * 0.5f;
            target.cy = sh * 0.5f;
            target.h = max_crop_h;
            target.bypass_deadzone = true;
        }
    }

    return target;
}

void AutoFramer::step_gimbal(const FramingTarget& target, float sw, float max_h, float ar,
                             float dt, int64_t now_ms, bool backwards_ts) {
    if (!initialized_) {
        cur_cx_ = target.cx;
        cur_cy_ = target.cy;
        cur_h_ = target.h;
        vel_cx_ = 0.0f;
        vel_cy_ = 0.0f;
        vel_h_ = 0.0f;
        has_last_ms_ = true;
        last_ms_ = now_ms;
        initialized_ = true;
        force_recenter_ = false;
        pan_latched_ = false;
        zoom_latched_ = false;
        pan_engage_ = 0.0f;
        zoom_engage_ = 0.0f;
        return;
    }

    if (backwards_ts) {
        return;
    }

    has_last_ms_ = true;
    last_ms_ = now_ms;

    const float cur_w = cur_h_ * ar;
    const float pan_err = std::hypot((target.cx - cur_cx_) / std::max(1.0f, cur_w),
                                     (target.cy - cur_cy_) / std::max(1.0f, cur_h_));
    const float zoom_err = std::abs(target.h - cur_h_) / std::max(1.0f, cur_h_);

    const float pan_enter = cfg_.deadzone;
    const float pan_exit = cfg_.deadzone * 0.25f;
    const float zoom_enter = (cfg_.deadzone > 0.0f) ? std::max(0.06f, cfg_.deadzone * 2.2f) : 0.0f;
    const float zoom_exit = zoom_enter * 0.25f;

    bool bypass_deadzone = target.bypass_deadzone;
    if (force_recenter_) {
        bypass_deadzone = true;
        if (pan_err <= std::max(0.005f, pan_exit) && zoom_err <= std::max(0.008f, zoom_exit)) {
            force_recenter_ = false;
        }
    }

    if (bypass_deadzone) {
        pan_latched_ = true;
        zoom_latched_ = true;
    } else {
        if (!pan_latched_ && pan_err > pan_enter) {
            pan_latched_ = true;
        } else if (pan_latched_ && pan_err <= pan_exit) {
            pan_latched_ = false;
        }
        if (!zoom_latched_ && zoom_err > zoom_enter) {
            zoom_latched_ = true;
        } else if (zoom_latched_ && zoom_err <= zoom_exit) {
            zoom_latched_ = false;
        }
    }

    if (dt > 0.0f) {
        // Smoothly ramp deadzone engagement [0, 1] so motion starts & stops with C2 continuity
        const float pan_goal = pan_latched_ ? 1.0f : 0.0f;
        const float zoom_goal = zoom_latched_ ? 1.0f : 0.0f;
        const float ramp_up = 1.0f - std::exp(-dt / 0.14f);
        const float ramp_dn = 1.0f - std::exp(-dt / 0.22f);
        pan_engage_ += (pan_goal - pan_engage_) * (pan_latched_ ? ramp_up : ramp_dn);
        zoom_engage_ += (zoom_goal - zoom_engage_) * (zoom_latched_ ? ramp_up : ramp_dn);

        const float eff_cx = cur_cx_ + pan_engage_ * (target.cx - cur_cx_);
        const float eff_cy = cur_cy_ + pan_engage_ * (target.cy - cur_cy_);
        const float eff_h = cur_h_ + zoom_engage_ * (target.h - cur_h_);

        const float omega_pan = 2.0f / cfg_.smooth_tau_sec;
        const float omega_zoom = 2.0f / (cfg_.smooth_tau_sec * 2.2f);
        const float max_pan_vel = 1.5f * sw;
        const float max_zoom_vel = 0.65f * max_h;

        step_critically_damped_spring(cur_cx_, vel_cx_, eff_cx, omega_pan, max_pan_vel, dt);
        step_critically_damped_spring(cur_cy_, vel_cy_, eff_cy, omega_pan, max_pan_vel, dt);
        step_critically_damped_spring(cur_h_, vel_h_, eff_h, omega_zoom, max_zoom_vel, dt);
    }
}

CropRect AutoFramer::clamp_and_build_crop(float sw, float sh, float ar,
                                          float min_crop_h, float max_crop_h) {
    // Clamp inside source bounds and zero outward velocity on boundary contact
    const float clamped_h = std::clamp(cur_h_, min_crop_h, max_crop_h);
    if (clamped_h != cur_h_) {
        cur_h_ = clamped_h;
        vel_h_ = 0.0f;
    }
    const float final_w = std::min(sw, cur_h_ * ar);
    const float final_h = std::min(sh, final_w / ar);

    const float half_fw = final_w * 0.5f;
    const float half_fh = final_h * 0.5f;
    const float clamped_cx = std::clamp(cur_cx_, half_fw, std::max(half_fw, sw - half_fw));
    if (clamped_cx != cur_cx_) {
        cur_cx_ = clamped_cx;
        vel_cx_ = 0.0f;
    }
    const float clamped_cy = std::clamp(cur_cy_, half_fh, std::max(half_fh, sh - half_fh));
    if (clamped_cy != cur_cy_) {
        cur_cy_ = clamped_cy;
        vel_cy_ = 0.0f;
    }

    return CropRect{
        std::clamp(cur_cx_ - final_w * 0.5f, 0.0f, std::max(0.0f, sw - final_w)),
        std::clamp(cur_cy_ - final_h * 0.5f, 0.0f, std::max(0.0f, sh - final_h)),
        final_w,
        final_h,
    };
}

FramingResult AutoFramer::update(const std::vector<FaceBox>& faces, int src_w, int src_h, int64_t now_ms) {
    src_w = std::max(1, src_w);
    src_h = std::max(1, src_h);
    const float sw = static_cast<float>(src_w);
    const float sh = static_cast<float>(src_h);
    const float ar = (cfg_.target_aspect > 0.0f) ? cfg_.target_aspect : (sw / sh);

    if (last_src_w_ != src_w || last_src_h_ != src_h) {
        initialized_ = false;
        face_lost_expired_ = false;
        has_last_face_ = false;
        has_last_ms_ = false;
        last_ms_ = 0;
        motion_.reset();
        face_x_filter_.reset();
        face_y_filter_.reset();
        face_scale_filter_.reset();
        last_src_w_ = src_w;
        last_src_h_ = src_h;
    }

    float max_w = sw;
    float max_h = sh;
    compute_max_crop(src_w, src_h, cfg_.target_aspect, max_w, max_h);

    const int tracked_idx = select_face(faces, src_w, src_h, now_ms);
    if (!cfg_.enabled) {
        return update_disabled(faces, tracked_idx, sw, sh, max_w, max_h, now_ms);
    }

    const bool has_face = (tracked_idx >= 0);
    const bool backwards_ts = initialized_ && (now_ms < last_ms_);
    const int64_t dt_ms = initialized_ ? saturating_sub_i64(now_ms, last_ms_) : 0;
    const float dt = (dt_ms > 0)
                         ? std::clamp(static_cast<float>(dt_ms) * 0.001f, 0.0f, 0.20f)
                         : 0.0f;
    const float min_crop_h = max_h / cfg_.max_zoom;
    const float max_crop_h = max_h / cfg_.min_zoom;

    const FramingTarget target = compute_face_target(
        faces, tracked_idx, sw, sh, ar, min_crop_h, max_crop_h, now_ms, backwards_ts);
    step_gimbal(target, sw, max_h, ar, dt, now_ms, backwards_ts);

    FramingResult res{};
    res.tracked_face_index = tracked_idx;
    res.crop_px = clamp_and_build_crop(sw, sh, ar, min_crop_h, max_crop_h);

    res.state.camera_enabled = true;
    res.state.auto_frame = true;
    res.state.tracking = has_face;
    res.state.holding = target.holding;
    res.state.x = res.crop_px.x / sw;
    res.state.y = res.crop_px.y / sh;
    res.state.w = res.crop_px.w / sw;
    res.state.h = res.crop_px.h / sh;
    res.state.zoom = max_h / std::max(1.0f, res.crop_px.h);
    res.state.timestamp_ms = backwards_ts ? last_ms_ : now_ms;
    res.state.seq = ++seq_;
    populate_face_boxes(faces, tracked_idx, sw, sh, res.crop_px, res.state);
    const bool motion_has_face = has_face && !backwards_ts && face_scale_filter_.initialized();
    motion_.update(motion_has_face,
                   motion_has_face ? (last_face_cx_ / sw) : 0.5f,
                   motion_has_face ? (last_face_cy_ / sh) : 0.5f,
                   motion_has_face ? face_scale_filter_.value() : 0.25f,
                   now_ms,
                   res.state);

    return res;
}

std::string framing_state_to_json(const FramingState& st) {
    std::ostringstream os = make_json_stream();
    os << "{"
       << "\"camera_enabled\":" << (st.camera_enabled ? "true" : "false") << ","
       << "\"auto_frame\":" << (st.auto_frame ? "true" : "false") << ","
       << "\"tracking\":" << (st.tracking ? "true" : "false") << ","
       << "\"holding\":" << (st.holding ? "true" : "false") << ","
       << "\"zoom\":" << sanitize_finite(st.zoom, 1.0f) << ","
       << "\"crop\":{"
       << "\"x\":" << sanitize_finite(st.x, 0.0f) << ","
       << "\"y\":" << sanitize_finite(st.y, 0.0f) << ","
       << "\"w\":" << sanitize_finite(st.w, 1.0f) << ","
       << "\"h\":" << sanitize_finite(st.h, 1.0f)
       << "},"
       << "\"face\":";
    write_box_json(os, st.face);
    os << ",\"face_rel\":";
    write_box_json(os, st.face_rel);
    os << ",\"motion\":{"
       << "\"vx\":" << sanitize_finite(st.motion_vx, 0.0f) << ","
       << "\"vy\":" << sanitize_finite(st.motion_vy, 0.0f) << ","
       << "\"energy\":" << sanitize_finite(st.motion_energy, 0.0f)
       << "}";
    os << ",\"ts\":" << st.timestamp_ms << ","
       << "\"seq\":" << st.seq
       << "}";
    return os.str();
}

static std::string aspect_range_error(const std::string& spec) {
    return "Aspect ratio out of supported range [" + format_fixed(kMinAspect, 1) + ", " +
           format_fixed(kMaxAspect, 1) + "]: " + spec;
}

bool parse_aspect_ratio(const std::string& spec, float& out_aspect, std::string& err) {
    const std::string s = to_lower(trim(spec));
    if (s.empty() || s == "auto" || s == "source") {
        out_aspect = 0.0f;
        return true;
    }
    const size_t sep = s.find_first_of(":/");
    if (sep != std::string::npos) {
        float w = 0.0f;
        float h = 0.0f;
        if (!parse_strict_float(s.substr(0, sep), w) ||
            !parse_strict_float(s.substr(sep + 1), h)) {
            err = "Invalid aspect ratio '" + spec + "' (expected e.g. auto, 16:9, 4:3, 1:1, 9:16)";
            return false;
        }
        if (!(w > 0.0f && h > 0.0f)) {
            err = "Invalid aspect ratio '" + spec + "' (width and height must be > 0)";
            return false;
        }
        const float ar = w / h;
        if (!std::isfinite(ar) || ar < kMinAspect || ar > kMaxAspect) {
            err = aspect_range_error(spec);
            return false;
        }
        out_aspect = ar;
        return true;
    }
    float ar = 0.0f;
    if (!parse_strict_float(s, ar)) {
        err = "Invalid aspect ratio '" + spec + "' (expected e.g. auto, 16:9, 4:3, 1:1, 9:16)";
        return false;
    }
    if (!std::isfinite(ar) || ar < kMinAspect || ar > kMaxAspect) {
        err = aspect_range_error(spec);
        return false;
    }
    out_aspect = ar;
    return true;
}

std::string output_size_range() {
    const std::string lo = "[" + std::to_string(kMinFrameDim) + "..";
    return lo + std::to_string(kMaxOutputWidth) + "]x" + lo + std::to_string(kMaxOutputHeight) + "]";
}

bool parse_frame_size(const std::string& spec, int& out_w, int& out_h, std::string& err) {
    const std::string s = to_lower(trim(spec));
    if (s.empty() || s == "auto") {
        out_w = 0;
        out_h = 0;
        return true;
    }
    const size_t sep = s.find('x');
    if (sep == std::string::npos) {
        err = "Invalid frame size '" + spec + "' (expected WxH, e.g. 1280x720 or 720x720)";
        return false;
    }
    int w = 0;
    int h = 0;
    if (!parse_strict_int(s.substr(0, sep), w) ||
        !parse_strict_int(s.substr(sep + 1), h)) {
        err = "Invalid frame size '" + spec + "' (expected WxH, e.g. 1280x720)";
        return false;
    }
    if (w < kMinFrameDim || w > kMaxOutputWidth || h < kMinFrameDim || h > kMaxOutputHeight) {
        err = "Frame size out of range " + output_size_range() + ": " + spec;
        return false;
    }
    out_w = w;
    out_h = h;
    return true;
}

void compute_output_dimensions(int src_w, int src_h, float target_aspect,
                               int req_w, int req_h, int& out_w, int& out_h) {
    src_w = std::max(kMinFrameDim, src_w);
    src_h = std::max(kMinFrameDim, src_h);
    if (req_w > 0 && req_h > 0) {
        out_w = std::clamp(req_w, kMinFrameDim, kMaxOutputWidth);
        out_h = std::clamp(req_h, kMinFrameDim, kMaxOutputHeight);
    } else {
        float max_w = static_cast<float>(src_w);
        float max_h = static_cast<float>(src_h);
        compute_max_crop(src_w, src_h, target_aspect, max_w, max_h);
        constexpr float limit_w = kMaxOutputWidth;
        constexpr float limit_h = kMaxOutputHeight;
        if (max_w > limit_w || max_h > limit_h) {
            const float scale = std::min(limit_w / max_w, limit_h / max_h);
            max_w *= scale;
            max_h *= scale;
        }
        out_w = std::clamp(static_cast<int>(std::lround(max_w)), kMinFrameDim, kMaxOutputWidth);
        out_h = std::clamp(static_cast<int>(std::lround(max_h)), kMinFrameDim, kMaxOutputHeight);
    }
    out_w = std::max(kMinFrameDim, out_w & ~1);
    out_h = std::max(kMinFrameDim, out_h & ~1);
}

void crop_and_resize_rgb(const uint8_t* src_rgb, int src_w, int src_h,
                         const CropRect& crop,
                         uint8_t* dst_rgb, int dst_w, int dst_h) {
    if (!src_rgb || !dst_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }

    const float sw_f = static_cast<float>(src_w);
    const float sh_f = static_cast<float>(src_h);
    const float cw = clamp_finite(crop.w, 1.0f, sw_f, sw_f);
    const float ch = clamp_finite(crop.h, 1.0f, sh_f, sh_f);
    const float cx = clamp_finite(crop.x, 0.0f, std::max(0.0f, sw_f - cw), 0.0f);
    const float cy = clamp_finite(crop.y, 0.0f, std::max(0.0f, sh_f - ch), 0.0f);

    if (dst_w == src_w && dst_h == src_h &&
        std::abs(cx) < 1e-3f && std::abs(cy) < 1e-3f &&
        std::abs(cw - sw_f) < 1e-3f &&
        std::abs(ch - sh_f) < 1e-3f) {
        std::memcpy(dst_rgb, src_rgb, static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3);
        return;
    }

    const float scale_x = cw / static_cast<float>(dst_w);
    const float scale_y = ch / static_cast<float>(dst_h);
    const float max_sx = static_cast<float>(src_w - 1);
    const float max_sy = static_cast<float>(src_h - 1);

    const size_t dst_w_sz = static_cast<size_t>(dst_w);
    thread_local std::vector<BilinearTapX> x_taps;
    if (x_taps.size() != dst_w_sz) {
        x_taps.resize(dst_w_sz);
    }
    for (int ox = 0; ox < dst_w; ++ox) {
        const float sx = std::clamp(cx + (static_cast<float>(ox) + 0.5f) * scale_x - 0.5f, 0.0f, max_sx);
        const int x0 = static_cast<int>(sx);
        const int x1 = std::min(x0 + 1, src_w - 1);
        const int fx = std::clamp(static_cast<int>((sx - static_cast<float>(x0)) * 256.0f + 0.5f), 0, 256);
        x_taps[static_cast<size_t>(ox)] = BilinearTapX{
            static_cast<size_t>(x0) * 3,
            static_cast<size_t>(x1) * 3,
            fx,
        };
    }

    const size_t src_stride = static_cast<size_t>(src_w) * 3;
    const size_t dst_stride = dst_w_sz * 3;

    // Horizontal pass, cached per source row: when zoomed in, neighbouring output rows share source
    // rows. Values are at most 255 * 256, so they fit 16 bits without losing precision.
    thread_local std::array<std::vector<uint16_t>, 2> rows;
    std::array<int, 2> cached_y{-1, -1};
    for (auto& row : rows) {
        row.resize(dst_stride);
    }
    const auto scaled_row = [&](int y, int keep_y) -> size_t {
        for (size_t slot = 0; slot < rows.size(); ++slot) {
            if (cached_y[slot] == y) return slot;
        }
        const size_t slot = (cached_y[0] == keep_y) ? 1 : 0;
        scale_row(src_rgb + static_cast<size_t>(y) * src_stride, src_stride - 3, x_taps, rows[slot].data());
        cached_y[slot] = y;
        return slot;
    };

    for (int oy = 0; oy < dst_h; ++oy) {
        const float sy = std::clamp(cy + (static_cast<float>(oy) + 0.5f) * scale_y - 0.5f, 0.0f, max_sy);
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const uint32_t fy = static_cast<uint32_t>(
            std::clamp(static_cast<int>((sy - static_cast<float>(y0)) * 256.0f + 0.5f), 0, 256));

        const uint16_t* top = rows[scaled_row(y0, y1)].data();
        const uint16_t* bottom = rows[scaled_row(y1, y0)].data();
        mix_rows(top, bottom, fy, dst_rgb + static_cast<size_t>(oy) * dst_stride, dst_stride);
    }
}

} // namespace ofe
