#include "features/gesture_reactions.hpp"

#include "features/format_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <sstream>

namespace ofe {

namespace {

// A hand gone for longer must hold its gesture again, however rarely hands are looked for.
constexpr int64_t kMaxMissToleranceMs = 3000;

inline float dist2d(const HandPoint& a, const HandPoint& b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

bool has_finite_hand_landmarks(const HandLandmarks& h) {
    for (const auto& p : h.points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
            return false;
        }
    }
    return true;
}

// Cosine of angle between segment (a -> b) and (b -> c); +1.0 = straight finger, <0.2 = bent/curled.
float joint_straightness(const HandPoint& a, const HandPoint& b, const HandPoint& c) {
    const float v1x = b.x - a.x;
    const float v1y = b.y - a.y;
    const float v2x = c.x - b.x;
    const float v2y = c.y - b.y;
    const float l1 = std::hypot(v1x, v1y);
    const float l2 = std::hypot(v2x, v2y);
    if (!std::isfinite(l1) || !std::isfinite(l2) || l1 < 1e-4f || l2 < 1e-4f) return 0.0f;
    return (v1x / l1) * (v2x / l2) + (v1y / l1) * (v2y / l2);
}

struct FingerState {
    bool extended = false;
    bool curled = false;
};

FingerState evaluate_finger(const HandLandmarks& h, int mcp, int pip, int tip) {
    const float d_tip = dist2d(h.points[0], h.points[tip]);
    const float d_pip = dist2d(h.points[0], h.points[pip]);
    const float d_mcp = dist2d(h.points[0], h.points[mcp]);
    const float straight = joint_straightness(h.points[mcp], h.points[pip], h.points[tip]);
    FingerState st;
    st.extended = (d_tip > d_pip * 1.06f) && (d_tip > d_mcp * 1.22f) && (straight > 0.25f);
    st.curled = (d_tip < d_pip * 1.12f) || (d_tip < d_mcp * 1.32f) || (straight < 0.35f);
    return st;
}

bool is_two_hand_promotion(ReactionKind from, ReactionKind to) {
    return (from == ReactionKind::ThumbsUp && to == ReactionKind::Fireworks) ||
           (from == ReactionKind::ThumbsDown && to == ReactionKind::Rain) ||
           (from == ReactionKind::Balloons && to == ReactionKind::Confetti);
}

bool is_two_hand_demotion(ReactionKind from, ReactionKind to) {
    return is_two_hand_promotion(to, from);
}

ReactionKind single_hand_reaction(HandPose p) {
    switch (p) {
        case HandPose::ThumbsUp: return ReactionKind::ThumbsUp;
        case HandPose::ThumbsDown: return ReactionKind::ThumbsDown;
        case HandPose::Peace: return ReactionKind::Balloons;
        default: return ReactionKind::None;
    }
}

ReactionKind detect_reaction_candidate_from_poses(const std::vector<HandLandmarks>& hands,
                                                  std::span<const HandPose> poses) {
    if (hands.empty() || poses.empty()) return ReactionKind::None;

    if (hands.size() >= 2 && poses.size() >= 2) {
        if (is_two_hand_heart(hands[0], hands[1])) {
            return ReactionKind::Hearts;
        }
        const HandPose p0 = poses[0];
        const HandPose p1 = poses[1];
        if (p0 == HandPose::ThumbsUp && p1 == HandPose::ThumbsUp) return ReactionKind::Fireworks;
        if (p0 == HandPose::ThumbsDown && p1 == HandPose::ThumbsDown) return ReactionKind::Rain;
        if (p0 == HandPose::Peace && p1 == HandPose::Peace) return ReactionKind::Confetti;
        if (p0 == HandPose::RockOn && p1 == HandPose::RockOn) return ReactionKind::Lasers;

        // Deterministic, order-independent 1-hand fallback for mixed two-hand poses
        const ReactionKind r0 = single_hand_reaction(p0);
        const ReactionKind r1 = single_hand_reaction(p1);
        if (r0 == ReactionKind::None) return r1;
        if (r1 == ReactionKind::None) return r0;
        return (static_cast<int>(r0) < static_cast<int>(r1)) ? r0 : r1;
    }

    return single_hand_reaction(poses[0]);
}

} // namespace

const char* hand_pose_name(HandPose pose) {
    switch (pose) {
        case HandPose::ThumbsUp: return "thumbs_up";
        case HandPose::ThumbsDown: return "thumbs_down";
        case HandPose::Peace: return "peace";
        case HandPose::RockOn: return "rock_on";
        case HandPose::OpenPalm: return "open_palm";
        case HandPose::Fist: return "fist";
        default: return "unknown";
    }
}

const char* reaction_id_str(ReactionKind kind) {
    switch (kind) {
        case ReactionKind::ThumbsUp: return "thumbs_up";
        case ReactionKind::ThumbsDown: return "thumbs_down";
        case ReactionKind::Fireworks: return "fireworks";
        case ReactionKind::Rain: return "rain";
        case ReactionKind::Balloons: return "balloons";
        case ReactionKind::Confetti: return "confetti";
        case ReactionKind::Hearts: return "hearts";
        case ReactionKind::Lasers: return "lasers";
        default: return "none";
    }
}

const char* reaction_label_str(ReactionKind kind) {
    switch (kind) {
        case ReactionKind::ThumbsUp: return "Thumbs Up";
        case ReactionKind::ThumbsDown: return "Thumbs Down";
        case ReactionKind::Fireworks: return "Fireworks";
        case ReactionKind::Rain: return "Rain";
        case ReactionKind::Balloons: return "Balloons";
        case ReactionKind::Confetti: return "Confetti";
        case ReactionKind::Hearts: return "Hearts";
        case ReactionKind::Lasers: return "Lasers";
        default: return "";
    }
}

const char* reaction_emoji_str(ReactionKind kind) {
    switch (kind) {
        case ReactionKind::ThumbsUp: return "👍";
        case ReactionKind::ThumbsDown: return "👎";
        case ReactionKind::Fireworks: return "🎆";
        case ReactionKind::Rain: return "🌧️";
        case ReactionKind::Balloons: return "🎈";
        case ReactionKind::Confetti: return "🎉";
        case ReactionKind::Hearts: return "❤️";
        case ReactionKind::Lasers: return "🤘";
        default: return "";
    }
}

bool parse_reaction_name(std::string_view name, ReactionKind& out) {
    const std::string s = to_lower(name);
    if (s == "thumbs_up" || s == "thumbsup" || s == "like") {
        out = ReactionKind::ThumbsUp;
        return true;
    }
    if (s == "thumbs_down" || s == "thumbsdown" || s == "dislike") {
        out = ReactionKind::ThumbsDown;
        return true;
    }
    if (s == "fireworks") {
        out = ReactionKind::Fireworks;
        return true;
    }
    if (s == "rain" || s == "storm") {
        out = ReactionKind::Rain;
        return true;
    }
    if (s == "balloons" || s == "peace") {
        out = ReactionKind::Balloons;
        return true;
    }
    if (s == "confetti") {
        out = ReactionKind::Confetti;
        return true;
    }
    if (s == "hearts" || s == "heart") {
        out = ReactionKind::Hearts;
        return true;
    }
    if (s == "lasers" || s == "laser" || s == "rock") {
        out = ReactionKind::Lasers;
        return true;
    }
    return false;
}

HandPose classify_hand_pose(const HandLandmarks& h) {
    if (!has_finite_hand_landmarks(h)) {
        return HandPose::Unknown;
    }

    const float palm = std::max(1.0f, dist2d(h.points[0], h.points[9]));

    const FingerState idx = evaluate_finger(h, 5, 6, 8);
    const FingerState mid = evaluate_finger(h, 9, 10, 12);
    const FingerState rng = evaluate_finger(h, 13, 14, 16);
    const FingerState pnk = evaluate_finger(h, 17, 18, 20);

    // 1. Peace / Victory: index + middle extended and separated, ring + pinky curled, upright
    if (idx.extended && mid.extended && rng.curled && pnk.curled &&
        !rng.extended && !pnk.extended) {
        const float tip_sep = dist2d(h.points[8], h.points[12]);
        const bool upright = (h.points[8].y < h.points[5].y) && (h.points[12].y < h.points[9].y);
        if (upright && tip_sep > palm * 0.18f) {
            return HandPose::Peace;
        }
    }

    // 2. Rock-On / Horns: index + pinky extended, middle + ring curled, upright
    if (idx.extended && pnk.extended && mid.curled && rng.curled &&
        !mid.extended && !rng.extended) {
        const bool upright = (h.points[8].y < h.points[5].y) && (h.points[20].y < h.points[17].y);
        if (upright) {
            return HandPose::RockOn;
        }
    }

    // 3. Thumbs Up / Thumbs Down: all 4 fingers curled, thumb clearly protruding up or down
    if (idx.curled && mid.curled && rng.curled && pnk.curled &&
        !idx.extended && !mid.extended && !rng.extended && !pnk.extended) {
        const float tx = h.points[4].x - h.points[2].x;
        const float ty = h.points[4].y - h.points[2].y;
        const float tlen = std::hypot(tx, ty);
        const float thumb_straight = joint_straightness(h.points[1], h.points[2], h.points[4]);
        const float far_from_idx = dist2d(h.points[4], h.points[5]);
        const float far_from_pnk = dist2d(h.points[4], h.points[17]);

        if (tlen > palm * 0.50f && thumb_straight > 0.30f &&
            far_from_idx > palm * 0.42f && far_from_pnk > palm * 0.60f) {
            const float min_knuckle_y = std::min({h.points[5].y, h.points[6].y, h.points[9].y, h.points[13].y});
            const float max_knuckle_y = std::max({h.points[5].y, h.points[6].y, h.points[9].y, h.points[13].y});
            if (ty < -0.55f * tlen && h.points[4].y < h.points[3].y &&
                h.points[4].y < min_knuckle_y - palm * 0.14f) {
                return HandPose::ThumbsUp;
            }
            if (ty > 0.55f * tlen && h.points[4].y > h.points[3].y &&
                h.points[4].y > max_knuckle_y + palm * 0.14f) {
                return HandPose::ThumbsDown;
            }
        }
        return HandPose::Fist;
    }

    if (idx.extended && mid.extended && rng.extended && pnk.extended) {
        return HandPose::OpenPalm;
    }
    return HandPose::Unknown;
}

bool is_two_hand_heart(const HandLandmarks& a, const HandLandmarks& b) {
    if (!has_finite_hand_landmarks(a) || !has_finite_hand_landmarks(b)) {
        return false;
    }

    const float palm_a = std::max(1.0f, dist2d(a.points[0], a.points[9]));
    const float palm_b = std::max(1.0f, dist2d(b.points[0], b.points[9]));
    const float avg_palm = 0.5f * palm_a + 0.5f * palm_b;
    if (!std::isfinite(avg_palm)) {
        return false;
    }

    // Hands separated horizontally (left & right forming a heart)
    const float wrist_dx = std::abs(a.points[0].x - b.points[0].x);
    if (!std::isfinite(wrist_dx) || !(wrist_dx >= avg_palm * 0.45f)) {
        return false;
    }

    // Index tips close together at top arch; thumb tips close together at bottom point
    const float idx_tip_dist = dist2d(a.points[8], b.points[8]);
    const float thumb_tip_dist = dist2d(a.points[4], b.points[4]);
    if (!(idx_tip_dist <= avg_palm * 0.88f && thumb_tip_dist <= avg_palm * 0.88f)) {
        return false;
    }

    // Index tips above thumb tips
    const float idx_mid_y = 0.5f * a.points[8].y + 0.5f * b.points[8].y;
    const float thumb_mid_y = 0.5f * a.points[4].y + 0.5f * b.points[4].y;
    const float vertical_gap = thumb_mid_y - idx_mid_y;
    if (!std::isfinite(vertical_gap) || !(vertical_gap >= avg_palm * 0.10f)) {
        return false;
    }

    // Index fingers form an arch (knuckles wider apart than touching tips)
    const float pip_dx = std::abs(a.points[6].x - b.points[6].x);
    if (!std::isfinite(pip_dx) || !(pip_dx >= idx_tip_dist)) {
        return false;
    }
    return true;
}

ReactionKind detect_reaction_candidate(const std::vector<HandLandmarks>& hands) {
    if (hands.empty()) return ReactionKind::None;
    std::array<HandPose, 2> poses{};
    const size_t n = std::min<size_t>(hands.size(), poses.size());
    for (size_t i = 0; i < n; ++i) {
        poses[i] = classify_hand_pose(hands[i]);
    }
    return detect_reaction_candidate_from_poses(hands, std::span<const HandPose>(poses.data(), n));
}

ReactionTrigger::ReactionTrigger(const ReactionConfig& cfg) : cfg_(cfg) {
    cfg_.hold_ms = std::clamp<int64_t>(cfg_.hold_ms, 0, kMaxReactionHoldMs);
    cfg_.cooldown_ms = std::clamp<int64_t>(cfg_.cooldown_ms, 0, kMaxReactionCooldownMs);
    cfg_.duration_ms = std::clamp<int64_t>(cfg_.duration_ms, 500, 10000);
    cfg_.flicker_ms = std::clamp<int64_t>(cfg_.flicker_ms, 0, 800);
    cfg_.release_ms = std::clamp<int64_t>(cfg_.release_ms, 100, 3000);
}

std::array<HandPose, 2> ReactionTrigger::update_live_hand_feedback(
    const std::vector<HandLandmarks>& hands, int64_t now_ms) {
    state_.enabled = true;
    state_.hands_detected = static_cast<int>(hands.size());
    state_.hand_poses.clear();
    state_.hand_poses.reserve(hands.size());
    std::array<HandPose, 2> first_poses{};
    for (size_t i = 0; i < hands.size(); ++i) {
        const HandPose pose = classify_hand_pose(hands[i]);
        if (i < first_poses.size()) {
            first_poses[i] = pose;
        }
        state_.hand_poses.emplace_back(hand_pose_name(pose));
    }
    state_.timestamp_ms = now_ms;
    ++state_.seq;
    return first_poses;
}

// A one-hand gesture is anchored at its own hand, everything else in the middle of all hands.
void ReactionTrigger::update_anchor(const std::vector<HandLandmarks>& hands, const std::array<HandPose, 2>& poses,
                                    ReactionKind candidate, int frame_w, int frame_h) {
    if (frame_w <= 0 || frame_h <= 0) return;
    const auto makes_candidate = [&](size_t i) {
        return i < poses.size() && candidate != ReactionKind::None && single_hand_reaction(poses[i]) == candidate;
    };
    bool one_hand = false;
    for (size_t i = 0; i < hands.size(); ++i) one_hand |= makes_candidate(i);

    float ax = 0.0f;
    float ay = 0.0f;
    int valid_anchors = 0;
    for (size_t i = 0; i < hands.size(); ++i) {
        const HandLandmarks& h = hands[i];
        if ((one_hand && !makes_candidate(i)) || !std::isfinite(h.cx) || !std::isfinite(h.cy)) continue;
        ax += h.cx;
        ay += h.cy;
        ++valid_anchors;
    }
    if (valid_anchors > 0) {
        state_.anchor_x = clamp_finite(
            (ax / static_cast<float>(valid_anchors)) / static_cast<float>(frame_w), 0.05f, 0.95f, 0.5f);
        state_.anchor_y = clamp_finite(
            (ay / static_cast<float>(valid_anchors)) / static_cast<float>(frame_h), 0.05f, 0.95f, 0.5f);
    }
}

void ReactionTrigger::track_detection_spacing(int64_t now_ms) {
    if (last_detection_ms_) {
        detection_gaps_ms_[next_gap_] =
            std::min(saturating_sub_i64(now_ms, *last_detection_ms_), kMaxMissToleranceMs);
        next_gap_ = (next_gap_ + 1) % detection_gaps_ms_.size();
    }
    last_detection_ms_ = now_ms;
}

// 2.5 times the usual spacing covers one missed detection but not two. The median ignores a single
// stall of the camera.
int64_t ReactionTrigger::miss_tolerance_ms() const {
    if (!cfg_.sparse_detections) return cfg_.flicker_ms;
    std::array<int64_t, 3> gaps = detection_gaps_ms_;
    std::sort(gaps.begin(), gaps.end());
    return std::clamp(gaps[1] * 5 / 2, cfg_.flicker_ms, kMaxMissToleranceMs);
}

float ReactionTrigger::hold_progress(int64_t now_ms) const {
    const int64_t held = saturating_sub_i64(now_ms, pending_start_ms_);
    if (held >= cfg_.hold_ms) return 1.0f; // also avoids 0 / 0
    return std::max(0.0f, static_cast<float>(held) / static_cast<float>(cfg_.hold_ms));
}

void ReactionTrigger::handle_no_candidate(int64_t now_ms) {
    if (wait_release_) {
        if (!release_tracking_) {
            release_start_ms_ = now_ms;
            release_tracking_ = true;
        } else if (saturating_sub_i64(now_ms, release_start_ms_) >= cfg_.release_ms) {
            wait_release_ = false;
            release_tracking_ = false;
            pending_ = ReactionKind::None;
            pending_dropped_ = false;
            release_start_ms_ = 0;
        }
    } else if (pending_ != ReactionKind::None) {
        if (saturating_sub_i64(now_ms, pending_last_seen_ms_) > miss_tolerance_ms()) {
            pending_ = ReactionKind::None;
            pending_dropped_ = false;
        } else {
            pending_dropped_ = true;
        }
    }
    state_.candidate_id = reaction_id_str(pending_);
    const bool in_cooldown = (state_.trigger_id > 0) && (now_ms < cooldown_until_ms_);
    state_.hold_progress =
        (pending_ != ReactionKind::None && !wait_release_ && !in_cooldown) ? hold_progress(now_ms) : 0.0f;
}

void ReactionTrigger::fire_pending_reaction(int64_t now_ms) {
    state_.active = true;
    state_.reaction = pending_;
    state_.reaction_id = reaction_id_str(pending_);
    state_.label = reaction_label_str(pending_);
    state_.emoji = reaction_emoji_str(pending_);
    ++state_.trigger_id;
    active_until_ms_ = saturating_add_i64(now_ms, cfg_.duration_ms);
    cooldown_until_ms_ = saturating_add_i64(now_ms, cfg_.cooldown_ms);
    wait_release_ = true;
    release_tracking_ = false;
    release_start_ms_ = 0;
    pending_ = ReactionKind::None;
    pending_dropped_ = false;
    state_.hold_progress = 1.0f;
}

bool ReactionTrigger::expire_active(int64_t now_ms) {
    if (!state_.active) {
        return false;
    }
    if (has_last_ms_ && now_ms < last_ms_) {
        return false;
    }
    if (now_ms < active_until_ms_) {
        return false;
    }
    has_last_ms_ = true;
    last_ms_ = now_ms;
    state_.active = false;
    state_.timestamp_ms = now_ms;
    ++state_.seq;
    return true;
}

ReactionState ReactionTrigger::update(const std::vector<HandLandmarks>& hands,
                                      int frame_w, int frame_h, int64_t now_ms) {
    if (has_last_ms_ && now_ms < last_ms_) {
        // Out-of-order / backwards timestamp: never rewind timestamp_ms, bump seq,
        // overwrite live hand feedback, or mutate pending/cooldown/release state.
        return state_;
    }
    has_last_ms_ = true;
    last_ms_ = now_ms;
    track_detection_spacing(now_ms);

    const std::array<HandPose, 2> first_poses = update_live_hand_feedback(hands, now_ms);

    if (state_.active && now_ms >= active_until_ms_) {
        state_.active = false;
    }

    const size_t top_n = std::min<size_t>(hands.size(), first_poses.size());
    const ReactionKind cand =
        detect_reaction_candidate_from_poses(hands, std::span<const HandPose>(first_poses.data(), top_n));
    update_anchor(hands, first_poses, cand, frame_w, frame_h);
    if (cand == ReactionKind::None) {
        handle_no_candidate(now_ms);
        return state_;
    }

    // Any active gesture resets the release timer so flickering hands cannot re-arm prematurely.
    release_tracking_ = false;
    release_start_ms_ = 0;

    if (wait_release_) {
        state_.candidate_id = reaction_id_str(cand);
        state_.hold_progress = 0.0f;
        return state_;
    }

    if (state_.trigger_id > 0 && now_ms < cooldown_until_ms_) {
        pending_ = ReactionKind::None;
        pending_dropped_ = false;
        state_.candidate_id = reaction_id_str(cand);
        state_.hold_progress = 0.0f;
        return state_;
    }

    if (pending_ != ReactionKind::None && pending_dropped_ &&
        saturating_sub_i64(now_ms, pending_last_seen_ms_) > miss_tolerance_ms()) {
        pending_ = ReactionKind::None;
        pending_dropped_ = false;
    }

    bool confirmed_this_frame = true;
    if (cand == pending_) {
        pending_last_seen_ms_ = std::max(pending_last_seen_ms_, now_ms);
        pending_dropped_ = false;
    } else if (is_two_hand_promotion(pending_, cand)) {
        // Seamlessly upgrade 1-hand hold to 2-hand reaction without firing the 1-hand version
        pending_ = cand;
        pending_last_seen_ms_ = std::max(pending_last_seen_ms_, now_ms);
        pending_dropped_ = false;
    } else if (is_two_hand_demotion(pending_, cand) &&
               saturating_sub_i64(now_ms, pending_last_seen_ms_) <= miss_tolerance_ms()) {
        // Ignore brief 1-hand flicker while holding a 2-hand gesture,
        // but do not fire the 2-hand reaction until 2 hands are confirmed again.
        confirmed_this_frame = false;
    } else {
        pending_ = cand;
        pending_start_ms_ = now_ms;
        pending_last_seen_ms_ = now_ms;
        pending_dropped_ = false;
    }

    state_.candidate_id = reaction_id_str(pending_);
    const int64_t held = saturating_sub_i64(now_ms, pending_start_ms_);
    state_.hold_progress = hold_progress(now_ms);

    if (confirmed_this_frame && held >= cfg_.hold_ms) {
        fire_pending_reaction(now_ms);
    }

    return state_;
}

ReactionState ReactionTrigger::trigger_manual(ReactionKind kind, int64_t now_ms) {
    if (std::string_view(reaction_id_str(kind)) == "none") {
        kind = ReactionKind::None;
    }
    if (!has_last_ms_ || now_ms > last_ms_) {
        has_last_ms_ = true;
        last_ms_ = now_ms;
    }
    const int64_t effective_ms = last_ms_;
    state_.enabled = true;
    state_.timestamp_ms = effective_ms;
    ++state_.seq;
    pending_ = ReactionKind::None;
    pending_dropped_ = false;
    state_.candidate_id = "none";
    state_.hold_progress = 0.0f;
    if (kind == ReactionKind::None) {
        state_.active = false;
        state_.reaction = ReactionKind::None;
        state_.reaction_id = reaction_id_str(ReactionKind::None);
        state_.label = reaction_label_str(ReactionKind::None);
        state_.emoji = reaction_emoji_str(ReactionKind::None);
        return state_;
    }
    const bool had_prev = (state_.trigger_id > 0);
    state_.active = true;
    state_.reaction = kind;
    state_.reaction_id = reaction_id_str(kind);
    state_.label = reaction_label_str(kind);
    state_.emoji = reaction_emoji_str(kind);
    ++state_.trigger_id;
    active_until_ms_ = saturating_add_i64(effective_ms, cfg_.duration_ms);
    const int64_t next_cd = saturating_add_i64(effective_ms, cfg_.cooldown_ms / 2);
    cooldown_until_ms_ = had_prev ? std::max(cooldown_until_ms_, next_cd) : next_cd;
    return state_;
}

std::pair<float, float> framed_anchor(const ReactionState& st) {
    if (st.hands_detected == 0) return {0.5f, 0.5f};
    const auto framed = [&](float at, float center, float size) {
        return clamp_finite(st.crop.valid ? (at - center) / std::max(size, 0.01f) + 0.5f : at, 0.0f, 1.0f, 0.5f);
    };
    return {framed(st.anchor_x, st.crop.x, st.crop.w), framed(st.anchor_y, st.crop.y, st.crop.h)};
}

std::string reaction_state_to_json(const ReactionState& st) {
    const auto [framed_x, framed_y] = framed_anchor(st);
    std::ostringstream os = make_json_stream();
    os << "{"
       << "\"enabled\":" << (st.enabled ? "true" : "false") << ","
       << "\"active\":" << (st.active ? "true" : "false") << ","
       << "\"reaction\":";
    write_json_string(os, st.reaction_id);
    os << ",\"label\":";
    write_json_string(os, st.label);
    os << ",\"emoji\":";
    write_json_string(os, st.emoji);
    os << ",\"trigger_id\":" << st.trigger_id << ","
       << "\"hands\":" << st.hands_detected << ","
       << "\"poses\":[";
    for (size_t i = 0; i < st.hand_poses.size(); ++i) {
        if (i > 0) os << ",";
        write_json_string(os, st.hand_poses[i]);
    }
    os << "],"
       << "\"candidate\":";
    write_json_string(os, st.candidate_id);
    os << ",\"progress\":" << sanitize_finite(st.hold_progress, 0.0f) << ","
       << "\"anchor\":{\"x\":" << sanitize_finite(st.anchor_x, 0.5f)
       << ",\"y\":" << sanitize_finite(st.anchor_y, 0.5f) << "},"
       << "\"framed_anchor\":{\"x\":" << framed_x
       << ",\"y\":" << framed_y << "},"
       << "\"ts\":" << st.timestamp_ms << ","
       << "\"seq\":" << st.seq
       << "}";
    return os.str();
}

} // namespace ofe
