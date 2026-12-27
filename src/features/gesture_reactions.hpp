#pragma once

#include "features/geometry.hpp"
#include "features/vision_types.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ofe {

enum class HandPose {
    Unknown = 0,
    ThumbsUp,
    ThumbsDown,
    Peace,
    RockOn,
    OpenPalm,
    Fist,
};

enum class ReactionKind {
    None = 0,
    ThumbsUp,    // 1x thumbs up -> 👍 bubble
    ThumbsDown,  // 1x thumbs down -> 👎 bubble
    Fireworks,   // 2x thumbs up -> 🎆 fireworks
    Rain,        // 2x thumbs down -> 🌠 meteor shower
    Balloons,    // 1x peace -> 🎈 rising balloons
    Confetti,    // 2x peace -> 🎉 confetti cannons
    Hearts,      // 2-hand heart -> ❤️ floating hearts
    Lasers,      // 2x rock-on -> 🎸 music icons
};

// What --reaction-hold-ms and --reaction-cooldown-ms accept (from 0).
inline constexpr int64_t kMaxReactionHoldMs = 600000;
inline constexpr int64_t kMaxReactionCooldownMs = 600000;

struct ReactionConfig {
    int64_t hold_ms = 750;      // how long to hold a gesture steady before firing (Apple-like)
    int64_t cooldown_ms = 4000; // minimum cooldown after firing before next trigger
    int64_t duration_ms = 3500; // active animation display window
    int64_t flicker_ms = 260;   // brief dropout / 1-hand demotion tolerance while holding
    bool sparse_detections = false; // hands are not looked for in every frame: tolerate one missed detection
    int64_t release_ms = 500;   // continuous non-gesture time required to re-arm after firing
};

struct ReactionState {
    bool enabled = true;
    bool active = false;
    ReactionKind reaction = ReactionKind::None;
    std::string reaction_id = "none";
    std::string label;
    std::string emoji;
    uint64_t trigger_id = 0; // increments each time a new reaction fires (for animations)

    // Live detection feedback (for debug HUD)
    int hands_detected = 0;
    std::vector<std::string> hand_poses;
    std::string candidate_id = "none";
    float hold_progress = 0.0f; // [0, 1] while holding before trigger
    float anchor_x = 0.5f;      // normalized [0, 1] center X of gesture hands
    float anchor_y = 0.5f;      // normalized [0, 1] center Y of gesture hands
    NormalizedBox crop{};       // what /camera shows of the full camera frame; not valid: all of it
    int64_t timestamp_ms = 0;
    uint64_t seq = 0;
};

const char* hand_pose_name(HandPose pose);
const char* reaction_id_str(ReactionKind kind);
const char* reaction_label_str(ReactionKind kind);
const char* reaction_emoji_str(ReactionKind kind);
std::vector<std::string_view> reaction_ids(); // of every reaction except None
bool parse_reaction_name(std::string_view name, ReactionKind& out);

// Classify a single hand's 21 landmarks into an orientation/scale-invariant pose.
HandPose classify_hand_pose(const HandLandmarks& hand);

// Detect the Apple two-hand heart gesture from two hands' 21 landmarks.
bool is_two_hand_heart(const HandLandmarks& a, const HandLandmarks& b);

// Detect combined 1-hand / 2-hand Apple Reaction candidate from 0..2 hands.
ReactionKind detect_reaction_candidate(const std::vector<HandLandmarks>& hands);

class ReactionTrigger {
public:
    explicit ReactionTrigger(const ReactionConfig& cfg = ReactionConfig{});

    // Feed current frame's detected hands; returns updated ReactionState.
    ReactionState update(const std::vector<HandLandmarks>& hands, int frame_w, int frame_h, int64_t now_ms);

    // Manually trigger a reaction (e.g. via POST /api/reactions/trigger).
    ReactionState trigger_manual(ReactionKind kind, int64_t now_ms);

    // Expire an active reaction once now_ms reaches active_until_ms_ without running inference.
    // Returns true only on an active true -> false transition.
    bool expire_active(int64_t now_ms);

    // The camera is gone, and the hands with it: an outage must not count as holding a gesture.
    // Returns true if the state changed.
    bool lose_hands(int64_t now_ms);

    void set_crop(const NormalizedBox& crop) { state_.crop = crop; }

    const ReactionState& state() const { return state_; }
    const ReactionConfig& config() const { return cfg_; }

private:
    std::array<HandPose, 2> update_live_hand_feedback(const std::vector<HandLandmarks>& hands, int64_t now_ms);
    void update_anchor(const std::vector<HandLandmarks>& hands, const std::array<HandPose, 2>& poses,
                       ReactionKind candidate, int frame_w, int frame_h);
    void track_detection_spacing(int64_t now_ms);
    int64_t miss_tolerance_ms() const;
    float hold_progress(int64_t now_ms) const;
    void handle_no_candidate(int64_t now_ms);
    void fire_pending_reaction(int64_t now_ms);
    ReactionConfig cfg_;
    ReactionState state_{};

    ReactionKind pending_ = ReactionKind::None;
    int64_t pending_start_ms_ = 0;
    int64_t pending_last_seen_ms_ = 0;
    bool pending_dropped_ = false;
    int64_t active_until_ms_ = 0;
    int64_t cooldown_until_ms_ = 0;
    int64_t release_start_ms_ = 0;
    bool release_tracking_ = false;
    bool wait_release_ = false;
    bool has_last_ms_ = false;
    int64_t last_ms_ = 0;
    std::optional<int64_t> last_detection_ms_;
    std::array<int64_t, 3> detection_gaps_ms_{}; // the latest ones, in no particular order
    size_t next_gap_ = 0;
};

// Where to draw a reaction in the /camera picture: at the hand, or in the middle if none is in view
// (reactions started over HTTP).
std::pair<float, float> framed_anchor(const ReactionState& st);

std::string reaction_state_to_json(const ReactionState& st);

} // namespace ofe
