#pragma once

#include "features/auto_framer.hpp"
#include "features/emotion_trigger.hpp"
#include "features/frame_motion.hpp"
#include "features/gesture_reactions.hpp"
#include "features/vision_types.hpp"

#include <algorithm>
#include <cstdint>

namespace ofe {

inline int sanitize_emotion_index(int index) {
    return (index >= 0 && index < kNumEmotions) ? index : kNeutralEmotionIndex;
}

inline bool emotion_state_changed(const EmotionState& prev, const EmotionState& next) {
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

struct SettledFramingParams {
    bool camera_enabled = true;
    bool auto_frame_enabled = true;
    int64_t now_ms = 0;
    uint64_t seq = 0;
};

inline FramingState make_capture_loss_framing_state(const FramingState& last_state,
                                                    const SettledFramingParams& params) {
    FramingState settled = last_state;
    settled.camera_enabled = params.camera_enabled;
    settled.auto_frame = params.auto_frame_enabled;
    settled.tracking = false;
    settled.holding = false;
    settled.motion_vx = 0.0f;
    settled.motion_vy = 0.0f;
    settled.motion_energy = 0.0f;
    settled.face = NormalizedBox{};
    settled.face_rel = NormalizedBox{};
    settled.timestamp_ms = params.now_ms;
    settled.seq = params.seq;
    return settled;
}

template <typename ReactionTriggerT, typename PublisherT>
inline bool expire_reaction_if_elapsed(ReactionTriggerT& reaction_trigger,
                                       PublisherT& publisher,
                                       int64_t now_ms) {
    if (!reaction_trigger.expire_active(now_ms)) {
        return false;
    }
    publisher.publish_reaction(reaction_trigger.state());
    return true;
}

struct CaptureLossSettleResult {
    bool published_emotion = false;
    bool published_reaction = false;
    bool published_framing = false;
};

template <typename EmotionTriggerT, typename CalibratorT,
          typename ReactionTriggerT, typename PublisherT>
struct CaptureLossContext {
    bool camera_enabled = true;
    bool auto_frame_enabled = true;
    bool emotion_enabled = false;
    bool reactions_active = false;
    bool reopening = false; // the camera is gone; false while frames are only late, e.g. at 1 FPS
    FrameMotionMeter& frame_motion;
    EmotionTriggerT& emotion_trigger;
    CalibratorT& calibrator;
    EmotionState& emotion_state;
    ReactionTriggerT& reaction_trigger;
    FramingState& last_framing_state;
    uint64_t& framing_seq;
    bool& framing_settled;
    PublisherT& publisher;
};

template <typename EmotionTriggerT, typename CalibratorT,
          typename ReactionTriggerT, typename PublisherT>
inline CaptureLossSettleResult settle_capture_loss_state(
    CaptureLossContext<EmotionTriggerT, CalibratorT, ReactionTriggerT, PublisherT>& ctx,
    int64_t now_ms) {
    CaptureLossSettleResult res{};
    ctx.frame_motion.reset();

    if (ctx.emotion_enabled) {
        const EmotionState prev = ctx.emotion_state;
        ctx.emotion_state = ctx.emotion_trigger.update_no_face(now_ms);
        ctx.emotion_state.calibrating = ctx.calibrator.is_calibrating();
        if (ctx.emotion_state.calibrating) {
            ctx.emotion_state.visible = false;
        }
        if (emotion_state_changed(prev, ctx.emotion_state)) {
            ctx.publisher.publish_emotion(ctx.emotion_state);
            res.published_emotion = true;
        }
    }

    if (ctx.reactions_active) {
        if (ctx.reopening && ctx.reaction_trigger.state().hands_detected > 0) {
            // The hands are out of view now. Otherwise the outage would count as holding the gesture.
            ctx.reaction_trigger.update({}, 0, 0, now_ms);
            ctx.publisher.publish_reaction(ctx.reaction_trigger.state());
            res.published_reaction = true;
        } else {
            res.published_reaction = expire_reaction_if_elapsed(ctx.reaction_trigger, ctx.publisher, now_ms);
        }
    }

    if (!ctx.framing_settled) {
        ctx.framing_seq = std::max(ctx.framing_seq, ctx.last_framing_state.seq) + 1;
        ctx.last_framing_state = make_capture_loss_framing_state(
            ctx.last_framing_state,
            SettledFramingParams{
                ctx.camera_enabled,
                ctx.auto_frame_enabled,
                now_ms,
                ctx.framing_seq,
            });
        ctx.publisher.publish_framing(ctx.last_framing_state);
        ctx.framing_settled = true;
        res.published_framing = true;
    }

    return res;
}

struct ControlPollResult {
    bool calibration_started = false;
    bool calibration_reset = false;
    bool framing_reset = false;
    ReactionKind manual_reaction = ReactionKind::None;
};

template <typename EmotionTriggerT, typename CalibratorT,
          typename AutoFramerT, typename ReactionTriggerT,
          typename ControlServerT>
struct ControlPollContext {
    bool emotion_enabled = false;
    bool camera_enabled = false;
    bool reactions_active = false;
    EmotionTriggerT& emotion_trigger;
    CalibratorT& calibrator;
    EmotionState& emotion_state;
    AutoFramerT& auto_framer;
    FrameMotionMeter& frame_motion;
    ReactionTriggerT& reaction_trigger;
    ControlServerT& server;
};

template <typename EmotionTriggerT, typename CalibratorT,
          typename AutoFramerT, typename ReactionTriggerT,
          typename ControlServerT>
inline ControlPollResult apply_control_requests(
    ControlPollContext<EmotionTriggerT, CalibratorT, AutoFramerT, ReactionTriggerT, ControlServerT>& ctx,
    int64_t poll_ms) {
    ControlPollResult res{};
    if (ctx.emotion_enabled && ctx.server.take_calibrate_request()) {
        ctx.emotion_trigger.clear_active();
        ctx.calibrator.start(poll_ms);
        ctx.emotion_state = ctx.emotion_trigger.update_no_face(poll_ms);
        ctx.emotion_state.calibrating = true;
        ctx.server.publish_emotion(ctx.emotion_state);
        res.calibration_started = true;
    }
    if (ctx.emotion_enabled && ctx.server.take_calibrate_reset_request()) {
        ctx.calibrator.reset();
        ctx.emotion_trigger.clear_active();
        ctx.emotion_state = ctx.emotion_trigger.update_no_face(poll_ms);
        ctx.emotion_state.calibrating = false;
        ctx.server.publish_emotion(ctx.emotion_state);
        res.calibration_reset = true;
    }
    if (ctx.camera_enabled && ctx.server.take_framing_reset_request()) {
        ctx.auto_framer.reset();
        ctx.frame_motion.reset();
        res.framing_reset = true;
    }
    if (ctx.reactions_active) {
        const ReactionKind manual_rk = ctx.server.take_manual_reaction_request();
        if (manual_rk != ReactionKind::None) {
            ctx.reaction_trigger.trigger_manual(manual_rk, poll_ms);
            ctx.server.publish_reaction(ctx.reaction_trigger.state());
            res.manual_reaction = manual_rk;
        }
    }
    return res;
}

} // namespace ofe
