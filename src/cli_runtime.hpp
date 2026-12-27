#pragma once

#include "capture/v4l2_camera.hpp"
#include "features/auto_framer.hpp"
#include "features/emotion_trigger.hpp"
#include "features/format_utils.hpp"
#include "features/frame_motion.hpp"
#include "features/gesture_reactions.hpp"
#include "features/vision_types.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ofe {

inline int sanitize_emotion_index(int index) {
    return (index >= 0 && index < kNumEmotions) ? index : kNeutralEmotionIndex;
}

inline bool regular_file_exists(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && !ec;
}

inline bool model_pair_exists(const std::filesystem::path& dir, std::string_view stem) {
    const std::string base(stem);
    return regular_file_exists(dir / (base + ".ncnn.param")) &&
           regular_file_exists(dir / (base + ".ncnn.bin"));
}

inline bool has_any_model_pair(const std::filesystem::path& dir) {
    return model_pair_exists(dir, face_model_name(FaceModelKind::Scrfd10gKps)) ||
           model_pair_exists(dir, face_model_name(FaceModelKind::Scrfd2_5gKps)) ||
           model_pair_exists(dir, face_model_name(FaceModelKind::RetinaFace320)) ||
           (model_pair_exists(dir, "palm_full") && model_pair_exists(dir, "hand_full")) ||
           model_pair_exists(dir, emotion_model_name(EmotionModelKind::EnetB0BestVgaf)) ||
           model_pair_exists(dir, emotion_model_name(EmotionModelKind::MbfVaMtl));
}

inline std::string find_models_dir(
    const char* argv0,
    const std::string& cli_dir,
    const std::optional<std::filesystem::path>& exe_path_override = std::nullopt) {
    namespace fs = std::filesystem;
    if (!cli_dir.empty()) {
        return cli_dir;
    }

    std::vector<fs::path> candidates;
    bool have_exe = false;
    fs::path exe;
    if (exe_path_override.has_value()) {
        if (!exe_path_override->empty()) {
            exe = *exe_path_override;
            have_exe = true;
        }
    } else {
        std::error_code ec;
        exe = fs::canonical("/proc/self/exe", ec);
        have_exe = !ec && !exe.empty();
    }

    if (have_exe) {
        candidates.push_back(exe.parent_path() / "models");
        candidates.push_back(exe.parent_path().parent_path() / "models");
    } else if (argv0 != nullptr && argv0[0] != '\0') {
        candidates.push_back(fs::path(argv0).parent_path() / "models");
    }
    candidates.emplace_back("models");

    for (const auto& candidate : candidates) {
        if (has_any_model_pair(candidate)) {
            return candidate.string();
        }
    }
    return "models";
}

inline void print_devices(const std::vector<VideoDeviceInfo>& devs, std::ostream& out = std::cout) {
    if (devs.empty()) {
        out << "No V4L2 video capture devices found.\n";
        return;
    }
    out << "Available video capture devices:\n";
    for (const auto& d : devs) {
        out << "  [" << d.index << "] " << d.path << " — " << d.name << " (";
        for (size_t i = 0; i < d.formats.size(); ++i) {
            if (i > 0) out << ", ";
            out << d.formats[i];
        }
        out << ") [" << d.bus_info << "]\n";
    }
}

inline bool resolve_device_by_index(const std::vector<VideoDeviceInfo>& devs,
                                    int idx,
                                    std::string& chosen_path) {
    for (const auto& d : devs) {
        if (d.index == idx) {
            chosen_path = d.path;
            return true;
        }
    }
    return false;
}

enum class InputWaitStatus {
    Ready,
    Interrupted,
    Error,
};

struct DeviceSelectIO {
    std::function<std::vector<VideoDeviceInfo>()> list_devices;
    std::function<bool()> is_interactive;
    std::function<InputWaitStatus()> wait_for_input;
    std::function<bool()> stop_requested;
    std::istream* in = &std::cin;
    std::ostream* out = &std::cout;
};

namespace detail {

inline bool select_device_interactive(const std::vector<VideoDeviceInfo>& devs,
                                      const DeviceSelectIO& io,
                                      std::string& chosen_path,
                                      std::string& err) {
    std::ostream& out = io.out ? *io.out : std::cout;
    auto is_stopped = [&]() -> bool {
        return io.stop_requested && io.stop_requested();
    };

    out << "Select device index [0]: " << std::flush;
    if (is_stopped()) {
        out << "\n" << std::flush;
        err = "Interrupted";
        return false;
    }

    if (io.wait_for_input) {
        const InputWaitStatus wait_status = io.wait_for_input();
        if (wait_status == InputWaitStatus::Interrupted || is_stopped()) {
            out << "\n" << std::flush;
            err = "Interrupted";
            return false;
        }
        if (wait_status == InputWaitStatus::Error) {
            err = "Device selection aborted (poll error on stdin)";
            return false;
        }
    }

    std::string line;
    if (!io.in || !std::getline(*io.in, line)) {
        if (is_stopped()) {
            out << "\n" << std::flush;
            err = "Interrupted";
        } else {
            err = "Device selection aborted (EOF or read error on stdin)";
        }
        return false;
    }
    if (is_stopped()) {
        out << "\n" << std::flush;
        err = "Interrupted";
        return false;
    }

    const std::string trimmed = trim(line);
    if (trimmed.empty()) {
        chosen_path = devs.front().path;
        return true;
    }

    int idx = -1;
    if (!parse_strict_int(trimmed, idx) || idx < 0) {
        err = "Invalid numeric selection: " + trimmed;
        return false;
    }
    if (!resolve_device_by_index(devs, idx, chosen_path)) {
        err = "Invalid selection: " + trimmed;
        return false;
    }
    return true;
}

} // namespace detail

inline bool select_device(std::string_view device_arg,
                          const DeviceSelectIO& io,
                          std::string& chosen_path,
                          std::string& err) {
    if (device_arg.rfind("/dev/", 0) == 0) {
        chosen_path = std::string(device_arg);
        return true;
    }

    int requested_idx = -1;
    if (!device_arg.empty() &&
        (!parse_strict_int(trim(device_arg), requested_idx) || requested_idx < 0)) {
        err = "Invalid --device argument: " + std::string(device_arg);
        return false;
    }

    const auto devs = io.list_devices ? io.list_devices() : std::vector<VideoDeviceInfo>{};
    if (io.stop_requested && io.stop_requested()) {
        err = "Interrupted";
        return false;
    }
    if (devs.empty()) {
        err = "No V4L2 video capture devices found under /dev/video*";
        return false;
    }

    if (!device_arg.empty()) {
        if (!resolve_device_by_index(devs, requested_idx, chosen_path)) {
            err = "Device index out of range: " + std::string(device_arg);
            return false;
        }
        return true;
    }

    std::ostream& out = io.out ? *io.out : std::cout;
    print_devices(devs, out);
    if (!(io.is_interactive && io.is_interactive())) {
        chosen_path = devs.front().path;
        out << "Non-interactive stdin: auto-selected [0] " << chosen_path << "\n";
        return true;
    }
    return detail::select_device_interactive(devs, io, chosen_path, err);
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
