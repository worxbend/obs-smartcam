#include "live_session.hpp"

#include "capture/capture_health.hpp"
#include "capture/frame_pool.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/video_worker.hpp"
#include "capture/virtual_camera.hpp"
#include "cli_runtime.hpp"
#include "features/auto_framer.hpp"
#include "features/emotion_trigger.hpp"
#include "features/frame_motion.hpp"
#include "features/gesture_reactions.hpp"
#include "features/limits.hpp"
#include "overlay/overlay_renderer.hpp"
#include "overlay/watermark.hpp"
#include "server/obs_server.hpp"
#include "vision/frame_sharpener.hpp"
#include "vision/analysis_worker.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <optional>
#include <signal.h>
#include <string>
#include <thread>
#include <vector>

namespace ofe {
namespace {

void ignore_sigpipe() {
    struct sigaction sa{};
    sa.sa_handler = SIG_IGN;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGPIPE, &sa, nullptr);
}

int64_t steady_now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

bool sleep_interruptible_ms(int64_t duration_ms) {
    constexpr int64_t kSliceMs = 50;
    const int64_t deadline = steady_now_ms() + std::max<int64_t>(0, duration_ms);
    while (!stop_requested()) {
        const int64_t remaining = deadline - steady_now_ms();
        if (remaining <= 0) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(remaining, kSliceMs)));
    }
    return false;
}

bool open_camera(ofe::V4L2Camera& camera, const ofe::AppConfig& cfg, const std::string& device_path, std::string& err) {
    return cfg.replay_path.empty() ? camera.open(device_path, cfg.width, cfg.height, cfg.fps, err)
                                   : camera.open_replay(cfg.replay_path, cfg.fps, err);
}

struct StartupBannerInfo {
    std::string device_path;
    int out_w = 0;
    int out_h = 0;
    bool reactions_active = false;
    ofe::AutoFrameConfig framing{};
    ofe::TriggerConfig trigger{};
    ofe::ReactionConfig reactions{};
    int64_t calibrate_ms = 0;
    const ofe::VirtualCamera* virtual_cam = nullptr;
};

void print_startup_banner(const ofe::AppConfig& cfg,
                          const StartupBannerInfo& info,
                          const ofe::V4L2Camera& camera,
                          const ofe::ObsServer& server) {
    std::cout << "Camera opened : " << info.device_path << " (" << camera.width() << "x" << camera.height()
              << " @ " << camera.fps() << " FPS, " << camera.pixel_format() << ")\n";
    if (const ofe::MjpegReplay* replay = camera.replay()) {
        // scripts/bench.py maps event timestamps to clip positions with this.
        std::cout << "Replay        : " << replay->frame_count() << " frames, started at "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(replay->start().time_since_epoch()).count() << " ms\n";
    }
    if (cfg.enable_camera) {
        std::cout << "Camera module : ON | auto-frame=" << (info.framing.enabled ? "ON" : "OFF")
                  << " (" << info.out_w << "x" << info.out_h << ", fill="
                  << std::lround(info.framing.face_fill * 100.0f)
                  << "%, zoom=" << info.framing.min_zoom << "x.." << info.framing.max_zoom
                  << "x, q=" << cfg.jpeg_quality << ")\n";
    } else {
        std::cout << "Camera module : OFF (--no-camera)\n";
    }
    if (info.virtual_cam) {
        std::cout << "Virtual camera: ";
        if (info.virtual_cam->active()) {
            std::cout << "ON | " << info.virtual_cam->label();
        } else {
            std::cout << "unavailable, retrying in background";
        }
        std::cout << " | auto-frame=" << (info.framing.enabled ? "ON" : "OFF")
                  << " (" << info.out_w << "x" << info.out_h << ")"
                  << " | reactions=" << (cfg.virtual_cam_reactions && info.reactions_active ? "ON" : "OFF")
                  << " emotion=" << (cfg.virtual_cam_emotion ? "ON" : "OFF") << "\n";
    }
    if (cfg.enable_emotion) {
        std::cout << "Emotion module: ON | threshold=" << std::lround(info.trigger.threshold * 100.0f) << "%"
                  << " hysteresis=" << std::lround(info.trigger.hysteresis * 100.0f) << "%"
                  << " hold=" << info.trigger.hold_ms << "ms smooth=" << info.trigger.smooth_alpha << "\n";
    } else {
        std::cout << "Emotion module: OFF (--no-emotion)\n";
    }
    if (info.reactions_active) {
        std::cout << "Reactions mod : ON | hold=" << info.reactions.hold_ms << "ms cooldown="
                  << info.reactions.cooldown_ms << "ms hand_skip=" << cfg.hand_skip << "\n";
    } else {
        std::cout << "Reactions mod : OFF\n";
    }

    if (!cfg.host.starts_with("127.")) {
        std::cout << std::flush;
        std::cerr << "Warning: --host " << cfg.host << " lets anyone who can reach this port "
                  << (cfg.enable_camera ? "watch your webcam and " : "") << "use the controls; there is no login\n";
    }
    std::cout << "OBS Browser Source URLs:\n";
    if (cfg.enable_camera) {
        std::cout << "  Auto-framed cam : " << server.base_url() << "camera?mirror=1\n"
                  << "    (options: ?shape=circle|rounded|fluid | ?fit=contain | ?debug=1)\n"
                  << "  Raw MJPEG feed  : " << server.base_url() << "video  (snapshot: "
                  << server.base_url() << "snapshot.jpg)\n";
    }
    if (cfg.enable_emotion) {
        std::cout << "  Emotion overlay : " << server.base_url() << "emotion\n"
                  << "    (options: ?label=1 | ?track=1&framed=1&mirror=1 | ?debug=1&label=1; alias: "
                  << server.base_url() << ")\n";
    }
    if (info.reactions_active) {
        std::cout << "  Reactions fx    : " << server.base_url() << "reactions?framed=1&mirror=1\n"
                  << "    (options: ?debug=1 -> keys 1-8 preview | POST /api/reactions/trigger?name=fireworks)\n";
    }
    std::cout << "  All in one      : " << server.base_url() << "all  (preview in a normal browser tab)\n";
    std::cout << "  Fluid mask      : " << server.base_url() << "mask\n";
    if (cfg.enable_emotion && !cfg.out_svg.empty()) {
        std::cout << "OBS Image SVG : " << cfg.out_svg << "\n";
    }
    if (cfg.enable_emotion && cfg.calibrate) {
        std::cout << "Calibration   : starting neutral calibration (" << info.calibrate_ms
                  << "ms) — look relaxed at your screen...\n";
    }
    std::cout << "Press Ctrl+C to stop.\n" << std::flush;
}

struct LiveStatus {
    uint64_t frame_count = 0;
    bool has_detector = false;
    bool reactions_active = false;
    double det_ms_ema = 0.0;
    double emo_ms_ema = 0.0;
    double hand_ms_ema = 0.0;
    double fps = 0.0; // measured, not derived from inference times
    int video_clients = 0;
    float zoom = 1.0f;
    int calibration_samples = 0;
    const ofe::VirtualCamera* virtual_cam = nullptr;
    const ofe::EmotionState* emo_state = nullptr;
    const ofe::ReactionState* reaction_state = nullptr;
};

void print_live_status(const ofe::AppConfig& cfg, const LiveStatus& st) {
    std::printf("\r[frame %5" PRIu64 "]", st.frame_count);
    if (st.has_detector) std::printf(" det=%.1fms", st.det_ms_ema);
    if (cfg.enable_emotion) std::printf(" emo=%.1fms", st.emo_ms_ema);
    if (st.reactions_active) std::printf(" hand=%.1fms", st.hand_ms_ema);
    std::printf(" (%.0f FPS)", st.fps);
    if (cfg.enable_camera) {
        std::printf(" | cam=%d zoom=%.2fx", st.video_clients, st.zoom);
    }
    if (st.virtual_cam) {
        std::printf(" | vcam=%s", st.virtual_cam->active() ? "on" : "retrying");
    }
    if (st.reactions_active && st.reaction_state) {
        std::printf(" | h=%d %-11s", st.reaction_state->hands_detected,
                    st.reaction_state->active ? st.reaction_state->reaction_id.c_str()
                                              : st.reaction_state->candidate_id.c_str());
    }
    if (cfg.enable_emotion && st.emo_state) {
        char status_buf[64];
        if (st.emo_state->calibrating) {
            std::snprintf(status_buf, sizeof(status_buf), "CALIBRATING (%d)", st.calibration_samples);
        } else if (st.emo_state->visible) {
            std::snprintf(status_buf, sizeof(status_buf), "%s %s %d%%",
                          st.emo_state->emotion.c_str(),
                          st.emo_state->emoji.c_str(),
                          static_cast<int>(st.emo_state->confidence * 100));
        } else {
            std::snprintf(status_buf, sizeof(status_buf), "hidden");
        }
        std::printf(" | emo: %-18s", status_buf);
    }
    std::printf("   ");
    std::fflush(stdout);
}

enum class CaptureAction {
    Retry,
    Reconnected,
    Stopped,
    FatalExit,
};

struct GrabFailure {
    const std::string& error;
    int64_t elapsed_ms = 0;
};

struct LiveFrameContext {
    std::shared_ptr<const ofe::FrameRGB> frame;
    const std::vector<ofe::FaceBox>& faces;
    const ofe::FramingResult& framing;
    int64_t now_ms = 0;
};

struct FaceDetectionResult {
    std::vector<ofe::FaceBox> faces;
    double elapsed_ms = 0.0;
};

struct LiveSessionDeps {
    const ofe::AppConfig& cfg;
    const std::string& device_path;
    const LoadedModels& models;
    ofe::V4L2Camera& camera;
    ofe::ObsServer& server;
    ofe::AsyncVideoWorker& video_worker;
    ofe::VirtualCamera* virtual_cam = nullptr;
    ofe::OverlayRenderer* overlay = nullptr;
    ofe::AutoFrameConfig effective_framing{};
    int out_w = 0;
    int out_h = 0;
};

// --enhance keeps the extra camera pixels as real detail for zooming in, so it caps automatic output
// sizes at 720 lines. An explicit --frame-size wins.
void output_dimensions(const ofe::AppConfig& cfg, const ofe::V4L2Camera& camera, float aspect,
                       int& out_w, int& out_h) {
    ofe::compute_output_dimensions(camera.width(), camera.height(), aspect,
                                   cfg.req_frame_width, cfg.req_frame_height, out_w, out_h);
    constexpr int kEnhancedHeight = 720;
    if (cfg.enhance && cfg.req_frame_height == 0 && out_h > kEnhancedHeight) {
        out_w = std::max(ofe::kMinFrameDim, static_cast<int>(static_cast<int64_t>(out_w) * kEnhancedHeight / out_h) & ~1);
        out_h = kEnhancedHeight;
    }
}

class LiveSessionPipeline {
public:
    explicit LiveSessionPipeline(const LiveSessionDeps& deps)
        : cfg_(deps.cfg),
          device_path_(deps.device_path),
          models_(deps.models),
          camera_(deps.camera),
          server_(deps.server),
          video_worker_(deps.video_worker),
          virtual_cam_(deps.virtual_cam),
          overlay_(deps.overlay),
          effective_framing_(deps.effective_framing),
          out_w_(deps.out_w),
          out_h_(deps.out_h),
          is_scrfd_(deps.models.detector && is_scrfd_detector(*deps.models.detector)),
          auto_framer_(deps.effective_framing),
          emotion_trigger_(deps.cfg.trigger),
          calibrator_(deps.cfg.calibrate_ms, deps.cfg.neutral_bias),
          reaction_trigger_(reaction_config(deps.cfg)) {
        effective_framing_ = auto_framer_.config();
        last_framing_state_.camera_enabled = cfg_.enable_camera;
        last_framing_state_.auto_frame = effective_framing_.enabled;
        emotion_active_ = cfg_.enable_emotion && models_.detector && models_.classifier;
        hands_active_ = models_.reactions_active && models_.hand_detector;
        if (emotion_active_ || hands_active_) {
            ScopedStopSignalMask sig_mask;
            analysis_ = std::make_unique<ofe::AnalysisWorker>(
                [this](const ofe::FrameRGB& frame, const ofe::AnalysisRequest& request) {
                    return analyze(frame, request);
                });
        }
    }

    LiveSessionPipeline(const LiveSessionPipeline&) = delete;
    LiveSessionPipeline& operator=(const LiveSessionPipeline&) = delete;

    StartupBannerInfo startup_banner_info() const {
        return StartupBannerInfo{
            device_path_,
            out_w_,
            out_h_,
            models_.reactions_active,
            auto_framer_.config(),
            emotion_trigger_.config(),
            reaction_trigger_.config(),
            calibrator_.duration_ms(),
            virtual_cam_,
        };
    }

    int run() {
        // Also when an exception ends the session: --out-svg must not keep showing the last emoji.
        struct EmotionShutdownGuard {
            LiveSessionPipeline& pipeline;
            ~EmotionShutdownGuard() {
                try {
                    pipeline.reset_emotion_on_shutdown();
                } catch (...) {
                }
            }
        };
        const EmotionShutdownGuard emotion_shutdown_guard{*this};

        if (!stop_requested()) {
            start_initial_calibration();
        }

        ofe::FramePool frames;
        std::string grab_err;
        while (!stop_requested()) {
            poll_control_requests(steady_now_ms());

            if (capture_health_.needs_reopen()) {
                if (!handle_capture_action(attempt_camera_reopen())) {
                    break;
                }
                continue;
            }

            const int64_t grab_start_ms = steady_now_ms();
            const std::shared_ptr<ofe::FrameRGB> frame = frames.get();
            if (!camera_.grab_rgb(*frame, 500, grab_err)) {
                const int64_t elapsed_ms = steady_now_ms() - grab_start_ms;
                if (!handle_capture_action(handle_grab_failure(GrabFailure{grab_err, elapsed_ms}))) {
                    break;
                }
                continue;
            }
            if (stop_requested()) {
                break;
            }
            capture_health_.record_success();

            const FaceDetectionResult det = detect_faces(*frame);
            if (stop_requested()) {
                break;
            }
            const int64_t now_ms = steady_now_ms();

            const ofe::FramingResult framing = update_framing_and_video(frame, det.faces, now_ms);
            process_analysis(LiveFrameContext{frame, det.faces, framing, now_ms});
            update_telemetry_and_print(det.elapsed_ms, framing.state.zoom, now_ms);

            if (cfg_.max_frames > 0 && frame_count_ >= static_cast<uint64_t>(cfg_.max_frames)) {
                break;
            }
        }
        return exit_code_;
    }

private:
    static ofe::ReactionConfig reaction_config(const ofe::AppConfig& cfg) {
        ofe::ReactionConfig out = cfg.reactions;
        out.sparse_detections = cfg.hand_skip > 1;
        return out;
    }

    void reset_emotion_on_shutdown() {
        if (!cfg_.enable_emotion || (!emotion_state_.visible && !emotion_state_.calibrating)) {
            return;
        }
        calibrator_.reset();
        emotion_trigger_.clear_active();
        emotion_state_ = emotion_trigger_.update_no_face(steady_now_ms());
        emotion_state_.calibrating = false;
        server_.publish_emotion(emotion_state_);
    }

    uint64_t next_framing_seq(uint64_t candidate) {
        framing_seq_ = std::max(candidate, framing_seq_ + 1);
        return framing_seq_;
    }

    void start_initial_calibration() {
        if (!cfg_.enable_emotion || !cfg_.calibrate) {
            return;
        }
        const int64_t cal_ms = steady_now_ms();
        calibrator_.start(cal_ms);
        emotion_state_ = emotion_trigger_.update_no_face(cal_ms);
        emotion_state_.calibrating = true;
        server_.publish_emotion(emotion_state_);
    }

    void poll_control_requests(int64_t poll_ms) {
        ofe::ControlPollContext<ofe::EmotionTrigger, ofe::NeutralCalibrator,
                                ofe::AutoFramer, ofe::ReactionTrigger, ofe::ObsServer>
            ctx{
                .emotion_enabled = cfg_.enable_emotion,
                .camera_enabled = cfg_.video_output_enabled(),
                .reactions_active = models_.reactions_active,
                .emotion_trigger = emotion_trigger_,
                .calibrator = calibrator_,
                .emotion_state = emotion_state_,
                .auto_framer = auto_framer_,
                .frame_motion = frame_motion_,
                .reaction_trigger = reaction_trigger_,
                .server = server_,
            };
        const ofe::ControlPollResult applied = ofe::apply_control_requests(ctx, poll_ms);
        if (cfg_.quiet) {
            return;
        }
        if (applied.calibration_started) {
            std::cout << "\nRecalibrating neutral baseline (" << calibrator_.duration_ms()
                      << "ms) — look relaxed at your screen...\n";
        }
        if (applied.calibration_reset) {
            std::cout << "\nNeutral calibration reset.\n";
        }
        if (applied.framing_reset) {
            std::cout << "\nAuto-framing reset.\n";
        }
    }

    void settle_capture_loss(int64_t now_ms, bool reopening) {
        // At 1 or 2 FPS every wait for a frame looks like a stall, so a stall must not drop results.
        if (analysis_ && reopening) {
            analysis_->discard();
        }
        ofe::CaptureLossContext<ofe::EmotionTrigger, ofe::NeutralCalibrator,
                                ofe::ReactionTrigger, ofe::ObsServer>
            ctx{
                .camera_enabled = cfg_.enable_camera,
                .auto_frame_enabled = effective_framing_.enabled,
                .emotion_enabled = cfg_.enable_emotion,
                .reactions_active = models_.reactions_active,
                .reopening = reopening,
                .frame_motion = frame_motion_,
                .emotion_trigger = emotion_trigger_,
                .calibrator = calibrator_,
                .emotion_state = emotion_state_,
                .reaction_trigger = reaction_trigger_,
                .last_framing_state = last_framing_state_,
                .framing_seq = framing_seq_,
                .framing_settled = framing_settled_,
                .publisher = server_,
            };
        ofe::settle_capture_loss_state(ctx, now_ms);
    }

    CaptureAction attempt_camera_reopen() {
        const int64_t now_ms = steady_now_ms();
        settle_capture_loss(now_ms, true);

        const ofe::ReopenDecision plan = capture_health_.plan_reopen(now_ms);
        if (plan.action == ofe::ReopenAction::FatalExit) {
            std::cerr << "\nError: sustained V4L2 capture failure on " << device_path_
                      << "; exiting cleanly.\n";
            return CaptureAction::FatalExit;
        }

        camera_.close();
        if (!sleep_interruptible_ms(plan.backoff_ms)) {
            return CaptureAction::Stopped;
        }

        std::string reopen_err;
        const bool opened = open_camera(camera_, cfg_, device_path_, reopen_err);
        if (stop_requested()) {
            camera_.close();
            return CaptureAction::Stopped;
        }
        if (opened) {
            capture_health_.record_reopen_success();
            if (virtual_cam_) virtual_cam_->set_fps(camera_.fps());
            std::cerr << "\nInfo: reconnected camera " << device_path_ << " (" << camera_.width()
                      << "x" << camera_.height() << " @ " << camera_.fps() << " FPS, "
                      << camera_.pixel_format() << ")\n";
            return CaptureAction::Reconnected;
        }

        if (capture_health_.record_reopen_failure(steady_now_ms())) {
            std::cerr << "\nWarning: camera reopen failed (" << reopen_err << ")\n";
        }
        return CaptureAction::Retry;
    }

    CaptureAction handle_grab_failure(const GrabFailure& failure) {
        if (stop_requested()) {
            return CaptureAction::Stopped;
        }

        const int64_t now_ms = steady_now_ms();
        const ofe::GrabFailureDecision decision = capture_health_.classify_grab_failure(
            now_ms, failure.elapsed_ms, camera_.disconnected());
        if (decision.should_log) {
            std::cerr << "\nWarning: V4L2 capture error (" << failure.error << ")\n";
        }
        if (decision.action == ofe::GrabFailureAction::Reopen) {
            return attempt_camera_reopen();
        }
        if (decision.should_settle) {
            settle_capture_loss(now_ms, false);
        }
        if (decision.backoff_ms > 0 && !sleep_interruptible_ms(decision.backoff_ms)) {
            return CaptureAction::Stopped;
        }
        return CaptureAction::Retry;
    }

    bool sync_video_worker_dimensions() {
        if (!cfg_.video_output_enabled()) {
            return true;
        }
        int new_out_w = 0;
        int new_out_h = 0;
        output_dimensions(cfg_, camera_, effective_framing_.target_aspect, new_out_w, new_out_h);
        if (new_out_w == out_w_ && new_out_h == out_h_) {
            return true;
        }

        bool restarted = false;
        {
            ScopedStopSignalMask sig_mask;
            restarted = video_worker_.start(
                &server_, new_out_w, new_out_h, cfg_.jpeg_quality, virtual_cam_);
        }
        if (!restarted) {
            if (!stop_requested()) {
                std::cerr << "\nError: failed to restart async video encoder worker ("
                          << new_out_w << "x" << new_out_h << ")\n";
                exit_code_ = 1;
            }
            return false;
        }
        out_w_ = new_out_w;
        out_h_ = new_out_h;
        if (!cfg_.quiet) {
            std::cerr << "\nInfo: resized video output to " << out_w_ << "x" << out_h_ << "\n";
        }
        return !stop_requested();
    }

    bool handle_capture_action(CaptureAction action) {
        switch (action) {
            case CaptureAction::FatalExit:
                exit_code_ = 1;
                return false;
            case CaptureAction::Stopped:
                return false;
            case CaptureAction::Reconnected:
                last_frame_ms_ = 0; // the outage is not a frame interval, so keep it out of the FPS display
                return sync_video_worker_dimensions();
            case CaptureAction::Retry:
                return true;
        }
        return true;
    }

    FaceDetectionResult detect_faces(const ofe::FrameRGB& frame) {
        FaceDetectionResult result{};
        const auto t0 = std::chrono::steady_clock::now();
        if (models_.detector) {
            std::optional<ScopedStopSignalMask> sig_mask;
            if (!detector_signals_warmed_) {
                sig_mask.emplace();
                detector_signals_warmed_ = true;
            }
            result.faces = models_.detector->detect_rgb(
                frame.data.data(), frame.width, frame.height, cfg_.face_conf);
        }
        const auto t1 = std::chrono::steady_clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return result;
    }

    ofe::FramingResult update_framing_and_video(const std::shared_ptr<const ofe::FrameRGB>& frame,
                                                const std::vector<ofe::FaceBox>& faces,
                                                int64_t now_ms) {
        const ofe::FrameMotionSample body_motion =
            frame_motion_.update(frame->data.data(), frame->width, frame->height, now_ms);

        ofe::FramingResult framing{};
        if (cfg_.video_output_enabled() || models_.detector) {
            framing = auto_framer_.update(faces, frame->width, frame->height, now_ms);
            framing.state.camera_enabled = cfg_.enable_camera;
            ofe::blend_frame_motion(framing.state, body_motion);
            framing.state.seq = next_framing_seq(framing.state.seq);
            last_framing_state_ = framing.state;
            framing_settled_ = false;
            server_.publish_framing(framing.state);
            const ofe::FramingState& crop = framing.state;
            reaction_trigger_.set_crop({true, crop.x + crop.w / 2, crop.y + crop.h / 2, crop.w, crop.h});
            if (overlay_) {
                overlay_->update(emotion_state_, reaction_trigger_.state(), framing.state, now_ms);
            }
            const bool wants_frame = server_.wants_video_frame() ||
                                     (virtual_cam_ && virtual_cam_->wants_frame(now_ms));
            if (wants_frame && !stop_requested()) {
                video_worker_.submit(frame, framing.crop_px);
            }
        } else {
            ofe::FramingState mstate{};
            mstate.camera_enabled = false;
            mstate.auto_frame = false;
            ofe::blend_frame_motion(mstate, body_motion);
            mstate.timestamp_ms = now_ms;
            mstate.seq = next_framing_seq(0);
            last_framing_state_ = mstate;
            framing_settled_ = false;
            server_.publish_framing(mstate);
        }
        return framing;
    }

    // Inference only; runs on the analysis thread.
    ofe::AnalysisResult analyze(const ofe::FrameRGB& frame, const ofe::AnalysisRequest& request) const {
        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point since) {
            return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        };
        ofe::AnalysisResult result;
        if (request.emotion_roi) {
            const ofe::PixelRoi& roi = *request.emotion_roi;
            const auto t0 = Clock::now();
            const ofe::EmotionPrediction prediction = models_.classifier->predict_roi_rgb(
                frame.data.data(), frame.width, frame.height, roi.x1, roi.y1, roi.x2, roi.y2);
            if (prediction.top_confidence > 0.0f) { // a failed run is not a face without expression
                result.emotion = prediction;
            }
            result.emotion_ms = elapsed_ms(t0);
        }
        if (request.hands) {
            const auto t0 = Clock::now();
            result.hands = models_.hand_detector->detect_rgb(
                frame.data.data(), frame.width, frame.height, cfg_.hand_conf, 2);
            result.hands_ms = elapsed_ms(t0);
        }
        return result;
    }

    // Apply the latest finished analysis, keep per-frame state fresh, then hand over the next frame.
    void process_analysis(const LiveFrameContext& fctx) {
        if (!analysis_) {
            return;
        }
        ofe::AnalysisResult result = analysis_->take_result().value_or(ofe::AnalysisResult{});
        if (emotion_active_) {
            apply_emotion(fctx, result);
        }
        if (hands_active_) {
            if (result.hands) {
                reaction_trigger_.update(*result.hands, fctx.frame->width, fctx.frame->height, fctx.now_ms);
                server_.publish_reaction(reaction_trigger_.state());
            } else {
                ofe::expire_reaction_if_elapsed(reaction_trigger_, server_, fctx.now_ms);
            }
        }
        update_ema(emo_ms_ema_, result.emotion_ms);
        update_ema(hand_ms_ema_, result.hands_ms);

        if (!analysis_->ready(fctx.now_ms)) {
            return;
        }
        ofe::AnalysisRequest request;
        if (emotion_active_ && has_tracked_face(fctx)) {
            ofe::PixelRoi roi;
            ofe::compute_emotion_roi(fctx.faces[static_cast<size_t>(fctx.framing.tracked_face_index)], is_scrfd_,
                                     fctx.frame->width, fctx.frame->height, roi.x1, roi.y1, roi.x2, roi.y2);
            request.emotion_roi = roi;
        }
        request.hands = hands_active_ &&
                        (!hands_submitted_ || frame_count_ - last_hands_frame_ >= static_cast<uint64_t>(cfg_.hand_skip));
        if (!request.emotion_roi && !request.hands) {
            return;
        }
        if (request.hands) {
            hands_submitted_ = true;
            last_hands_frame_ = frame_count_;
        }
        analysis_->submit(fctx.frame, request, fctx.now_ms);
    }

    static bool has_tracked_face(const LiveFrameContext& fctx) {
        return fctx.framing.tracked_face_index >= 0 &&
               static_cast<size_t>(fctx.framing.tracked_face_index) < fctx.faces.size();
    }

    void apply_emotion(const LiveFrameContext& fctx, const ofe::AnalysisResult& result) {
        const std::optional<ofe::EmotionPrediction>& prediction = result.emotion;
        const bool failed = !prediction && result.emotion_ms > 0.0;
        // While the model fails, the last emotion fades like without a face instead of staying forever.
        if (!has_tracked_face(fctx) || failed) {
            emotion_state_ = emotion_trigger_.update_no_face(fctx.now_ms);
            emotion_state_.calibrating = calibrator_.is_calibrating();
        } else if (prediction && calibrator_.is_calibrating()) {
            const bool finished = calibrator_.feed_sample(*prediction, fctx.now_ms);
            emotion_state_ = emotion_trigger_.update_no_face(fctx.now_ms);
            emotion_state_.calibrating = !finished;
            if (finished && !cfg_.quiet) {
                print_calibration_result();
            }
        } else if (prediction) {
            const ofe::EmotionPrediction pred =
                calibrator_.is_calibrated() ? calibrator_.apply(*prediction) : *prediction;
            emotion_state_ = emotion_trigger_.update(pred, fctx.framing.state.face, fctx.now_ms);
            emotion_state_.calibrating = false;
        }
        if (has_tracked_face(fctx)) {
            // The face moves between predictions, so overlays need its position on every frame.
            emotion_state_.face_box = fctx.framing.state.face;
            emotion_state_.framed_box = fctx.framing.state.face_rel;
        }
        if (emotion_state_.calibrating) {
            emotion_state_.visible = false;
        }
        server_.publish_emotion(emotion_state_);
    }

    void print_calibration_result() const {
        const auto& b = calibrator_.baseline();
        int max_idx = 0;
        for (int i = 1; i < ofe::kNumEmotions; ++i) {
            if (b[i] > b[max_idx]) max_idx = i;
        }
        std::printf("\nCalibration complete (%d samples, removed %s resting bias %.2f)\n",
                    calibrator_.sample_count(),
                    ofe::kEmotionNames[max_idx],
                    static_cast<double>(b[max_idx]));
        std::fflush(stdout);
    }

    static void update_ema(double& ema, double sample) {
        if (sample > 0.0) {
            ema = (ema == 0.0) ? sample : (0.85 * ema + 0.15 * sample);
        }
    }

    void update_telemetry_and_print(double det_ms, float zoom, int64_t now_ms) {
        update_ema(det_ms_ema_, det_ms);
        if (last_frame_ms_ > 0) {
            update_ema(frame_ms_ema_, static_cast<double>(now_ms - last_frame_ms_));
        }
        last_frame_ms_ = now_ms;
        ++frame_count_;

        if (!cfg_.quiet && (now_ms - last_print_ms_ >= 200)) {
            last_print_ms_ = now_ms;
            print_live_status(cfg_, LiveStatus{
                frame_count_,
                models_.detector != nullptr,
                models_.reactions_active,
                det_ms_ema_,
                emo_ms_ema_,
                hand_ms_ema_,
                frame_ms_ema_ > 0.0 ? 1000.0 / frame_ms_ema_ : 0.0,
                server_.video_client_count(),
                zoom,
                calibrator_.sample_count(),
                virtual_cam_,
                &emotion_state_,
                &reaction_trigger_.state(),
            });
        }
    }

    const ofe::AppConfig& cfg_;
    const std::string& device_path_;
    const LoadedModels& models_;
    ofe::V4L2Camera& camera_;
    ofe::ObsServer& server_;
    ofe::AsyncVideoWorker& video_worker_;
    ofe::VirtualCamera* virtual_cam_ = nullptr;
    ofe::OverlayRenderer* overlay_ = nullptr;
    ofe::AutoFrameConfig effective_framing_{};
    int out_w_ = 0;
    int out_h_ = 0;
    bool is_scrfd_ = false;
    ofe::AutoFramer auto_framer_;
    ofe::FrameMotionMeter frame_motion_{};
    ofe::EmotionTrigger emotion_trigger_;
    ofe::NeutralCalibrator calibrator_;
    ofe::ReactionTrigger reaction_trigger_;
    ofe::EmotionState emotion_state_{};
    ofe::FramingState last_framing_state_{};
    uint64_t framing_seq_ = 0;
    bool framing_settled_ = false;
    uint64_t frame_count_ = 0;
    double det_ms_ema_ = 0.0;
    double emo_ms_ema_ = 0.0;
    double hand_ms_ema_ = 0.0;
    double frame_ms_ema_ = 0.0;
    int64_t last_frame_ms_ = 0;
    int64_t last_print_ms_ = 0;
    uint64_t last_hands_frame_ = 0;
    bool hands_submitted_ = false;
    bool emotion_active_ = false;
    bool hands_active_ = false;
    bool detector_signals_warmed_ = false;
    ofe::CaptureHealth capture_health_{};
    int exit_code_ = 0;
    std::unique_ptr<ofe::AnalysisWorker> analysis_; // last: its thread uses the members above
};

// Runs on the video worker. Either argument may be null, but not both.
ofe::AsyncVideoWorker::FrameFilter make_video_filter(ofe::BackgroundRemover* remover, ofe::FrameSharpener* sharpener) {
    if (!sharpener) {
        return [remover](const uint8_t* src, int w, int h, uint8_t* dst) { remover->apply(src, w, h, dst); };
    }
    if (!remover) {
        return [sharpener](const uint8_t* src, int w, int h, uint8_t* dst) { sharpener->apply(src, w, h, dst); };
    }
    // The background goes first, so that sharpening does not affect the mask or waste detail on it.
    return [remover, sharpener, cutout = std::vector<uint8_t>()](const uint8_t* src, int w, int h, uint8_t* dst) mutable {
        cutout.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
        remover->apply(src, w, h, cutout.data());
        sharpener->apply(cutout.data(), w, h, dst);
    };
}

} // namespace

int run_live_session(const ofe::AppConfig& cfg,
                     const std::string& device_path,
                     const LoadedModels& models) {
    ignore_sigpipe();

    // Maintain strict RAII declaration order so shutdown always runs:
    // video_worker.stop() -> server.stop() -> camera.close(). The virtual camera must outlive
    // video_worker, which writes to it.
    ofe::V4L2Camera camera;
    std::string err;
    if (!open_camera(camera, cfg, device_path, err)) {
        if (stop_requested()) {
            return 0;
        }
        std::cerr << "Error: " << err << "\n";
        return 1;
    }
    if (stop_requested()) {
        return 0;
    }

    ofe::AutoFrameConfig effective_framing = cfg.framing;
    effective_framing.enabled = cfg.video_output_enabled() && cfg.framing.enabled;

    ofe::ServerConfig scfg;
    scfg.host = cfg.host;
    scfg.port = cfg.port;
    scfg.out_svg_path = cfg.out_svg;
    scfg.emotion_enabled = cfg.enable_emotion;
    scfg.camera_enabled = cfg.enable_camera;
    scfg.auto_frame_enabled = effective_framing.enabled;
    scfg.reactions_enabled = models.reactions_active;
    scfg.virtual_camera_enabled = cfg.virtual_cam;
    ofe::Watermark watermark;
    if (cfg.watermark) {
        watermark = ofe::make_watermark(ofe::distribution_name());
        scfg.watermark_svg = ofe::watermark_svg(watermark);
    }

    ofe::ObsServer server;
    bool server_started = false;
    {
        ScopedStopSignalMask sig_mask;
        server_started = server.start(scfg, err);
    }
    if (!server_started) {
        if (stop_requested()) {
            return 0;
        }
        std::cerr << "Error: " << err << "\n";
        return 1;
    }
    if (stop_requested()) {
        return 0;
    }

    int out_w = 0;
    int out_h = 0;
    if (cfg.video_output_enabled()) {
        output_dimensions(cfg, camera, effective_framing.target_aspect, out_w, out_h);
    }

    std::unique_ptr<ofe::OverlayRenderer> overlay;
    std::unique_ptr<ofe::VirtualCamera> virtual_cam;
    if (cfg.virtual_cam) {
        const ofe::OverlayConfig overlay_cfg{cfg.virtual_cam_reactions && models.reactions_active,
                                             cfg.virtual_cam_emotion, std::move(watermark)};
        if (overlay_cfg.any()) {
            overlay = std::make_unique<ofe::OverlayRenderer>(overlay_cfg);
        }
        virtual_cam = std::make_unique<ofe::VirtualCamera>(
            ofe::make_v4l2_output_device({
                cfg.virtual_cam_device,
                device_path,
                cfg.virtual_cam_name.empty()
                    ? ofe::default_virtual_camera_name(ofe::v4l2_card_name(device_path))
                    : cfg.virtual_cam_name,
            }),
            camera.fps(),
            overlay.get());
        // Best-effort: failure is logged and retried, so the session always continues.
        (void)virtual_cam->start(out_w, out_h, steady_now_ms());
    }

    std::unique_ptr<ofe::FrameSharpener> sharpener; // must outlive video_worker
    if (cfg.enhance && cfg.video_output_enabled()) {
        sharpener = std::make_unique<ofe::FrameSharpener>(cfg.sharpness, cfg.use_vulkan);
        if (!cfg.quiet) {
            std::cout << "Enhance       : camera " << camera.width() << "x" << camera.height() << " -> output "
                      << out_w << "x" << out_h << ", sharpening on " << sharpener->backend_label() << "\n";
        }
    }

    ofe::AsyncVideoWorker video_worker;
    ofe::BackgroundRemover* const remover = models.background_remover.get();
    if (remover && !cfg.quiet) {
        std::cout << "Background    : replaced, using " << remover->backend_label() << "\n";
    }
    if (remover || sharpener) {
        video_worker.set_filter(make_video_filter(remover, sharpener.get()));
    }
    if (cfg.video_output_enabled()) {
        bool worker_started = false;
        {
            ScopedStopSignalMask sig_mask;
            worker_started = video_worker.start(&server, out_w, out_h, cfg.jpeg_quality, virtual_cam.get());
        }
        if (!worker_started) {
            if (stop_requested()) {
                return 0;
            }
            std::cerr << "Error: failed to start async video encoder worker\n";
            return 1;
        }
        if (stop_requested()) {
            return 0;
        }
    }

    LiveSessionPipeline pipeline(LiveSessionDeps{
        cfg,
        device_path,
        models,
        camera,
        server,
        video_worker,
        virtual_cam.get(),
        overlay.get(),
        effective_framing,
        out_w,
        out_h,
    });
    print_startup_banner(cfg, pipeline.startup_banner_info(), camera, server);

    const int exit_code = pipeline.run();

    if (!cfg.quiet) std::cout << "\n";
    video_worker.stop();
    server.stop();
    camera.close();
    return exit_code;
}

} // namespace ofe
