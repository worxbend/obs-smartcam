#include "live_session.hpp"

#include "capture/capture_health.hpp"
#include "capture/frame_pool.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/video_worker.hpp"
#include "capture/virtual_camera.hpp"
#include "features/auto_framer.hpp"
#include "features/emotion_session.hpp"
#include "features/emotion_trigger.hpp"
#include "features/frame_motion.hpp"
#include "features/gesture_reactions.hpp"
#include "features/limits.hpp"
#include "overlay/overlay_renderer.hpp"
#include "overlay/watermark.hpp"
#include "server/obs_server.hpp"
#include "session_console.hpp"
#include "vision/frame_sharpener.hpp"
#include "vision/analysis_worker.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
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

bool open_camera(V4L2Camera& camera, const AppConfig& cfg, const std::string& device_path, std::string& err) {
    return cfg.replay_path.empty() ? camera.open(device_path, cfg.width, cfg.height, cfg.fps, err)
                                   : camera.open_replay(cfg.replay_path, cfg.fps, err);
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
    std::shared_ptr<const FrameRGB> frame;
    const std::vector<FaceBox>& faces;
    const FramingResult& framing;
    int64_t now_ms = 0;
};

struct FaceDetectionResult {
    std::vector<FaceBox> faces;
    double elapsed_ms = 0.0;
};

struct LiveSessionDeps {
    const AppConfig& cfg;
    const std::string& device_path;
    const LoadedModels& models;
    V4L2Camera& camera;
    ObsServer& server;
    AsyncVideoWorker& video_worker;
    VirtualCamera* virtual_cam = nullptr;
    OverlayRenderer* overlay = nullptr;
    AutoFrameConfig effective_framing{};
    int out_w = 0;
    int out_h = 0;
};

// --enhance keeps the extra camera pixels as real detail for zooming in, so it caps automatic output
// sizes at 720 lines. An explicit --frame-size wins.
void output_dimensions(const AppConfig& cfg, const V4L2Camera& camera, float aspect,
                       int& out_w, int& out_h) {
    compute_output_dimensions(camera.width(), camera.height(), aspect,
                              cfg.req_frame_width, cfg.req_frame_height, out_w, out_h);
    constexpr int kEnhancedHeight = 720;
    if (cfg.enhance && cfg.req_frame_height == 0 && out_h > kEnhancedHeight) {
        out_w = std::max(kMinFrameDim, static_cast<int>(static_cast<int64_t>(out_w) * kEnhancedHeight / out_h) & ~1);
        out_h = kEnhancedHeight;
    }
}

// Also restarts a running worker, with another output size.
bool start_video_worker(AsyncVideoWorker& worker, ObsServer& server, int out_w, int out_h,
                        int jpeg_quality, VirtualCamera* virtual_cam) {
    ScopedStopSignalMask sig_mask;
    return worker.start(&server, out_w, out_h, jpeg_quality, virtual_cam);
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
          emotion_(deps.cfg.trigger, deps.cfg.calibrate_ms, deps.cfg.neutral_bias),
          reaction_trigger_(reaction_config(deps.cfg)) {
        effective_framing_ = auto_framer_.config();
        emotion_active_ = cfg_.enable_emotion && models_.detector && models_.classifier;
        hands_active_ = models_.reactions_active && models_.hand_detector;
        if (emotion_active_ || hands_active_) {
            ScopedStopSignalMask sig_mask;
            analysis_ = std::make_unique<AnalysisWorker>(
                [this](const FrameRGB& frame, const AnalysisRequest& request) {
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
            emotion_.config(),
            reaction_trigger_.config(),
            emotion_.calibrator().duration_ms(),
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

        FramePool frames;
        std::string grab_err;
        while (!stop_requested()) {
            apply_control_requests(steady_now_ms());

            if (capture_health_.needs_reopen()) {
                if (!handle_capture_action(attempt_camera_reopen())) {
                    break;
                }
                continue;
            }

            const int64_t grab_start_ms = steady_now_ms();
            const std::shared_ptr<FrameRGB> frame = frames.get();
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

            const FramingResult framing = update_framing_and_video(frame, det.faces, now_ms);
            process_analysis(LiveFrameContext{frame, det.faces, framing, now_ms});
            update_telemetry_and_print(det.elapsed_ms, framing.state.zoom, now_ms);

            if (cfg_.max_frames > 0 && telemetry_.frame_count >= static_cast<uint64_t>(cfg_.max_frames)) {
                break;
            }
        }
        return exit_code_;
    }

private:
    static ReactionConfig reaction_config(const AppConfig& cfg) {
        ReactionConfig out = cfg.reactions;
        out.sparse_detections = cfg.hand_skip > 1;
        return out;
    }

    void reset_emotion_on_shutdown() {
        if (emotion_.stop(steady_now_ms())) {
            server_.publish_emotion(emotion_.state());
        }
    }

    void start_initial_calibration() {
        if (!cfg_.enable_emotion || !cfg_.calibrate) {
            return;
        }
        emotion_.start_calibration(steady_now_ms());
        server_.publish_emotion(emotion_.state());
    }

    void apply_control_requests(int64_t now_ms) {
        if (cfg_.enable_emotion && server_.take_calibrate_request()) {
            emotion_.start_calibration(now_ms);
            server_.publish_emotion(emotion_.state());
            if (!cfg_.quiet) {
                std::cout << "\nRecalibrating neutral baseline (" << emotion_.calibrator().duration_ms()
                          << "ms) — look relaxed at your screen...\n";
            }
        }
        if (cfg_.enable_emotion && server_.take_calibrate_reset_request()) {
            emotion_.reset_calibration(now_ms);
            server_.publish_emotion(emotion_.state());
            if (!cfg_.quiet) {
                std::cout << "\nNeutral calibration reset.\n";
            }
        }
        if (cfg_.video_output_enabled() && server_.take_framing_reset_request()) {
            auto_framer_.reset();
            frame_motion_.reset();
            if (!cfg_.quiet) {
                std::cout << "\nAuto-framing reset.\n";
            }
        }
        if (models_.reactions_active) {
            const ReactionKind manual = server_.take_manual_reaction_request();
            if (manual != ReactionKind::None) {
                reaction_trigger_.trigger_manual(manual, now_ms);
                server_.publish_reaction(reaction_trigger_.state());
            }
        }
    }

    // `reopening`: the camera is gone. Otherwise frames are only late: at 1 or 2 FPS every wait for one
    // looks like a stall, which must not drop results or gestures.
    void settle_capture_loss(int64_t now_ms, bool reopening) {
        if (analysis_ && reopening) {
            analysis_->discard();
        }
        frame_motion_.reset();
        if (cfg_.enable_emotion && emotion_.settle_capture_loss(now_ms)) {
            server_.publish_emotion(emotion_.state());
        }
        if (models_.reactions_active &&
            (reopening ? reaction_trigger_.lose_hands(now_ms) : reaction_trigger_.expire_active(now_ms))) {
            server_.publish_reaction(reaction_trigger_.state());
        }
        if (const auto settled = framing_sequence_.settle(cfg_.enable_camera, effective_framing_.enabled, now_ms)) {
            server_.publish_framing(*settled);
        }
    }

    CaptureAction attempt_camera_reopen() {
        const int64_t now_ms = steady_now_ms();
        settle_capture_loss(now_ms, true);

        const ReopenDecision plan = capture_health_.plan_reopen(now_ms);
        if (plan.action == ReopenAction::FatalExit) {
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
        const GrabFailureDecision decision = capture_health_.classify_grab_failure(
            now_ms, failure.elapsed_ms, camera_.disconnected());
        if (decision.should_log) {
            std::cerr << "\nWarning: V4L2 capture error (" << failure.error << ")\n";
        }
        if (decision.action == GrabFailureAction::Reopen) {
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

        if (!start_video_worker(video_worker_, server_, new_out_w, new_out_h, cfg_.jpeg_quality, virtual_cam_)) {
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
                telemetry_.skip_interval();
                return sync_video_worker_dimensions();
            case CaptureAction::Retry:
                return true;
        }
        return true;
    }

    FaceDetectionResult detect_faces(const FrameRGB& frame) {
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

    FramingResult update_framing_and_video(const std::shared_ptr<const FrameRGB>& frame,
                                           const std::vector<FaceBox>& faces,
                                           int64_t now_ms) {
        const FrameMotionSample body_motion =
            frame_motion_.update(frame->data.data(), frame->width, frame->height, now_ms);

        FramingResult framing{};
        if (cfg_.video_output_enabled() || models_.detector) {
            framing = auto_framer_.update(faces, frame->width, frame->height, now_ms);
            framing.state.camera_enabled = cfg_.enable_camera;
            blend_frame_motion(framing.state, body_motion);
            framing.state = framing_sequence_.next(framing.state);
            server_.publish_framing(framing.state);
            const FramingState& crop = framing.state;
            reaction_trigger_.set_crop({true, crop.x + crop.w / 2, crop.y + crop.h / 2, crop.w, crop.h});
            if (overlay_) {
                overlay_->update(emotion_.state(), reaction_trigger_.state(), framing.state, now_ms);
            }
            const bool wants_frame = server_.wants_video_frame() ||
                                     (virtual_cam_ && virtual_cam_->wants_frame(now_ms));
            if (wants_frame && !stop_requested()) {
                video_worker_.submit(frame, framing.crop_px);
            }
        } else {
            FramingState mstate{};
            mstate.camera_enabled = false;
            mstate.auto_frame = false;
            blend_frame_motion(mstate, body_motion);
            mstate.timestamp_ms = now_ms;
            server_.publish_framing(framing_sequence_.next(mstate));
        }
        return framing;
    }

    // Inference only; runs on the analysis thread.
    AnalysisResult analyze(const FrameRGB& frame, const AnalysisRequest& request) const {
        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point since) {
            return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        };
        AnalysisResult result;
        if (request.emotion_roi) {
            const PixelRoi& roi = *request.emotion_roi;
            const auto t0 = Clock::now();
            const EmotionPrediction prediction = models_.classifier->predict_roi_rgb(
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
        AnalysisResult result = analysis_->take_result().value_or(AnalysisResult{});
        if (emotion_active_) {
            apply_emotion(fctx, result);
        }
        if (hands_active_) {
            if (result.hands) {
                reaction_trigger_.update(*result.hands, fctx.frame->width, fctx.frame->height, fctx.now_ms);
                server_.publish_reaction(reaction_trigger_.state());
            } else if (reaction_trigger_.expire_active(fctx.now_ms)) {
                server_.publish_reaction(reaction_trigger_.state());
            }
        }
        telemetry_.record_analysis(result.emotion_ms, result.hands_ms);

        if (!analysis_->ready(fctx.now_ms)) {
            return;
        }
        AnalysisRequest request;
        if (emotion_active_ && has_tracked_face(fctx)) {
            request.emotion_roi = compute_emotion_roi(
                fctx.faces[static_cast<size_t>(fctx.framing.tracked_face_index)], is_scrfd_,
                fctx.frame->width, fctx.frame->height);
        }
        request.hands = hands_active_ &&
                        (!hands_submitted_ || telemetry_.frame_count - last_hands_frame_ >= static_cast<uint64_t>(cfg_.hand_skip));
        if (!request.emotion_roi && !request.hands) {
            return;
        }
        if (request.hands) {
            hands_submitted_ = true;
            last_hands_frame_ = telemetry_.frame_count;
        }
        analysis_->submit(fctx.frame, request, fctx.now_ms);
    }

    static bool has_tracked_face(const LiveFrameContext& fctx) {
        return fctx.framing.tracked_face_index >= 0 &&
               static_cast<size_t>(fctx.framing.tracked_face_index) < fctx.faces.size();
    }

    void apply_emotion(const LiveFrameContext& fctx, const AnalysisResult& result) {
        const bool failed = !result.emotion && result.emotion_ms > 0.0;
        const FramingState* const tracked = has_tracked_face(fctx) ? &fctx.framing.state : nullptr;
        if (emotion_.update(result.emotion, failed, tracked, fctx.now_ms) && !cfg_.quiet) {
            print_calibration_result(emotion_.calibrator());
        }
        server_.publish_emotion(emotion_.state());
    }

    void update_telemetry_and_print(double det_ms, float zoom, int64_t now_ms) {
        telemetry_.record_frame(det_ms, now_ms);
        if (!cfg_.quiet && telemetry_.print_due(now_ms)) {
            print_live_status(cfg_, LiveStatus{
                telemetry_,
                models_.detector != nullptr,
                models_.reactions_active,
                server_.video_client_count(),
                zoom,
                emotion_.calibrator().sample_count(),
                virtual_cam_,
                &emotion_.state(),
                &reaction_trigger_.state(),
            });
        }
    }

    const AppConfig& cfg_;
    const std::string& device_path_;
    const LoadedModels& models_;
    V4L2Camera& camera_;
    ObsServer& server_;
    AsyncVideoWorker& video_worker_;
    VirtualCamera* virtual_cam_ = nullptr;
    OverlayRenderer* overlay_ = nullptr;
    AutoFrameConfig effective_framing_{};
    int out_w_ = 0;
    int out_h_ = 0;
    bool is_scrfd_ = false;
    AutoFramer auto_framer_;
    FrameMotionMeter frame_motion_{};
    EmotionSession emotion_;
    ReactionTrigger reaction_trigger_;
    FramingSequence framing_sequence_{};
    SessionTelemetry telemetry_{};
    uint64_t last_hands_frame_ = 0;
    bool hands_submitted_ = false;
    bool emotion_active_ = false;
    bool hands_active_ = false;
    bool detector_signals_warmed_ = false;
    CaptureHealth capture_health_{};
    int exit_code_ = 0;
    std::unique_ptr<AnalysisWorker> analysis_; // last: its thread uses the members above
};

// Runs on the video worker. Either argument may be null, but not both.
AsyncVideoWorker::FrameFilter make_video_filter(BackgroundRemover* remover, FrameSharpener* sharpener) {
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

ServerConfig make_server_config(const AppConfig& cfg, const AutoFrameConfig& framing, bool reactions_active,
                                const Watermark& watermark) {
    ServerConfig out;
    out.host = cfg.host;
    out.port = cfg.port;
    out.out_svg_path = cfg.out_svg;
    out.emotion_enabled = cfg.enable_emotion;
    out.camera_enabled = cfg.enable_camera;
    out.auto_frame_enabled = framing.enabled;
    out.reactions_enabled = reactions_active;
    out.virtual_camera_enabled = cfg.virtual_cam;
    out.watermark_svg = watermark_svg(watermark);
    return out;
}

// `overlay` may be null and must outlive the result.
std::unique_ptr<VirtualCamera> make_virtual_camera(const AppConfig& cfg, const std::string& device_path,
                                                   int fps, OverlayRenderer* overlay) {
    return std::make_unique<VirtualCamera>(
        make_v4l2_output_device({
            cfg.virtual_cam_device,
            device_path,
            cfg.virtual_cam_name.empty()
                ? default_virtual_camera_name(v4l2_card_name(device_path))
                : cfg.virtual_cam_name,
        }),
        fps,
        overlay);
}

} // namespace

int run_live_session(const AppConfig& cfg,
                     const std::string& device_path,
                     const LoadedModels& models) {
    ignore_sigpipe();

    // Maintain strict RAII declaration order so shutdown always runs:
    // video_worker.stop() -> server.stop() -> camera.close(). The virtual camera must outlive
    // video_worker, which writes to it.
    V4L2Camera camera;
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

    AutoFrameConfig effective_framing = cfg.framing;
    effective_framing.enabled = cfg.video_output_enabled() && cfg.framing.enabled;

    const Watermark watermark = cfg.watermark ? make_watermark(distribution_name()) : Watermark{};
    ObsServer server;
    bool server_started = false;
    {
        ScopedStopSignalMask sig_mask;
        server_started = server.start(
            make_server_config(cfg, effective_framing, models.reactions_active, watermark), err);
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

    std::unique_ptr<OverlayRenderer> overlay;
    std::unique_ptr<VirtualCamera> virtual_cam;
    if (cfg.virtual_cam) {
        const OverlayConfig overlay_cfg{cfg.virtual_cam_reactions && models.reactions_active,
                                        cfg.virtual_cam_emotion, watermark};
        if (overlay_cfg.any()) {
            overlay = std::make_unique<OverlayRenderer>(overlay_cfg);
        }
        virtual_cam = make_virtual_camera(cfg, device_path, camera.fps(), overlay.get());
        // Best-effort: failure is logged and retried, so the session always continues.
        (void)virtual_cam->start(out_w, out_h, steady_now_ms());
    }

    std::unique_ptr<FrameSharpener> sharpener; // must outlive video_worker
    if (cfg.enhance && cfg.video_output_enabled()) {
        sharpener = std::make_unique<FrameSharpener>(cfg.sharpness, cfg.use_vulkan);
        if (!cfg.quiet) {
            std::cout << "Enhance       : camera " << camera.width() << "x" << camera.height() << " -> output "
                      << out_w << "x" << out_h << ", sharpening on " << sharpener->backend_label() << "\n";
        }
    }

    AsyncVideoWorker video_worker;
    BackgroundRemover* const remover = models.background_remover.get();
    if (remover && !cfg.quiet) {
        std::cout << "Background    : replaced, using " << remover->backend_label() << "\n";
    }
    if (remover || sharpener) {
        video_worker.set_filter(make_video_filter(remover, sharpener.get()));
    }
    if (cfg.video_output_enabled()) {
        if (!start_video_worker(video_worker, server, out_w, out_h, cfg.jpeg_quality, virtual_cam.get())) {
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
