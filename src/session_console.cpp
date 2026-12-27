#include "session_console.hpp"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <iostream>

namespace ofe {
namespace {

void print_modules(const AppConfig& cfg, const StartupBannerInfo& info, const V4L2Camera& camera) {
    std::cout << "Camera opened : " << info.device_path << " (" << camera.width() << "x" << camera.height()
              << " @ " << camera.fps() << " FPS, " << camera.pixel_format() << ")\n";
    if (const MjpegReplay* replay = camera.replay()) {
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
}

void print_urls(const AppConfig& cfg, const StartupBannerInfo& info, const ObsServer& server) {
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

void update_ema(double& ema, double sample) {
    if (sample > 0.0) {
        ema = (ema == 0.0) ? sample : (0.85 * ema + 0.15 * sample);
    }
}

} // namespace

void print_startup_banner(const AppConfig& cfg,
                          const StartupBannerInfo& info,
                          const V4L2Camera& camera,
                          const ObsServer& server) {
    print_modules(cfg, info, camera);
    if (!cfg.host.starts_with("127.")) {
        std::cout << std::flush;
        std::cerr << "Warning: --host " << cfg.host << " lets anyone who can reach this port "
                  << (cfg.enable_camera ? "watch your webcam and " : "") << "use the controls; there is no login\n";
    }
    print_urls(cfg, info, server);
}

void SessionTelemetry::record_frame(double detection_ms, int64_t now_ms) {
    update_ema(det_ms, detection_ms);
    if (last_frame_ms > 0) {
        update_ema(frame_ms, static_cast<double>(now_ms - last_frame_ms));
    }
    last_frame_ms = now_ms;
    ++frame_count;
}

void SessionTelemetry::record_analysis(double emotion_run_ms, double hands_run_ms) {
    update_ema(emotion_ms, emotion_run_ms);
    update_ema(hands_ms, hands_run_ms);
}

bool SessionTelemetry::print_due(int64_t now_ms) {
    if (now_ms - last_print_ms < 200) {
        return false;
    }
    last_print_ms = now_ms;
    return true;
}

void print_live_status(const AppConfig& cfg, const LiveStatus& st) {
    std::printf("\r[frame %5" PRIu64 "]", st.telemetry.frame_count);
    if (st.has_detector) std::printf(" det=%.1fms", st.telemetry.det_ms);
    if (cfg.enable_emotion) std::printf(" emo=%.1fms", st.telemetry.emotion_ms);
    if (st.reactions_active) std::printf(" hand=%.1fms", st.telemetry.hands_ms);
    std::printf(" (%.0f FPS)", st.telemetry.fps());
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

void print_calibration_result(const NeutralCalibrator& calibrator) {
    const auto& b = calibrator.baseline();
    int max_idx = 0;
    for (int i = 1; i < kNumEmotions; ++i) {
        if (b[i] > b[max_idx]) max_idx = i;
    }
    std::printf("\nCalibration complete (%d samples, removed %s resting bias %.2f)\n",
                calibrator.sample_count(),
                kEmotionNames[max_idx],
                static_cast<double>(b[max_idx]));
    std::fflush(stdout);
}

} // namespace ofe
