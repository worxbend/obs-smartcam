#pragma once

#include "app_config.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/virtual_camera.hpp"
#include "server/obs_server.hpp"

#include <cstdint>
#include <string>

// What a live session writes to the terminal. scripts/bench.py reads the "Replay" line and the status line.
namespace ofe {

struct StartupBannerInfo {
    std::string device_path;
    int out_w = 0;
    int out_h = 0;
    bool reactions_active = false;
    AutoFrameConfig framing{};
    TriggerConfig trigger{};
    ReactionConfig reactions{};
    int64_t calibrate_ms = 0;
    const VirtualCamera* virtual_cam = nullptr;
};

void print_startup_banner(const AppConfig& cfg,
                          const StartupBannerInfo& info,
                          const V4L2Camera& camera,
                          const ObsServer& server);

// Counts frames and smooths how long things take.
struct SessionTelemetry {
    uint64_t frame_count = 0;
    double det_ms = 0.0;
    double emotion_ms = 0.0;
    double hands_ms = 0.0;
    double frame_ms = 0.0; // between frames
    int64_t last_frame_ms = 0;
    int64_t last_print_ms = 0;

    void record_frame(double detection_ms, int64_t now_ms);
    void record_analysis(double emotion_run_ms, double hands_run_ms);
    void skip_interval() { last_frame_ms = 0; } // an outage is not a frame interval
    bool print_due(int64_t now_ms); // true at most every 200 ms
    double fps() const { return frame_ms > 0.0 ? 1000.0 / frame_ms : 0.0; } // measured, not derived from inference times
};

struct LiveStatus {
    const SessionTelemetry& telemetry;
    bool has_detector = false;
    bool reactions_active = false;
    int video_clients = 0;
    float zoom = 1.0f;
    int calibration_samples = 0;
    const VirtualCamera* virtual_cam = nullptr;
    const EmotionState* emo_state = nullptr;
    const ReactionState* reaction_state = nullptr;
};

void print_live_status(const AppConfig& cfg, const LiveStatus& st);

void print_calibration_result(const NeutralCalibrator& calibrator);

} // namespace ofe
