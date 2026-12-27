#pragma once

#include "features/auto_framer.hpp"
#include "features/background.hpp"
#include "features/emotion_trigger.hpp"
#include "features/gesture_reactions.hpp"
#include "features/vision_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ofe {

struct AppConfig {
    // Immediate actions
    bool show_help = false;
    bool show_version = false;
    bool list_devices = false;

    // Feature modules (all enabled by default and run simultaneously on one camera)
    bool enable_emotion = true;
    bool enable_camera = true;
    bool enable_reactions = true;

    // Virtual camera (v4l2loopback) output of the auto-framed video; best-effort, off by default
    bool virtual_cam = false;
    std::string virtual_cam_device; // empty = auto-detect
    std::string virtual_cam_name;   // empty = "Worxbend Camera (<input device>)"
    bool virtual_cam_reactions = false; // draw reactions into the virtual camera video
    bool virtual_cam_emotion = false;   // draw the emotion emoji into the virtual camera video

    bool watermark = false; // logo and distribution name over /camera and the virtual camera

    // Framed video is needed by the web feed (/camera, /video), the virtual camera, or both.
    bool video_output_enabled() const { return enable_camera || virtual_cam; }

    // Capture / input
    std::string device;
    std::string image_path;
    std::string replay_path; // MJPEG file played in a loop instead of a camera, for benchmarks
    int width = 1280;
    int height = 720;
    bool capture_size_set = false; // --width or --height was given
    int fps = 30;
    FaceModelKind face_model_kind = FaceModelKind::Scrfd10gKps;
    std::string face_model = face_model_name(face_model_kind);
    int face_input_size = 480;
    float face_conf = 0.45f;

    // Emotion module
    EmotionModelKind emotion_model_kind = EmotionModelKind::EnetB0BestVgaf;
    std::string emotion_model = emotion_model_name(emotion_model_kind);
    TriggerConfig trigger{};
    bool calibrate = false;
    int64_t calibrate_ms = 2500;
    float neutral_bias = 2.5f;
    std::string out_svg;

    // Face-tracking & auto-framing camera module
    AutoFrameConfig framing{};
    int req_frame_width = 0;
    int req_frame_height = 0;
    int jpeg_quality = 85;
    bool enhance = false;    // capture at 1080p, output at most 720 lines, sharpened
    float sharpness = 0.5f;  // 0..1, used with enhance
    bool remove_background = false;
    BackgroundStyle background{}; // shown instead, used with remove_background

    // Hand gesture reactions module
    ReactionConfig reactions{};
    float hand_conf = 0.42f;
    int hand_skip = 1; // run palm/hand detection every N frames (1 = every frame)

    // HTTP / OBS server
    std::string host = "127.0.0.1";
    int port = 8787;

    // Runtime
    std::string models_dir;
    bool use_vulkan = true;
    int threads = 8;
    int max_frames = 0;
    bool quiet = false;
};

// Validate and normalize a populated AppConfig (ranges, IPv4 host, model names, paths).
bool validate_app_config(AppConfig& cfg, std::string& err);

// Parse CLI arguments into AppConfig. Returns false and populates err on invalid flags.
bool parse_cli_args(int argc, char** argv, AppConfig& cfg, std::string& err);

// Move accepted values that the modules cannot use to the nearest usable ones. Returns a message for each.
std::vector<std::string> apply_effective_limits(AppConfig& cfg);

// Print formatted CLI usage/help text.
void print_cli_help(const char* argv0);

} // namespace ofe
