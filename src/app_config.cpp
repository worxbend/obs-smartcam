#include "app_config.hpp"

#include "features/format_utils.hpp"
#include "features/limits.hpp"
#include "server/svg_file_writer.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cmath>
#include <iostream>
#include <netinet/in.h>
#include <sstream>
#include <thread>
#include <type_traits>

namespace ofe {

namespace {

template <typename T>
bool check_range(const char* flag, T value, std::type_identity_t<T> lo, std::type_identity_t<T> hi, std::string& err) {
    if (!(value >= lo && value <= hi)) { // also rejects NaN
        std::ostringstream os;
        os << "Invalid " << flag << " (expected " << lo << ".." << hi << ")";
        err = os.str();
        return false;
    }
    return true;
}

bool validate_out_svg_path(const std::string& out_svg, std::string& err) {
    if (out_svg.empty()) {
        return true;
    }
    int out_errno = 0;
    return validate_svg_output_path(out_svg, out_errno, &err);
}

bool validate_server_and_runtime(const AppConfig& cfg, std::string& err) {
    in_addr host_addr{};
    if (cfg.host.find('\0') != std::string::npos ||
        ::inet_pton(AF_INET, cfg.host.c_str(), &host_addr) != 1) {
        err = "Invalid --host (expected IPv4 address, e.g. 127.0.0.1): '" + cfg.host + "'";
        return false;
    }
    if (!check_range("--port", cfg.port, 1, 65535, err)) {
        return false;
    }
    if (!check_range("--threads", cfg.threads, 1, 64, err)) {
        return false;
    }
    if (cfg.max_frames < 0) {
        err = "Invalid --max-frames (must be >= 0)";
        return false;
    }
    return true;
}

bool validate_capture_config(const AppConfig& cfg, std::string& err) {
    if (cfg.width < kMinFrameDim || cfg.width > kMaxFrameDim ||
        cfg.height < kMinFrameDim || cfg.height > kMaxFrameDim) {
        err = "Invalid capture dimensions (--width and --height must be in " +
              std::to_string(kMinFrameDim) + ".." + std::to_string(kMaxFrameDim) + ")";
        return false;
    }
    if (!check_range("--fps", cfg.fps, 1, 1000, err)) {
        return false;
    }
    if (!check_range("--face-size", cfg.face_input_size, 64, 4096, err)) {
        return false;
    }
    if (!check_range("--jpeg-quality", cfg.jpeg_quality, 30, 98, err)) {
        return false;
    }
    if (!check_range("--face-conf", cfg.face_conf, 0.0f, 1.0f, err)) {
        return false;
    }
    return true;
}

bool validate_emotion_config(const AppConfig& cfg, std::string& err) {
    if (!validate_out_svg_path(cfg.out_svg, err)) {
        return false;
    }
    if (!check_range("--threshold", cfg.trigger.threshold, 0.0f, 1.0f, err)) {
        return false;
    }
    if (!check_range("--hysteresis", cfg.trigger.hysteresis, 0.0f, 1.0f, err)) {
        return false;
    }
    if (!check_range("--smooth", cfg.trigger.smooth_alpha, 0.0f, 0.95f, err)) {
        return false;
    }
    if (!check_range("--hold-ms", cfg.trigger.hold_ms, 0, 600000, err)) {
        return false;
    }
    if (!check_range("--calibrate-ms", cfg.calibrate_ms, 0, 60000, err)) {
        return false;
    }
    if (!check_range("--neutral-bias", cfg.neutral_bias, 0.0f, 6.0f, err)) {
        return false;
    }
    return true;
}

bool validate_framing_config(AppConfig& cfg, std::string& err) {
    if (!std::isfinite(cfg.framing.target_aspect) ||
        (cfg.framing.target_aspect != 0.0f &&
         (cfg.framing.target_aspect < kMinAspect || cfg.framing.target_aspect > kMaxAspect))) {
        err = "Invalid --frame-aspect (expected 0 for auto or " + format_fixed(kMinAspect, 1) + ".." +
              format_fixed(kMaxAspect, 1) + ")";
        return false;
    }
    if (cfg.req_frame_width != 0 || cfg.req_frame_height != 0) {
        if (cfg.req_frame_width < kMinFrameDim || cfg.req_frame_width > kMaxOutputWidth ||
            cfg.req_frame_height < kMinFrameDim || cfg.req_frame_height > kMaxOutputHeight) {
            err = "Invalid --frame-size (expected 0x0 for auto or " + output_size_range() + ")";
            return false;
        }
        if (cfg.framing.target_aspect == 0.0f) {
            const float derived_aspect =
                static_cast<float>(cfg.req_frame_width) / static_cast<float>(cfg.req_frame_height);
            if (!std::isfinite(derived_aspect) || derived_aspect < kMinAspect || derived_aspect > kMaxAspect) {
                err = "Derived aspect ratio from --frame-size is out of supported range [" +
                      format_fixed(kMinAspect, 1) + ", " + format_fixed(kMaxAspect, 1) + "]";
                return false;
            }
            cfg.framing.target_aspect = derived_aspect;
        }
    }
    if (!check_range("--frame-fill", cfg.framing.face_fill, 0.12f, 0.85f, err)) {
        return false;
    }
    if (!check_range("--frame-headroom", cfg.framing.headroom, 0.18f, 0.65f, err)) {
        return false;
    }
    if (!check_range("--frame-min-zoom", cfg.framing.min_zoom, 1.0f, 6.0f, err)) {
        return false;
    }
    if (!check_range("--frame-max-zoom", cfg.framing.max_zoom, 1.0f, 6.0f, err)) {
        return false;
    }
    if (cfg.framing.min_zoom > cfg.framing.max_zoom) {
        err = "Invalid zoom range (--frame-min-zoom must be <= --frame-max-zoom)";
        return false;
    }
    if (!check_range("--frame-smooth", cfg.framing.smooth_tau_sec, 0.0f, 3.0f, err)) {
        return false;
    }
    if (!check_range("--frame-deadzone", cfg.framing.deadzone, 0.0f, 0.35f, err)) {
        return false;
    }
    if (!check_range("--frame-lost-ms", cfg.framing.lost_hold_ms, 0, 600000, err)) {
        return false;
    }
    return true;
}

bool validate_reactions_config(const AppConfig& cfg, std::string& err) {
    if (!check_range("--hand-skip", cfg.hand_skip, 1, 1000, err)) {
        return false;
    }
    if (!check_range("--hand-conf", cfg.hand_conf, 0.0f, 1.0f, err)) {
        return false;
    }
    if (!check_range("--reaction-hold-ms", cfg.reactions.hold_ms, 0, kMaxReactionHoldMs, err)) {
        return false;
    }
    if (!check_range("--reaction-cooldown-ms", cfg.reactions.cooldown_ms, 0, kMaxReactionCooldownMs, err)) {
        return false;
    }
    return true;
}

bool validate_and_normalize_models(AppConfig& cfg, std::string& err) {
    if (cfg.face_model == face_model_name(FaceModelKind::Scrfd10gKps) || cfg.face_model == "scrfd_10g") {
        cfg.face_model_kind = FaceModelKind::Scrfd10gKps;
    } else if (cfg.face_model == face_model_name(FaceModelKind::Scrfd2_5gKps) || cfg.face_model == "scrfd_2.5g") {
        cfg.face_model_kind = FaceModelKind::Scrfd2_5gKps;
    } else if (cfg.face_model == face_model_name(FaceModelKind::RetinaFace320) || cfg.face_model == "retinaface_320") {
        cfg.face_model_kind = FaceModelKind::RetinaFace320;
    } else {
        err = "Unsupported --face-model '" + cfg.face_model +
              "' (choose scrfd_10g_kps, scrfd_2.5g_kps, or retinaface_320)";
        return false;
    }
    cfg.face_model = face_model_name(cfg.face_model_kind);

    if (cfg.emotion_model == emotion_model_name(EmotionModelKind::MbfVaMtl)) {
        cfg.emotion_model_kind = EmotionModelKind::MbfVaMtl;
    } else if (cfg.emotion_model == emotion_model_name(EmotionModelKind::EnetB0BestVgaf)) {
        cfg.emotion_model_kind = EmotionModelKind::EnetB0BestVgaf;
    } else {
        err = "Unsupported --model '" + cfg.emotion_model + "' (choose mbf_va_mtl or enet_b0_8_best_vgaf)";
        return false;
    }
    return true;
}

enum class FlagParseStatus {
    NotMatched,
    Matched,
    Error,
};

FlagParseStatus from_parse_ok(bool ok) {
    return ok ? FlagParseStatus::Matched : FlagParseStatus::Error;
}

struct DeferredCliOptions {
    std::string emotions_csv;
    bool has_emotions_arg = false;
    bool include_neutral = false;
    std::string frame_aspect;
    bool has_frame_aspect = false;
    std::string frame_size;
    bool has_frame_size = false;
};

class CliArgCursor {
public:
    CliArgCursor(int argc, char** argv, std::string& err)
        : argc_(argc), argv_(argv), err_(err) {}

    bool has_next() const { return index_ < argc_; }
    std::string& error() { return err_; }

    bool next_flag(std::string& flag) {
        if (argv_[index_] == nullptr) {
            err_ = "Invalid CLI argument (null entry)";
            return false;
        }
        flag = argv_[index_++];
        return true;
    }

    bool need_val(const std::string& flag, std::string& out) {
        if (index_ >= argc_ || argv_[index_] == nullptr) {
            err_ = "Missing value for " + flag;
            return false;
        }
        out = argv_[index_++];
        return true;
    }

    bool need_non_empty_val(const std::string& flag, std::string& out) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (val.empty()) {
            err_ = "Empty value for " + flag;
            return false;
        }
        out = std::move(val);
        return true;
    }

    bool need_non_blank_val(const std::string& flag, std::string& out) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (trim(val).empty()) {
            err_ = "Empty value for " + flag;
            return false;
        }
        out = std::move(val);
        return true;
    }

    bool parse_int(const std::string& flag, int& target) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (!parse_strict_int(val, target)) {
            err_ = "Invalid integer value for " + flag + ": '" + val + "'";
            return false;
        }
        return true;
    }

    bool parse_i64(const std::string& flag, int64_t& target) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (!parse_strict_int64(val, target)) {
            err_ = "Invalid integer value for " + flag + ": '" + val + "'";
            return false;
        }
        return true;
    }

    bool parse_float(const std::string& flag, float& target) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (!parse_strict_float(val, target)) {
            err_ = "Invalid numeric value for " + flag + ": '" + val + "'";
            return false;
        }
        return true;
    }

private:
    int argc_ = 0;
    char** argv_ = nullptr;
    int index_ = 1;
    std::string& err_;
};

bool parse_module_flag(const std::string& flag, AppConfig& cfg) {
    if (flag == "-l" || flag == "--list-devices") {
        cfg.list_devices = true;
    } else if (flag == "--emotion") {
        cfg.enable_emotion = true;
    } else if (flag == "--no-emotion") {
        cfg.enable_emotion = false;
    } else if (flag == "--camera") {
        cfg.enable_camera = true;
    } else if (flag == "--no-camera") {
        cfg.enable_camera = false;
    } else if (flag == "--reactions") {
        cfg.enable_reactions = true;
    } else if (flag == "--no-reactions") {
        cfg.enable_reactions = false;
    } else if (flag == "--virtual-cam") {
        cfg.virtual_cam = true;
    } else if (flag == "--virtual-cam-reactions") {
        cfg.virtual_cam = true;
        cfg.virtual_cam_reactions = true;
    } else if (flag == "--virtual-cam-emotion") {
        cfg.virtual_cam = true;
        cfg.virtual_cam_emotion = true;
    } else if (flag == "--no-virtual-cam") {
        cfg.virtual_cam = false;
    } else if (flag == "--watermark") {
        cfg.watermark = true;
    } else if (flag == "--enhance") {
        cfg.enhance = true;
    } else if (flag == "--no-enhance") {
        cfg.enhance = false;
    } else if (flag == "--remove-background") {
        cfg.remove_background = true;
    } else if (flag == "--no-remove-background") {
        cfg.remove_background = false;
    } else if (flag == "--auto-frame") {
        cfg.framing.enabled = true;
    } else if (flag == "--no-auto-frame") {
        cfg.framing.enabled = false;
    } else {
        return false;
    }
    return true;
}

FlagParseStatus parse_capture_flag(const std::string& flag, CliArgCursor& cursor, AppConfig& cfg) {
    if (flag == "-d" || flag == "--device") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.device));
    }
    if (flag == "--virtual-cam-device") {
        if (!cursor.need_non_empty_val(flag, cfg.virtual_cam_device)) return FlagParseStatus::Error;
        cfg.virtual_cam = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--virtual-cam-name") {
        if (!cursor.need_non_blank_val(flag, cfg.virtual_cam_name)) return FlagParseStatus::Error;
        cfg.virtual_cam = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--image") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.image_path));
    }
    if (flag == "--replay") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.replay_path));
    }
    if (flag == "--width") {
        cfg.capture_size_set = true;
        return from_parse_ok(cursor.parse_int(flag, cfg.width));
    }
    if (flag == "--height") {
        cfg.capture_size_set = true;
        return from_parse_ok(cursor.parse_int(flag, cfg.height));
    }
    if (flag == "--fps") {
        return from_parse_ok(cursor.parse_int(flag, cfg.fps));
    }
    if (flag == "--face-model") {
        return from_parse_ok(cursor.need_val(flag, cfg.face_model));
    }
    if (flag == "--face-size") {
        return from_parse_ok(cursor.parse_int(flag, cfg.face_input_size));
    }
    if (flag == "--face-conf") {
        return from_parse_ok(cursor.parse_float(flag, cfg.face_conf));
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus parse_emotion_flag(const std::string& flag, CliArgCursor& cursor,
                                   AppConfig& cfg, DeferredCliOptions& deferred) {
    if (flag == "-m" || flag == "--model") {
        return from_parse_ok(cursor.need_val(flag, cfg.emotion_model));
    }
    if (flag == "-t" || flag == "--threshold") {
        return from_parse_ok(cursor.parse_float(flag, cfg.trigger.threshold));
    }
    if (flag == "--hysteresis") {
        return from_parse_ok(cursor.parse_float(flag, cfg.trigger.hysteresis));
    }
    if (flag == "--hold-ms") {
        return from_parse_ok(cursor.parse_i64(flag, cfg.trigger.hold_ms));
    }
    if (flag == "--smooth") {
        return from_parse_ok(cursor.parse_float(flag, cfg.trigger.smooth_alpha));
    }
    if (flag == "--emotions") {
        if (!cursor.need_val(flag, deferred.emotions_csv)) return FlagParseStatus::Error;
        deferred.has_emotions_arg = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--include-neutral") {
        deferred.include_neutral = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--calibrate") {
        cfg.calibrate = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--calibrate-ms") {
        if (!cursor.parse_i64(flag, cfg.calibrate_ms)) return FlagParseStatus::Error;
        cfg.calibrate = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--neutral-bias") {
        return from_parse_ok(cursor.parse_float(flag, cfg.neutral_bias));
    }
    if (flag == "--out-svg") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.out_svg));
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus parse_framing_flag(const std::string& flag, CliArgCursor& cursor,
                                   AppConfig& cfg, DeferredCliOptions& deferred) {
    if (flag == "--frame-aspect") {
        if (!cursor.need_non_blank_val(flag, deferred.frame_aspect)) return FlagParseStatus::Error;
        deferred.has_frame_aspect = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--frame-size") {
        if (!cursor.need_non_blank_val(flag, deferred.frame_size)) return FlagParseStatus::Error;
        deferred.has_frame_size = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--frame-fill") {
        return from_parse_ok(cursor.parse_float(flag, cfg.framing.face_fill));
    }
    if (flag == "--frame-headroom") {
        return from_parse_ok(cursor.parse_float(flag, cfg.framing.headroom));
    }
    if (flag == "--frame-min-zoom") {
        return from_parse_ok(cursor.parse_float(flag, cfg.framing.min_zoom));
    }
    if (flag == "--frame-max-zoom") {
        return from_parse_ok(cursor.parse_float(flag, cfg.framing.max_zoom));
    }
    if (flag == "--frame-smooth") {
        return from_parse_ok(cursor.parse_float(flag, cfg.framing.smooth_tau_sec));
    }
    if (flag == "--frame-deadzone") {
        return from_parse_ok(cursor.parse_float(flag, cfg.framing.deadzone));
    }
    if (flag == "--frame-lost-ms") {
        return from_parse_ok(cursor.parse_i64(flag, cfg.framing.lost_hold_ms));
    }
    if (flag == "--sharpness") {
        cfg.enhance = true;
        return from_parse_ok(cursor.parse_float(flag, cfg.sharpness));
    }
    if (flag == "--background") {
        std::string text;
        if (!cursor.need_non_empty_val(flag, text) || !parse_background(text, cfg.background, cursor.error())) {
            return FlagParseStatus::Error;
        }
        cfg.remove_background = true;
        return FlagParseStatus::Matched;
    }
    if (flag == "--jpeg-quality") {
        return from_parse_ok(cursor.parse_int(flag, cfg.jpeg_quality));
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus parse_reactions_flag(const std::string& flag, CliArgCursor& cursor, AppConfig& cfg) {
    if (flag == "--reaction-hold-ms") {
        return from_parse_ok(cursor.parse_i64(flag, cfg.reactions.hold_ms));
    }
    if (flag == "--reaction-cooldown-ms") {
        return from_parse_ok(cursor.parse_i64(flag, cfg.reactions.cooldown_ms));
    }
    if (flag == "--hand-conf") {
        return from_parse_ok(cursor.parse_float(flag, cfg.hand_conf));
    }
    if (flag == "--hand-skip") {
        return from_parse_ok(cursor.parse_int(flag, cfg.hand_skip));
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus parse_server_and_runtime_flag(const std::string& flag, CliArgCursor& cursor, AppConfig& cfg) {
    if (flag == "--host") {
        return from_parse_ok(cursor.need_val(flag, cfg.host));
    }
    if (flag == "-p" || flag == "--port") {
        return from_parse_ok(cursor.parse_int(flag, cfg.port));
    }
    if (flag == "--models-dir") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.models_dir));
    }
    if (flag == "--cpu") {
        cfg.use_vulkan = false;
        return FlagParseStatus::Matched;
    }
    if (flag == "--threads") {
        return from_parse_ok(cursor.parse_int(flag, cfg.threads));
    }
    if (flag == "--max-frames") {
        return from_parse_ok(cursor.parse_int(flag, cfg.max_frames));
    }
    if (flag == "-q" || flag == "--quiet") {
        cfg.quiet = true;
        return FlagParseStatus::Matched;
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus dispatch_cli_flag(const std::string& flag, CliArgCursor& cursor,
                                  AppConfig& cfg, DeferredCliOptions& deferred) {
    if (parse_module_flag(flag, cfg)) return FlagParseStatus::Matched;
    if (const auto st = parse_capture_flag(flag, cursor, cfg); st != FlagParseStatus::NotMatched) return st;
    if (const auto st = parse_emotion_flag(flag, cursor, cfg, deferred); st != FlagParseStatus::NotMatched) return st;
    if (const auto st = parse_framing_flag(flag, cursor, cfg, deferred); st != FlagParseStatus::NotMatched) return st;
    if (const auto st = parse_reactions_flag(flag, cursor, cfg); st != FlagParseStatus::NotMatched) return st;
    return parse_server_and_runtime_flag(flag, cursor, cfg);
}

} // namespace

void print_cli_help(const char* argv0) {
    const char* prog = (argv0 != nullptr && argv0[0] != '\0') ? argv0 : "obs-smartcam";
    const AppConfig d; // for the defaults
    std::cout << "obs-smartcam — AI Auto-Framing Camera, Hand Gesture Reactions & Emotion Overlays for OBS (C++ / ncnn Vulkan)\n\n"
              << "Usage:\n"
              << "  " << prog << " [options]\n\n"
              << "Modules (all enabled by default and run simultaneously on one camera):\n"
              << "      --emotion / --no-emotion     Enable or disable emotion recognition & /emotion overlay\n"
              << "      --camera  / --no-camera      Enable or disable /camera & /video auto-framed camera stream\n"
              << "      --reactions / --no-reactions Enable or disable hand gesture /reactions overlay\n"
              << "      --auto-frame / --no-auto-frame\n"
              << "                                   Enable or disable dynamic face-tracking crop/zoom on /camera\n"
              << "      --virtual-cam / --no-virtual-cam\n"
              << "                                   Also send the auto-framed video to a v4l2loopback virtual camera\n"
              << "                                   (default: off; retries if unavailable; add --no-camera to turn\n"
              << "                                   off the /camera & /video web feed)\n"
              << "      --virtual-cam-reactions      Draw gesture reactions into the virtual camera (implies --virtual-cam)\n"
              << "      --virtual-cam-emotion        Draw the emotion emoji into the virtual camera (implies --virtual-cam)\n"
              << "      --virtual-cam-name <name>    Virtual camera name, up to 31 bytes (implies --virtual-cam;\n"
              << "                                   default: \"Worxbend Camera (<your camera>)\")\n"
              << "      --virtual-cam-device </dev/...>\n"
              << "                                   Use this existing device as is (implies --virtual-cam)\n\n"
              << "Device Selection:\n"
              << "  -l, --list-devices            List available V4L2 video capture devices and exit\n"
              << "  -d, --device <idx|/dev/...>   Select camera by index (0, 1, ...) or path (/dev/video1)\n"
              << "                                If omitted in a terminal, prompts interactively\n"
              << "      --width <px>              Capture width (default: " << d.width << ")\n"
              << "      --height <px>             Capture height (default: " << d.height << ")\n"
              << "      --fps <n>                 Capture FPS (default: " << d.fps << ")\n"
              << "      --face-model <name>       Face detector: scrfd_10g_kps (default, best accuracy & 5-pt landmarks),\n"
              << "                                scrfd_2.5g_kps (fast), or retinaface_320 (ultra-light)\n"
              << "      --face-size <px>          SCRFD detector input long-edge size, 256..960 in steps of 32\n"
              << "                                (default: " << d.face_input_size << "; 640 for distant faces)\n"
              << "      --face-conf <0..1>        Face detector confidence threshold (default: " << format_fixed(d.face_conf, 2) << ")\n"
              << "      --image <file.jpg>        Print the detections in one JPEG image and exit; there is no video, so\n"
              << "                                options that change the picture have no effect\n\n"
              << "Face-Tracking & Auto-Framing (/camera, /video):\n"
              << "      --frame-aspect <w:h>      Target crop aspect: auto, 16:9, 4:3, 1:1, 9:16 (default: auto)\n"
              << "      --enhance / --no-enhance  Sharper picture: capture at 1080p, output up to 720p (--width/--height and\n"
              << "                                --frame-size override this) and sharpen on the GPU (default: off)\n"
              << "      --sharpness <0..1>        Sharpening strength (default: " << format_fixed(d.sharpness, 1) << "; implies --enhance)\n"
              << "      --remove-background / --no-remove-background\n"
              << "                                Show only you, on a green background, for OBS's Chroma Key filter (default: off)\n"
              << "      --background <what>       green, blur, #rrggbb or a JPEG file (implies --remove-background)\n"
              << "      --watermark               Show the Linux logo, \"Linux camera\" and your distribution's name in the corner of\n"
              << "                                /camera and the virtual camera; /video and /snapshot.jpg stay clean (default: off)\n"
              << "      --frame-size <WxH>        Output stream resolution, e.g. 1280x720 or 720x720 (default: auto)\n"
              << "      --frame-fill <0.12..0.85> Desired face height ratio in frame (default: " << format_fixed(d.framing.face_fill, 2) << ")\n"
              << "      --frame-headroom <0.18..0.65> Vertical face anchor from top (default: " << format_fixed(d.framing.headroom, 2) << ")\n"
              << "      --frame-min-zoom <1..6>   Minimum digital zoom (default: " << format_fixed(d.framing.min_zoom, 1) << ")\n"
              << "      --frame-max-zoom <1..6>   Maximum digital zoom (default: " << format_fixed(d.framing.max_zoom, 1) << ")\n"
              << "      --frame-smooth <sec>      Gimbal spring pan time constant in seconds, 0.05..3 (default: " << format_fixed(d.framing.smooth_tau_sec, 2) << ")\n"
              << "      --frame-deadzone <0..0.35> Soft anti-jitter deadzone radius (default: " << format_fixed(d.framing.deadzone, 3) << ")\n"
              << "      --frame-lost-ms <ms>      Hold crop after face disappears before zooming out (default: " << d.framing.lost_hold_ms << ")\n"
              << "      --jpeg-quality <30..98>   MJPEG stream compression quality (default: " << d.jpeg_quality << ")\n\n"
              << "Hand Gesture Reactions (/reactions):\n"
              << "      --reaction-hold-ms <ms>   Gesture steady hold time before triggering, 0..600000\n"
              << "                                (default: " << d.reactions.hold_ms << "; 0 = as soon as it is seen)\n"
              << "      --reaction-cooldown-ms <ms> Cooldown between triggers, 0..600000 (default: " << d.reactions.cooldown_ms << "; 0 = none)\n"
              << "      --hand-conf <0..1>        BlazePalm detection confidence threshold (default: " << format_fixed(d.hand_conf, 2) << ")\n"
              << "      --hand-skip <n>           Run hand detection every N frames (default: " << d.hand_skip << ")\n\n"
              << "Emotion Overlay (/emotion and /):\n"
              << "  -m, --model <name>            Emotion model: enet_b0_8_best_vgaf (default, best accuracy)\n"
              << "                                or mbf_va_mtl (fastest + Valence/Arousal)\n"
              << "  -t, --threshold <0..1>        Probability threshold to trigger emoji, used within 0.01..0.99 (default: " << format_fixed(d.trigger.threshold, 2) << ")\n"
              << "      --hysteresis <0..1>       Release hysteresis below threshold, at most 0.9 x threshold (default: " << format_fixed(d.trigger.hysteresis, 2) << ")\n"
              << "      --hold-ms <ms>            Minimum emoji display duration (default: " << d.trigger.hold_ms << ")\n"
              << "      --smooth <0..0.95>        EMA probability smoothing (default: " << format_fixed(d.trigger.smooth_alpha, 2) << ")\n"
              << "      --emotions <csv>          Comma-separated trigger emotions (default: all non-Neutral)\n"
              << "                                Names: Anger,Contempt,Disgust,Fear,Happiness,Neutral,Sadness,Surprise,all\n"
              << "      --include-neutral         Also allow Neutral to trigger an emoji\n"
              << "      --calibrate               Calibrate resting neutral face at startup (fixes high-camera Anger bias)\n"
              << "      --calibrate-ms <ms>       Neutral calibration duration in ms, 200..60000 (default: " << d.calibrate_ms << ")\n"
              << "      --neutral-bias <f>        Neutral logit prior after calibration (default: " << format_fixed(d.neutral_bias, 1) << ")\n"
              << "      --out-svg <path>          Optional atomic SVG file output (for OBS Image Source)\n\n"
              << "Server & Runtime:\n"
              << "      --host <ip>               HTTP/SSE/MJPEG bind IP (default: " << d.host << ")\n"
              << "  -p, --port <port>             HTTP/SSE/MJPEG port (default: " << d.port << ")\n"
              << "      --models-dir <dir>        Directory with .ncnn.param/.bin files (auto-detected)\n"
              << "      --cpu                     Force CPU inference (disable Vulkan GPU)\n"
              << "      --threads <n>             CPU thread count (default: 8, or fewer on smaller CPUs)\n"
              << "      --max-frames <n>          Stop after N frames (0 = unlimited)\n"
              << "      --replay <file.mjpeg>     Developer option: play this MJPEG file in a loop at --fps instead of a\n"
              << "                                camera, for repeatable tests; its picture size is used as is\n"
              << "  -q, --quiet                   Suppress live console status line\n"
              << "  -v, --version                 Show version and exit\n"
              << "  -h, --help                    Show this help\n";
}

bool parse_cli_args(int argc, char** argv, AppConfig& cfg, std::string& err) {
    if (argc > 1 && argv == nullptr) {
        err = "Invalid CLI arguments (null argv)";
        return false;
    }

    cfg.threads = std::min(8, static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));

    CliArgCursor cursor(argc, argv, err);
    DeferredCliOptions deferred;
    while (cursor.has_next()) {
        std::string flag;
        if (!cursor.next_flag(flag)) {
            return false;
        }
        if (flag == "-h" || flag == "--help") {
            cfg.show_help = true;
            return true;
        }
        if (flag == "-v" || flag == "--version") {
            cfg.show_version = true;
            return true;
        }
        const FlagParseStatus st = dispatch_cli_flag(flag, cursor, cfg, deferred);
        if (st == FlagParseStatus::Error) {
            return false;
        }
        if (st == FlagParseStatus::NotMatched) {
            err = "Unknown option: " + flag + " (use --help)";
            return false;
        }
    }

    if (cfg.list_devices) {
        return true;
    }

    if (deferred.has_emotions_arg &&
        !parse_emotion_list(deferred.emotions_csv, cfg.trigger.enabled, err)) {
        return false;
    }
    if (deferred.include_neutral) {
        cfg.trigger.enabled[ofe::kNeutralEmotionIndex] = true;
    }
    if (deferred.has_frame_aspect &&
        !parse_aspect_ratio(deferred.frame_aspect, cfg.framing.target_aspect, err)) {
        return false;
    }
    if (deferred.has_frame_size &&
        !parse_frame_size(deferred.frame_size, cfg.req_frame_width, cfg.req_frame_height, err)) {
        return false;
    }

    if (cfg.enhance && !cfg.capture_size_set) {
        cfg.width = 1920;
        cfg.height = 1080;
    }

    return validate_app_config(cfg, err);
}

std::vector<std::string> apply_effective_limits(AppConfig& cfg) {
    std::vector<std::string> notes;
    const auto limit = [&](const char* flag, auto& value, auto lo, auto hi) {
        const auto used = std::clamp(value, lo, hi);
        if (used == value) return;
        std::ostringstream os;
        os << flag << " " << value << " is outside " << lo << ".." << hi << "; using " << used;
        notes.push_back(os.str());
        value = used;
    };
    if (cfg.face_model_kind != FaceModelKind::RetinaFace320) { // which has a fixed size
        limit("--face-size", cfg.face_input_size, kMinFaceInputSize, kMaxFaceInputSize);
    }
    limit("--frame-smooth", cfg.framing.smooth_tau_sec, AutoFrameConfig::kMinSmoothTauSec, 3.0f);
    limit("--calibrate-ms", cfg.calibrate_ms, NeutralCalibrator::kMinDurationMs, int64_t{60000});
    limit("--threshold", cfg.trigger.threshold, TriggerConfig::kMinThreshold, TriggerConfig::kMaxThreshold);
    limit("--hysteresis", cfg.trigger.hysteresis, 0.0f, cfg.trigger.threshold * TriggerConfig::kMaxHysteresisShare);
    return notes;
}

bool validate_app_config(AppConfig& cfg, std::string& err) {
    if (!cfg.enable_emotion && !cfg.video_output_enabled() && !cfg.enable_reactions) {
        err = "Cannot disable all modules (--no-emotion --no-camera --no-reactions)";
        return false;
    }
    if (!cfg.replay_path.empty() && (!cfg.device.empty() || !cfg.image_path.empty())) {
        err = "--replay cannot be combined with --device or --image";
        return false;
    }
    if (cfg.virtual_cam_name.size() > kMaxVirtualCameraName) {
        err = "Invalid --virtual-cam-name (at most " + std::to_string(kMaxVirtualCameraName) +
              " bytes): '" + cfg.virtual_cam_name + "'";
        return false;
    }
    if (cfg.virtual_cam && cfg.virtual_cam_reactions && !cfg.enable_reactions) {
        err = "--virtual-cam-reactions needs the reactions module (remove --no-reactions)";
        return false;
    }
    if (cfg.virtual_cam && cfg.virtual_cam_emotion && !cfg.enable_emotion) {
        err = "--virtual-cam-emotion needs the emotion module (remove --no-emotion)";
        return false;
    }
    if (cfg.remove_background && !cfg.video_output_enabled()) {
        err = "--remove-background needs video output (remove --no-camera or add --virtual-cam)";
        return false;
    }
    if (!check_range("--sharpness", cfg.sharpness, 0.0f, 1.0f, err)) {
        return false;
    }
    if (!cfg.virtual_cam_device.empty() && !cfg.virtual_cam_device.starts_with("/dev/")) {
        err = "Invalid --virtual-cam-device (expected a /dev/... path): '" + cfg.virtual_cam_device + "'";
        return false;
    }
    if (!validate_server_and_runtime(cfg, err)) {
        return false;
    }
    if (!validate_capture_config(cfg, err)) {
        return false;
    }
    if (!validate_emotion_config(cfg, err)) {
        return false;
    }
    if (!validate_framing_config(cfg, err)) {
        return false;
    }
    if (!validate_reactions_config(cfg, err)) {
        return false;
    }
    return validate_and_normalize_models(cfg, err);
}

} // namespace ofe
