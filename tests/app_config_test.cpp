#include "app_config.hpp"
#include "features/format_utils.hpp"
#include "test_macros.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace {

bool parse_args(std::initializer_list<const char*> args, ofe::AppConfig& out, std::string& err) {
    std::vector<std::string> storage;
    storage.reserve(args.size() + 1);
    storage.emplace_back("obs-smartcam");
    for (const char* a : args) {
        storage.emplace_back(a);
    }
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (auto& s : storage) {
        argv.push_back(s.data());
    }
    err.clear();
    return ofe::parse_cli_args(static_cast<int>(argv.size()), argv.data(), out, err);
}

// Accepted values that the modules cannot use are changed with a note, one each; usable ones are not.
void test_effective_limits() {
    using namespace ofe;
    const auto notes_for = [](std::initializer_list<const char*> args, AppConfig& cfg) {
        std::string err;
        cfg = AppConfig{};
        CHECK(parse_args(args, cfg, err));
        const std::vector<std::string> notes = apply_effective_limits(cfg);
        CHECK(apply_effective_limits(cfg).empty());
        return notes;
    };
    AppConfig cfg;
    CHECK(notes_for({}, cfg).empty());
    CHECK(cfg.face_input_size == 480 && cfg.calibrate_ms == 2500);

    CHECK(notes_for({"--face-size", "1280"}, cfg) ==
          std::vector<std::string>{"--face-size 1280 is outside 256..960; using 960"});
    CHECK(cfg.face_input_size == 960);
    CHECK(notes_for({"--face-size", "64"}, cfg).size() == 1 && cfg.face_input_size == 256);
    CHECK(notes_for({"--face-size", "4096", "--face-model", "retinaface_320"}, cfg).empty());

    CHECK(notes_for({"--frame-smooth", "0"}, cfg).size() == 1 && cfg.framing.smooth_tau_sec == 0.05f);
    CHECK(notes_for({"--calibrate-ms", "0"}, cfg).size() == 1 && cfg.calibrate_ms == 200);
    CHECK(notes_for({"--threshold", "1"}, cfg).size() == 1 && cfg.trigger.threshold == 0.99f);
    CHECK(notes_for({"--threshold", "0", "--hysteresis", "0"}, cfg).size() == 1 && cfg.trigger.threshold == 0.01f);
    CHECK(notes_for({"--threshold", "0.5", "--hysteresis", "1"}, cfg) ==
          std::vector<std::string>{"--hysteresis 1 is outside 0..0.45; using 0.45"});

    // The limits themselves and the upper ends are used as given.
    CHECK(notes_for({"--face-size", "256", "--frame-smooth", "0.05", "--calibrate-ms", "200",
                     "--threshold", "0.01", "--hysteresis", "0"}, cfg).empty());
    CHECK(notes_for({"--face-size", "960", "--frame-smooth", "3", "--calibrate-ms", "60000",
                     "--threshold", "0.99", "--hysteresis", "0.8"}, cfg).empty());
}

} // namespace

int main() {
    using namespace ofe;
    test_effective_limits();

    // 1. Defaults & immediate action flags / aliases (-h/--help, -v/--version, -l/--list-devices)
    {
        AppConfig cfg;
        std::string err;
        CHECK(parse_args({}, cfg, err));
        CHECK(!cfg.show_help && !cfg.show_version && !cfg.list_devices);
        CHECK(cfg.enable_emotion && cfg.enable_camera && cfg.enable_reactions && cfg.framing.enabled);
        CHECK(cfg.host == "127.0.0.1" && cfg.port == 8787);
        CHECK(cfg.width == 1280 && cfg.height == 720 && cfg.fps == 30);
        CHECK(cfg.face_model == "scrfd_10g_kps" && cfg.face_model_kind == FaceModelKind::Scrfd10gKps);
        CHECK(cfg.emotion_model == "enet_b0_8_best_vgaf" &&
              cfg.emotion_model_kind == EmotionModelKind::EnetB0BestVgaf);
        CHECK(cfg.use_vulkan && !cfg.quiet && !cfg.calibrate);
        CHECK(cfg.threads >= 1 && cfg.threads <= 8);
        // Default emotions: all non-Neutral enabled
        for (int i = 0; i < kNumEmotions; ++i) {
            CHECK(cfg.trigger.enabled[i] == (i != 5));
        }

        AppConfig h1, h2;
        CHECK(parse_args({"-h"}, h1, err) && h1.show_help);
        CHECK(parse_args({"--help"}, h2, err) && h2.show_help);

        AppConfig v1, v2;
        CHECK(parse_args({"-v"}, v1, err) && v1.show_version);
        CHECK(parse_args({"--version"}, v2, err) && v2.show_version);

        AppConfig l1, l2;
        CHECK(parse_args({"-l"}, l1, err) && l1.list_devices);
        CHECK(parse_args({"--list-devices"}, l2, err) && l2.list_devices);

        // print_cli_help smoke test (captured so test output stays clean)
        std::ostringstream sink;
        auto* old_buf = std::cout.rdbuf(sink.rdbuf());
        print_cli_help("obs-smartcam");
        std::cout.rdbuf(old_buf);
        CHECK(sink.str().find("Usage:") != std::string::npos);
        CHECK(sink.str().find("--frame-size") != std::string::npos);

        // print_cli_help null / empty argv0 guard
        std::ostringstream sink_null;
        old_buf = std::cout.rdbuf(sink_null.rdbuf());
        print_cli_help(nullptr);
        print_cli_help("");
        std::cout.rdbuf(old_buf);
        CHECK(sink_null.str().find("  obs-smartcam [options]") != std::string::npos);
    }

    // 2. Module toggles & single-module combinations
    {
        std::string err;

        AppConfig c_all_off;
        CHECK(!parse_args({"--no-emotion", "--no-camera", "--no-reactions"}, c_all_off, err));
        CHECK(!err.empty());

        AppConfig c_re_enable;
        CHECK(parse_args({"--no-emotion", "--emotion", "--no-camera", "--camera",
                          "--no-reactions", "--reactions", "--no-auto-frame", "--auto-frame"},
                         c_re_enable, err));
        CHECK(c_re_enable.enable_emotion && c_re_enable.enable_camera &&
              c_re_enable.enable_reactions && c_re_enable.framing.enabled);

        AppConfig c_emo_only;
        CHECK(parse_args({"--no-camera", "--no-reactions"}, c_emo_only, err));
        CHECK(c_emo_only.enable_emotion && !c_emo_only.enable_camera && !c_emo_only.enable_reactions);

        AppConfig c_cam_only;
        CHECK(parse_args({"--no-emotion", "--no-reactions", "--no-auto-frame"}, c_cam_only, err));
        CHECK(!c_cam_only.enable_emotion && c_cam_only.enable_camera &&
              !c_cam_only.enable_reactions && !c_cam_only.framing.enabled);

        AppConfig c_react_only;
        CHECK(parse_args({"--no-emotion", "--no-camera"}, c_react_only, err));
        CHECK(!c_react_only.enable_emotion && !c_react_only.enable_camera && c_react_only.enable_reactions);
        CHECK(!c_react_only.virtual_cam && !c_react_only.video_output_enabled());

        // --virtual-cam keeps the web feed on unless --no-camera is given, and counts as a module
        AppConfig c_vcam;
        CHECK(parse_args({"--virtual-cam"}, c_vcam, err));
        CHECK(c_vcam.virtual_cam && c_vcam.enable_camera && c_vcam.virtual_cam_device.empty());
        AppConfig c_vcam_only;
        CHECK(parse_args({"--virtual-cam", "--no-camera", "--no-emotion", "--no-reactions"}, c_vcam_only, err));
        CHECK(c_vcam_only.video_output_enabled() && !c_vcam_only.enable_camera);
        AppConfig c_vcam_dev;
        CHECK(parse_args({"--virtual-cam-device", "/dev/video9"}, c_vcam_dev, err));
        CHECK(c_vcam_dev.virtual_cam && c_vcam_dev.virtual_cam_device == "/dev/video9");
        AppConfig c_vcam_bad;
        CHECK(!parse_args({"--virtual-cam-device", "video9"}, c_vcam_bad, err));
        CHECK(!parse_args({"--virtual-cam-device"}, c_vcam_bad, err));
        AppConfig c_vcam_fx;
        CHECK(!c_vcam.virtual_cam_reactions && !c_vcam.virtual_cam_emotion);
        CHECK(parse_args({"--virtual-cam-reactions", "--virtual-cam-emotion", "--virtual-cam-name", "My Cam"}, c_vcam_fx, err));
        CHECK(c_vcam_fx.virtual_cam && c_vcam_fx.virtual_cam_reactions && c_vcam_fx.virtual_cam_emotion);
        CHECK(c_vcam_fx.virtual_cam_name == "My Cam");
        CHECK(!parse_args({"--virtual-cam-name", "12345678901234567890123456789012"}, c_vcam_bad, err));
        AppConfig c_vcam_conflict1;
        CHECK(!parse_args({"--virtual-cam-reactions", "--no-reactions"}, c_vcam_conflict1, err));
        AppConfig c_vcam_conflict2;
        CHECK(!parse_args({"--virtual-cam-emotion", "--no-emotion"}, c_vcam_conflict2, err));
        AppConfig c_vcam_off;
        CHECK(parse_args({"--virtual-cam", "--no-virtual-cam"}, c_vcam_off, err));
        CHECK(!c_vcam_off.virtual_cam);

        // --enhance raises the capture size unless one was given, in either order
        AppConfig c_enh;
        CHECK(parse_args({"--enhance"}, c_enh, err));
        AppConfig c_replay, c_replay_bad;
        CHECK(parse_args({"--replay", "clip.mjpeg"}, c_replay, err) && c_replay.replay_path == "clip.mjpeg");
        CHECK(!parse_args({"--replay", "clip.mjpeg", "--device", "0"}, c_replay_bad, err));
        CHECK(!parse_args({"--replay"}, c_replay_bad, err));
        CHECK(c_enh.enhance && c_enh.width == 1920 && c_enh.height == 1080 && c_enh.req_frame_width == 0);
        AppConfig c_enh_size;
        CHECK(parse_args({"--width", "1280", "--height", "720", "--sharpness", "0.8"}, c_enh_size, err));
        CHECK(c_enh_size.enhance && c_enh_size.width == 1280 && c_enh_size.height == 720);
        CHECK(c_enh_size.sharpness > 0.79f && c_enh_size.sharpness < 0.81f);
        AppConfig c_enh_bad;
        CHECK(!parse_args({"--sharpness", "1.5"}, c_enh_bad, err));
        AppConfig c_enh_off;
        CHECK(parse_args({}, c_enh_off, err));
        CHECK(!c_enh_off.enhance && c_enh_off.width == 1280 && c_enh_off.height == 720);
        CHECK(!c_enh_off.remove_background);

        // Background removal
        AppConfig c_bg;
        CHECK(parse_args({"--remove-background"}, c_bg, err));
        CHECK(c_bg.remove_background && c_bg.background.kind == BackgroundKind::Color);
        AppConfig c_bg_color;
        CHECK(parse_args({"--background", "#1a2B3c"}, c_bg_color, err));
        CHECK(c_bg_color.remove_background && c_bg_color.background.color == (std::array<uint8_t, 3>{0x1a, 0x2b, 0x3c}));
        AppConfig c_bg_blur;
        CHECK(parse_args({"--background", "blur"}, c_bg_blur, err) && c_bg_blur.background.kind == BackgroundKind::Blur);
        AppConfig c_bg_image;
        CHECK(parse_args({"--background", "room.jpg"}, c_bg_image, err));
        CHECK(c_bg_image.background.kind == BackgroundKind::Image && c_bg_image.background.image_path == "room.jpg");
        AppConfig c_bg_off;
        CHECK(parse_args({"--background", "blur", "--no-remove-background"}, c_bg_off, err) && !c_bg_off.remove_background);
        for (const char* bad : {"purple", "#12345", "#12345g", ""}) {
            AppConfig c_bg_bad;
            CHECK(!parse_args({"--background", bad}, c_bg_bad, err) && !err.empty());
        }
        AppConfig c_bg_no_video;
        CHECK(!parse_args({"--remove-background", "--no-camera"}, c_bg_no_video, err));
    }

    // 3. All flag groups & short/long aliases
    {
        std::string err;
        AppConfig cfg;
        CHECK(parse_args({
                             "-d", "/dev/video2",
                             "--image", "sample.jpg",
                             "--width", "1920",
                             "--height", "1080",
                             "--fps", "60",
                             "--face-model", "scrfd_2.5g",
                             "--face-size", "640",
                             "--face-conf", "0.55",
                             "--frame-aspect", "4:3",
                             "--frame-size", "960x720",
                             "--frame-fill", "0.40",
                             "--frame-headroom", "0.38",
                             "--frame-min-zoom", "1.2",
                             "--frame-max-zoom", "3.5",
                             "--frame-smooth", "0.60",
                             "--frame-deadzone", "0.08",
                             "--frame-lost-ms", "1500",
                             "--jpeg-quality", "92",
                             "--reaction-hold-ms", "900",
                             "--reaction-cooldown-ms", "2500",
                             "--hand-conf", "0.50",
                             "--hand-skip", "2",
                             "-m", "mbf_va_mtl",
                             "-t", "0.72",
                             "--hysteresis", "0.12",
                             "--hold-ms", "1800",
                             "--smooth", "0.55",
                             "--calibrate-ms", "3000",
                             "--neutral-bias", "3.1",
                             "--out-svg", "/tmp/test.svg",
                             "--host", "127.0.0.1",
                             "-p", "9090",
                             "--models-dir", "/opt/models",
                             "--cpu",
                             "--threads", "4",
                             "--max-frames", "120",
                             "-q",
                         },
                         cfg, err));

        CHECK(cfg.device == "/dev/video2");
        CHECK(cfg.image_path == "sample.jpg");
        CHECK(cfg.width == 1920 && cfg.height == 1080 && cfg.fps == 60);
        CHECK(cfg.face_model == "scrfd_2.5g_kps" && cfg.face_model_kind == FaceModelKind::Scrfd2_5gKps);
        CHECK(cfg.face_input_size == 640 && std::abs(cfg.face_conf - 0.55f) < 1e-5f);
        CHECK(std::abs(cfg.framing.target_aspect - (4.0f / 3.0f)) < 1e-4f);
        CHECK(cfg.req_frame_width == 960 && cfg.req_frame_height == 720);
        CHECK(std::abs(cfg.framing.face_fill - 0.40f) < 1e-5f);
        CHECK(std::abs(cfg.framing.headroom - 0.38f) < 1e-5f);
        CHECK(std::abs(cfg.framing.min_zoom - 1.2f) < 1e-5f);
        CHECK(std::abs(cfg.framing.max_zoom - 3.5f) < 1e-5f);
        CHECK(std::abs(cfg.framing.smooth_tau_sec - 0.60f) < 1e-5f);
        CHECK(std::abs(cfg.framing.deadzone - 0.08f) < 1e-5f);
        CHECK(cfg.framing.lost_hold_ms == 1500 && cfg.jpeg_quality == 92);
        CHECK(cfg.reactions.hold_ms == 900 && cfg.reactions.cooldown_ms == 2500);
        CHECK(std::abs(cfg.hand_conf - 0.50f) < 1e-5f && cfg.hand_skip == 2);
        CHECK(cfg.emotion_model == "mbf_va_mtl" && cfg.emotion_model_kind == EmotionModelKind::MbfVaMtl);
        CHECK(std::abs(cfg.trigger.threshold - 0.72f) < 1e-5f);
        CHECK(std::abs(cfg.trigger.hysteresis - 0.12f) < 1e-5f);
        CHECK(cfg.trigger.hold_ms == 1800 && std::abs(cfg.trigger.smooth_alpha - 0.55f) < 1e-5f);
        CHECK(cfg.calibrate && cfg.calibrate_ms == 3000);
        CHECK(std::abs(cfg.neutral_bias - 3.1f) < 1e-5f);
        CHECK(cfg.out_svg == "/tmp/test.svg");
        CHECK(cfg.host == "127.0.0.1" && cfg.port == 9090);
        CHECK(cfg.models_dir == "/opt/models");
        CHECK(!cfg.use_vulkan && cfg.threads == 4 && cfg.max_frames == 120 && cfg.quiet);

        // Long aliases for short flags & face/emotion model aliases
        AppConfig a2;
        CHECK(parse_args({"--device", "1", "--model", "enet_b0_8_best_vgaf",
                          "--threshold", "0.60", "--port", "8888", "--quiet",
                          "--calibrate", "--face-model", "scrfd_10g"},
                         a2, err));
        CHECK(a2.device == "1" && a2.emotion_model_kind == EmotionModelKind::EnetB0BestVgaf &&
              a2.port == 8888 && a2.quiet && a2.calibrate &&
              a2.face_model == "scrfd_10g_kps" && a2.face_model_kind == FaceModelKind::Scrfd10gKps);

        AppConfig a3;
        CHECK(parse_args({"--face-model", "retinaface_320"}, a3, err));
        CHECK(a3.face_model == "RetinaFace_mobile320" && a3.face_model_kind == FaceModelKind::RetinaFace320);

        AppConfig a4;
        CHECK(parse_args({"--face-model", "RetinaFace_mobile320"}, a4, err));
        CHECK(a4.face_model == "RetinaFace_mobile320" && a4.face_model_kind == FaceModelKind::RetinaFace320);

        AppConfig bad_fm, bad_em, bad_opt;
        CHECK(!parse_args({"--face-model", "yolo_face"}, bad_fm, err));
        CHECK(!parse_args({"--model", "resnet99"}, bad_em, err));
        CHECK(!parse_args({"--does-not-exist"}, bad_opt, err));
    }

    // 4. --frame-size aspect derivation vs explicit --frame-aspect precedence
    {
        std::string err;

        // Implicit aspect derived from --frame-size when --frame-aspect is auto
        AppConfig sq;
        CHECK(parse_args({"--frame-size", "720x720"}, sq, err));
        CHECK(sq.req_frame_width == 720 && sq.req_frame_height == 720);
        CHECK(std::abs(sq.framing.target_aspect - 1.0f) < 1e-5f);

        AppConfig portrait;
        CHECK(parse_args({"--frame-size", "720x1280"}, portrait, err));
        CHECK(std::abs(portrait.framing.target_aspect - (9.0f / 16.0f)) < 1e-4f);

        // Explicit --frame-aspect takes precedence over --frame-size ratio
        AppConfig explicit_ar;
        CHECK(parse_args({"--frame-size", "720x720", "--frame-aspect", "16:9"}, explicit_ar, err));
        CHECK(explicit_ar.req_frame_width == 720 && explicit_ar.req_frame_height == 720);
        CHECK(std::abs(explicit_ar.framing.target_aspect - (16.0f / 9.0f)) < 1e-4f);

        // Out-of-range derived aspect [0.2, 5.0] rejected
        AppConfig too_wide, too_tall;
        CHECK(!parse_args({"--frame-size", "3840x64"}, too_wide, err));
        CHECK(!parse_args({"--frame-size", "64x1000"}, too_tall, err));

        // Explicit slash and float aspect specs
        AppConfig slash_ar, float_ar, auto_ar;
        CHECK(parse_args({"--frame-aspect", "16/9"}, slash_ar, err));
        CHECK(std::abs(slash_ar.framing.target_aspect - (16.0f / 9.0f)) < 1e-4f);
        CHECK(parse_args({"--frame-aspect", "1.5"}, float_ar, err));
        CHECK(std::abs(float_ar.framing.target_aspect - 1.5f) < 1e-5f);
        CHECK(parse_args({"--frame-aspect", "source"}, auto_ar, err));
        CHECK(auto_ar.framing.target_aspect == 0.0f);
    }

    // 5. --emotions combined with --include-neutral in BOTH orders
    {
        std::string err;

        AppConfig order1;
        CHECK(parse_args({"--emotions", "Happiness,Surprise", "--include-neutral"}, order1, err));
        CHECK(order1.trigger.enabled[4] && order1.trigger.enabled[5] && order1.trigger.enabled[7]);
        CHECK(!order1.trigger.enabled[0] && !order1.trigger.enabled[1] && !order1.trigger.enabled[2] &&
              !order1.trigger.enabled[3] && !order1.trigger.enabled[6]);

        AppConfig order2;
        CHECK(parse_args({"--include-neutral", "--emotions", "Happiness,Surprise"}, order2, err));
        CHECK(order2.trigger.enabled[4] && order2.trigger.enabled[5] && order2.trigger.enabled[7]);
        CHECK(!order2.trigger.enabled[0] && !order2.trigger.enabled[1] && !order2.trigger.enabled[2] &&
              !order2.trigger.enabled[3] && !order2.trigger.enabled[6]);

        AppConfig neu_only;
        CHECK(parse_args({"--include-neutral"}, neu_only, err));
        for (bool b : neu_only.trigger.enabled) CHECK(b);

        AppConfig all_emo;
        CHECK(parse_args({"--emotions", "all"}, all_emo, err));
        for (bool b : all_emo.trigger.enabled) CHECK(b);

        AppConfig bad_emo;
        CHECK(!parse_args({"--emotions", ""}, bad_emo, err));
        CHECK(!parse_args({"--emotions", "all,NotReal"}, bad_emo, err));
    }

    // 6. Strict rejection of trailing garbage, NaN/Inf, out-of-range values, and min_zoom > max_zoom
    {
        std::string err;
        auto expect_fail = [&](std::initializer_list<const char*> args) {
            AppConfig c;
            const bool ok = parse_args(args, c, err);
            CHECK(!ok);
            CHECK(!err.empty());
        };

        // Trailing garbage on integer, int64, and float flags
        expect_fail({"--port", "8787abc"});
        expect_fail({"--width", "1280px"});
        expect_fail({"--hold-ms", "1500ms"});
        expect_fail({"--threshold", "0.65f"});
        expect_fail({"--frame-smooth", "0.5s"});
        expect_fail({"--frame-aspect", "16:9extra"});
        expect_fail({"--frame-size", "1280x720px"});

        // NaN / Inf / -Inf floats
        expect_fail({"--threshold", "nan"});
        expect_fail({"--threshold", "NaN"});
        expect_fail({"--hysteresis", "inf"});
        expect_fail({"--smooth", "-inf"});
        expect_fail({"--face-conf", "infinity"});
        expect_fail({"--hand-conf", "nan"});
        expect_fail({"--neutral-bias", "inf"});
        expect_fail({"--frame-fill", "nan"});
        expect_fail({"--frame-headroom", "inf"});
        expect_fail({"--frame-min-zoom", "nan"});
        expect_fail({"--frame-max-zoom", "inf"});
        expect_fail({"--frame-smooth", "nan"});
        expect_fail({"--frame-deadzone", "inf"});
        expect_fail({"--frame-aspect", "nan"});
        expect_fail({"--frame-aspect", "inf:1"});

        // Out-of-range ports / dimensions / threads / counts / percentages
        expect_fail({"--port", "0"});
        expect_fail({"--port", "-1"});
        expect_fail({"--port", "65536"});
        expect_fail({"--width", "63"});
        expect_fail({"--height", "63"});
        expect_fail({"--fps", "0"});
        expect_fail({"--threads", "0"});
        expect_fail({"--threads", "-4"});
        expect_fail({"--face-size", "63"});
        expect_fail({"--jpeg-quality", "29"});
        expect_fail({"--jpeg-quality", "99"});
        expect_fail({"--hand-skip", "0"});
        expect_fail({"--max-frames", "-1"});
        expect_fail({"--face-conf", "-0.01"});
        expect_fail({"--face-conf", "1.01"});
        expect_fail({"--hand-conf", "-0.01"});
        expect_fail({"--hand-conf", "1.01"});
        expect_fail({"--threshold", "-0.01"});
        expect_fail({"--threshold", "1.01"});
        expect_fail({"--hysteresis", "-0.01"});
        expect_fail({"--hysteresis", "1.01"});
        expect_fail({"--smooth", "-0.01"});
        expect_fail({"--smooth", "0.96"});
        expect_fail({"--hold-ms", "-1"});
        expect_fail({"--calibrate-ms", "-1"});
        expect_fail({"--neutral-bias", "-0.01"});
        expect_fail({"--frame-fill", "0.11"});
        expect_fail({"--frame-fill", "0.86"});
        expect_fail({"--frame-headroom", "0.17"});
        expect_fail({"--frame-headroom", "0.66"});
        expect_fail({"--frame-min-zoom", "0.99"});
        expect_fail({"--frame-min-zoom", "6.01"});
        expect_fail({"--frame-max-zoom", "0.99"});
        expect_fail({"--frame-max-zoom", "6.01"});
        expect_fail({"--frame-smooth", "-0.01"});
        expect_fail({"--frame-deadzone", "-0.01"});
        expect_fail({"--frame-deadzone", "0.36"});
        expect_fail({"--frame-lost-ms", "-1"});
        expect_fail({"--reaction-hold-ms", "-1"});
        expect_fail({"--reaction-cooldown-ms", "-1"});

        // min_zoom > max_zoom (explicit and implicit against default max_zoom=2.4)
        expect_fail({"--frame-min-zoom", "3.0", "--frame-max-zoom", "2.0"});
        expect_fail({"--frame-max-zoom", "1.5", "--frame-min-zoom", "2.0"});
        expect_fail({"--frame-min-zoom", "3.0"});
    }

    // --watermark is off by default and needs no other option
    {
        std::string err;
        AppConfig c;
        CHECK(!c.watermark);
        CHECK(parse_args({"--watermark"}, c, err));
        CHECK(c.watermark && !c.virtual_cam);
        CHECK(!parse_args({"--watermark=yes"}, c, err));
    }

    // 7. Missing values for every value-taking flag
    {
        const char* value_flags[] = {
            "-d", "--device", "--image", "--models-dir", "-m", "--model",
            "-t", "--threshold", "--hysteresis", "--hold-ms", "--smooth",
            "--emotions", "--calibrate-ms", "--neutral-bias", "--face-model",
            "--face-size", "--face-conf", "--frame-aspect", "--frame-size",
            "--frame-fill", "--frame-headroom", "--frame-min-zoom", "--frame-max-zoom",
            "--frame-smooth", "--frame-deadzone", "--frame-lost-ms", "--jpeg-quality",
            "--reaction-hold-ms", "--reaction-cooldown-ms", "--hand-conf", "--hand-skip",
            "--host", "-p", "--port", "--out-svg", "--width", "--height",
            "--fps", "--threads", "--max-frames",
        };
        std::string err;
        for (const char* flag : value_flags) {
            AppConfig c;
            CHECK(!parse_args({flag}, c, err));
            CHECK(err.find("Missing value") != std::string::npos);
        }
    }

    // 8. Valid zero values and boundary values
    {
        std::string err;
        AppConfig cz;
        CHECK(parse_args({
                             "--max-frames", "0",
                             "--frame-deadzone", "0",
                             "--frame-smooth", "0",
                             "--frame-lost-ms", "0",
                             "--hold-ms", "0",
                             "--calibrate-ms", "0",
                             "--neutral-bias", "0",
                             "--hysteresis", "0",
                             "--smooth", "0",
                             "--threshold", "0",
                             "--face-conf", "0",
                             "--hand-conf", "0",
                             "--reaction-hold-ms", "0",
                             "--reaction-cooldown-ms", "0",
                         },
                         cz, err));
        CHECK(cz.max_frames == 0 && cz.framing.deadzone == 0.0f &&
              cz.framing.smooth_tau_sec == 0.0f && cz.framing.lost_hold_ms == 0 &&
              cz.trigger.hold_ms == 0 && cz.calibrate_ms == 0 && cz.neutral_bias == 0.0f &&
              cz.trigger.hysteresis == 0.0f && cz.trigger.smooth_alpha == 0.0f &&
              cz.trigger.threshold == 0.0f && cz.face_conf == 0.0f && cz.hand_conf == 0.0f &&
              cz.reactions.hold_ms == 0 && cz.reactions.cooldown_ms == 0);

        AppConfig cmin;
        CHECK(parse_args({
                             "--port", "1",
                             "--width", "64",
                             "--height", "64",
                             "--fps", "1",
                             "--threads", "1",
                             "--face-size", "64",
                             "--jpeg-quality", "30",
                             "--hand-skip", "1",
                             "--frame-fill", "0.12",
                             "--frame-headroom", "0.18",
                             "--frame-min-zoom", "1.0",
                             "--frame-max-zoom", "1.0",
                         },
                         cmin, err));
        CHECK(cmin.port == 1 && cmin.width == 64 && cmin.height == 64 && cmin.jpeg_quality == 30);

        AppConfig cmax;
        CHECK(parse_args({
                             "--port", "65535",
                             "--jpeg-quality", "98",
                             "--smooth", "0.95",
                             "--threshold", "1.0",
                             "--hysteresis", "1.0",
                             "--face-conf", "1.0",
                             "--hand-conf", "1.0",
                             "--frame-fill", "0.85",
                             "--frame-headroom", "0.65",
                             "--frame-min-zoom", "6.0",
                             "--frame-max-zoom", "6.0",
                             "--frame-deadzone", "0.35",
                         },
                         cmax, err));
        CHECK(cmax.port == 65535 && cmax.jpeg_quality == 98 &&
              std::abs(cmax.framing.min_zoom - 6.0f) < 1e-5f &&
              std::abs(cmax.framing.max_zoom - 6.0f) < 1e-5f);

        // Valid upper boundaries for runtime-capped flags
        AppConfig ccap;
        CHECK(parse_args({
                             "--width", "8192",
                             "--height", "8192",
                             "--face-size", "4096",
                             "--threads", "64",
                             "--fps", "1000",
                             "--hand-skip", "1000",
                             "--hold-ms", "600000",
                             "--frame-lost-ms", "600000",
                             "--reaction-hold-ms", "600000",
                             "--reaction-cooldown-ms", "600000",
                             "--calibrate-ms", "60000",
                             "--host", "0.0.0.0",
                             "--out-svg", "./emotion.svg",
                         },
                         ccap, err));
        CHECK(ccap.width == 8192 && ccap.height == 8192 && ccap.face_input_size == 4096 &&
              ccap.threads == 64 && ccap.fps == 1000 && ccap.hand_skip == 1000 &&
              ccap.trigger.hold_ms == 600000 && ccap.framing.lost_hold_ms == 600000 &&
              ccap.reactions.hold_ms == 600000 && ccap.reactions.cooldown_ms == 600000 &&
              ccap.calibrate_ms == 60000 && ccap.host == "0.0.0.0" &&
              ccap.out_svg == "./emotion.svg");
    }

    // 9. Upper-bound rejections, --host IPv4 validation, --out-svg directory rejection, validate_app_config
    {
        std::string err;
        auto expect_fail = [&](std::initializer_list<const char*> args) {
            AppConfig c;
            CHECK(!parse_args(args, c, err));
            CHECK(!err.empty());
        };

        // Upper bounds exceeded (including INT64_MAX and INT_MAX boundary checks)
        expect_fail({"--width", "8193"});
        expect_fail({"--width", "2147483647"});
        expect_fail({"--height", "8193"});
        expect_fail({"--height", "2147483647"});
        expect_fail({"--face-size", "4097"});
        expect_fail({"--threads", "65"});
        expect_fail({"--threads", "2147483647"});
        expect_fail({"--fps", "1001"});
        expect_fail({"--hand-skip", "1001"});
        expect_fail({"--hold-ms", "600001"});
        expect_fail({"--hold-ms", "9223372036854775807"});
        expect_fail({"--hold-ms", "9223372036854775808"});
        expect_fail({"--frame-lost-ms", "600001"});
        expect_fail({"--frame-lost-ms", "9223372036854775807"});
        expect_fail({"--frame-lost-ms", "9223372036854775808"});
        expect_fail({"--reaction-hold-ms", "600001"});
        expect_fail({"--reaction-hold-ms", "9223372036854775807"});
        expect_fail({"--reaction-cooldown-ms", "600001"});
        expect_fail({"--reaction-cooldown-ms", "9223372036854775807"});
        expect_fail({"--calibrate-ms", "60001"});
        expect_fail({"--calibrate-ms", "9223372036854775807"});

        // Hex floats & leading whitespace rejected by from_chars
        expect_fail({"--threshold", "0x1p-1"});
        expect_fail({"--threshold", "0X1.0P-1"});
        expect_fail({"--threshold", " 0.5"});
        expect_fail({"--port", " 8787"});
        expect_fail({"--hold-ms", " 100"});

        // --host IPv4 validation
        expect_fail({"--host", ""});
        expect_fail({"--host", "localhost"});
        expect_fail({"--host", "999.0.0.1"});
        expect_fail({"--host", "::1"});
        expect_fail({"--host", "127.0.0.1:8787"});

        AppConfig ok_lan;
        CHECK(parse_args({"--host", "192.168.1.50"}, ok_lan, err));
        CHECK(ok_lan.host == "192.168.1.50");

        // Programmatic AppConfig::host with embedded NUL byte must be rejected by validate_app_config()
        {
            const std::string nul_hosts[] = {
                std::string("127.0.0.1") + '\0' + "trailing",
                std::string("127.0.0.1") + '\0',
                std::string(1, '\0') + "127.0.0.1",
            };
            for (const std::string& bad_host : nul_hosts) {
                AppConfig c_nul{};
                c_nul.host = bad_host;
                err.clear();
                CHECK(!validate_app_config(c_nul, err));
                CHECK(err.find("Invalid --host") != std::string::npos);
            }
        }

        // --out-svg directory path rejection
        expect_fail({"--out-svg", "/"});
        expect_fail({"--out-svg", "/tmp/"});
        expect_fail({"--out-svg", "out/"});
        expect_fail({"--out-svg", "."});
        expect_fail({"--out-svg", ".."});
        expect_fail({"--out-svg", "/tmp/."});
        expect_fail({"--out-svg", "/tmp/.."});

        AppConfig ok_svg;
        CHECK(parse_args({"--out-svg", ".hidden.svg"}, ok_svg, err));
        CHECK(ok_svg.out_svg == ".hidden.svg");

        // Direct validate_app_config() checks (including NaN fields)
        AppConfig direct{};
        CHECK(validate_app_config(direct, err));
        direct.trigger.threshold = std::numeric_limits<float>::quiet_NaN();
        CHECK(!validate_app_config(direct, err));

        // Empty string values rejected for -d/--device, --image, --models-dir, --out-svg
        expect_fail({"-d", ""});
        expect_fail({"--device", ""});
        expect_fail({"--image", ""});
        expect_fail({"--models-dir", ""});
        expect_fail({"--out-svg", ""});

        // Direct validate_app_config() checks for framing.target_aspect & req_frame_width/height
        {
            const float kNaN = std::numeric_limits<float>::quiet_NaN();
            const float kInf = std::numeric_limits<float>::infinity();

            // --neutral-bias (0..6) and --frame-smooth (0..3) upper bounds (including extreme values)
            AppConfig ok_bounds{};
            CHECK(parse_args({"--neutral-bias", "6.0", "--frame-smooth", "3.0"}, ok_bounds, err));
            CHECK(std::abs(ok_bounds.neutral_bias - 6.0f) < 1e-5f);
            CHECK(std::abs(ok_bounds.framing.smooth_tau_sec - 3.0f) < 1e-5f);

            expect_fail({"--neutral-bias", "6.01"});
            expect_fail({"--neutral-bias", "100"});
            expect_fail({"--neutral-bias", "1e30"});
            expect_fail({"--frame-smooth", "3.01"});
            expect_fail({"--frame-smooth", "10"});
            expect_fail({"--frame-smooth", "1e30"});

            for (float bad_bias : {-0.01f, 6.01f, 1e30f, std::numeric_limits<float>::max(), kNaN, kInf}) {
                AppConfig direct_bias{};
                direct_bias.neutral_bias = bad_bias;
                CHECK(!validate_app_config(direct_bias, err));
                CHECK(!err.empty());
            }
            for (float bad_smooth : {-0.01f, 3.01f, 1e30f, std::numeric_limits<float>::max(), kNaN, kInf}) {
                AppConfig direct_smooth{};
                direct_smooth.framing.smooth_tau_sec = bad_smooth;
                CHECK(!validate_app_config(direct_smooth, err));
                CHECK(!err.empty());
            }

            for (float bad_ar : {-1.0f, -0.01f, 0.19f, 5.01f, kNaN, kInf, -kInf}) {
                AppConfig c{};
                c.framing.target_aspect = bad_ar;
                CHECK(!validate_app_config(c, err));
            }
            for (float good_ar : {0.0f, 0.2f, 1.0f, 16.0f / 9.0f, 5.0f}) {
                AppConfig c{};
                c.framing.target_aspect = good_ar;
                CHECK(validate_app_config(c, err));
            }

            // req_frame_width / req_frame_height: both 0, or both in [64..3840]x[64..2160]
            // Direct validate_app_config() normalizes framing.target_aspect from req_frame_width/height when 0.
            struct SizeCase {
                int w;
                int h;
                float ar;
                bool ok;
                float expected_ar;
            };
            const SizeCase size_cases[] = {
                {0, 0, 0.0f, true, 0.0f},
                {720, 720, 0.0f, true, 1.0f},
                {720, 1280, 0.0f, true, 9.0f / 16.0f},
                {1280, 720, 0.0f, true, 1280.0f / 720.0f},
                {320, 1600, 0.0f, true, 0.2f},
                {1600, 320, 0.0f, true, 5.0f},
                {3840, 2160, 0.0f, true, 3840.0f / 2160.0f},
                {64, 64, 0.0f, true, 1.0f},
                {1280, 0, 0.0f, false, 0.0f},
                {0, 720, 0.0f, false, 0.0f},
                {-64, 720, 0.0f, false, 0.0f},
                {63, 720, 0.0f, false, 0.0f},
                {3841, 720, 0.0f, false, 0.0f},
                {1280, 63, 0.0f, false, 0.0f},
                {1280, 2161, 0.0f, false, 0.0f},
                {3840, 64, 0.0f, false, 0.0f},  // derived aspect 60.0 > 5.0
                {64, 1000, 0.0f, false, 0.0f},  // derived aspect 0.064 < 0.2
                {3840, 64, 1.0f, true, 1.0f},   // explicit target_aspect overrides derived aspect
                {64, 1000, 0.5f, true, 0.5f},   // explicit target_aspect overrides derived aspect
                {720, 720, 16.0f / 9.0f, true, 16.0f / 9.0f},
            };
            for (const auto& sc : size_cases) {
                AppConfig c{};
                c.req_frame_width = sc.w;
                c.req_frame_height = sc.h;
                c.framing.target_aspect = sc.ar;
                CHECK(validate_app_config(c, err) == sc.ok);
                if (sc.ok) {
                    CHECK(std::abs(c.framing.target_aspect - sc.expected_ar) < 1e-4f);
                }
            }
        }

        // Existing directory, character device (/dev/null), and FIFO rejected for --out-svg;
        // regular file, symlink, and non-existent path accepted
        {
            expect_fail({"--out-svg", "/tmp"});
            expect_fail({"--out-svg", "/dev/null"});
            {
                AppConfig c_devnull{};
                c_devnull.out_svg = "/dev/null";
                CHECK(!validate_app_config(c_devnull, err));
            }

            const std::filesystem::path tmp_dir =
                std::filesystem::temp_directory_path() /
                ("obs_smartcam_cfg_dir_" + std::to_string(static_cast<long>(::getpid())));
            std::error_code ec;
            std::filesystem::remove_all(tmp_dir, ec);
            CHECK(std::filesystem::create_directories(tmp_dir, ec));

            const std::string dir_str = tmp_dir.string();
            AppConfig c_dir_cli{};
            CHECK(!parse_args({"--out-svg", dir_str.c_str()}, c_dir_cli, err));
            CHECK(!err.empty());

            AppConfig c_dir_direct{};
            c_dir_direct.out_svg = dir_str;
            CHECK(!validate_app_config(c_dir_direct, err));

            // Named pipe (FIFO) rejected without modifying or unlinking the FIFO
            const std::filesystem::path fifo_path = tmp_dir / "out.fifo";
            CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0);
            const std::string fifo_str = fifo_path.string();
            AppConfig c_fifo_cli{};
            CHECK(!parse_args({"--out-svg", fifo_str.c_str()}, c_fifo_cli, err));
            CHECK(!err.empty());
            AppConfig c_fifo_direct{};
            c_fifo_direct.out_svg = fifo_str;
            CHECK(!validate_app_config(c_fifo_direct, err));
            CHECK(!err.empty());
            struct stat fifo_st{};
            CHECK(::lstat(fifo_path.c_str(), &fifo_st) == 0 && S_ISFIFO(fifo_st.st_mode));

            // Regular file inside the directory is accepted
            const std::filesystem::path reg_file = tmp_dir / "out.svg";
            {
                std::ofstream ofs(reg_file);
                ofs << "<svg/>";
            }
            const std::string file_str = reg_file.string();
            AppConfig c_file_cli{};
            CHECK(parse_args({"--out-svg", file_str.c_str()}, c_file_cli, err));
            CHECK(c_file_cli.out_svg == file_str);

            // Symlink (to regular file and dangling) accepted
            const std::filesystem::path sym_valid = tmp_dir / "link_valid.svg";
            const std::filesystem::path sym_dangling = tmp_dir / "link_dangling.svg";
            std::filesystem::create_symlink(reg_file, sym_valid, ec);
            CHECK(!ec);
            std::filesystem::create_symlink(tmp_dir / "missing_target.svg", sym_dangling, ec);
            CHECK(!ec);
            AppConfig c_sym1{}, c_sym2{};
            CHECK(parse_args({"--out-svg", sym_valid.c_str()}, c_sym1, err));
            CHECK(parse_args({"--out-svg", sym_dangling.c_str()}, c_sym2, err));

            std::filesystem::remove_all(tmp_dir, ec);
        }
    }

    // 10. format_utils strict parsers (std::from_chars) and write_json_string escaping
    {
        int vi = 42;
        CHECK(parse_strict_int("0", vi) && vi == 0);
        CHECK(parse_strict_int("-12345", vi) && vi == -12345);
        vi = 42;
        CHECK(!parse_strict_int("", vi) && vi == 42);
        CHECK(!parse_strict_int(" 10", vi) && vi == 42);
        CHECK(!parse_strict_int("10 ", vi) && vi == 42);
        CHECK(!parse_strict_int("+10", vi) && vi == 42);
        CHECK(!parse_strict_int("10abc", vi) && vi == 42);
        CHECK(!parse_strict_int("99999999999999999999", vi) && vi == 42);

        int64_t v64 = 77;
        CHECK(parse_strict_int64("600000", v64) && v64 == 600000);
        CHECK(parse_strict_int64("-9223372036854775808", v64) &&
              v64 == std::numeric_limits<int64_t>::min());
        v64 = 77;
        CHECK(!parse_strict_int64(" 600", v64) && v64 == 77);
        CHECK(!parse_strict_int64("600ms", v64) && v64 == 77);
        CHECK(!parse_strict_int64("99999999999999999999999", v64) && v64 == 77);

        float vf = 3.25f;
        CHECK(parse_strict_float("0.5", vf) && std::abs(vf - 0.5f) < 1e-6f);
        CHECK(parse_strict_float("-1.25e2", vf) && std::abs(vf - (-125.0f)) < 1e-4f);
        vf = 3.25f;
        CHECK(!parse_strict_float("", vf) && vf == 3.25f);
        CHECK(!parse_strict_float(" 0.5", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("0x1p2", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("0X1.4P+2", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("-0x1.8p1", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("0.5f", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("nan", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("inf", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("-inf", vf) && vf == 3.25f);
        CHECK(!parse_strict_float("1e100", vf) && vf == 3.25f);

        // write_json_string escaping & stream formatting preservation
        std::ostringstream os = make_json_stream(4);
        std::string tricky = "a\"b\\c\nd\re\tf";
        tricky.push_back('\x00');
        tricky.push_back('\x08');
        tricky.push_back('\x1f');
        tricky += "😄";
        write_json_string(os, tricky);
        os << "," << 1.25f;
        CHECK(os.str() == "\"a\\\"b\\\\c\\nd\\re\\tf\\u0000\\u0008\\u001f😄\",1.2500");

        // saturating_sub_i64 edge cases (UBSan-clean signed int64 subtraction)
        constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
        constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
        CHECK(saturating_sub_i64(10, 3) == 7);
        CHECK(saturating_sub_i64(3, 10) == -7);
        CHECK(saturating_sub_i64(kMax, kMin) == kMax);
        CHECK(saturating_sub_i64(0, kMin) == kMax);
        CHECK(saturating_sub_i64(-1, kMin) == kMax);
        CHECK(saturating_sub_i64(-2, kMin) == kMax - 1);
        CHECK(saturating_sub_i64(kMin, kMin) == 0);
        CHECK(saturating_sub_i64(kMax, kMax) == 0);
        CHECK(saturating_sub_i64(kMin, 1) == kMin);
        CHECK(saturating_sub_i64(kMin, kMax) == kMin);
        CHECK(saturating_sub_i64(-1, kMax) == kMin);
        CHECK(saturating_sub_i64(0, kMax) == kMin + 1);
        CHECK(saturating_sub_i64(kMin, 0) == kMin);
        CHECK(saturating_sub_i64(kMax, 0) == kMax);

        // saturating_add_i64 edge cases (INT64_MAX/INT64_MIN overflow & underflow)
        CHECK(saturating_add_i64(0, 0) == 0);
        CHECK(saturating_add_i64(10, 5) == 15);
        CHECK(saturating_add_i64(10, -3) == 7);
        CHECK(saturating_add_i64(-10, -5) == -15);
        CHECK(saturating_add_i64(kMax, 0) == kMax);
        CHECK(saturating_add_i64(0, kMax) == kMax);
        CHECK(saturating_add_i64(kMax - 5, 5) == kMax);
        CHECK(saturating_add_i64(kMax - 5, 6) == kMax);
        CHECK(saturating_add_i64(kMax, 1) == kMax);
        CHECK(saturating_add_i64(1, kMax) == kMax);
        CHECK(saturating_add_i64(kMax, kMax) == kMax);
        CHECK(saturating_add_i64(kMax / 2 + 1, kMax / 2 + 1) == kMax);
        CHECK(saturating_add_i64(kMin, 0) == kMin);
        CHECK(saturating_add_i64(0, kMin) == kMin);
        CHECK(saturating_add_i64(kMin + 5, -5) == kMin);
        CHECK(saturating_add_i64(kMin + 5, -6) == kMin);
        CHECK(saturating_add_i64(kMin, -1) == kMin);
        CHECK(saturating_add_i64(-1, kMin) == kMin);
        CHECK(saturating_add_i64(kMin, kMin) == kMin);
        CHECK(saturating_add_i64(kMin / 2 - 1, kMin / 2 - 1) == kMin);
        CHECK(saturating_add_i64(kMax, kMin) == -1);
        CHECK(saturating_add_i64(kMin, kMax) == -1);
        CHECK(saturating_add_i64(kMax, -1) == kMax - 1);
        CHECK(saturating_add_i64(kMin, 1) == kMin + 1);

        // sanitize_finite edge cases (-0.0f signbit normalization, NaN, +/-Inf)
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        CHECK(sanitize_finite(1.25f) == 1.25f);
        CHECK(sanitize_finite(-3.5f) == -3.5f);
        {
            const float p0 = sanitize_finite(0.0f);
            CHECK(p0 == 0.0f && !std::signbit(p0));
            const float n0 = sanitize_finite(-0.0f);
            CHECK(n0 == 0.0f && !std::signbit(n0));
            const float n0_fb = sanitize_finite(-0.0f, 9.0f);
            CHECK(n0_fb == 0.0f && !std::signbit(n0_fb));
            const float nan_def = sanitize_finite(kNaN);
            CHECK(nan_def == 0.0f && !std::signbit(nan_def));
            CHECK(sanitize_finite(kNaN, 0.75f) == 0.75f);
            CHECK(sanitize_finite(kInf) == 0.0f);
            CHECK(sanitize_finite(kInf, -2.5f) == -2.5f);
            CHECK(sanitize_finite(-kInf) == 0.0f);
            CHECK(sanitize_finite(-kInf, 4.25f) == 4.25f);
        }

        // clamp_finite edge cases (in-range, out-of-range, non-finite & clamped fallbacks)
        CHECK(clamp_finite(0.5f, 0.0f, 1.0f, 0.25f) == 0.5f);
        CHECK(clamp_finite(0.0f, 0.0f, 1.0f, 0.25f) == 0.0f);
        CHECK(clamp_finite(1.0f, 0.0f, 1.0f, 0.25f) == 1.0f);
        CHECK(clamp_finite(-10.0f, 0.0f, 1.0f, 0.25f) == 0.0f);
        CHECK(clamp_finite(10.0f, 0.0f, 1.0f, 0.25f) == 1.0f);
        CHECK(clamp_finite(kNaN, 0.0f, 1.0f, 0.4f) == 0.4f);
        CHECK(clamp_finite(kInf, -1.0f, 1.0f, 0.2f) == 0.2f);
        CHECK(clamp_finite(-kInf, -1.0f, 1.0f, -0.3f) == -0.3f);
        CHECK(clamp_finite(kNaN, 0.1f, 0.9f, -5.0f) == 0.1f);
        CHECK(clamp_finite(kInf, 0.1f, 0.9f, 5.0f) == 0.9f);
        CHECK(clamp_finite(-kInf, 0.1f, 0.9f, -5.0f) == 0.1f);
    }

    // 11. CLI null-argv guards, pre-populated framing preservation, and non-empty --frame-aspect/--frame-size
    {
        std::string err;

        // Null argv when argc > 1 fails cleanly; argc <= 1 with nullptr argv succeeds
        {
            AppConfig c_null{};
            err.clear();
            CHECK(!parse_cli_args(2, nullptr, c_null, err));
            CHECK(!err.empty());

            AppConfig c_zero{};
            err.clear();
            CHECK(parse_cli_args(0, nullptr, c_zero, err));
            CHECK(parse_cli_args(1, nullptr, c_zero, err));
        }

        // Null entry inside argv[] fails cleanly both as option and as flag value
        {
            char prog[] = "obs-smartcam";
            char flag_host[] = "--host";
            char* argv_null_prog[] = {nullptr};
            AppConfig c0{};
            err.clear();
            CHECK(parse_cli_args(1, argv_null_prog, c0, err));

            char* argv_null_opt[] = {prog, nullptr};
            AppConfig c1{};
            err.clear();
            CHECK(!parse_cli_args(2, argv_null_opt, c1, err));
            CHECK(!err.empty());

            char* argv_null_val[] = {prog, flag_host, nullptr};
            AppConfig c2{};
            err.clear();
            CHECK(!parse_cli_args(3, argv_null_val, c2, err));
            CHECK(!err.empty());
        }

        // Pre-populated framing fields are NOT overwritten when --frame-aspect / --frame-size are omitted
        {
            AppConfig pre{};
            pre.framing.target_aspect = 4.0f / 3.0f;
            pre.req_frame_width = 960;
            pre.req_frame_height = 720;
            CHECK(parse_args({"--quiet"}, pre, err));
            CHECK(std::abs(pre.framing.target_aspect - (4.0f / 3.0f)) < 1e-5f);
            CHECK(pre.req_frame_width == 960 && pre.req_frame_height == 720);

            // Explicit --frame-aspect auto / --frame-size auto still reset them when provided
            CHECK(parse_args({"--frame-aspect", "auto", "--frame-size", "auto"}, pre, err));
            CHECK(pre.framing.target_aspect == 0.0f);
            CHECK(pre.req_frame_width == 0 && pre.req_frame_height == 0);
        }

        // Empty string rejected for --frame-aspect and --frame-size on CLI,
        // while direct parse_aspect_ratio("") / parse_frame_size("") remain accepted as auto
        {
            AppConfig c_empty_ar{};
            err.clear();
            CHECK(!parse_args({"--frame-aspect", ""}, c_empty_ar, err));
            CHECK(!err.empty());

            AppConfig c_empty_sz{};
            err.clear();
            CHECK(!parse_args({"--frame-size", ""}, c_empty_sz, err));
            CHECK(!err.empty());

            float ar = 1.5f;
            int fw = 640, fh = 480;
            CHECK(parse_aspect_ratio("", ar, err) && ar == 0.0f);
            CHECK(parse_frame_size("", fw, fh, err) && fw == 0 && fh == 0);
        }
    }

    // 12. B2 hardening & CLI coverage: ENOTDIR/ELOOP --out-svg, whitespace-only aspect/size,
    //     repeated-flag last-wins, --calibrate-ms 0 enabling calibration, and --list-devices precedence
    {
        std::string err;

        // (a) --out-svg rejects ENOTDIR (/dev/null/out.svg and file-as-dir) and ELOOP (symlink loop)
        {
            const std::string enotdir_msg = std::generic_category().message(ENOTDIR);
            const std::string eloop_msg = std::generic_category().message(ELOOP);

            AppConfig c_devnull_child{};
            CHECK(!parse_args({"--out-svg", "/dev/null/out.svg"}, c_devnull_child, err));
            CHECK(err.find(enotdir_msg) != std::string::npos);

            AppConfig c_devnull_direct{};
            c_devnull_direct.out_svg = "/dev/null/out.svg";
            err.clear();
            CHECK(!validate_app_config(c_devnull_direct, err));
            CHECK(err.find(enotdir_msg) != std::string::npos);

            const std::filesystem::path tmp_dir =
                std::filesystem::temp_directory_path() /
                ("obs_smartcam_cfg_svg_" + std::to_string(static_cast<long>(::getpid())));
            std::error_code ec;
            std::filesystem::remove_all(tmp_dir, ec);
            CHECK(std::filesystem::create_directories(tmp_dir, ec));

            // Regular file used as directory component -> ENOTDIR
            const std::filesystem::path reg_file = tmp_dir / "not_a_dir";
            {
                std::ofstream ofs(reg_file);
                ofs << "x";
            }
            const std::string reg_child = (reg_file / "out.svg").string();
            AppConfig c_reg_child{};
            CHECK(!parse_args({"--out-svg", reg_child.c_str()}, c_reg_child, err));
            CHECK(err.find(enotdir_msg) != std::string::npos);

            // Symlink loop traversed as parent directory -> ELOOP
            const std::filesystem::path loop_a = tmp_dir / "loop_a";
            const std::filesystem::path loop_b = tmp_dir / "loop_b";
            std::filesystem::create_symlink(loop_b, loop_a, ec);
            CHECK(!ec);
            std::filesystem::create_symlink(loop_a, loop_b, ec);
            CHECK(!ec);
            const std::string loop_child = (loop_a / "out.svg").string();

            AppConfig c_loop_cli{};
            CHECK(!parse_args({"--out-svg", loop_child.c_str()}, c_loop_cli, err));
            CHECK(err.find(eloop_msg) != std::string::npos);

            AppConfig c_loop_direct{};
            c_loop_direct.out_svg = loop_child;
            err.clear();
            CHECK(!validate_app_config(c_loop_direct, err));
            CHECK(err.find(eloop_msg) != std::string::npos);

            std::filesystem::remove_all(tmp_dir, ec);
        }

        // (b) Whitespace-only values rejected for --frame-aspect / --frame-size on CLI,
        //     while direct parse_aspect_ratio("") / parse_frame_size("") remain auto
        {
            for (const char* blank : {" ", "   ", "\t\n", " \r\t "}) {
                AppConfig c_ar{};
                CHECK(!parse_args({"--frame-aspect", blank}, c_ar, err));
                CHECK(err == "Empty value for --frame-aspect");

                AppConfig c_sz{};
                CHECK(!parse_args({"--frame-size", blank}, c_sz, err));
                CHECK(err == "Empty value for --frame-size");
            }

            float ar = 2.0f;
            int fw = 800, fh = 600;
            CHECK(parse_aspect_ratio("", ar, err) && ar == 0.0f);
            ar = 2.0f;
            CHECK(parse_aspect_ratio(" \t ", ar, err) && ar == 0.0f);
            CHECK(parse_frame_size("", fw, fh, err) && fw == 0 && fh == 0);
            fw = 800;
            fh = 600;
            CHECK(parse_frame_size(" \t ", fw, fh, err) && fw == 0 && fh == 0);
        }

        // (c) Repeated-flag last-wins semantics across value, boolean, and deferred flags
        {
            AppConfig rep{};
            CHECK(parse_args({
                                 "--port", "8080", "--port", "9191",
                                 "--width", "640", "--width", "1920",
                                 "--face-model", "retinaface_320", "--face-model", "scrfd_2.5g",
                                 "--model", "mbf_va_mtl", "--model", "enet_b0_8_best_vgaf",
                                 "--frame-aspect", "16:9", "--frame-aspect", "1:1",
                                 "--frame-size", "640x480", "--frame-size", "1280x720",
                                 "--emotions", "Anger", "--emotions", "Happiness,Surprise",
                                 "--no-camera", "--camera", "--no-camera",
                                 "--device", "/dev/video0", "-d", "/dev/video3",
                             },
                             rep, err));
            CHECK(rep.port == 9191);
            CHECK(rep.width == 1920);
            CHECK(rep.face_model == "scrfd_2.5g_kps" && rep.face_model_kind == FaceModelKind::Scrfd2_5gKps);
            CHECK(rep.emotion_model == "enet_b0_8_best_vgaf" &&
                  rep.emotion_model_kind == EmotionModelKind::EnetB0BestVgaf);
            CHECK(std::abs(rep.framing.target_aspect - 1.0f) < 1e-5f);
            CHECK(rep.req_frame_width == 1280 && rep.req_frame_height == 720);
            CHECK(!rep.trigger.enabled[0] && rep.trigger.enabled[4] && rep.trigger.enabled[7]);
            CHECK(!rep.enable_camera);
            CHECK(rep.device == "/dev/video3");
        }

        // (d) --calibrate-ms 0 enables cfg.calibrate == true
        {
            AppConfig cal0{};
            CHECK(parse_args({"--calibrate-ms", "0"}, cal0, err));
            CHECK(cal0.calibrate);
            CHECK(cal0.calibrate_ms == 0);
        }

        // (e) --list-devices precedence (skips validation/deferred parsers, yields to --help/--version,
        //     but still rejects unknown options encountered in argv)
        {
            AppConfig ld1{};
            CHECK(parse_args({"--list-devices", "--no-emotion", "--no-camera", "--no-reactions"}, ld1, err));
            CHECK(ld1.list_devices);

            AppConfig ld2{};
            CHECK(parse_args({"-l", "--port", "0", "--host", "invalid",
                              "--emotions", "NotReal", "--frame-aspect", "bogus"},
                             ld2, err));
            CHECK(ld2.list_devices);

            AppConfig ld_help{};
            CHECK(parse_args({"--list-devices", "--help", "--unknown-flag"}, ld_help, err));
            CHECK(ld_help.show_help);

            AppConfig ver_short{};
            CHECK(parse_args({"--version", "--unknown-flag"}, ver_short, err));
            CHECK(ver_short.show_version);

            AppConfig ld_bad{};
            CHECK(!parse_args({"--list-devices", "--unknown-flag"}, ld_bad, err));
            CHECK(err.find("Unknown option") != std::string::npos);
        }
    }

    std::cout << "All AppConfig CLI tests passed!\n";
    return 0;
}
