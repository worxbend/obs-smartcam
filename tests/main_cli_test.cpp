#include "capture/jpeg_encoder.hpp"
#include "device_select.hpp"
#include "models_dir.hpp"
#include "single_image.hpp"
#include "test_http_helpers.hpp"
#include "test_process.hpp"

#include <climits>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void write_dummy_model_pair(const std::filesystem::path& dir, const std::string& stem) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    CHECK(!ec);
    {
        std::ofstream p(dir / (stem + ".ncnn.param"));
        p << "7767517\n0 0\n";
    }
    {
        std::ofstream b(dir / (stem + ".ncnn.bin"), std::ios::binary);
        b << "bin";
    }
}

void test_device_selection_seam() {
    const std::vector<ofe::VideoDeviceInfo> sample_devs = {
        {0, "/dev/video0", "Front Cam", "uvcvideo", "usb-0", {"MJPG", "YUYV"}},
        {1, "/dev/video2", "USB Cam", "uvcvideo", "usb-1", {"MJPG"}},
        {2, "/dev/video4", "Capture Card", "uvcvideo", "usb-2", {"YUYV"}},
    };

    // Explicit /dev/ path bypasses list_devices completely
    {
        bool listed = false;
        ofe::DeviceSelectIO io{
            [&]() {
                listed = true;
                return sample_devs;
            },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("/dev/video9", io, chosen, err));
        CHECK(chosen == "/dev/video9");
        CHECK(!listed);
    }

    // Invalid explicit --device fails before listing devices
    {
        bool listed = false;
        ofe::DeviceSelectIO io{
            [&]() {
                listed = true;
                return sample_devs;
            },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("bad0", io, chosen, err));
        CHECK(err.find("Invalid --device argument: bad0") != std::string::npos);
        CHECK(!listed);
    }

    // Explicit valid / out-of-range numeric index
    {
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("1", io, chosen, err));
        CHECK(chosen == "/dev/video2");

        CHECK(!ofe::select_device("7", io, chosen, err));
        CHECK(err.find("Device index out of range: 7") != std::string::npos);
    }

    // Empty device list
    {
        ofe::DeviceSelectIO io{
            []() { return std::vector<ofe::VideoDeviceInfo>{}; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            nullptr,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("No V4L2 video capture devices found") != std::string::npos);
    }

    // Non-interactive stdin auto-selects first device
    {
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return false; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            nullptr,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("", io, chosen, err));
        CHECK(chosen == "/dev/video0");
        CHECK(out.str().find("Non-interactive stdin: auto-selected [0] /dev/video0") != std::string::npos);
    }

    // Interactive: default Enter (empty line and whitespace-only line)
    for (const char* input_line : {"\n", "   \t \n"}) {
        std::istringstream in(input_line);
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("", io, chosen, err));
        CHECK(chosen == "/dev/video0");
        CHECK(out.str().find("Select device index [0]: ") != std::string::npos);
    }

    // Interactive: valid index (including surrounding whitespace)
    {
        std::istringstream in(" 2 \n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(ofe::select_device("", io, chosen, err));
        CHECK(chosen == "/dev/video4");
    }

    // Interactive: out-of-range index
    {
        std::istringstream in("99\n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err == "Invalid selection: 99");
    }

    // Interactive: non-numeric / malformed inputs
    for (const char* bad_input : {"abc\n", "-1\n", "+0\n", "1abc\n"}) {
        std::istringstream in(bad_input);
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("Invalid numeric selection:") != std::string::npos);
    }

    // Interactive: EOF on stdin
    {
        std::istringstream in("");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Ready; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("EOF or read error") != std::string::npos);
    }

    // Interactive: poll error on stdin
    {
        std::istringstream in("0\n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            []() { return ofe::InputWaitStatus::Error; },
            []() { return false; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err.find("poll error on stdin") != std::string::npos);
    }

    // Interactive: interrupted during wait_for_input prints trailing '\n'
    {
        bool stopped = false;
        std::istringstream in("0\n");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            [&]() {
                stopped = true;
                return ofe::InputWaitStatus::Interrupted;
            },
            [&]() { return stopped; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err == "Interrupted");
        CHECK(out.str().find("Select device index [0]: \n") != std::string::npos);
    }

    // Interactive: interrupted during stdin getline prints trailing '\n'
    {
        bool stopped = false;
        std::istringstream in("");
        std::ostringstream out;
        ofe::DeviceSelectIO io{
            [&]() { return sample_devs; },
            []() { return true; },
            [&]() {
                stopped = true;
                return ofe::InputWaitStatus::Ready;
            },
            [&]() { return stopped; },
            &in,
            &out,
        };
        std::string chosen;
        std::string err;
        CHECK(!ofe::select_device("", io, chosen, err));
        CHECK(err == "Interrupted");
        CHECK(out.str().find("Select device index [0]: \n") != std::string::npos);
    }
}

void test_find_models_dir_seam(const std::filesystem::path& tmp_dir, const std::string& tag) {
    const auto root = tmp_dir / ("smartcam_find_models_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(root, ec);

    const auto bin_dir = root / "bin";
    const auto fake_exe = bin_dir / "obs-smartcam";
    const auto exe_models = bin_dir / "models";
    const auto parent_models = root / "models";
    const auto argv_dir = root / "argv_root";
    const auto argv_exe = argv_dir / "obs-smartcam";
    const auto argv_models = argv_dir / "models";

    std::filesystem::create_directories(bin_dir, ec);
    CHECK(!ec);
    std::filesystem::create_directories(argv_dir, ec);
    CHECK(!ec);

    // Explicit --models-dir wins immediately
    CHECK(ofe::find_models_dir(nullptr, "/custom/models", fake_exe) == "/custom/models");

    // Empty candidates fall back to "models" even with nullptr argv0
    const auto saved_cwd = std::filesystem::current_path(ec);
    CHECK(!ec);
    const auto isolated_cwd = root / "cwd";
    std::filesystem::create_directories(isolated_cwd, ec);
    CHECK(!ec);
    std::filesystem::current_path(isolated_cwd, ec);
    CHECK(!ec);

    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == "models");
    CHECK(ofe::find_models_dir(nullptr, "", std::filesystem::path{}) == "models");

    // Dangling .param without .bin and directory-named pairs in exe_models are ignored
    std::filesystem::create_directories(exe_models / "scrfd_10g_kps.ncnn.param", ec);
    std::filesystem::create_directories(exe_models / "scrfd_10g_kps.ncnn.bin", ec);
    {
        std::ofstream dangling(exe_models / "RetinaFace_mobile320.ncnn.param");
        dangling << "7767517\n0 0\n";
    }
    // Partial hand pair (palm_full without hand_full) must NOT match
    write_dummy_model_pair(exe_models, "palm_full");
    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == "models");

    // Parent models directory with complete emotion pair is found
    write_dummy_model_pair(parent_models, "enet_b0_8_best_vgaf");
    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == parent_models.string());

    // Completing hand_full in exe_models promotes exe_models over parent_models
    write_dummy_model_pair(exe_models, "hand_full");
    CHECK(ofe::find_models_dir(nullptr, "", fake_exe) == exe_models.string());

    // Empty exe_path_override simulates /proc/self/exe failure -> uses argv0 parent / models
    write_dummy_model_pair(argv_models, "mbf_va_mtl");
    CHECK(ofe::find_models_dir(argv_exe.c_str(), "", std::filesystem::path{}) == argv_models.string());

    std::filesystem::current_path(saved_cwd, ec);
    std::filesystem::remove_all(root, ec);
}

void test_sanitize_emotion_index() {
    for (int i = 0; i < ofe::kNumEmotions; ++i) {
        CHECK(ofe::sanitize_emotion_index(i) == i);
    }
    CHECK(ofe::sanitize_emotion_index(-1) == ofe::kNeutralEmotionIndex);
    CHECK(ofe::sanitize_emotion_index(ofe::kNumEmotions) == ofe::kNeutralEmotionIndex);
    CHECK(ofe::sanitize_emotion_index(INT_MIN) == ofe::kNeutralEmotionIndex);
    CHECK(ofe::sanitize_emotion_index(INT_MAX) == ofe::kNeutralEmotionIndex);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    const std::string bin = std::filesystem::absolute(argv[1]).string();
    CHECK(std::filesystem::exists(bin));

#ifndef SMARTCAM_MODELS_DIR
#define SMARTCAM_MODELS_DIR "models"
#endif

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string tag = std::to_string(::getpid());

    // 0. Direct unit tests for extracted CLI runtime seams
    test_device_selection_seam();
    test_find_models_dir_seam(tmp_dir, tag);
    test_sanitize_emotion_index();

    // 1. Immediate CLI flags
    bool has_embedded_models = false;
    {
        const auto ver = run_binary(bin, {"--version"});
        CHECK(ver.exit_code == 0);
        CHECK(ver.out.find("obs-smartcam ") != std::string::npos);
        has_embedded_models = (ver.out.find("embedded models") != std::string::npos);

        const auto help = run_binary(bin, {"--help"});
        CHECK(help.exit_code == 0);
        CHECK(help.out.find("Usage:") != std::string::npos);
    }

    // Create temporary valid JPEG and empty models directory for offline tests
    const auto valid_jpg = tmp_dir / ("smartcam_valid_" + tag + ".jpg");
    const auto empty_models = tmp_dir / ("smartcam_empty_models_" + tag);
    std::error_code ec;
    std::filesystem::create_directories(empty_models, ec);
    {
        ofe::JpegEncoder enc;
        std::vector<uint8_t> rgb(64 * 48 * 3, 128);
        std::vector<uint8_t> jpg;
        std::string jerr;
        CHECK(enc.encode_rgb(rgb.data(), 64, 48, 85, jpg, jerr));
        std::ofstream ofs(valid_jpg, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(jpg.data()), static_cast<std::streamsize>(jpg.size()));
    }

    // 2. Fail-fast --image readability validation BEFORE model loading
    {
        const auto r = run_binary(bin, {
            "--image", (tmp_dir / ("does_not_exist_" + tag + ".jpg")).string(),
            "--models-dir", empty_models.string(),
        });
        CHECK(r.exit_code == 1);
        CHECK(r.err.find("Failed to open JPEG file") != std::string::npos);
        CHECK(r.out.find("Loaded models") == std::string::npos);
    }

    // 3. Fail-fast strict --device index parsing BEFORE model loading
    {
        for (const char* bad_dev : {"0abc", "-1", "+0", "999999999999999"}) {
            const std::string bad_str(bad_dev);
            const auto r = run_binary(bin, {
                "--device", bad_str,
                "--models-dir", empty_models.string(),
            });
            CHECK(r.exit_code == 1);
            CHECK(r.err.find("Invalid --device argument: " + bad_str) != std::string::npos);
            CHECK(r.out.find("Loaded models") == std::string::npos);
        }
    }

    // 4. Explicit /dev/ path bypasses list_video_devices() and reaches camera.open()
    {
        const std::string fake_dev = "/dev/nonexistent_smartcam_video_" + tag;
        const auto r = run_binary(bin, {
            "--device", fake_dev,
            "--no-auto-frame",
            "--no-emotion",
            "--no-reactions",
        });
        CHECK(r.exit_code == 1);
        CHECK(r.out.find("Loaded models : none") != std::string::npos);
        CHECK(r.err.find("Cannot open " + fake_dev) != std::string::npos);
        CHECK(r.err.find("No V4L2 video capture devices found") == std::string::npos);
    }

    // 5. Zero-idle model loading: --no-auto-frame --no-emotion skips SCRFD completely
    {
        const auto r_passthrough = run_binary(bin, {
            "--camera",
            "--no-auto-frame",
            "--no-emotion",
            "--no-reactions",
            "--image", valid_jpg.string(),
        });
        CHECK(r_passthrough.exit_code == 0);
        CHECK(r_passthrough.out.find("Loaded models : none") != std::string::npos);
        CHECK(r_passthrough.out.find("SCRFD") == std::string::npos);
        CHECK(r_passthrough.out.find("RetinaFace") == std::string::npos);
        CHECK(r_passthrough.out.find("MediaPipe Hands") == std::string::npos);

        // Reactions + static camera (--no-auto-frame --no-emotion): loads ONLY hand models, zero face models
        std::vector<std::string> react_args = {
            "--camera",
            "--no-auto-frame",
            "--no-emotion",
            "--reactions",
            "--cpu",
            "--image", valid_jpg.string(),
        };
        if (!has_embedded_models) {
            react_args.push_back("--models-dir");
            react_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_react_cam = run_binary(bin, react_args);
        CHECK(r_react_cam.exit_code == 0);
        CHECK(r_react_cam.out.find("MediaPipe Hands") != std::string::npos);
        CHECK(r_react_cam.out.find("Hands detected:") != std::string::npos);
        CHECK(r_react_cam.out.find("SCRFD") == std::string::npos);
        CHECK(r_react_cam.out.find("RetinaFace") == std::string::npos);
        CHECK(r_react_cam.out.find("enet_b0") == std::string::npos);
        CHECK(r_react_cam.out.find("mbf_va_mtl") == std::string::npos);
    }

    // 6. Fail-fast when --no-camera --no-emotion --reactions has no hand models available on disk
    {
        const auto r_empty = run_binary(bin, {
            "--no-camera",
            "--no-emotion",
            "--reactions",
            "--models-dir", empty_models.string(),
            "--image", valid_jpg.string(),
        });
        CHECK(r_empty.exit_code == 1);
        CHECK(r_empty.err.find("disabling reactions module") != std::string::npos);
        CHECK(r_empty.err.find("No active modules") != std::string::npos);
    }

    // 7. Full single-image pipeline with all models (exercises bounded embedded load_from_memory + no-face path)
    {
        std::vector<std::string> full_args = {
            "--cpu",
            "--image", valid_jpg.string(),
        };
        if (!has_embedded_models) {
            full_args.push_back("--models-dir");
            full_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_full = run_binary(bin, full_args);
        CHECK(r_full.exit_code == 0);
        CHECK(r_full.out.find("Loaded models :") != std::string::npos);
        CHECK(r_full.out.find("No face detected in ") != std::string::npos);
        CHECK(r_full.out.find("Hands detected:") != std::string::npos);
    }

    // 7b. Face-detected + emotion + crop formatting path on models/test.jpg
    {
        const auto test_jpg = std::filesystem::path(SMARTCAM_MODELS_DIR) / "test.jpg";
        CHECK(std::filesystem::exists(test_jpg));

        std::vector<std::string> face_args = {
            "--cpu",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            face_args.push_back("--models-dir");
            face_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_face = run_binary(bin, face_args);
        CHECK(r_face.exit_code == 0);
        CHECK(r_face.err.empty());
        CHECK(r_face.out.find("Face @ (") != std::string::npos);
        CHECK(r_face.out.find("score=") != std::string::npos);
        CHECK(r_face.out.find("%)") != std::string::npos);
        CHECK(r_face.out.find("| crop=(") != std::string::npos);
        CHECK(r_face.out.find("| det=") != std::string::npos);
        CHECK(r_face.out.find("emo=") != std::string::npos);
        CHECK(r_face.out.find("total=") != std::string::npos);
        CHECK(r_face.out.find("Hands detected:") != std::string::npos);

        // Also exercise Valence/Arousal formatting branch via mbf_va_mtl
        std::vector<std::string> va_args = {
            "--cpu",
            "--model", "mbf_va_mtl",
            "--no-reactions",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            va_args.push_back("--models-dir");
            va_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_va = run_binary(bin, va_args);
        CHECK(r_va.exit_code == 0);
        CHECK(r_va.err.empty());
        CHECK(r_va.out.find("Face @ (") != std::string::npos);
        CHECK(r_va.out.find(" V=") != std::string::npos);
        CHECK(r_va.out.find(" A=") != std::string::npos);
        CHECK(r_va.out.find("| crop=(") != std::string::npos);
        CHECK(r_va.out.find("Hands detected:") == std::string::npos);

        // Camera-only auto-frame formatting (no emotion classifier, no hands)
        std::vector<std::string> cam_only_args = {
            "--cpu",
            "--no-emotion",
            "--no-reactions",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            cam_only_args.push_back("--models-dir");
            cam_only_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_cam_only = run_binary(bin, cam_only_args);
        CHECK(r_cam_only.exit_code == 0);
        CHECK(r_cam_only.err.empty());
        CHECK(r_cam_only.out.find("Face @ (") != std::string::npos);
        CHECK(r_cam_only.out.find("| crop=(") != std::string::npos);
        CHECK(r_cam_only.out.find("| det=") != std::string::npos);
        CHECK(r_cam_only.out.find("emo=") == std::string::npos);
        CHECK(r_cam_only.out.find("total=") == std::string::npos);
        CHECK(r_cam_only.out.find("Hands detected:") == std::string::npos);

        // Emotion-only formatting (--no-camera omits crop) + RetinaFace ROI path (is_scrfd_detector == false)
        std::vector<std::string> emo_rf_args = {
            "--cpu",
            "--no-camera",
            "--no-reactions",
            "--face-model", "RetinaFace_mobile320",
            "--image", test_jpg.string(),
        };
        if (!has_embedded_models) {
            emo_rf_args.push_back("--models-dir");
            emo_rf_args.push_back(SMARTCAM_MODELS_DIR);
        }
        const auto r_emo_rf = run_binary(bin, emo_rf_args);
        CHECK(r_emo_rf.exit_code == 0);
        CHECK(r_emo_rf.err.empty());
        CHECK(r_emo_rf.out.find("RetinaFace_mobile320") != std::string::npos);
        CHECK(r_emo_rf.out.find("Face @ (") != std::string::npos);
        CHECK(r_emo_rf.out.find("%)") != std::string::npos);
        CHECK(r_emo_rf.out.find("| crop=(") == std::string::npos);
        CHECK(r_emo_rf.out.find("| det=") != std::string::npos);
        CHECK(r_emo_rf.out.find("emo=") != std::string::npos);
        CHECK(r_emo_rf.out.find("total=") != std::string::npos);
        CHECK(r_emo_rf.out.find("Hands detected:") == std::string::npos);
    }

    // 7c. Subprocess SIGINT & SIGTERM clean exit-0 tests
    {
        const auto test_jpg = std::filesystem::path(SMARTCAM_MODELS_DIR) / "test.jpg";
        CHECK(std::filesystem::exists(test_jpg));

        for (int sig : {SIGINT, SIGTERM}) {
            std::vector<std::string> sig_args = {
                "--cpu",
                "--threads", "1",
                "--face-size", "960",
                "--image", test_jpg.string(),
            };
            if (!has_embedded_models) {
                sig_args.push_back("--models-dir");
                sig_args.push_back(SMARTCAM_MODELS_DIR);
            }
            const auto r_sig = run_binary(
                bin,
                sig_args,
                RunBinaryOptions{.signal_on_trigger = sig, .trigger_substring = "Loaded models :"});
            CHECK(!r_sig.signaled);
            CHECK(r_sig.exit_code == 0);
            CHECK(r_sig.err.empty());
            CHECK(r_sig.out.find("Loaded models :") != std::string::npos);
            CHECK(r_sig.out.find("Hands detected:") == std::string::npos);
        }
    }

    // 8. Model-pair validation: dangling .param without .bin triggers fallback to complete RetinaFace pair,
    //    and a dangling RetinaFace .param without .bin must NOT trigger a bogus fallback warning.
    {
        const auto models_src = std::filesystem::path(SMARTCAM_MODELS_DIR);
        const auto rf_param = models_src / "RetinaFace_mobile320.ncnn.param";
        const auto rf_bin = models_src / "RetinaFace_mobile320.ncnn.bin";
        if (std::filesystem::exists(rf_param) && std::filesystem::exists(rf_bin)) {
            const auto partial_dir = tmp_dir / ("smartcam_partial_models_" + tag);
            std::filesystem::create_directories(partial_dir, ec);
            CHECK(!ec);
            {
                // Dangling scrfd_10g_kps.ncnn.param (missing .bin) alongside complete RetinaFace pair
                std::ofstream ofs(partial_dir / "scrfd_10g_kps.ncnn.param");
                ofs << "7767517\n0 0\n";
            }
            std::filesystem::copy_file(rf_param, partial_dir / "RetinaFace_mobile320.ncnn.param",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);
            std::filesystem::copy_file(rf_bin, partial_dir / "RetinaFace_mobile320.ncnn.bin",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);

            const auto r_fb = run_binary(bin, {
                "--cpu",
                "--no-emotion",
                "--no-reactions",
                "--models-dir", partial_dir.string(),
                "--image", valid_jpg.string(),
            });
            CHECK(r_fb.exit_code == 0);
            CHECK(r_fb.err.find("falling back to RetinaFace_mobile320") != std::string::npos);
            CHECK(r_fb.out.find("RetinaFace_mobile320") != std::string::npos);

            // Remove RetinaFace .bin so neither pair is complete: fallback must not trigger
            std::filesystem::remove(partial_dir / "RetinaFace_mobile320.ncnn.bin", ec);
            const auto r_nofb = run_binary(bin, {
                "--cpu",
                "--no-emotion",
                "--no-reactions",
                "--models-dir", partial_dir.string(),
                "--image", valid_jpg.string(),
            });
            CHECK(r_nofb.exit_code == 1);
            CHECK(r_nofb.err.find("falling back to RetinaFace_mobile320") == std::string::npos);

            std::filesystem::remove_all(partial_dir, ec);
        }
    }

    // 8b. Regular-file validation: directories named like .ncnn.param/.bin are ignored
    {
        const auto dir_models = tmp_dir / ("smartcam_dir_models_" + tag);
        std::filesystem::create_directories(dir_models / "palm_full.ncnn.param", ec);
        CHECK(!ec);
        std::filesystem::create_directories(dir_models / "palm_full.ncnn.bin", ec);
        CHECK(!ec);
        std::filesystem::create_directories(dir_models / "hand_full.ncnn.param", ec);
        CHECK(!ec);
        std::filesystem::create_directories(dir_models / "hand_full.ncnn.bin", ec);
        CHECK(!ec);

        const auto r_dir_hands = run_binary(bin, {
            "--no-camera",
            "--no-emotion",
            "--reactions",
            "--models-dir", dir_models.string(),
            "--image", valid_jpg.string(),
        });
        CHECK(r_dir_hands.exit_code == 1);
        CHECK(r_dir_hands.err.find("disabling reactions module") != std::string::npos);
        CHECK(r_dir_hands.err.find("No active modules") != std::string::npos);

        const auto models_src = std::filesystem::path(SMARTCAM_MODELS_DIR);
        const auto rf_param = models_src / "RetinaFace_mobile320.ncnn.param";
        const auto rf_bin = models_src / "RetinaFace_mobile320.ncnn.bin";
        if (std::filesystem::exists(rf_param) && std::filesystem::exists(rf_bin)) {
            std::filesystem::create_directories(dir_models / "scrfd_10g_kps.ncnn.param", ec);
            CHECK(!ec);
            std::filesystem::create_directories(dir_models / "scrfd_10g_kps.ncnn.bin", ec);
            CHECK(!ec);
            std::filesystem::copy_file(rf_param, dir_models / "RetinaFace_mobile320.ncnn.param",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);
            std::filesystem::copy_file(rf_bin, dir_models / "RetinaFace_mobile320.ncnn.bin",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            CHECK(!ec);

            const auto r_dir_fb = run_binary(bin, {
                "--cpu",
                "--no-emotion",
                "--no-reactions",
                "--models-dir", dir_models.string(),
                "--image", valid_jpg.string(),
            });
            CHECK(r_dir_fb.exit_code == 0);
            CHECK(r_dir_fb.err.find("falling back to RetinaFace_mobile320") != std::string::npos);
            CHECK(r_dir_fb.out.find("RetinaFace_mobile320") != std::string::npos);
        }

        std::filesystem::remove_all(dir_models, ec);
    }

    // 9. Lazy models_dir resolution + boundary-clamped runtime flags on --image
    {
        const auto isolated_cwd = tmp_dir / ("smartcam_isolated_cwd_" + tag);
        std::filesystem::create_directories(isolated_cwd, ec);
        CHECK(!ec);

        // Zero models enabled succeeds from an isolated cwd with no models/ directory
        const auto r_zero = run_binary(bin, {
            "--camera",
            "--no-auto-frame",
            "--no-emotion",
            "--no-reactions",
            "--image", valid_jpg.string(),
        }, RunBinaryOptions{.cwd = isolated_cwd});
        CHECK(r_zero.exit_code == 0);
        CHECK(r_zero.out.find("Loaded models : none") != std::string::npos);

        // Embedded models load cleanly from .rodata in an isolated cwd with boundary-clamped options
        if (has_embedded_models) {
            const auto r_emb = run_binary(bin, {
                "--cpu",
                "--threshold", "0.2",
                "--hysteresis", "0.5",
                "--reaction-hold-ms", "50",
                "--reaction-cooldown-ms", "99999",
                "--calibrate",
                "--calibrate-ms", "10",
                "--frame-smooth", "0.0",
                "--image", valid_jpg.string(),
            }, RunBinaryOptions{.cwd = isolated_cwd});
            CHECK(r_emb.exit_code == 0);
            CHECK(r_emb.err == "Note: --frame-smooth 0 is outside 0.05..3; using 0.05\n"
                               "Note: --calibrate-ms 10 is outside 200..60000; using 200\n"
                               "Note: --hysteresis 0.5 is outside 0..0.18; using 0.18\n");
            CHECK(r_emb.out.find("Loaded models :") != std::string::npos);
            CHECK(r_emb.out.find("No face detected in ") != std::string::npos);
            CHECK(r_emb.out.find("Hands detected:") != std::string::npos);
        }

        std::filesystem::remove_all(isolated_cwd, ec);
    }

    // 10. --replay runs the live pipeline from a file (a single JPEG is a one-picture clip)
    {
        const auto r_replay = run_binary(bin, {"--replay", valid_jpg.string(), "--fps", "100", "--max-frames", "5",
                                               "--no-emotion", "--no-reactions", "--no-auto-frame", "--port", std::to_string(free_port())});
        CHECK(r_replay.exit_code == 0);
        CHECK(r_replay.out.find("Replay        : 1 frames") != std::string::npos);
        const auto r_background = run_binary(bin, {"--cpu", "--replay", valid_jpg.string(), "--fps", "100", "--max-frames", "5", "--quiet", "--remove-background",
                                                   "--models-dir", SMARTCAM_MODELS_DIR, "--no-emotion", "--no-reactions", "--no-auto-frame", "--port", std::to_string(free_port())});
        CHECK(r_background.exit_code == 0);
        CHECK(r_background.out.find("camera passthrough") == std::string::npos);
        CHECK(r_background.out.find("PP-HumanSeg (ncnn CPU") != std::string::npos);
        CHECK(r_background.out.find("Tip:") == std::string::npos);
        const auto r_missing = run_binary(bin, {"--replay", "/nonexistent/clip.mjpeg", "--no-emotion", "--no-reactions", "--no-auto-frame"});
        CHECK(r_missing.exit_code == 1 && r_missing.err.find("Cannot open replay file") != std::string::npos);
    }

    std::filesystem::remove(valid_jpg, ec);
    std::filesystem::remove_all(empty_models, ec);
    std::filesystem::remove_all(empty_home(), ec);

    std::cout << "All main CLI & orchestration tests passed!\n";
    return 0;
}
