#include "app_config.hpp"
#include "app_runtime.hpp"
#include "capture/v4l2_camera.hpp"
#include "cli_runtime.hpp"
#include "device_select.hpp"
#include "features/auto_framer.hpp"
#include "features/gesture_reactions.hpp"
#include "live_session.hpp"
#include "models_dir.hpp"
#include "vision/embedded_models.hpp"
#include "vision/emotion.hpp"
#include "vision/face_detector.hpp"
#include "vision/hand_detector.hpp"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <memory>
#include <poll.h>
#include <string>
#include <unistd.h>
#include <utility>

namespace {

using ofe::LoadedModels;
using ofe::ScopedStopSignalMask;
using ofe::is_scrfd_detector;
using ofe::stop_requested;

ofe::InputWaitStatus wait_for_stdin_ready() {
    while (!stop_requested()) {
        pollfd pfd{};
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 100);
        if (pr > 0) {
            if ((pfd.revents & POLLNVAL) != 0 ||
                ((pfd.revents & POLLERR) != 0 && (pfd.revents & POLLIN) == 0)) {
                return ofe::InputWaitStatus::Error;
            }
            return ofe::InputWaitStatus::Ready;
        }
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return ofe::InputWaitStatus::Error;
        }
    }
    return ofe::InputWaitStatus::Interrupted;
}

bool select_live_device(const ofe::AppConfig& cfg, std::string& chosen_path, std::string& err) {
    ofe::DeviceSelectIO io{
        []() { return ofe::list_video_devices(); },
        []() { return ::isatty(STDIN_FILENO) != 0; },
        []() { return wait_for_stdin_ready(); },
        []() { return stop_requested(); },
        &std::cin,
        &std::cout,
    };
    return ofe::select_device(cfg.device, io, chosen_path, err);
}

template <typename ResolveModelsDir>
bool load_face_model(const ofe::AppConfig& cfg, const ResolveModelsDir& resolve_models_dir,
                     std::unique_ptr<ofe::FaceDetector>& detector, std::string& err) {
    namespace fs = std::filesystem;
    auto local_detector = std::make_unique<ofe::FaceDetector>();
    ofe::FaceModelKind active_kind = cfg.face_model_kind;
    std::string active_name = cfg.face_model;

    const ofe::EmbeddedModelData* emb =
        cfg.models_dir.empty() ? ofe::find_embedded_model(active_name) : nullptr;
    if (emb) {
        if (!local_detector->load_from_memory(active_kind, *emb,
                                              cfg.use_vulkan, cfg.threads, err, cfg.face_input_size)) {
            return false;
        }
        detector = std::move(local_detector);
        return true;
    }

    const std::string& models_dir = resolve_models_dir();
    const fs::path dir(models_dir);
    if (!ofe::model_pair_exists(dir, active_name) &&
        active_kind != ofe::FaceModelKind::RetinaFace320 &&
        ofe::model_pair_exists(dir, ofe::face_model_name(ofe::FaceModelKind::RetinaFace320))) {
        active_kind = ofe::FaceModelKind::RetinaFace320;
        active_name = ofe::face_model_name(active_kind);
        std::cerr << "Warning: " << cfg.face_model << " not found in " << models_dir
                  << ", falling back to " << active_name << "\n";
    }
    if (!local_detector->load(active_kind,
                              (dir / (active_name + ".ncnn.param")).string(),
                              (dir / (active_name + ".ncnn.bin")).string(),
                              cfg.use_vulkan, cfg.threads, err, cfg.face_input_size)) {
        return false;
    }
    detector = std::move(local_detector);
    return true;
}

template <typename ResolveModelsDir>
bool load_emotion_model(const ofe::AppConfig& cfg, const ResolveModelsDir& resolve_models_dir,
                        std::unique_ptr<ofe::EmotionClassifier>& classifier, std::string& err) {
    namespace fs = std::filesystem;
    auto local_classifier = std::make_unique<ofe::EmotionClassifier>();
    const ofe::EmbeddedModelData* emb =
        cfg.models_dir.empty() ? ofe::find_embedded_model(cfg.emotion_model) : nullptr;
    if (emb) {
        if (!local_classifier->load_from_memory(cfg.emotion_model_kind, *emb,
                                                cfg.use_vulkan, cfg.threads, err)) {
            return false;
        }
        classifier = std::move(local_classifier);
        return true;
    }
    const std::string& models_dir = resolve_models_dir();
    const fs::path dir(models_dir);
    if (!local_classifier->load(cfg.emotion_model_kind,
                                (dir / (cfg.emotion_model + ".ncnn.param")).string(),
                                (dir / (cfg.emotion_model + ".ncnn.bin")).string(),
                                cfg.use_vulkan, cfg.threads, err)) {
        return false;
    }
    classifier = std::move(local_classifier);
    return true;
}

template <typename ResolveModelsDir>
bool load_hand_models(const ofe::AppConfig& cfg, const ResolveModelsDir& resolve_models_dir,
                      LoadedModels& models, std::string& err) {
    namespace fs = std::filesystem;
    const bool use_embedded = cfg.models_dir.empty();
    const ofe::EmbeddedModelData* palm_emb = use_embedded ? ofe::find_embedded_model("palm_full") : nullptr;
    const ofe::EmbeddedModelData* hand_emb = use_embedded ? ofe::find_embedded_model("hand_full") : nullptr;
    if (palm_emb && hand_emb) {
        auto local_hand = std::make_unique<ofe::HandDetector>();
        if (!local_hand->load_from_memory(*palm_emb, *hand_emb, cfg.use_vulkan, cfg.threads, err)) {
            return false;
        }
        models.hand_detector = std::move(local_hand);
        return true;
    }

    const std::string& models_dir = resolve_models_dir();
    const fs::path dir(models_dir);
    if (ofe::model_pair_exists(dir, "palm_full") && ofe::model_pair_exists(dir, "hand_full")) {
        auto local_hand = std::make_unique<ofe::HandDetector>();
        if (!local_hand->load((dir / "palm_full.ncnn.param").string(),
                              (dir / "palm_full.ncnn.bin").string(),
                              (dir / "hand_full.ncnn.param").string(),
                              (dir / "hand_full.ncnn.bin").string(),
                              cfg.use_vulkan, cfg.threads, err)) {
            return false;
        }
        models.hand_detector = std::move(local_hand);
        return true;
    }

    std::cerr << "Warning: hand gesture models (palm_full/hand_full) not found in "
              << models_dir << " — disabling reactions module\n";
    models.reactions_active = false;
    return true;
}

// Where scripts/fetch-rvm.sh puts the optional model.
std::filesystem::path user_models_dir() {
    namespace fs = std::filesystem;
    const char* data = std::getenv("XDG_DATA_HOME");
    if (data && data[0] == '/') return fs::path(data) / "obs-smartcam" / "models";
    const char* home = std::getenv("HOME");
    return home && home[0] == '/' ? fs::path(home) / ".local/share/obs-smartcam/models" : fs::path();
}

template <typename ResolveModelsDir>
bool load_background_remover(const ofe::AppConfig& cfg, const ResolveModelsDir& resolve_models_dir,
                             std::unique_ptr<ofe::BackgroundRemover>& out, std::string& err) {
    namespace fs = std::filesystem;
    auto remover = std::make_unique<ofe::BackgroundRemover>(cfg.background);
    if (cfg.background.kind == ofe::BackgroundKind::Image) {
        ofe::FrameRGB image;
        if (!ofe::load_jpeg_file(cfg.background.image_path, image, err)) {
            err = "--background: " + err;
            return false;
        }
        remover->painter().set_image(std::move(image.data), image.width, image.height);
    }

    const auto files = [](const fs::path& dir, const char* name) {
        return std::pair{(dir / (std::string(name) + ".ncnn.param")).string(), (dir / (std::string(name) + ".ncnn.bin")).string()};
    };
    const ofe::EmbeddedModelData* emb = cfg.models_dir.empty() ? ofe::find_embedded_model(ofe::kHumanSegModel) : nullptr;
    if (emb) {
        if (!remover->load_human_seg(*emb, cfg.use_vulkan, cfg.threads, err)) return false;
    } else {
        const auto [param, bin] = files(resolve_models_dir(), ofe::kHumanSegModel);
        if (!remover->load_human_seg(param, bin, cfg.use_vulkan, cfg.threads, err)) return false;
    }

    bool found = false;
    for (const fs::path& dir : {fs::path(cfg.models_dir), user_models_dir()}) {
        if (dir.empty() || !ofe::model_pair_exists(dir, ofe::kRvmModel)) continue;
        found = true;
        const auto [param, bin] = files(dir, ofe::kRvmModel);
        std::string rvm_err;
        if (remover->load_rvm(param, bin, cfg.use_vulkan, cfg.threads, rvm_err)) break;
        std::cerr << "Warning: " << rvm_err << "; using PP-HumanSeg\n";
    }
    if (!found && !cfg.quiet) {
        std::cout << "Tip: for cleaner edges in --remove-background, install Robust Video Matting (GPL-3.0):\n"
                     "     curl -fsSL https://raw.githubusercontent.com/worxbend/obs-smartcam/main/scripts/fetch-rvm.sh | bash\n";
    }
    out = std::move(remover);
    return true;
}

bool load_models(const ofe::AppConfig& cfg, const char* argv0,
                 LoadedModels& models, std::string& err) {
    std::string cached_models_dir;
    bool models_dir_resolved = false;
    auto resolve_models_dir = [&]() -> const std::string& {
        if (!models_dir_resolved) {
            cached_models_dir = ofe::find_models_dir(argv0, cfg.models_dir);
            models_dir_resolved = true;
        }
        return cached_models_dir;
    };
    // Loading a model can take seconds, so look for a stop request before each one.
    const auto run_step = [&](const auto& load) {
        if (stop_requested()) {
            err = "Interrupted";
            return false;
        }
        ScopedStopSignalMask sig_mask;
        return load();
    };

    const bool need_face = (cfg.video_output_enabled() && cfg.framing.enabled) || cfg.enable_emotion;
    if (need_face &&
        !run_step([&] { return load_face_model(cfg, resolve_models_dir, models.detector, err); })) {
        return false;
    }
    if (cfg.enable_emotion &&
        !run_step([&] { return load_emotion_model(cfg, resolve_models_dir, models.classifier, err); })) {
        return false;
    }
    models.reactions_active = cfg.enable_reactions;
    if (models.reactions_active &&
        !run_step([&] { return load_hand_models(cfg, resolve_models_dir, models, err); })) {
        return false;
    }
    if (cfg.remove_background && cfg.image_path.empty() &&
        !run_step([&] { return load_background_remover(cfg, resolve_models_dir, models.background_remover, err); })) {
        return false;
    }

    if (!cfg.video_output_enabled() && !cfg.enable_emotion && !models.reactions_active) {
        err = "No active modules remaining after model loading (hand gesture models unavailable)";
        return false;
    }
    return true;
}

void print_loaded_models(const LoadedModels& models) {
    std::cout << "Loaded models : ";
    bool printed_any = false;
    if (models.detector) {
        std::cout << models.detector->backend_label();
        printed_any = true;
    }
    if (models.classifier) {
        std::cout << (printed_any ? " + " : "") << models.classifier->backend_label();
        printed_any = true;
    }
    if (models.hand_detector) {
        std::cout << (printed_any ? " + " : "") << models.hand_detector->backend_label();
        printed_any = true;
    }
    if (models.background_remover) {
        std::cout << (printed_any ? " + " : "") << models.background_remover->backend_label();
        printed_any = true;
    }
    if (!printed_any) {
        std::cout << "none (camera passthrough)";
    }
    std::cout << "\n" << std::flush;
}

struct SingleImageFaceReport {
    const ofe::FaceBox& face;
    const ofe::FramingResult& framing;
    const ofe::EmotionPrediction* emotion = nullptr;
    double det_ms = 0.0;
    double emo_ms = 0.0;
};

void print_single_image_face_report(const ofe::AppConfig& cfg,
                                    const SingleImageFaceReport& report) {
    const auto& f = report.face;
    std::cout << std::fixed << std::setprecision(2)
              << "Face @ (" << static_cast<int>(f.x1) << " " << static_cast<int>(f.y1)
              << " " << static_cast<int>(f.x2) << " " << static_cast<int>(f.y2)
              << ") score=" << std::setprecision(4) << f.score;
    if (report.emotion != nullptr) {
        const int emo_idx = ofe::sanitize_emotion_index(report.emotion->top_index);
        std::cout << " | " << ofe::kEmotionNames[emo_idx] << " "
                  << ofe::kEmotionEmojis[emo_idx] << " (" << std::setprecision(1)
                  << (report.emotion->top_confidence * 100.0f) << "%)";
        if (report.emotion->has_va) {
            std::cout << std::setprecision(2)
                      << " V=" << report.emotion->valence << " A=" << report.emotion->arousal;
        }
    }

    if (cfg.enable_camera) {
        std::cout << std::setprecision(2)
                  << " | crop=(" << static_cast<int>(report.framing.crop_px.x) << ","
                  << static_cast<int>(report.framing.crop_px.y) << " "
                  << static_cast<int>(report.framing.crop_px.w) << "x"
                  << static_cast<int>(report.framing.crop_px.h) << " "
                  << report.framing.state.zoom << "x)";
    }

    std::cout << std::setprecision(2) << " | det=" << report.det_ms << "ms";
    if (report.emotion != nullptr) {
        std::cout << " emo=" << report.emo_ms << "ms total=" << (report.det_ms + report.emo_ms) << "ms";
    }
    std::cout << "\n";
}

bool run_single_image_face_and_emotion(const ofe::AppConfig& cfg,
                                       const ofe::FrameRGB& frame,
                                       const LoadedModels& models) {
    if (!models.detector) {
        return true;
    }
    if (stop_requested()) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto faces = models.detector->detect_rgb(
        frame.data.data(), frame.width, frame.height, cfg.face_conf);
    const auto t1 = std::chrono::steady_clock::now();
    if (stop_requested()) {
        return false;
    }

    ofe::AutoFrameConfig effective_framing = cfg.framing;
    effective_framing.enabled = cfg.enable_camera && cfg.framing.enabled;
    ofe::AutoFramer framer(effective_framing);
    const auto framing = framer.update(faces, frame.width, frame.height, 0);

    if (framing.tracked_face_index < 0 ||
        static_cast<size_t>(framing.tracked_face_index) >= faces.size()) {
        std::cout << "No face detected in " << cfg.image_path << "\n";
        return true;
    }

    const auto& face = faces[static_cast<size_t>(framing.tracked_face_index)];
    const double det_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double emo_ms = 0.0;
    ofe::EmotionPrediction pred{};
    if (models.classifier) {
        if (stop_requested()) {
            return false;
        }
        const ofe::PixelRoi roi = ofe::compute_emotion_roi(
            face, is_scrfd_detector(*models.detector), frame.width, frame.height);
        const auto t_emo0 = std::chrono::steady_clock::now();
        pred = models.classifier->predict_roi_rgb(
            frame.data.data(), frame.width, frame.height, roi.x1, roi.y1, roi.x2, roi.y2);
        const auto t_emo1 = std::chrono::steady_clock::now();
        emo_ms = std::chrono::duration<double, std::milli>(t_emo1 - t_emo0).count();
        if (stop_requested()) {
            return false;
        }
    }

    print_single_image_face_report(
        cfg,
        SingleImageFaceReport{face, framing, models.classifier ? &pred : nullptr, det_ms, emo_ms});
    return true;
}

void run_single_image_hands(const ofe::AppConfig& cfg,
                            const ofe::FrameRGB& frame,
                            const LoadedModels& models) {
    if (!models.hand_detector || stop_requested()) {
        return;
    }

    const auto th0 = std::chrono::steady_clock::now();
    const auto hands = models.hand_detector->detect_rgb(
        frame.data.data(), frame.width, frame.height, cfg.hand_conf, 2);
    const auto th1 = std::chrono::steady_clock::now();
    if (stop_requested()) {
        return;
    }

    const double hand_ms = std::chrono::duration<double, std::milli>(th1 - th0).count();
    std::cout << std::fixed << std::setprecision(2)
              << "Hands detected: " << hands.size()
              << " | candidate=" << ofe::reaction_id_str(ofe::detect_reaction_candidate(hands))
              << " | hand=" << hand_ms << "ms\n";
    for (size_t i = 0; i < hands.size(); ++i) {
        const auto& h = hands[i];
        std::cout << "  hand[" << i << "] palm=" << h.palm_score
                  << " score=" << h.landmark_score
                  << " pose=" << ofe::hand_pose_name(ofe::classify_hand_pose(h))
                  << " wrist=(" << h.points[0].x << "," << h.points[0].y << ")"
                  << " thumb=(" << h.points[4].x << "," << h.points[4].y << ")"
                  << " idx=(" << h.points[8].x << "," << h.points[8].y << ")"
                  << " mid=(" << h.points[12].x << "," << h.points[12].y << ")"
                  << " pnk=(" << h.points[20].x << "," << h.points[20].y << ")\n";
    }
}

int run_single_image(const ofe::AppConfig& cfg,
                     const ofe::FrameRGB& frame,
                     const LoadedModels& models) {
    if (!run_single_image_face_and_emotion(cfg, frame, models) || stop_requested()) {
        return 0;
    }
    run_single_image_hands(cfg, frame, models);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#ifdef __GLIBC__
    // By default glibc may give the models' working memory back to the kernel after every frame and fault it
    // in again on the next one. Both limits are needed: setting one turns off the automatic choice of the other.
    ::mallopt(M_MMAP_THRESHOLD, 16 * 1024 * 1024);
    ::mallopt(M_TRIM_THRESHOLD, 32 * 1024 * 1024);
#endif
    try {
        const char* const argv0 = (argc > 0 && argv != nullptr) ? argv[0] : nullptr;

        ofe::AppConfig cfg;
        std::string err;
        if (!ofe::parse_cli_args(argc, argv, cfg, err)) {
            std::cerr << "Error: " << err << "\n";
            return 2;
        }

        if (cfg.show_help) {
            ofe::print_cli_help(argv0);
            return 0;
        }
        if (cfg.show_version) {
            std::cout << "obs-smartcam " << SMARTCAM_VERSION;
            const size_t n_emb = ofe::embedded_model_count();
            if (n_emb > 0) {
                std::cout << " (self-contained, " << n_emb << " embedded models)";
            }
            std::cout << "\n";
            return 0;
        }
        if (cfg.list_devices) {
            ofe::print_devices(ofe::list_video_devices());
            return 0;
        }

        for (const std::string& note : ofe::apply_effective_limits(cfg)) {
            std::cerr << "Note: " << note << "\n";
        }

        ofe::install_signal_handlers();

        // Validate input (--image or live camera device) before loading neural network models.
        ofe::FrameRGB image_frame;
        std::string device_path;
        if (!cfg.image_path.empty()) {
            if (!ofe::load_jpeg_file(cfg.image_path, image_frame, err)) {
                if (stop_requested()) {
                    return 0;
                }
                std::cerr << "Error: " << err << "\n";
                return 1;
            }
        } else if (!cfg.replay_path.empty()) {
            device_path = cfg.replay_path;
        } else {
            if (!select_live_device(cfg, device_path, err)) {
                if (stop_requested()) {
                    return 0;
                }
                std::cerr << "Error: " << err << "\n";
                return 1;
            }
        }
        if (stop_requested()) {
            return 0;
        }

        LoadedModels models;
        if (!load_models(cfg, argv0, models, err)) {
            if (stop_requested()) {
                return 0;
            }
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        if (stop_requested()) {
            return 0;
        }
        print_loaded_models(models);

        if (!cfg.image_path.empty()) {
            return run_single_image(cfg, image_frame, models);
        }

        return ofe::run_live_session(cfg, device_path, models);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
