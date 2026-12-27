#include "model_loading.hpp"

#include "capture/frame_decode.hpp"
#include "models_dir.hpp"
#include "vision/embedded_models.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>

namespace ofe {
namespace {

// Looks for the directory once, and only when a model is not embedded.
class ModelsDir {
public:
    ModelsDir(const char* argv0, const std::string& cli_dir) : argv0_(argv0), cli_dir_(cli_dir) {}

    const std::string& path() {
        if (!path_) path_ = find_models_dir(argv0_, cli_dir_);
        return *path_;
    }

private:
    const char* argv0_;
    const std::string& cli_dir_;
    std::optional<std::string> path_;
};

bool load_face_model(const AppConfig& cfg, ModelsDir& lookup,
                     std::unique_ptr<FaceDetector>& detector, std::string& err) {
    namespace fs = std::filesystem;
    auto local_detector = std::make_unique<FaceDetector>();
    FaceModelKind active_kind = cfg.face_model_kind;
    std::string active_name = cfg.face_model;

    const EmbeddedModelData* emb =
        cfg.models_dir.empty() ? find_embedded_model(active_name) : nullptr;
    if (emb) {
        if (!local_detector->load_from_memory(active_kind, *emb,
                                              cfg.use_vulkan, cfg.threads, err, cfg.face_input_size)) {
            return false;
        }
        detector = std::move(local_detector);
        return true;
    }

    const std::string& models_dir = lookup.path();
    const fs::path dir(models_dir);
    if (!model_pair_exists(dir, active_name) &&
        active_kind != FaceModelKind::RetinaFace320 &&
        model_pair_exists(dir, face_model_name(FaceModelKind::RetinaFace320))) {
        active_kind = FaceModelKind::RetinaFace320;
        active_name = face_model_name(active_kind);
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

bool load_emotion_model(const AppConfig& cfg, ModelsDir& lookup,
                        std::unique_ptr<EmotionClassifier>& classifier, std::string& err) {
    namespace fs = std::filesystem;
    auto local_classifier = std::make_unique<EmotionClassifier>();
    const EmbeddedModelData* emb =
        cfg.models_dir.empty() ? find_embedded_model(cfg.emotion_model) : nullptr;
    if (emb) {
        if (!local_classifier->load_from_memory(cfg.emotion_model_kind, *emb,
                                                cfg.use_vulkan, cfg.threads, err)) {
            return false;
        }
        classifier = std::move(local_classifier);
        return true;
    }
    const std::string& models_dir = lookup.path();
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

bool load_hand_models(const AppConfig& cfg, ModelsDir& lookup,
                      LoadedModels& models, std::string& err) {
    namespace fs = std::filesystem;
    const bool use_embedded = cfg.models_dir.empty();
    const EmbeddedModelData* palm_emb = use_embedded ? find_embedded_model("palm_full") : nullptr;
    const EmbeddedModelData* hand_emb = use_embedded ? find_embedded_model("hand_full") : nullptr;
    if (palm_emb && hand_emb) {
        auto local_hand = std::make_unique<HandDetector>();
        if (!local_hand->load_from_memory(*palm_emb, *hand_emb, cfg.use_vulkan, cfg.threads, err)) {
            return false;
        }
        models.hand_detector = std::move(local_hand);
        return true;
    }

    const std::string& models_dir = lookup.path();
    const fs::path dir(models_dir);
    if (model_pair_exists(dir, "palm_full") && model_pair_exists(dir, "hand_full")) {
        auto local_hand = std::make_unique<HandDetector>();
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

bool load_background_remover(const AppConfig& cfg, ModelsDir& lookup,
                             std::unique_ptr<BackgroundRemover>& out, std::string& err) {
    namespace fs = std::filesystem;
    auto remover = std::make_unique<BackgroundRemover>(cfg.background);
    if (cfg.background.kind == BackgroundKind::Image) {
        FrameRGB image;
        if (!load_jpeg_file(cfg.background.image_path, image, err)) {
            err = "--background: " + err;
            return false;
        }
        remover->painter().set_image(std::move(image.data), image.width, image.height);
    }

    const auto files = [](const fs::path& dir, const char* name) {
        return std::pair{(dir / (std::string(name) + ".ncnn.param")).string(), (dir / (std::string(name) + ".ncnn.bin")).string()};
    };
    const EmbeddedModelData* emb = cfg.models_dir.empty() ? find_embedded_model(kHumanSegModel) : nullptr;
    if (emb) {
        if (!remover->load_human_seg(*emb, cfg.use_vulkan, cfg.threads, err)) return false;
    } else {
        const auto [param, bin] = files(lookup.path(), kHumanSegModel);
        if (!remover->load_human_seg(param, bin, cfg.use_vulkan, cfg.threads, err)) return false;
    }

    bool found = false;
    for (const fs::path& dir : {fs::path(cfg.models_dir), user_models_dir()}) {
        if (dir.empty() || !model_pair_exists(dir, kRvmModel)) continue;
        found = true;
        const auto [param, bin] = files(dir, kRvmModel);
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

} // namespace

bool load_models(const AppConfig& cfg, const char* argv0,
                 LoadedModels& models, std::string& err) {
    ModelsDir models_dir(argv0, cfg.models_dir);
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
        !run_step([&] { return load_face_model(cfg, models_dir, models.detector, err); })) {
        return false;
    }
    if (cfg.enable_emotion &&
        !run_step([&] { return load_emotion_model(cfg, models_dir, models.classifier, err); })) {
        return false;
    }
    models.reactions_active = cfg.enable_reactions;
    if (models.reactions_active &&
        !run_step([&] { return load_hand_models(cfg, models_dir, models, err); })) {
        return false;
    }
    if (cfg.remove_background && cfg.image_path.empty() &&
        !run_step([&] { return load_background_remover(cfg, models_dir, models.background_remover, err); })) {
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

} // namespace ofe
