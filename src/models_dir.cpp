#include "models_dir.hpp"

#include "features/vision_types.hpp"

#include <system_error>
#include <vector>

namespace ofe {
namespace {

bool regular_file_exists(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && !ec;
}

} // namespace

bool model_pair_exists(const std::filesystem::path& dir, std::string_view stem) {
    const std::string base(stem);
    return regular_file_exists(dir / (base + ".ncnn.param")) &&
           regular_file_exists(dir / (base + ".ncnn.bin"));
}

namespace {

bool has_any_model_pair(const std::filesystem::path& dir) {
    return model_pair_exists(dir, face_model_name(FaceModelKind::Scrfd10gKps)) ||
           model_pair_exists(dir, face_model_name(FaceModelKind::Scrfd2_5gKps)) ||
           model_pair_exists(dir, face_model_name(FaceModelKind::RetinaFace320)) ||
           (model_pair_exists(dir, "palm_full") && model_pair_exists(dir, "hand_full")) ||
           model_pair_exists(dir, emotion_model_name(EmotionModelKind::EnetB0BestVgaf)) ||
           model_pair_exists(dir, emotion_model_name(EmotionModelKind::MbfVaMtl));
}

} // namespace

std::string find_models_dir(
    const char* argv0,
    const std::string& cli_dir,
    const std::optional<std::filesystem::path>& exe_path_override) {
    namespace fs = std::filesystem;
    if (!cli_dir.empty()) {
        return cli_dir;
    }

    std::vector<fs::path> candidates;
    bool have_exe = false;
    fs::path exe;
    if (exe_path_override.has_value()) {
        if (!exe_path_override->empty()) {
            exe = *exe_path_override;
            have_exe = true;
        }
    } else {
        std::error_code ec;
        exe = fs::canonical("/proc/self/exe", ec);
        have_exe = !ec && !exe.empty();
    }

    if (have_exe) {
        candidates.push_back(exe.parent_path() / "models");
        candidates.push_back(exe.parent_path().parent_path() / "models");
    } else if (argv0 != nullptr && argv0[0] != '\0') {
        candidates.push_back(fs::path(argv0).parent_path() / "models");
    }
    candidates.emplace_back("models");

    for (const auto& candidate : candidates) {
        if (has_any_model_pair(candidate)) {
            return candidate.string();
        }
    }
    return "models";
}

} // namespace ofe
