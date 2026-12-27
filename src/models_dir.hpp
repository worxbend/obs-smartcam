#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace ofe {

// Whether `dir` has both files of this model.
bool model_pair_exists(const std::filesystem::path& dir, std::string_view stem);

// `cli_dir` if given, else the first directory with models next to the program, above it, or in the
// current directory.
std::string find_models_dir(
    const char* argv0,
    const std::string& cli_dir,
    const std::optional<std::filesystem::path>& exe_path_override = std::nullopt);

} // namespace ofe
