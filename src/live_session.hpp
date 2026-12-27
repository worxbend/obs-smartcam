#pragma once

#include "app_config.hpp"
#include "app_runtime.hpp"

#include <string>

namespace ofe {

// Runs until a stop signal, --max-frames, or a fatal capture error; returns the process exit code.
int run_live_session(const AppConfig& cfg,
                     const std::string& device_path,
                     const LoadedModels& models);

} // namespace ofe
