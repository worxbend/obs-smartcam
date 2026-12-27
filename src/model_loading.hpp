#pragma once

#include "app_config.hpp"
#include "app_runtime.hpp"

#include <string>

namespace ofe {

// Loads the models `cfg` needs: the embedded ones, or those of --models-dir. A stop request fails too.
bool load_models(const AppConfig& cfg, const char* argv0, LoadedModels& models, std::string& err);

void print_loaded_models(const LoadedModels& models);

} // namespace ofe
