#pragma once

#include "app_config.hpp"
#include "app_runtime.hpp"
#include "features/frame.hpp"
#include "features/vision_types.hpp"

namespace ofe {

inline int sanitize_emotion_index(int index) {
    return (index >= 0 && index < kNumEmotions) ? index : kNeutralEmotionIndex;
}

// --image: prints what the models find in one picture; returns the process exit code.
int run_single_image(const AppConfig& cfg, const FrameRGB& frame, const LoadedModels& models);

} // namespace ofe
