#pragma once

#include "features/vision_types.hpp"
#include "vision/embedded_models.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace ofe {

class EmotionClassifier {
public:
    EmotionClassifier();
    ~EmotionClassifier();

    EmotionClassifier(const EmotionClassifier&) = delete;
    EmotionClassifier& operator=(const EmotionClassifier&) = delete;

    bool load(EmotionModelKind kind, const std::string& param_path, const std::string& bin_path,
              bool use_vulkan, int cpu_threads, std::string& err);

    // Load emotion model from a bounded embedded descriptor using param_size directly (no strnlen).
    bool load_from_memory(EmotionModelKind kind, const EmbeddedModelData& model,
                          bool use_vulkan, int cpu_threads, std::string& err);

    // Load emotion model from in-memory buffers (e.g. embedded .rodata models).
    // Preconditions:
    // - param_mem must be NUL-terminated plain ncnn param text.
    // - bin_mem must remain valid for the entire lifetime of this EmotionClassifier (ncnn
    //   references weights zero-copy in place; static storage is recommended) and must
    //   be at least 4-byte aligned ((reinterpret_cast<uintptr_t>(bin_mem) % 4) == 0).
    bool load_from_memory(EmotionModelKind kind, const char* param_mem,
                          const unsigned char* bin_mem, size_t bin_size,
                          bool use_vulkan, int cpu_threads, std::string& err);

    // Classify a cropped face region inside an RGB24 frame. If it fails, top_confidence is 0.
    // On the GPU, call from one thread at a time: if it keeps failing, the model moves to the CPU.
    EmotionPrediction predict_roi_rgb(const uint8_t* rgb, int frame_w, int frame_h,
                                      int x1, int y1, int x2, int y2) const;

    bool is_loaded() const { return loaded_; }
    std::string model_name() const { return model_name_; }
    std::string backend_label() const { return backend_label_; }

    // For tests: the next `runs` model runs on the GPU fail.
    void fail_next_runs(int runs);

private:
    void prepare_metadata(EmotionModelKind kind);
    // Loads what prepare_metadata() described with `load`, which is kept to repeat it on the CPU.
    bool load_net(const std::function<bool(std::string&)>& load, bool use_vulkan, int cpu_threads, std::string& err);
    void unload();
    bool probe_inference() const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    EmotionModelKind kind_ = EmotionModelKind::MbfVaMtl;
    int input_size_ = 112;
    std::string model_name_;
    std::string backend_label_;
};

} // namespace ofe
