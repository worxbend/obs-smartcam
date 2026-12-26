#pragma once

#include "features/vision_types.hpp"
#include "vision/embedded_models.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ofe {

class HandDetector {
public:
    HandDetector();
    ~HandDetector();

    HandDetector(const HandDetector&) = delete;
    HandDetector& operator=(const HandDetector&) = delete;

    bool load(const std::string& palm_param, const std::string& palm_bin,
              const std::string& hand_param, const std::string& hand_bin,
              bool use_vulkan, int cpu_threads, std::string& err);

    // Load palm + hand landmark models from bounded embedded descriptors (no strnlen).
    bool load_from_memory(const EmbeddedModelData& palm_model,
                          const EmbeddedModelData& hand_model,
                          bool use_vulkan, int cpu_threads, std::string& err);

    // Load palm + hand landmark models from in-memory buffers (e.g. embedded .rodata models).
    // Preconditions:
    // - palm_param_mem and hand_param_mem must be NUL-terminated plain ncnn param text.
    // - palm_bin_mem and hand_bin_mem must remain valid for the entire lifetime of this
    //   HandDetector (ncnn references weights zero-copy in place; static storage is recommended)
    //   and must be at least 4-byte aligned ((reinterpret_cast<uintptr_t>(ptr) % 4) == 0).
    bool load_from_memory(const char* palm_param_mem, const unsigned char* palm_bin_mem, size_t palm_bin_size,
                          const char* hand_param_mem, const unsigned char* hand_bin_mem, size_t hand_bin_size,
                          bool use_vulkan, int cpu_threads, std::string& err);

    // On the GPU, detect from one thread at a time: if it keeps failing, the models move to the CPU.
    // Detect up to max_hands (default 2) and regress 21 landmarks per hand.
    std::vector<HandLandmarks> detect_rgb(const uint8_t* rgb, int width, int height,
                                          float palm_thres = 0.55f, int max_hands = 2) const;

    bool is_loaded() const { return loaded_; }
    std::string backend_label() const { return backend_label_; }

    // For tests: the next `runs` detections on the GPU fail.
    void fail_next_runs(int runs);

private:
    // `load` is kept to repeat it on the CPU.
    bool load_nets(const std::function<bool(std::string&)>& load, bool use_vulkan, int cpu_threads, std::string& err);
    void unload();
    bool probe_inference() const;
    // False if a model run failed; `results` then holds what was found anyway.
    bool find_hands(const uint8_t* rgb, int width, int height, float palm_thres, int max_hands,
                    std::vector<HandLandmarks>& results) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    std::string backend_label_;
};

} // namespace ofe
