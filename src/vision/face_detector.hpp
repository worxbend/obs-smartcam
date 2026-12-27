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

class FaceDetector {
public:
    FaceDetector();
    ~FaceDetector();

    FaceDetector(const FaceDetector&) = delete;
    FaceDetector& operator=(const FaceDetector&) = delete;

    bool load(FaceModelKind kind, const std::string& param_path, const std::string& bin_path,
              bool use_vulkan, int cpu_threads, std::string& err, int target_size = 480);

    // Load model from a bounded embedded descriptor using param_size directly (no strnlen).
    bool load_from_memory(FaceModelKind kind, const EmbeddedModelData& model,
                          bool use_vulkan, int cpu_threads, std::string& err, int target_size = 480);

    // Load model from in-memory buffers (e.g. embedded .rodata models).
    // Preconditions:
    // - param_mem must be NUL-terminated plain ncnn param text.
    // - bin_mem must remain valid for the entire lifetime of this FaceDetector (ncnn
    //   references weights zero-copy in place; static storage is recommended) and must
    //   be at least 4-byte aligned ((reinterpret_cast<uintptr_t>(bin_mem) % 4) == 0).
    bool load_from_memory(FaceModelKind kind, const char* param_mem,
                          const unsigned char* bin_mem, size_t bin_size,
                          bool use_vulkan, int cpu_threads, std::string& err, int target_size = 480);

    // On the GPU, detect from one thread at a time: if it keeps failing, the model moves to the CPU.
    std::vector<FaceBox> detect_rgb(const uint8_t* rgb, int width, int height,
                                    float conf_thres = 0.45f, float nms_thres = 0.4f) const;

    bool is_loaded() const { return loaded_; }
    FaceModelKind kind() const { return kind_; }
    std::string model_name() const { return model_name_; }
    std::string backend_label() const { return backend_label_; }

    // For tests: the next `runs` model runs on the GPU fail.
    void fail_next_runs(int runs);

private:
    void prepare_metadata(FaceModelKind kind, int target_size);
    // Loads what prepare_metadata() described with `load`, which is kept to repeat it on the CPU.
    bool load_net(const std::function<bool(std::string&)>& load, bool use_vulkan, int cpu_threads, std::string& err);
    void unload();
    bool probe_inference() const;
    std::vector<FaceBox> detect_scrfd(const uint8_t* rgb, int width, int height,
                                      float conf_thres, float nms_thres) const;
    std::vector<FaceBox> detect_retinaface(const uint8_t* rgb, int width, int height,
                                           float conf_thres, float nms_thres) const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    FaceModelKind kind_ = FaceModelKind::Scrfd10gKps;
    int scrfd_target_size_ = 480;
    std::string model_name_;
    std::string backend_label_;
};

} // namespace ofe
