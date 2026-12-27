#pragma once

#include "features/background.hpp"
#include "vision/embedded_models.hpp"
#include "vision/gpu_failover.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace ncnn {
class Net;
}

namespace ofe {

// The optional, better model. It is not shipped because its license is GPL-3.0; see scripts/fetch-rvm.sh.
inline constexpr const char* kRvmModel = "rvm_mobilenetv3";
inline constexpr const char* kHumanSegModel = "pphumanseg"; // shipped

// Finds the person in RGB24 frames and replaces everything else. Uses Robust Video Matting, which
// remembers earlier frames, when it is loaded, and otherwise (or if it fails) PP-HumanSeg. If neither
// works, only the new background is shown, never the real one. A model that keeps failing on the GPU
// is given up (Robust Video Matting) or moved to the CPU (PP-HumanSeg). Use from one thread at a time.
class BackgroundRemover {
public:
    explicit BackgroundRemover(BackgroundStyle style);
    ~BackgroundRemover();

    BackgroundRemover(const BackgroundRemover&) = delete;
    BackgroundRemover& operator=(const BackgroundRemover&) = delete;

    bool load_human_seg(const std::string& param_path, const std::string& bin_path, bool use_vulkan, int cpu_threads, std::string& err);
    // `model` must stay valid as long as this object.
    bool load_human_seg(const EmbeddedModelData& model, bool use_vulkan, int cpu_threads, std::string& err);
    bool load_rvm(const std::string& param_path, const std::string& bin_path, bool use_vulkan, int cpu_threads, std::string& err);

    BackgroundPainter& painter() { return painter_; }

    // `src` and `dst` hold width * height * 3 bytes and must not overlap.
    void apply(const uint8_t* src, int width, int height, uint8_t* dst);

    // The person in this frame; false if no model could tell.
    bool find_person(const uint8_t* src, int width, int height, PersonMask& mask);

    std::string backend_label() const;

    // Failed frames in a row before a model is given up or moved to the CPU.
    static constexpr int kMaxFailures = GpuFailover::kMaxFailures;

private:
    // The next `runs` model runs fail, like after a GPU error. For tests, see tests/model_faults.hpp.
    friend struct ModelFaults;
    void fail_next_runs(int runs) { fail_runs_ = runs; }

    struct HumanSeg;
    struct Rvm;
    std::unique_ptr<HumanSeg> human_seg_;
    std::unique_ptr<Rvm> rvm_;
    BackgroundPainter painter_;
    PersonMask mask_;
    int rvm_failures_ = 0; // in a row
    GpuFailover human_seg_failover_;
    std::chrono::steady_clock::time_point last_failure_{};
    int fail_runs_ = 0;

    using LoadNet = std::function<bool(ncnn::Net& net, std::string& err)>;
    // `load` is kept to repeat it on the CPU.
    bool load_human_seg_net(const LoadNet& load, bool use_vulkan, int cpu_threads, std::string& err);
    template <typename Model>
    bool run(Model& model, const uint8_t* src, int width, int height, PersonMask& mask);
};

} // namespace ofe
