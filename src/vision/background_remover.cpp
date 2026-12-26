#include "vision/background_remover.hpp"

#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace ofe {
namespace {

ncnn::Mat to_input(const uint8_t* rgb, int width, int height, int in_w, int in_h, float mean, float scale) {
    ncnn::Mat in = ncnn_from_pixels_resize_c3(rgb, ncnn::Mat::PIXEL_RGB, width, height, in_w, in_h);
    if (in.empty()) return in;
    const float means[3] = {mean, mean, mean}, scales[3] = {scale, scale, scale};
    in.substract_mean_normalize(means, scales);
    return in;
}

bool to_float(ncnn::Mat& m) {
    if (!m.empty() && m.elembits() == 16) {
        ncnn::Mat wide;
        ncnn::cast_float16_to_float32(m, wide);
        m = wide;
    }
    return is_unpacked_fp32_mat(m);
}

using Clock = std::chrono::steady_clock;

// Nobody watched, or the camera was gone: what the model remembers may be another scene.
bool paused_since(Clock::time_point last_run) { return Clock::now() - last_run > std::chrono::seconds(1); }

uint8_t to_byte(float v) { return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); }

} // namespace

// PP-HumanSeg looks at every frame on its own, so its mask is smoothed over time here.
struct BackgroundRemover::HumanSeg {
    static constexpr int kSize = 192;
    ncnn::Net net;
    std::vector<float> smooth;
    Clock::time_point last_run{}; // when it ended, so that slow inference is no pause

    bool run(const uint8_t* rgb, int width, int height, PersonMask& mask) {
        if (paused_since(last_run)) smooth.clear();
        const ncnn::Mat in = to_input(rgb, width, height, kSize, kSize, 127.5f, 1.0f / 127.5f);
        ncnn::Mat out;
        const NcnnOutputSlot slot{"out0", &out, true};
        if (in.empty() || !extract_ncnn_outputs(net, "in0", in, &slot, 1) || !to_float(out)) return false;
        if (out.w != kSize || out.h != kSize || out.c != 2) return false;
        const size_t count = static_cast<size_t>(kSize) * kSize;
        const bool first = smooth.size() != count;
        smooth.resize(count);
        mask.width = mask.height = kSize;
        mask.data.resize(count);
        const float* other = out.channel(0);
        const float* person = out.channel(1);
        for (size_t i = 0; i < count; ++i) {
            const float margin = other[i] - person[i];
            if (!std::isfinite(margin)) { // checked here, because an infinite margin gives a valid-looking 0 or 1
                smooth.clear();
                return false;
            }
            const float p = 1.0f / (1.0f + std::exp(margin));
            // Follow real movement at once, but not small changes.
            const float change = std::abs(p - smooth[i]);
            smooth[i] = first ? p : smooth[i] + (p - smooth[i]) * std::min(1.0f, 0.3f + 1.4f * change);
            const float edge = std::clamp((smooth[i] - 0.2f) / 0.6f, 0.0f, 1.0f); // tighter outline
            mask.data[i] = to_byte(edge * edge * (3.0f - 2.0f * edge));
        }
        // The model is unsure about the lowest rows, which would show as a line across the body.
        for (int y = kSize - 3; y < kSize; ++y) {
            std::copy_n(&mask.data[static_cast<size_t>(kSize - 4) * kSize], kSize, &mask.data[static_cast<size_t>(y) * kSize]);
        }
        last_run = Clock::now();
        return true;
    }
};

// Robust Video Matting. The converted model has a fixed 640x360 input, so other shapes get black bars.
struct BackgroundRemover::Rvm {
    static constexpr int kW = 640, kH = 360;
    static constexpr size_t kStates = 4;
    static constexpr std::array<const char*, kStates> kStateIn{"in1", "in2", "in3", "in4"};
    static constexpr std::array<const char*, kStates> kStateOut{"out2", "out3", "out4", "out5"};
    static constexpr std::array<std::array<int, 3>, kStates> kStateShape{{{160, 90, 16}, {80, 45, 20}, {40, 23, 40}, {20, 12, 64}}};

    ncnn::Net net;
    int width = 0, height = 0;
    bool remembers = false; // the states below hold the previous frame
    Clock::time_point last_run{}; // when it ended
    std::array<ncnn::Mat, kStates> cpu_states;
#if NCNN_VULKAN
    std::unique_ptr<VkAllocatorsGuard> allocs; // must outlive the states
    std::array<ncnn::VkMat, kStates> gpu_states;
#endif

    void forget() {
        remembers = false;
        for (ncnn::Mat& s : cpu_states) s.release();
#if NCNN_VULKAN
        for (ncnn::VkMat& s : gpu_states) s.release();
#endif
    }

    void clear() {
        forget();
#if NCNN_VULKAN
        allocs.reset();
#endif
    }

    ~Rvm() { clear(); }

    static ncnn::Mat blank(size_t i) {
        ncnn::Mat m(kStateShape[i][0], kStateShape[i][1], kStateShape[i][2]);
        if (!m.empty()) m.fill(0.0f);
        return m;
    }

    bool infer(const ncnn::Mat& in, ncnn::Mat& alpha) {
#if NCNN_VULKAN
        if (net.opt.use_vulkan_compute && net.vulkan_device() != nullptr) {
            if (!allocs) allocs = std::make_unique<VkAllocatorsGuard>(net.vulkan_device());
            if (!allocs->blob || !allocs->staging) return false;
            ncnn::Extractor ex = net.create_extractor();
            ex.set_blob_vkallocator(allocs->blob);
            ex.set_workspace_vkallocator(allocs->blob);
            ex.set_staging_vkallocator(allocs->staging);
            if (ex.input("in0", in) != 0) return false;
            for (size_t i = 0; i < kStates; ++i) { // the states never leave the GPU
                if ((remembers ? ex.input(kStateIn[i], gpu_states[i]) : ex.input(kStateIn[i], blank(i))) != 0) return false;
            }
            ncnn::VkCompute cmd(net.vulkan_device());
            ncnn::VkMat gpu_alpha;
            std::array<ncnn::VkMat, kStates> next;
            if (ex.extract("out1", gpu_alpha, cmd) != 0) return false;
            for (size_t i = 0; i < kStates; ++i) {
                if (ex.extract(kStateOut[i], next[i], cmd) != 0 || next[i].empty()) return false;
            }
            ncnn::Option opt = net.opt;
            opt.blob_vkallocator = allocs->blob;
            opt.workspace_vkallocator = allocs->blob;
            opt.staging_vkallocator = allocs->staging;
            opt.use_packing_layout = false;
            cmd.record_download(gpu_alpha, alpha, opt);
            if (cmd.submit_and_wait() != 0) return false;
            gpu_states = next;
            remembers = true;
            return true;
        }
#endif
        ncnn::Extractor ex = net.create_extractor();
        if (ex.input("in0", in) != 0) return false;
        for (size_t i = 0; i < kStates; ++i) {
            if (ex.input(kStateIn[i], remembers ? cpu_states[i] : blank(i)) != 0) return false;
        }
        std::array<ncnn::Mat, kStates> next;
        if (ex.extract("out1", alpha) != 0) return false;
        for (size_t i = 0; i < kStates; ++i) {
            if (ex.extract(kStateOut[i], next[i]) != 0 || next[i].empty()) return false;
        }
        cpu_states = next;
        remembers = true;
        return true;
    }

    bool run(const uint8_t* rgb, int w, int h, PersonMask& mask) {
        if (w != width || h != height || paused_since(last_run)) forget();
        width = w;
        height = h;
        const double scale = std::min(static_cast<double>(kW) / w, static_cast<double>(kH) / h);
        const int fit_w = std::clamp(static_cast<int>(std::lround(w * scale)), 1, kW);
        const int fit_h = std::clamp(static_cast<int>(std::lround(h * scale)), 1, kH);
        const int left = (kW - fit_w) / 2, top = (kH - fit_h) / 2;
        ncnn::Mat in = to_input(rgb, w, h, fit_w, fit_h, 0.0f, 1.0f / 255.0f);
        in = ncnn_pad_constant(in, top, kH - fit_h - top, left, kW - fit_w - left, 0.0f, net);
        ncnn::Mat alpha;
        if (in.empty() || !infer(in, alpha) || !to_float(alpha) || alpha.w != kW || alpha.h != kH || alpha.c != 1) {
            forget();
            return false;
        }
        mask.width = fit_w;
        mask.height = fit_h;
        mask.data.resize(static_cast<size_t>(fit_w) * static_cast<size_t>(fit_h));
        uint8_t* out = mask.data.data();
        for (int y = 0; y < fit_h; ++y) {
            const float* row = alpha.channel(0).row(top + y) + left;
            bool finite = true; // no early exit, so that the compiler can vectorize the loop
            for (int x = 0; x < fit_w; ++x) finite &= std::abs(row[x]) <= std::numeric_limits<float>::max();
            if (!finite) {
                forget();
                return false;
            }
            for (int x = 0; x < fit_w; ++x) out[x] = to_byte(row[x]);
            out += fit_w;
        }
        last_run = Clock::now();
        return true;
    }
};

namespace {

// Loads a net and tries it on a grey picture; falls back to the CPU if the GPU does not work.
template <typename Model, typename LoadFn, typename ResetFn>
bool load_and_probe(Model& model, const char* name, bool use_vulkan, int cpu_threads, LoadFn&& load, ResetFn&& reset, std::string& err) {
    const std::vector<uint8_t> grey(64 * 36 * 3, 127);
    const bool ok = load_ncnn_net_with_probe(
        model.net, {"Background removal", name, use_vulkan, cpu_threads},
        [&](std::string& attempt_err) {
            reset();
            return load(attempt_err);
        },
        [&] {
            PersonMask mask;
            const bool worked = model.run(grey.data(), 64, 36, mask);
            reset();
            return worked;
        },
        err);
    return ok;
}

} // namespace

BackgroundRemover::BackgroundRemover(BackgroundStyle style) : painter_(std::move(style)) {}
BackgroundRemover::~BackgroundRemover() = default;

bool BackgroundRemover::load_human_seg(const std::string& param_path, const std::string& bin_path, bool use_vulkan, int cpu_threads, std::string& err) {
    auto model = std::make_unique<HumanSeg>();
    if (!load_and_probe(*model, kHumanSegModel, use_vulkan, cpu_threads,
                        [&](std::string& e) { return load_ncnn_net_files(model->net, param_path, bin_path, "background removal", e); },
                        [&] { model->smooth.clear(); }, err)) {
        return false;
    }
    human_seg_ = std::move(model);
    human_seg_failover_.reset(nullptr);
    if (human_seg_->net.opt.use_vulkan_compute) {
        human_seg_failover_.reset([this, param_path, bin_path, cpu_threads](std::string& e) { return load_human_seg(param_path, bin_path, false, cpu_threads, e); });
    }
    return true;
}

bool BackgroundRemover::load_human_seg(const EmbeddedModelData& data, bool use_vulkan, int cpu_threads, std::string& err) {
    if (!validate_ncnn_embedded_model(data, "background removal", err)) return false;
    auto model = std::make_unique<HumanSeg>();
    if (!load_and_probe(*model, kHumanSegModel, use_vulkan, cpu_threads,
                        [&](std::string& e) {
                            return load_ncnn_net_memory(model->net, reinterpret_cast<const char*>(data.param_data), data.param_size,
                                                        data.bin_data, data.bin_size, "background removal", e);
                        },
                        [&] { model->smooth.clear(); }, err)) {
        return false;
    }
    human_seg_ = std::move(model);
    human_seg_failover_.reset(nullptr);
    if (human_seg_->net.opt.use_vulkan_compute) {
        human_seg_failover_.reset([this, data, cpu_threads](std::string& e) { return load_human_seg(data, false, cpu_threads, e); });
    }
    return true;
}

bool BackgroundRemover::load_rvm(const std::string& param_path, const std::string& bin_path, bool use_vulkan, int cpu_threads, std::string& err) {
    auto model = std::make_unique<Rvm>();
    if (!load_and_probe(*model, kRvmModel, use_vulkan, cpu_threads,
                        [&](std::string& e) { return load_ncnn_net_files(model->net, param_path, bin_path, "background removal", e); },
                        [&] { model->clear(); }, err)) {
        return false;
    }
    rvm_ = std::move(model);
    return true;
}

template <typename Model>
bool BackgroundRemover::run(Model& model, const uint8_t* src, int width, int height, PersonMask& mask) {
    if (fail_runs_ > 0) {
        --fail_runs_;
        return false;
    }
    return model.run(src, width, height, mask);
}

bool BackgroundRemover::find_person(const uint8_t* src, int width, int height, PersonMask& mask) {
    if (!src || !is_valid_rgb24_dims(width, height)) return false;
    if (rvm_) {
        if (run(*rvm_, src, width, height, mask)) {
            rvm_failures_ = 0;
            return true;
        }
        if (++rvm_failures_ >= kMaxFailures) {
            std::fprintf(stderr, "\nWarning: Robust Video Matting failed; %s\n", human_seg_ ? "continuing with PP-HumanSeg" : "no other model is loaded");
            rvm_.reset();
        }
    }
    return human_seg_ && human_seg_failover_.run("background removal", [&] { return run(*human_seg_, src, width, height, mask); });
}

void BackgroundRemover::apply(const uint8_t* src, int width, int height, uint8_t* dst) {
    if (find_person(src, width, height, mask_)) {
        painter_.paint(src, width, height, mask_, dst);
        return;
    }
    const auto now = Clock::now();
    if (now - last_failure_ > std::chrono::seconds(10)) { // say it once, not for every frame
        std::fprintf(stderr, "\nWarning: background removal failed; showing only the background to keep your room private\n");
    }
    last_failure_ = now;
    painter_.paint_empty(width, height, dst);
}

std::string BackgroundRemover::backend_label() const {
    if (rvm_) return format_ncnn_backend_label("Robust Video Matting", rvm_->net);
    if (human_seg_) return format_ncnn_backend_label("PP-HumanSeg", human_seg_->net);
    return "none";
}

} // namespace ofe
