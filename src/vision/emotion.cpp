#include "vision/emotion.hpp"
#include "vision/gpu_failover.hpp"
#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <cmath>
#include "net.h"

namespace ofe {

struct EmotionClassifier::Impl {
    ncnn::Net net;
    GpuFailover failover;
    float mean[3] = {127.5f, 127.5f, 127.5f};
    float norm[3] = {1.0f / 127.5f, 1.0f / 127.5f, 1.0f / 127.5f};
};

EmotionClassifier::EmotionClassifier() : impl_(std::make_unique<Impl>()) {}
EmotionClassifier::~EmotionClassifier() = default;

void EmotionClassifier::prepare_metadata(EmotionModelKind kind) {
    kind_ = kind;
    if (kind == EmotionModelKind::MbfVaMtl) {
        input_size_ = 112;
        model_name_ = "mbf_va_mtl";
        for (int i = 0; i < 3; ++i) {
            impl_->mean[i] = 127.5f;
            impl_->norm[i] = 1.0f / 127.5f;
        }
    } else {
        input_size_ = 224;
        model_name_ = "enet_b0_8_best_vgaf";
        impl_->mean[0] = 0.485f * 255.0f;
        impl_->mean[1] = 0.456f * 255.0f;
        impl_->mean[2] = 0.406f * 255.0f;
        impl_->norm[0] = 1.0f / (0.229f * 255.0f);
        impl_->norm[1] = 1.0f / (0.224f * 255.0f);
        impl_->norm[2] = 1.0f / (0.225f * 255.0f);
    }
}

bool EmotionClassifier::probe_inference() const {
    ncnn::Mat in(input_size_, input_size_, 3);
    if (in.empty()) return false;
    in.fill(0.0f);

    ncnn::Mat out;
    const NcnnOutputSlot slot{"out0", &out, true};
    if (!extract_ncnn_outputs(impl_->net, "in0", in, &slot, 1)) {
        return false;
    }
    const size_t elems = ncnn_flat_fp32_elements(out);
    if (elems < static_cast<size_t>(kNumEmotions)) {
        return false;
    }
    const float* raw = static_cast<const float*>(out.data);
    for (size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(raw[i])) {
            return false;
        }
    }
    return true;
}

void EmotionClassifier::unload() {
    impl_->net.clear();
    impl_->failover.reset(nullptr);
    loaded_ = false;
    model_name_.clear();
    backend_label_.clear();
}

bool EmotionClassifier::load_net(const std::function<bool(std::string&)>& load, bool use_vulkan, int cpu_threads, std::string& err) {
    err.clear();
    if (!load_ncnn_net_with_probe(impl_->net, {"Emotion classifier", model_name_, use_vulkan, cpu_threads},
                                  load, [this] { return probe_inference(); }, err)) {
        unload();
        return false;
    }
    loaded_ = true;
    backend_label_ = format_ncnn_backend_label(model_name_, impl_->net);
    impl_->failover.reset(nullptr);
    if (impl_->net.opt.use_vulkan_compute) {
        impl_->failover.reset([this, load, cpu_threads](std::string& e) { return load_net(load, false, cpu_threads, e); });
    }
    return true;
}

void EmotionClassifier::fail_next_runs(int runs) { impl_->failover.fail_next_runs(runs); }

bool EmotionClassifier::load(EmotionModelKind kind, const std::string& param_path,
                             const std::string& bin_path, bool use_vulkan,
                             int cpu_threads, std::string& err) {
    prepare_metadata(kind);
    return load_net([this, param_path, bin_path](std::string& attempt_err) {
        return load_ncnn_net_files(impl_->net, param_path, bin_path, "emotion", attempt_err);
    }, use_vulkan, cpu_threads, err);
}

bool EmotionClassifier::load_from_memory(EmotionModelKind kind, const EmbeddedModelData& model,
                                         bool use_vulkan, int cpu_threads, std::string& err) {
    unload();
    if (!validate_ncnn_embedded_model(model, "emotion", err)) {
        return false;
    }
    prepare_metadata(kind);
    // The weights stay with the caller, but the param text is needed only while loading: keep a copy.
    const std::string param(reinterpret_cast<const char*>(model.param_data), model.param_size);
    return load_net([this, param, bin = model.bin_data, bin_size = model.bin_size](std::string& attempt_err) {
        return load_ncnn_net_memory(impl_->net, param.data(), param.size(), bin, bin_size, model_name_.c_str(), attempt_err);
    }, use_vulkan, cpu_threads, err);
}

bool EmotionClassifier::load_from_memory(EmotionModelKind kind, const char* param_mem,
                                         const unsigned char* bin_mem, size_t bin_size,
                                         bool use_vulkan, int cpu_threads, std::string& err) {
    size_t param_len = 0;
    if (!validate_ncnn_memory_buffers(param_mem, bin_mem, bin_size, param_len, "emotion", err)) {
        unload();
        return false;
    }

    const EmbeddedModelData model{
        nullptr,
        reinterpret_cast<const unsigned char*>(param_mem),
        param_len,
        bin_mem,
        bin_size,
    };
    return load_from_memory(kind, model, use_vulkan, cpu_threads, err);
}

EmotionPrediction EmotionClassifier::predict_roi_rgb(const uint8_t* rgb, int frame_w, int frame_h,
                                                     int x1, int y1, int x2, int y2) const {
    EmotionPrediction pred;
    if (!loaded_ || !rgb || !is_valid_rgb24_dims(frame_w, frame_h)) {
        return pred;
    }

    x1 = std::clamp(x1, 0, frame_w - 1);
    y1 = std::clamp(y1, 0, frame_h - 1);
    x2 = std::clamp(x2, x1 + 1, frame_w);
    y2 = std::clamp(y2, y1 + 1, frame_h);
    const int roi_w = x2 - x1;
    const int roi_h = y2 - y1;

    ncnn::Mat in = ncnn_from_pixels_roi_resize_c3(
        rgb, ncnn::Mat::PIXEL_RGB, frame_w, frame_h,
        x1, y1, roi_w, roi_h, input_size_, input_size_);
    if (in.empty()) {
        return pred;
    }
    in.substract_mean_normalize(impl_->mean, impl_->norm);

    ncnn::Mat out;
    const NcnnOutputSlot slot{"out0", &out, true};
    if (!impl_->failover.run("emotion detection", [&] { return extract_ncnn_outputs(impl_->net, "in0", in, &slot, 1); })) {
        return pred;
    }

    const size_t out_elems = ncnn_flat_fp32_elements(out);
    if (out_elems < static_cast<size_t>(kNumEmotions)) {
        return pred;
    }

    const float* raw = out;
    for (int i = 0; i < kNumEmotions; ++i) {
        if (!std::isfinite(raw[i])) {
            return EmotionPrediction{};
        }
    }

    float max_logit = raw[0];
    for (int i = 0; i < kNumEmotions; ++i) {
        pred.logits[i] = raw[i];
        max_logit = std::max(max_logit, raw[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < kNumEmotions; ++i) {
        pred.probs[i] = std::exp(raw[i] - max_logit);
        sum += pred.probs[i];
    }
    if (!std::isfinite(sum) || !(sum > 0.0f)) {
        return EmotionPrediction{};
    }

    int best = 0;
    for (int i = 0; i < kNumEmotions; ++i) {
        pred.probs[i] /= sum;
        if (pred.probs[i] > pred.probs[best]) {
            best = i;
        }
    }
    pred.top_index = best;
    pred.top_confidence = pred.probs[best];

    if (kind_ == EmotionModelKind::MbfVaMtl && out_elems >= 10) {
        if (std::isfinite(raw[8]) && std::isfinite(raw[9])) {
            pred.has_va = true;
            pred.valence = std::clamp(raw[8], -1.0f, 1.0f);
            pred.arousal = std::clamp(raw[9], -1.0f, 1.0f);
        }
    }
    return pred;
}

} // namespace ofe
