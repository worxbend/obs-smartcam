#include "vision/face_detector.hpp"
#include "vision/gpu_failover.hpp"
#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include "net.h"

namespace ofe {

namespace {

constexpr int kRetinaW = 320;
constexpr int kRetinaH = 320;
constexpr float kRetinaMeanBGR[3] = {104.0f, 117.0f, 123.0f};
constexpr float kRetinaVar0 = 0.1f;
constexpr float kRetinaVar1 = 0.2f;

constexpr float kScrfdMeanRGB[3] = {127.5f, 127.5f, 127.5f};
constexpr float kScrfdNormRGB[3] = {1.0f / 128.0f, 1.0f / 128.0f, 1.0f / 128.0f};
constexpr size_t kMaxNmsCandidates = 512;

bool is_fp32_mat_finite(const ncnn::Mat& m) {
    if (!is_unpacked_fp32_mat(m) || m.d != 1 || m.w <= 0 || m.h <= 0 || m.c <= 0) {
        return false;
    }
    const size_t plane_elems = static_cast<size_t>(m.w) * static_cast<size_t>(m.h);
    for (int q = 0; q < m.c; ++q) {
        const float* p = m.channel(q);
        for (size_t i = 0; i < plane_elems; ++i) {
            if (!std::isfinite(p[i])) {
                return false;
            }
        }
    }
    return true;
}

struct Prior {
    float cx;
    float cy;
    float sx;
    float sy;
};

bool is_finite_face_box(const FaceBox& box) {
    if (!std::isfinite(box.score) ||
        !std::isfinite(box.x1) || !std::isfinite(box.y1) ||
        !std::isfinite(box.x2) || !std::isfinite(box.y2)) {
        return false;
    }
    if (box.has_landmarks) {
        for (const auto& lm : box.landmarks) {
            if (!std::isfinite(lm.x) || !std::isfinite(lm.y)) {
                return false;
            }
        }
    }
    return true;
}

std::vector<Prior> build_retina_priors() {
    std::vector<Prior> priors;
    priors.reserve(4200);
    const int steps[3] = {8, 16, 32};
    const int min_sizes[3][2] = {{16, 32}, {64, 128}, {256, 512}};
    for (int k = 0; k < 3; ++k) {
        const int fm_h = static_cast<int>(std::ceil(static_cast<float>(kRetinaH) / steps[k]));
        const int fm_w = static_cast<int>(std::ceil(static_cast<float>(kRetinaW) / steps[k]));
        for (int i = 0; i < fm_h; ++i) {
            const float cy = (static_cast<float>(i) + 0.5f) * steps[k] / kRetinaH;
            for (int j = 0; j < fm_w; ++j) {
                const float cx = (static_cast<float>(j) + 0.5f) * steps[k] / kRetinaW;
                for (int m = 0; m < 2; ++m) {
                    const float sx = static_cast<float>(min_sizes[k][m]) / kRetinaW;
                    const float sy = static_cast<float>(min_sizes[k][m]) / kRetinaH;
                    priors.push_back({cx, cy, sx, sy});
                }
            }
        }
    }
    return priors;
}

struct ScrfdOutput {
    int stride;
    ncnn::Mat score, bbox, kps;
};

using ScrfdOutputs = std::array<ScrfdOutput, 3>;

ScrfdOutputs empty_scrfd_outputs() { return {{{8, {}, {}, {}}, {16, {}, {}, {}}, {32, {}, {}, {}}}}; }

bool run_scrfd(const ncnn::Net& net, const ncnn::Mat& in, ScrfdOutputs& out) {
    const NcnnOutputSlot slots[9] = {
        {"score_8", &out[0].score, true},
        {"bbox_8", &out[0].bbox, true},
        {"kps_8", &out[0].kps, false},
        {"score_16", &out[1].score, true},
        {"bbox_16", &out[1].bbox, true},
        {"kps_16", &out[1].kps, false},
        {"score_32", &out[2].score, true},
        {"bbox_32", &out[2].bbox, true},
        {"kps_32", &out[2].kps, false},
    };
    return extract_ncnn_outputs(net, "input.1", in, slots, 9);
}

void decode_scrfd_stride(const ScrfdOutput& out, float prob_thres, std::vector<FaceBox>& proposals) {
    const auto& [feat_stride, score_blob, bbox_blob, kps_blob] = out;
    if (!std::isfinite(prob_thres) || prob_thres > 1.0f) return;
    if (!is_unpacked_fp32_mat(score_blob) || !is_unpacked_fp32_mat(bbox_blob)) return;
    if (score_blob.d != 1 || bbox_blob.d != 1) return;
    const int w = score_blob.w;
    const int h = score_blob.h;
    if (w <= 0 || h <= 0 || bbox_blob.w != w || bbox_blob.h != h) return;

    const bool has_kps = is_unpacked_fp32_mat(kps_blob) &&
                         kps_blob.d == 1 &&
                         kps_blob.c >= 20 &&
                         kps_blob.w == w &&
                         kps_blob.h == h;

    const size_t uw = static_cast<size_t>(w);
    const float fstride = static_cast<float>(feat_stride);

    for (int q = 0; q < 2; ++q) {
        if (q >= score_blob.c || (q * 4 + 3) >= bbox_blob.c) break;
        const float* score_ptr = score_blob.channel(q);
        const float* bbox_ptr[4] = {
            bbox_blob.channel(q * 4 + 0),
            bbox_blob.channel(q * 4 + 1),
            bbox_blob.channel(q * 4 + 2),
            bbox_blob.channel(q * 4 + 3),
        };
        const float* kps_ptr[10] = {};
        if (has_kps) {
            for (int c = 0; c < 10; ++c) {
                kps_ptr[c] = kps_blob.channel(q * 10 + c);
            }
        }

        for (int i = 0; i < h; ++i) {
            const size_t row_off = static_cast<size_t>(i) * uw;
            const float cy = static_cast<float>(i) * fstride;
            for (int j = 0; j < w; ++j) {
                const size_t idx = row_off + static_cast<size_t>(j);
                const float prob = score_ptr[idx];
                if (std::isfinite(prob) && (prob >= prob_thres)) {
                    const float dx = bbox_ptr[0][idx] * fstride;
                    const float dy = bbox_ptr[1][idx] * fstride;
                    const float dw = bbox_ptr[2][idx] * fstride;
                    const float dh = bbox_ptr[3][idx] * fstride;

                    const float cx = static_cast<float>(j) * fstride;

                    FaceBox box{};
                    box.x1 = cx - dx;
                    box.y1 = cy - dy;
                    box.x2 = cx + dw + 1.0f;
                    box.y2 = cy + dh + 1.0f;
                    box.score = prob;
                    if (has_kps) {
                        box.has_landmarks = true;
                        for (int k = 0; k < 5; ++k) {
                            box.landmarks[k].x = cx + kps_ptr[k * 2][idx] * fstride;
                            box.landmarks[k].y = cy + kps_ptr[k * 2 + 1][idx] * fstride;
                        }
                    }
                    if (is_finite_face_box(box) && box.x2 > box.x1 && box.y2 > box.y1) {
                        proposals.push_back(box);
                    }
                }
            }
        }
    }
}

float iou(const FaceBox& a, const FaceBox& b) {
    const double xx1 = std::max(static_cast<double>(a.x1), static_cast<double>(b.x1));
    const double yy1 = std::max(static_cast<double>(a.y1), static_cast<double>(b.y1));
    const double xx2 = std::min(static_cast<double>(a.x2), static_cast<double>(b.x2));
    const double yy2 = std::min(static_cast<double>(a.y2), static_cast<double>(b.y2));
    const double w = xx2 - xx1 + 1.0;
    const double h = yy2 - yy1 + 1.0;
    if (!(w > 0.0) || !(h > 0.0)) {
        return 0.0f;
    }
    const double inter = w * h;
    const double aw = std::max(0.0, static_cast<double>(a.x2) - static_cast<double>(a.x1) + 1.0);
    const double ah = std::max(0.0, static_cast<double>(a.y2) - static_cast<double>(a.y1) + 1.0);
    const double bw = std::max(0.0, static_cast<double>(b.x2) - static_cast<double>(b.x1) + 1.0);
    const double bh = std::max(0.0, static_cast<double>(b.y2) - static_cast<double>(b.y1) + 1.0);
    const double area_a = aw * ah;
    const double area_b = bw * bh;
    const double denom = area_a + area_b - inter;
    if (!std::isfinite(inter) || !std::isfinite(denom) || !(denom > 0.0)) {
        return 0.0f;
    }
    return static_cast<float>(inter / denom);
}

std::vector<FaceBox> nms(std::vector<FaceBox>& candidates, float nms_thres) {
    if (!std::isfinite(nms_thres)) return {};
    std::erase_if(candidates, [](const FaceBox& box) { return !is_finite_face_box(box); });
    auto score_desc = [](const FaceBox& a, const FaceBox& b) { return a.score > b.score; };
    if (candidates.size() > kMaxNmsCandidates) {
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(kMaxNmsCandidates),
                          candidates.end(), score_desc);
        candidates.resize(kMaxNmsCandidates);
    } else {
        std::sort(candidates.begin(), candidates.end(), score_desc);
    }

    std::vector<FaceBox> kept;
    kept.reserve(std::min<size_t>(candidates.size(), 32));
    for (const auto& c : candidates) {
        bool suppressed = false;
        for (const auto& k : kept) {
            if (iou(c, k) > nms_thres) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(c);
        }
    }
    return kept;
}

} // namespace

struct FaceDetector::Impl {
    ncnn::Net net;
    GpuFailover failover;
    std::vector<Prior> retina_priors;
};

FaceDetector::FaceDetector() : impl_(std::make_unique<Impl>()) {}

FaceDetector::~FaceDetector() = default;

void FaceDetector::prepare_metadata(FaceModelKind kind, int target_size) {
    kind_ = kind;
    const int clamped_target = std::clamp(target_size, kMinFaceInputSize, kMaxFaceInputSize);
    scrfd_target_size_ = std::clamp(((clamped_target + 16) / 32) * 32, kMinFaceInputSize, kMaxFaceInputSize);
    switch (kind_) {
        case FaceModelKind::Scrfd10gKps:
            model_name_ = "scrfd_10g_kps";
            break;
        case FaceModelKind::Scrfd2_5gKps:
            model_name_ = "scrfd_2.5g_kps";
            break;
        case FaceModelKind::RetinaFace320:
            model_name_ = "RetinaFace_mobile320";
            if (impl_->retina_priors.empty()) {
                impl_->retina_priors = build_retina_priors();
            }
            break;
    }
}

bool FaceDetector::probe_inference() const {
    if (kind_ == FaceModelKind::RetinaFace320) {
        ncnn::Mat in(kRetinaW, kRetinaH, 3);
        if (in.empty()) return false;
        in.fill(0.0f);

        ncnn::Mat loc, conf, landms;
        const NcnnOutputSlot slots[3] = {
            {"out0", &loc, true},
            {"out1", &conf, true},
            {"out2", &landms, false},
        };
        if (!extract_ncnn_outputs(impl_->net, "in0", in, slots, 3)) {
            return false;
        }
        if (ncnn_flat_fp32_elements(loc) == 0 ||
            ncnn_flat_fp32_elements(conf) == 0 ||
            loc.w < 4 || conf.w < 2 || loc.h != conf.h) {
            return false;
        }
        if (!is_fp32_mat_finite(loc) || !is_fp32_mat_finite(conf)) {
            return false;
        }
        if (!landms.empty() && !is_fp32_mat_finite(landms)) {
            return false;
        }
        return true;
    }

    const int probe_w = scrfd_target_size_;
    const int probe_h = ((scrfd_target_size_ * 9 / 16 + 31) / 32) * 32;
    ncnn::Mat in(probe_w, probe_h, 3);
    if (in.empty()) return false;
    in.fill(0.0f);

    ScrfdOutputs outputs = empty_scrfd_outputs();
    if (!run_scrfd(impl_->net, in, outputs)) {
        return false;
    }
    return std::all_of(outputs.begin(), outputs.end(), [](const ScrfdOutput& out) {
        const auto& [stride, s, b, k] = out;
        if (!is_unpacked_fp32_mat(s) || !is_unpacked_fp32_mat(b) ||
            s.d != 1 || b.d != 1 ||
            s.w <= 0 || s.h <= 0 ||
            s.c < 2 || b.c < 8 ||
            b.w != s.w || b.h != s.h) {
            return false;
        }
        if (!is_fp32_mat_finite(s) || !is_fp32_mat_finite(b)) {
            return false;
        }
        if (!k.empty() && !is_fp32_mat_finite(k)) {
            return false;
        }
        return true;
    });
}

void FaceDetector::unload() {
    impl_->net.clear();
    impl_->failover.reset(nullptr);
    loaded_ = false;
    model_name_.clear();
    backend_label_.clear();
}

bool FaceDetector::load_net(const std::function<bool(std::string&)>& load, bool use_vulkan, int cpu_threads, std::string& err) {
    err.clear();
    if (!load_ncnn_net_with_probe(impl_->net, {"Face detector", model_name_, use_vulkan, cpu_threads},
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

void FaceDetector::fail_next_runs(int runs) { impl_->failover.fail_next_runs(runs); }

bool FaceDetector::load(FaceModelKind kind, const std::string& param_path, const std::string& bin_path,
                        bool use_vulkan, int cpu_threads, std::string& err, int target_size) {
    prepare_metadata(kind, target_size);
    return load_net([this, param_path, bin_path](std::string& attempt_err) {
        return load_ncnn_net_files(impl_->net, param_path, bin_path, "face detector", attempt_err);
    }, use_vulkan, cpu_threads, err);
}

bool FaceDetector::load_from_memory(FaceModelKind kind, const EmbeddedModelData& model,
                                    bool use_vulkan, int cpu_threads, std::string& err, int target_size) {
    unload();
    if (!validate_ncnn_embedded_model(model, "face detector", err)) {
        return false;
    }
    prepare_metadata(kind, target_size);
    // The weights stay with the caller, but the param text is needed only while loading: keep a copy.
    const std::string param(reinterpret_cast<const char*>(model.param_data), model.param_size);
    return load_net([this, param, bin = model.bin_data, bin_size = model.bin_size](std::string& attempt_err) {
        return load_ncnn_net_memory(impl_->net, param.data(), param.size(), bin, bin_size, model_name_.c_str(), attempt_err);
    }, use_vulkan, cpu_threads, err);
}

bool FaceDetector::load_from_memory(FaceModelKind kind, const char* param_mem,
                                    const unsigned char* bin_mem, size_t bin_size,
                                    bool use_vulkan, int cpu_threads, std::string& err, int target_size) {
    size_t param_len = 0;
    if (!validate_ncnn_memory_buffers(param_mem, bin_mem, bin_size, param_len, "face detector", err)) {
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
    return load_from_memory(kind, model, use_vulkan, cpu_threads, err, target_size);
}

std::vector<FaceBox> FaceDetector::detect_rgb(const uint8_t* rgb, int width, int height,
                                              float conf_thres, float nms_thres) const {
    if (!loaded_ || !rgb || !is_valid_rgb24_dims(width, height) ||
        width < 9 || height < 9 ||
        !std::isfinite(conf_thres) || conf_thres > 1.0f ||
        !std::isfinite(nms_thres)) {
        return {};
    }
    if (kind_ == FaceModelKind::RetinaFace320) {
        return detect_retinaface(rgb, width, height, conf_thres, nms_thres);
    }
    return detect_scrfd(rgb, width, height, conf_thres, nms_thres);
}

std::vector<FaceBox> FaceDetector::detect_scrfd(const uint8_t* rgb, int width, int height,
                                                float conf_thres, float nms_thres) const {
    int w = width;
    int h = height;
    float scale = 1.0f;
    if (w > h) {
        scale = static_cast<float>(scrfd_target_size_) / static_cast<float>(w);
        w = scrfd_target_size_;
        h = std::max(1, static_cast<int>(h * scale));
    } else {
        scale = static_cast<float>(scrfd_target_size_) / static_cast<float>(h);
        h = scrfd_target_size_;
        w = std::max(1, static_cast<int>(w * scale));
    }

    ncnn::Mat in = ncnn_from_pixels_resize_c3(rgb, ncnn::Mat::PIXEL_RGB, width, height, w, h);
    if (in.empty()) return {};

    const int wpad = (w + 31) / 32 * 32 - w;
    const int hpad = (h + 31) / 32 * 32 - h;
    ncnn::Mat in_pad = ncnn_pad_constant(
        in, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, 0.0f, impl_->net);
    if (in_pad.empty()) return {};
    in_pad.substract_mean_normalize(kScrfdMeanRGB, kScrfdNormRGB);

    ScrfdOutputs outputs = empty_scrfd_outputs();
    if (!impl_->failover.run("face detection", [&] { return run_scrfd(impl_->net, in_pad, outputs); })) {
        return {};
    }

    std::vector<FaceBox> proposals;
    proposals.reserve(64);
    for (const ScrfdOutput& out : outputs) decode_scrfd_stride(out, conf_thres, proposals);

    std::vector<FaceBox> kept = nms(proposals, nms_thres);
    const float pad_x = static_cast<float>(wpad / 2);
    const float pad_y = static_cast<float>(hpad / 2);
    const float max_x = static_cast<float>(width - 1);
    const float max_y = static_cast<float>(height - 1);

    std::vector<FaceBox> result;
    result.reserve(kept.size());
    for (auto& f : kept) {
        f.x1 = std::clamp((f.x1 - pad_x) / scale, 0.0f, max_x);
        f.y1 = std::clamp((f.y1 - pad_y) / scale, 0.0f, max_y);
        f.x2 = std::clamp((f.x2 - pad_x) / scale, 0.0f, max_x);
        f.y2 = std::clamp((f.y2 - pad_y) / scale, 0.0f, max_y);
        if (f.has_landmarks) {
            for (auto& lm : f.landmarks) {
                lm.x = std::clamp((lm.x - pad_x) / scale, 0.0f, max_x);
                lm.y = std::clamp((lm.y - pad_y) / scale, 0.0f, max_y);
            }
        }
        if (f.x2 - f.x1 >= 8.0f && f.y2 - f.y1 >= 8.0f) {
            result.push_back(f);
        }
    }
    return result;
}

std::vector<FaceBox> FaceDetector::detect_retinaface(const uint8_t* rgb, int width, int height,
                                                     float conf_thres, float nms_thres) const {
    const float ar = std::min(static_cast<float>(kRetinaW) / width,
                              static_cast<float>(kRetinaH) / height);
    if (!(ar > 0.0f) || !std::isfinite(ar)) return {};

    const int new_w = std::max(1, static_cast<int>(width * ar));
    const int new_h = std::max(1, static_cast<int>(height * ar));
    const int pad_x = (kRetinaW - new_w) / 2;
    const int pad_y = (kRetinaH - new_h) / 2;
    const int pad_right = kRetinaW - new_w - pad_x;
    const int pad_bottom = kRetinaH - new_h - pad_y;

    ncnn::Mat resized = ncnn_from_pixels_resize_c3(
        rgb, ncnn::Mat::PIXEL_RGB2BGR, width, height, new_w, new_h);
    if (resized.empty()) return {};

    ncnn::Mat in = ncnn_pad_constant(
        resized, pad_y, pad_bottom, pad_x, pad_right, 114.0f, impl_->net);
    if (in.empty()) return {};
    in.substract_mean_normalize(kRetinaMeanBGR, nullptr);

    ncnn::Mat loc, conf, landms;
    const NcnnOutputSlot slots[3] = {
        {"out0", &loc, true},
        {"out1", &conf, true},
        {"out2", &landms, false},
    };
    if (!impl_->failover.run("face detection", [&] { return extract_ncnn_outputs(impl_->net, "in0", in, slots, 3); })) {
        return {};
    }

    if (ncnn_flat_fp32_elements(loc) == 0 || ncnn_flat_fp32_elements(conf) == 0 ||
        loc.w < 4 || conf.w < 2) {
        return {};
    }

    const bool has_lm = (ncnn_flat_fp32_elements(landms) > 0 && landms.w >= 10);
    const float max_x = static_cast<float>(width - 1);
    const float max_y = static_cast<float>(height - 1);
    std::vector<FaceBox> candidates;
    const int n_priors = static_cast<int>(impl_->retina_priors.size());
    const int rows = std::min({n_priors, conf.h, loc.h});
    for (int i = 0; i < rows; ++i) {
        const float score = conf.row(i)[1];
        if (!std::isfinite(score) || !(score >= conf_thres)) continue;

        const float* l = loc.row(i);
        if (!std::isfinite(l[0]) || !std::isfinite(l[1]) ||
            !std::isfinite(l[2]) || !std::isfinite(l[3])) {
            continue;
        }
        const Prior& p = impl_->retina_priors[i];
        const float cx = p.cx + l[0] * kRetinaVar0 * p.sx;
        const float cy = p.cy + l[1] * kRetinaVar0 * p.sy;
        const float bw = p.sx * std::exp(l[2] * kRetinaVar1);
        const float bh = p.sy * std::exp(l[3] * kRetinaVar1);
        if (!std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(bw) || !std::isfinite(bh)) {
            continue;
        }

        FaceBox box{};
        box.x1 = std::clamp(((cx - bw * 0.5f) * kRetinaW - pad_x) / ar, 0.0f, max_x);
        box.y1 = std::clamp(((cy - bh * 0.5f) * kRetinaH - pad_y) / ar, 0.0f, max_y);
        box.x2 = std::clamp(((cx + bw * 0.5f) * kRetinaW - pad_x) / ar, 0.0f, max_x);
        box.y2 = std::clamp(((cy + bh * 0.5f) * kRetinaH - pad_y) / ar, 0.0f, max_y);
        box.score = score;

        if (has_lm && i < landms.h) {
            const float* m = landms.row(i);
            bool lm_valid = true;
            box.has_landmarks = true;
            for (int k = 0; k < 5; ++k) {
                const float mx = m[k * 2];
                const float my = m[k * 2 + 1];
                if (!std::isfinite(mx) || !std::isfinite(my)) {
                    lm_valid = false;
                    break;
                }
                const float lx = p.cx + mx * kRetinaVar0 * p.sx;
                const float ly = p.cy + my * kRetinaVar0 * p.sy;
                box.landmarks[k].x = std::clamp((lx * kRetinaW - pad_x) / ar, 0.0f, max_x);
                box.landmarks[k].y = std::clamp((ly * kRetinaH - pad_y) / ar, 0.0f, max_y);
            }
            if (!lm_valid) continue;
        }

        if (is_finite_face_box(box) && box.x2 - box.x1 >= 8.0f && box.y2 - box.y1 >= 8.0f) {
            candidates.push_back(box);
        }
    }

    return nms(candidates, nms_thres);
}

} // namespace ofe
