#include "model_faults.hpp"
#include "test_macros.hpp"
#include "capture/frame_decode.hpp"
#include "features/background.hpp"
#include "features/emotion_trigger.hpp"
#include "features/sharpen.hpp"
#include "vision/background_remover.hpp"
#include "vision/frame_sharpener.hpp"
#include "vision/gpu_failover.hpp"
#include "vision/emotion.hpp"
#include "vision/face_detector.hpp"
#include "vision/hand_detector.hpp"
#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

bool read_file_bytes(const std::filesystem::path& path, std::vector<unsigned char>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

bool read_file_text(const std::filesystem::path& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return !out.empty();
}

// A model in memory; `param` may be null.
ofe::EmbeddedModelData in_memory(const char* param, const unsigned char* bin, size_t bin_size) {
    return {"test", reinterpret_cast<const unsigned char*>(param), param ? std::strlen(param) : 0, bin, bin_size};
}

bool is_valid_prediction(const ofe::EmotionPrediction& p) {
    if (p.top_index < 0 || p.top_index >= ofe::kNumEmotions) return false;
    if (!std::isfinite(p.top_confidence) || p.top_confidence < 0.0f || p.top_confidence > 1.01f) {
        return false;
    }
    float psum = 0.0f;
    for (int i = 0; i < ofe::kNumEmotions; ++i) {
        if (!std::isfinite(p.logits[i]) || !std::isfinite(p.probs[i]) || p.probs[i] < 0.0f) {
            return false;
        }
        psum += p.probs[i];
    }
    return std::abs(psum - 1.0f) < 1e-3f;
}

} // namespace

int main() {
    using namespace ofe;

#if defined(__SANITIZE_ADDRESS__)
    constexpr bool kAllowVulkan = false; // Avoid third-party Vulkan ICD dlopen leak noise under LSan
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    constexpr bool kAllowVulkan = false;
#else
    constexpr bool kAllowVulkan = true;
#endif
#else
    constexpr bool kAllowVulkan = true;
#endif

    const std::filesystem::path models_dir = SMARTCAM_MODELS_DIR;
    // All of these are in git, so a missing one is an error and not a reason to skip checks.
    for (const char* name : {"scrfd_10g_kps", "scrfd_2.5g_kps", "RetinaFace_mobile320", "enet_b0_8_best_vgaf",
                             "mbf_va_mtl", "palm_full", "hand_full", "pphumanseg"}) {
        const std::string stem = (models_dir / name).string();
        if (!std::filesystem::exists(stem + ".ncnn.param") || !std::filesystem::exists(stem + ".ncnn.bin")) {
            std::cerr << "Missing model: " << stem << "\n";
            return 1;
        }
    }
    CHECK(std::filesystem::exists(models_dir / "test.jpg"));

    // Background painting: the person stays, the rest is replaced, and the edge in between is mixed
    {
        constexpr int kW = 64, kH = 32;
        std::vector<uint8_t> src(kW * kH * 3, 200), dst(src.size(), 0);
        PersonMask mask{4, 1, {255, 255, 0, 0}}; // person on the left
        const auto px = [&](int x, int y) { return &dst[static_cast<size_t>(y * kW + x) * 3]; };
        BackgroundStyle style;
        style.color = {10, 20, 30};
        BackgroundPainter color(style);
        color.paint(src.data(), kW, kH, mask, dst.data());
        CHECK(px(3, 9)[0] == 200 && px(60, 9)[0] == 10 && px(60, 9)[2] == 30);
        CHECK(px(32, 9)[0] > 90 && px(32, 9)[0] < 120);
        color.paint_empty(kW, kH, dst.data());
        CHECK(px(3, 9)[1] == 20);
        color.paint(src.data(), kW, kH, PersonMask{}, dst.data()); // no mask: nothing from the camera
        CHECK(px(3, 9)[1] == 20);

        // Blur must not smear the person into the background
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW / 2; ++x) std::fill_n(&src[static_cast<size_t>(y * kW + x) * 3], 3, uint8_t{0});
        }
        style.kind = BackgroundKind::Blur;
        BackgroundPainter blur(style);
        blur.paint(src.data(), kW, kH, mask, dst.data());
        CHECK(px(3, 9)[0] == 0 && px(60, 9)[0] >= 195);

        style.kind = BackgroundKind::Image;
        BackgroundPainter image(style);
        image.paint(src.data(), kW, kH, mask, dst.data()); // no image yet: plain color
        CHECK(px(60, 9)[1] == 20);
        image.set_image(std::vector<uint8_t>(5 * 90 * 3, 77), 5, 90);
        image.paint(src.data(), kW, kH, mask, dst.data());
        CHECK(px(60, 9)[1] == 77 && px(3, 9)[1] == 0);
    }

    // Copying whole runs of person or background gives exactly the bytes of the plain formula
    {
        constexpr int kW = 61, kH = 34;
        std::vector<uint8_t> src(kW * kH * 3), dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 73 + i / 183 * 29);
        BackgroundStyle style;
        style.color = {10, 200, 30};
        BackgroundPainter painter(style);
        const auto tap = [](int out, int out_size, int in_size) {
            const float at = std::clamp((static_cast<float>(out) + 0.5f) * static_cast<float>(in_size) / static_cast<float>(out_size) - 0.5f,
                                        0.0f, static_cast<float>(in_size - 1));
            const int a = static_cast<int>(at);
            return std::array<int, 3>{a, std::min(a + 1, in_size - 1), static_cast<int>((at - static_cast<float>(a)) * 256.0f + 0.5f)};
        };
        for (const auto& [mw, mh] : {std::pair{16, 9}, {61, 34}, {100, 70}, {5, 1}, {1, 5}}) {
            PersonMask mask{mw, mh, {}};
            for (int i = 0; i < mw * mh; ++i) { // runs of 0, 255 and values in between
                const int kind = (i / 4 + i / mw) % 5;
                mask.data.push_back(static_cast<uint8_t>(kind < 2 ? 0 : kind < 4 ? 255 : i * 37));
            }
            painter.paint(src.data(), kW, kH, mask, dst.data());
            for (int i = 0; i < kW * kH * 3; ++i) {
                const auto [x0, x1, fx] = tap(i / 3 % kW, kW, mw);
                const auto [y0, y1, fy] = tap(i / 3 / kW, kH, mh);
                const auto at = [&, w = mw](int x, int y) { return int{mask.data[static_cast<size_t>(y * w + x)]}; };
                const int upper = at(x0, y0) * (256 - fx) + at(x1, y0) * fx, lower = at(x0, y1) * (256 - fx) + at(x1, y1) * fx;
                const int mixed = (upper * (256 - fy) + lower * fy) >> 8;
                const auto a = static_cast<uint32_t>(mixed + (mixed >> 8));
                const size_t at_byte = static_cast<size_t>(i);
                CHECK(dst[at_byte] == (src[at_byte] * a + style.color[at_byte % 3] * (65535 - a) + 32768) >> 16);
            }
        }
    }

    // Background removal keeps the person of the test photo, and shows nothing of the room without a model
    {
        const std::filesystem::path dir(SMARTCAM_MODELS_DIR);
        FrameRGB photo;
        std::string err;
        CHECK(load_jpeg_file((dir / "test.jpg").string(), photo, err));
        const auto pw = static_cast<size_t>(photo.width);
        std::vector<uint8_t> dst(photo.data.size(), 0);
        BackgroundRemover remover{BackgroundStyle{}};
        remover.apply(photo.data.data(), photo.width, photo.height, dst.data());
        CHECK(dst[0] == 0 && dst[1] == 177 && dst[2] == 64);
        CHECK(!remover.load_human_seg("missing.param", "missing.bin", false, 2, err) && !err.empty());
        CHECK(remover.load_human_seg((dir / "pphumanseg.ncnn.param").string(), (dir / "pphumanseg.ncnn.bin").string(), kAllowVulkan, 2, err));
        CHECK(!remover.load_rvm("missing.param", "missing.bin", false, 2, err));
        for (int i = 0; i < 3; ++i) remover.apply(photo.data.data(), photo.width, photo.height, dst.data());
        const size_t face = (static_cast<size_t>(200) * pw + 390) * 3, wall = (static_cast<size_t>(100) * pw + 60) * 3;
        CHECK(std::equal(&dst[face], &dst[face] + 3, &photo.data[face]));
        CHECK(dst[wall] == 0 && dst[wall + 1] == 177 && dst[wall + 2] == 64);
        std::cout << "Background removal: " << remover.backend_label() << "\n";

        // One failed frame shows no room and changes nothing else; a GPU that keeps failing is replaced by the CPU
        const auto wall_hidden = [&] { return dst[wall] == 0 && dst[wall + 1] == 177 && dst[wall + 2] == 64; };
        const auto face_shown = [&] { return std::equal(&dst[face], &dst[face] + 3, &photo.data[face]); };
        const std::string backend = remover.backend_label();
        const bool on_gpu = backend.find("Vulkan") != std::string::npos;
        ModelFaults::fail_next_runs(remover, 1);
        remover.apply(photo.data.data(), photo.width, photo.height, dst.data());
        CHECK(wall_hidden() && !face_shown());
        remover.apply(photo.data.data(), photo.width, photo.height, dst.data());
        CHECK(wall_hidden() && face_shown() && remover.backend_label() == backend);
        ModelFaults::fail_next_runs(remover, BackgroundRemover::kMaxFailures);
        for (int i = 1; i < BackgroundRemover::kMaxFailures; ++i) {
            remover.apply(photo.data.data(), photo.width, photo.height, dst.data());
            CHECK(wall_hidden() && !face_shown() && remover.backend_label() == backend);
        }
        remover.apply(photo.data.data(), photo.width, photo.height, dst.data());
        CHECK(wall_hidden() && face_shown() == on_gpu);
        CHECK(remover.backend_label().find("CPU") != std::string::npos);
        remover.apply(photo.data.data(), photo.width, photo.height, dst.data());
        CHECK(wall_hidden() && face_shown());

        // After a pause the mask depends only on the new picture
        std::vector<uint8_t> dark = photo.data; // similar enough for smoothing to show
        for (uint8_t& v : dark) v /= 3;
        PersonMask fresh, after_pause, no_pause;
        BackgroundRemover other{BackgroundStyle{}};
        CHECK(other.load_human_seg((dir / "pphumanseg.ncnn.param").string(), (dir / "pphumanseg.ncnn.bin").string(), false, 2, err));
        CHECK(other.find_person(dark.data(), photo.width, photo.height, fresh));
        CHECK(other.find_person(photo.data.data(), photo.width, photo.height, no_pause));
        CHECK(other.find_person(dark.data(), photo.width, photo.height, no_pause) && no_pause.data != fresh.data);
        CHECK(other.find_person(photo.data.data(), photo.width, photo.height, after_pause));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        CHECK(other.find_person(dark.data(), photo.width, photo.height, after_pause) && after_pause.data == fresh.data);
    }

    // Infinite model output is a failure, not a mask: on a pure green picture this tiny model answers
    // "certainly a person" everywhere, which would show the room. The grey load probe stays finite, also
    // where ncnn stores 16-bit floats (arm64), which end at 65504.
    {
        const auto stem = std::filesystem::temp_directory_path() / ("smartcam_inf_model_" + std::to_string(::getpid()));
        const std::string param = stem.string() + ".param", bin = stem.string() + ".bin";
        std::ofstream(param) << "7767517\n5 5\n"
                                "Input input 0 1 in0\n"
                                "Crop two_channels 1 1 in0 a 2=0 3=192 4=192 5=2\n"
                                "BinaryOp scale1 1 1 a b 0=2 1=1 2=100\n"
                                "UnaryOp exp 1 1 b c 0=7\n"
                                "BinaryOp scale2 1 1 c out0 0=2 1=1 2=200\n";
        std::ofstream(bin, std::ios::binary) << std::string(4, '\0');
        BackgroundRemover broken{BackgroundStyle{}};
        std::string err;
        const bool loaded = broken.load_human_seg(param, bin, false, 1, err);
        std::filesystem::remove(param);
        std::filesystem::remove(bin);
        CHECK(loaded);
        std::vector<uint8_t> green(64 * 36 * 3, 0);
        for (size_t i = 1; i < green.size(); i += 3) green[i] = 255;
        PersonMask mask;
        CHECK(!broken.find_person(green.data(), 64, 36, mask));
    }

    // 0. Sharpening: flat areas stay put, edges gain contrast, and GPU and CPU agree
    {
        constexpr int kW = 321, kH = 182; // byte count is not a multiple of 4
        std::vector<uint8_t> flat(kW * kH * 3, 120), out(flat.size());
        sharpen_rgb(flat.data(), kW, kH, 1.0f, out.data());
        CHECK(out == flat);

        std::vector<uint8_t> img(flat.size());
        for (size_t i = 0; i < img.size(); ++i) {
            const size_t x = (i / 3) % kW;
            img[i] = static_cast<uint8_t>(x < 160 ? 80 : (x == 160 ? 120 : 160) + (i / 977) % 9);
        }
        sharpen_rgb(img.data(), kW, kH, 0.0f, out.data());
        CHECK(out == img);
        std::vector<uint8_t> edge(flat.size());
        for (size_t i = 0; i < edge.size(); ++i) edge[i] = (i / 3) % kW < 160 ? 80 : 160;
        sharpen_rgb(edge.data(), kW, kH, 1.0f, out.data());
        const size_t mid = (size_t{90} * kW + 159) * 3;
        CHECK(out[mid] < 80 && out[mid + 3] > 160);

        sharpen_rgb(img.data(), kW, kH, 0.7f, out.data());
        for (const bool vulkan : {false, kAllowVulkan}) {
            FrameSharpener sharpener(0.7f, vulkan);
            if (vulkan && resolve_ncnn_backend(true, 1).use_vulkan) {
                CHECK(sharpener.backend_label() != "CPU"); // a silent fallback would hide a broken shader
            }
            std::vector<uint8_t> got(img.size() + 1, 0xA5);
            sharpener.apply(img.data(), kW, kH, got.data());
            CHECK(got.back() == 0xA5);
            int worst = 0;
            for (size_t i = 0; i < img.size(); ++i) worst = std::max(worst, std::abs(int{got[i]} - int{out[i]}));
            CHECK(worst <= 1);

            // An even size, which the GPU copies without a detour
            std::vector<uint8_t> want(320 * kH * 3), even(want.size() + 1, 0xA5);
            sharpen_rgb(img.data(), 320, kH, 0.7f, want.data());
            sharpener.apply(img.data(), 320, kH, even.data());
            CHECK(even.back() == 0xA5);
            for (size_t i = 0; i < want.size(); ++i) CHECK(std::abs(int{even[i]} - int{want[i]}) <= 1);
        }
    }

    // 1. Negative / zero / huge cpu_threads clamping, tensor helpers, padding helper, and bounded embedded validation
    {
        CHECK(clamp_ncnn_threads(std::numeric_limits<int>::min()) == 1);
        CHECK(clamp_ncnn_threads(-100) == 1);
        CHECK(clamp_ncnn_threads(-1) == 1);
        CHECK(clamp_ncnn_threads(0) == 1);
        CHECK(clamp_ncnn_threads(1) == 1);
        CHECK(clamp_ncnn_threads(8) == 8);
        CHECK(clamp_ncnn_threads(64) == 64);
        CHECK(clamp_ncnn_threads(65) == 64);
        CHECK(clamp_ncnn_threads(10000) == 64);
        CHECK(clamp_ncnn_threads(std::numeric_limits<int>::max()) == 64);

        const auto cfg_lo = resolve_ncnn_backend(false, -16);
        CHECK(!cfg_lo.use_vulkan && cfg_lo.cpu_threads == 1);
        const auto cfg_hi = resolve_ncnn_backend(false, 99999);
        CHECK(!cfg_hi.use_vulkan && cfg_hi.cpu_threads == 64);

        // is_valid_rgb24_dims boundary & 2D int32 multiplication overflow checks
        constexpr int kMaxRgbDim = std::numeric_limits<int>::max() / 3;
        CHECK(!is_valid_rgb24_dims(0, 64));
        CHECK(!is_valid_rgb24_dims(64, 0));
        CHECK(!is_valid_rgb24_dims(-1, 64));
        CHECK(!is_valid_rgb24_dims(64, -1));
        CHECK(!is_valid_rgb24_dims(std::numeric_limits<int>::min(), 1));
        CHECK(!is_valid_rgb24_dims(std::numeric_limits<int>::max(), 1));
        CHECK(is_valid_rgb24_dims(1, 1));
        CHECK(is_valid_rgb24_dims(kMaxRgbDim, 1));
        CHECK(!is_valid_rgb24_dims(kMaxRgbDim + 1, 1));
        CHECK(is_valid_rgb24_dims(1, kMaxRgbDim));
        CHECK(!is_valid_rgb24_dims(1, kMaxRgbDim + 1));
        // 26754^2 * 3 = 2,147,329,548 <= INT_MAX; 26755^2 * 3 = 2,147,490,075 > INT_MAX
        CHECK(is_valid_rgb24_dims(26754, 26754));
        CHECK(!is_valid_rgb24_dims(26755, 26755));
        CHECK(!is_valid_rgb24_dims(30000, 30000));

        // 1px padded ROI INT_MAX overflow rejection in ncnn_from_pixels_roi_resize_c3:
        // frame_w=INT_MAX/3, frame_h=1 passes frame validation, but pad_h=2 overflows int32.
        {
            const uint8_t dummy_rgb[3] = {10, 20, 30};
            CHECK(ncnn_from_pixels_roi_resize_c3(
                      dummy_rgb, ncnn::Mat::PIXEL_RGB, kMaxRgbDim, 1,
                      0, 0, kMaxRgbDim, 1, 2, 2).empty());
            CHECK(ncnn_from_pixels_roi_resize_c3(
                      dummy_rgb, ncnn::Mat::PIXEL_RGB, 1, kMaxRgbDim,
                      0, 0, 1, kMaxRgbDim, 2, 2).empty());
            const ncnn::Mat ok_1px = ncnn_from_pixels_roi_resize_c3(
                dummy_rgb, ncnn::Mat::PIXEL_RGB, 1, 1, 0, 0, 1, 1, 4, 4);
            CHECK(!ok_1px.empty() && ok_1px.w == 4 && ok_1px.h == 4 && ok_1px.c == 3);
        }

        // load_ncnn_net_with_probe helpers (single-net and multi-net overloads)
        {
            CHECK(kVulkanWarmupPasses == 3);
            ncnn::Net test_net;
            std::string perr;
            int load_calls = 0;
            int probe_calls = 0;
            CHECK(!load_ncnn_net_with_probe(
                test_net, {"Test component", "dummy_model", false, 2},
                [&](std::string&) {
                    ++load_calls;
                    return true;
                },
                [&]() {
                    ++probe_calls;
                    return false;
                },
                perr));
            CHECK(load_calls == 1 && probe_calls == 1);
            CHECK(perr == "Test component inference probe failed for dummy_model");

            perr.clear();
            CHECK(load_ncnn_net_with_probe(
                test_net, {"Test component", "dummy_model", false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            CHECK(perr.empty());

            // Multi-net overload: empty/null rejection, success, and Vulkan parity mismatch rejection
            ncnn::Net net_a;
            ncnn::Net net_b;
            CHECK(!load_ncnn_net_with_probe(
                std::initializer_list<ncnn::Net*>{},
                {"Multi component", {}, false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            CHECK(!load_ncnn_net_with_probe(
                {&net_a, nullptr},
                {"Multi component", {}, false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            perr.clear();
            CHECK(!load_ncnn_net_with_probe(
                {&net_a, &net_b},
                {"Multi component", {}, false, 2},
                [&](std::string&) {
                    net_b.opt.use_vulkan_compute = !net_a.opt.use_vulkan_compute;
                    return true;
                },
                [&]() { return true; },
                perr));
            CHECK(perr.find("Vulkan backend mismatch") != std::string::npos);

            perr.clear();
            CHECK(load_ncnn_net_with_probe(
                {&net_a, &net_b},
                {"Multi component", {}, false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            CHECK(perr.empty());
        }

        // Tensor validation & logical element count helper (vs alignment-padded Mat::total())
        ncnn::Mat empty_m;
        CHECK(!is_unpacked_fp32_mat(empty_m));
        CHECK(ncnn_flat_fp32_elements(empty_m) == 0);

        ncnn::Mat vec8(8);
        CHECK(is_unpacked_fp32_mat(vec8));
        CHECK(ncnn_flat_fp32_elements(vec8) == 8);
        // Simulate alignment-padded cstep larger than w * h: helper must still report 8, not 16.
        vec8.cstep = 16;
        CHECK(vec8.total() == 16);
        CHECK(ncnn_flat_fp32_elements(vec8) == 8);

        ncnn::Mat mat2d(18, 2016);
        CHECK(ncnn_flat_fp32_elements(mat2d) == 18u * 2016u);

        ncnn::Mat mat3d(8, 8, 3);
        CHECK(is_unpacked_fp32_mat(mat3d));
        CHECK(ncnn_flat_fp32_elements(mat3d) == 0); // c != 1

        ncnn::Mat mat4d(4, 4, 2, 1);
        CHECK(is_unpacked_fp32_mat(mat4d));
        CHECK(ncnn_flat_fp32_elements(mat4d) == 0); // d != 1

        ncnn::Mat packed(8, static_cast<size_t>(4), 4);
        CHECK(!is_unpacked_fp32_mat(packed));
        CHECK(ncnn_flat_fp32_elements(packed) == 0);

        ncnn::Mat fp16(8, static_cast<size_t>(2), 1);
        CHECK(!is_unpacked_fp32_mat(fp16));
        CHECK(ncnn_flat_fp32_elements(fp16) == 0);

        // ncnn_pad_constant skips copy_make_border when all borders are 0
        ncnn::Net dummy_net;
        dummy_net.opt.num_threads = 2;
        ncnn::Mat src_img(4, 4, 3);
        src_img.fill(1.0f);
        ncnn::Mat unpadded = ncnn_pad_constant(src_img, 0, 0, 0, 0, 0.0f, dummy_net);
        CHECK(unpadded.data == src_img.data);
        ncnn::Mat padded = ncnn_pad_constant(src_img, 1, 1, 2, 2, 7.0f, dummy_net);
        CHECK(padded.w == 8 && padded.h == 6 && padded.c == 3);
        CHECK(padded.channel(0)[0] == 7.0f);

        // Param text and 4-byte aligned weights
        alignas(16) unsigned char aligned_bin[32] = {};
        const char* param_ok = "7767517\n0 0\n";
        std::string merr;
        CHECK(!validate_ncnn_embedded_model(in_memory(nullptr, aligned_bin, sizeof(aligned_bin)), "test", merr));
        CHECK(!validate_ncnn_embedded_model(in_memory(param_ok, nullptr, sizeof(aligned_bin)), "test", merr));
        CHECK(!validate_ncnn_embedded_model(in_memory(param_ok, aligned_bin, 0), "test", merr));
        CHECK(!validate_ncnn_embedded_model(in_memory("", aligned_bin, sizeof(aligned_bin)), "test", merr));
        for (size_t off : {1u, 2u, 3u}) {
            CHECK(!validate_ncnn_embedded_model(in_memory(param_ok, aligned_bin + off, sizeof(aligned_bin) - off), "test", merr));
        }
        CHECK(validate_ncnn_embedded_model(in_memory(param_ok, aligned_bin, sizeof(aligned_bin)), "test", merr));

        // Bounded EmbeddedModelData validation without NUL terminator
        const std::vector<unsigned char> non_nul_param = {'7', '7', '6', '7', '5', '1', '7', '\n', '0', ' ', '0', '\n'};
        std::string verr;
        EmbeddedModelData em{"test", non_nul_param.data(), non_nul_param.size(), aligned_bin, sizeof(aligned_bin)};
        CHECK(validate_ncnn_embedded_model(em, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", nullptr, 12, aligned_bin, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 0, aligned_bin, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), kMaxNcnnParamMemBytes, aligned_bin, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 12, nullptr, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 12, aligned_bin, 0}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 12, aligned_bin + 1, 31}, "test", verr));
    }

    // 2. Unloaded / null / zero-dimension / negative-dimension / inverted-ROI guards
    {
        std::vector<uint8_t> rgb(64 * 64 * 3, 128);

        FaceDetector fd;
        CHECK(!fd.is_loaded());
        CHECK(fd.detect_rgb(rgb.data(), 64, 64).empty());
        CHECK(fd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(fd.detect_rgb(rgb.data(), 0, 64).empty());
        CHECK(fd.detect_rgb(rgb.data(), 64, 0).empty());
        CHECK(fd.detect_rgb(rgb.data(), -32, -32).empty());
        const std::vector<uint8_t> unloaded_1x1(1 * 1 * 3, 128);
        const std::vector<uint8_t> unloaded_8x64(8 * 64 * 3, 128);
        const std::vector<uint8_t> unloaded_64x8(64 * 8 * 3, 128);
        CHECK(fd.detect_rgb(unloaded_1x1.data(), 1, 1).empty());
        CHECK(fd.detect_rgb(unloaded_8x64.data(), 8, 64).empty());
        CHECK(fd.detect_rgb(unloaded_64x8.data(), 64, 8).empty());

        HandDetector hd;
        CHECK(!hd.is_loaded());
        CHECK(hd.detect_rgb(rgb.data(), 64, 64).empty());
        CHECK(hd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(hd.detect_rgb(rgb.data(), 0, 64).empty());
        CHECK(hd.detect_rgb(rgb.data(), 64, 0).empty());
        CHECK(hd.detect_rgb(rgb.data(), -16, 64).empty());
        CHECK(hd.detect_rgb(rgb.data(), 64, 64, 0.5f, 0).empty());
        CHECK(hd.detect_rgb(rgb.data(), 64, 64, 0.5f, -2).empty());

        EmotionClassifier ec;
        CHECK(!ec.is_loaded());
        auto check_default_pred = [](const EmotionPrediction& p) {
            CHECK(p.top_index == 5 && p.top_confidence == 0.0f && !p.has_va);
        };
        check_default_pred(ec.predict_roi_rgb(rgb.data(), 64, 64, 0, 0, 64, 64));
        check_default_pred(ec.predict_roi_rgb(nullptr, 64, 64, 0, 0, 64, 64));
        check_default_pred(ec.predict_roi_rgb(rgb.data(), 0, 64, 0, 0, 64, 64));
        check_default_pred(ec.predict_roi_rgb(rgb.data(), 64, 0, 0, 0, 64, 64));
        check_default_pred(ec.predict_roi_rgb(rgb.data(), -64, 64, 0, 0, 64, 64));
        check_default_pred(ec.predict_roi_rgb(rgb.data(), std::numeric_limits<int>::max(), 64, 0, 0, 64, 64));
        // Out-of-bounds and inverted ROIs while unloaded
        check_default_pred(ec.predict_roi_rgb(rgb.data(), 64, 64, -50, -50, 200, 200));
        check_default_pred(ec.predict_roi_rgb(rgb.data(), 64, 64, 50, 50, 10, 10));
        check_default_pred(ec.predict_roi_rgb(rgb.data(), 64, 64, 32, 32, 32, 32));
    }

    // 3. Truncated / misaligned / null / empty load_from_memory buffers
    {
        alignas(16) unsigned char bin_buf[64] = {};
        const char* minimal_param = "7767517\n0 0\n";
        const char* bogus_param = "not a valid ncnn param file";
        const char* truncated_param = "7767517\n1 1\nConvolution conv0 1 1 in0 out0 0=8 1=3\n";
        std::string err;

        FaceDetector fd;
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(nullptr, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(minimal_param, nullptr, sizeof(bin_buf)), false, 2, err));
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(minimal_param, bin_buf, 0), false, 2, err));
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory("", bin_buf, sizeof(bin_buf)), false, 2, err));
        for (size_t off : {1u, 2u, 3u}) {
            CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(minimal_param, bin_buf + off, sizeof(bin_buf) - off), false, 2, err));
        }
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(bogus_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(truncated_param, bin_buf, 8), false, 2, err));
        CHECK(!fd.is_loaded() && fd.backend_label().empty());

        HandDetector hd;
        CHECK(!hd.load_from_memory(in_memory(nullptr, bin_buf, sizeof(bin_buf)),
                                   in_memory(minimal_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!hd.load_from_memory(in_memory(minimal_param, bin_buf, sizeof(bin_buf)),
                                   in_memory(nullptr, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!hd.load_from_memory(in_memory(minimal_param, bin_buf + 1, sizeof(bin_buf) - 1),
                                   in_memory(minimal_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!hd.load_from_memory(in_memory(minimal_param, bin_buf, sizeof(bin_buf)),
                                   in_memory(minimal_param, bin_buf + 2, sizeof(bin_buf) - 2), false, 2, err));
        CHECK(!hd.load_from_memory(in_memory(bogus_param, bin_buf, sizeof(bin_buf)),
                                   in_memory(bogus_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!hd.load_from_memory(in_memory(truncated_param, bin_buf, 8),
                                   in_memory(truncated_param, bin_buf, 8), false, 2, err));
        CHECK(!hd.is_loaded() && hd.backend_label().empty());

        EmotionClassifier ec;
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(nullptr, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(minimal_param, nullptr, sizeof(bin_buf)), false, 2, err));
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(minimal_param, bin_buf, 0), false, 2, err));
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(minimal_param, bin_buf + 3, sizeof(bin_buf) - 3), false, 2, err));
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(bogus_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(truncated_param, bin_buf, 8), false, 2, err));
        // Empty graph ("7767517\n0 0\n") fails probe_inference cleanly and clears model_name_
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(minimal_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!fd.is_loaded() && fd.backend_label().empty() && fd.model_name().empty());
        CHECK(!hd.load_from_memory(in_memory(minimal_param, bin_buf, sizeof(bin_buf)),
                                   in_memory(minimal_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!hd.is_loaded() && hd.backend_label().empty());
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(minimal_param, bin_buf, sizeof(bin_buf)), false, 2, err));
        CHECK(!ec.is_loaded() && ec.backend_label().empty() && ec.model_name().empty());
    }

    // 4. Real model exercises: truncated bin rejection, aligned in-memory load, thread clamping, out-of-bounds/inverted ROIs
    std::vector<uint8_t> rgb64(64 * 64 * 3, 120);
    std::string err;

    // FaceDetector: real param + truncated bin rejected; real aligned in-memory load + thread clamping + null/zero dims
    {
        std::string param_txt;
        std::vector<unsigned char> bin_bytes;
        CHECK(read_file_text(models_dir / "RetinaFace_mobile320.ncnn.param", param_txt));
        CHECK(read_file_bytes(models_dir / "RetinaFace_mobile320.ncnn.bin", bin_bytes));

        FaceDetector fd;
        // Truncated bin buffer (16 bytes) must fail cleanly without OOB reads
        alignas(16) unsigned char trunc_bin[16] = {};
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(param_txt.c_str(), trunc_bin, sizeof(trunc_bin)), false, 2, err));
        CHECK(!fd.is_loaded());

        // Real in-memory load with negative cpu_threads -> clamped to 1T on CPU
        CHECK(fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(param_txt.c_str(), bin_bytes.data(), bin_bytes.size()), false, -8, err));
        CHECK(fd.is_loaded());
        CHECK(fd.backend_label().find("ncnn CPU 1T") != std::string::npos);

        // Null / zero / negative / int32-overflow dims, 1x1/2x2 images, & non-finite thresholds return safely
        CHECK(fd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 0, 64).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 0).empty());
        CHECK(fd.detect_rgb(rgb64.data(), -10, 64).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 30000, 30000).empty());
        CHECK(fd.detect_rgb(rgb64.data(), std::numeric_limits<int>::max() / 3 + 1, 1).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, std::numeric_limits<float>::quiet_NaN(), 0.4f).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, 0.45f, std::numeric_limits<float>::quiet_NaN()).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, std::numeric_limits<float>::infinity(), 0.4f).empty());
        // conf_thres > 1.0f short-circuits immediately (matching HandDetector::detect_rgb)
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, 1.01f, 0.4f).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, 2.5f, 0.4f).empty());
        // Sub-9px dimensions short-circuit before resize/inference (cannot pass >= 8.0f box filter)
        std::vector<uint8_t> exact_1x1(1 * 1 * 3, 128);
        std::vector<uint8_t> exact_8x64(8 * 64 * 3, 128);
        std::vector<uint8_t> exact_64x8(64 * 8 * 3, 128);
        CHECK(fd.detect_rgb(exact_1x1.data(), 1, 1).empty());
        CHECK(fd.detect_rgb(exact_8x64.data(), 8, 64).empty());
        CHECK(fd.detect_rgb(exact_64x8.data(), 64, 8).empty());
        CHECK(fd.detect_rgb(exact_1x1.data(), 1, 1, 0.0f, 0.4f).empty());
        CHECK(fd.detect_rgb(exact_8x64.data(), 8, 64, 0.0f, 0.4f).empty());
        CHECK(fd.detect_rgb(exact_64x8.data(), 64, 8, 0.0f, 0.4f).empty());

        std::vector<uint8_t> small_buf(64 * 9 * 3, 128);
        CHECK(fd.detect_rgb(small_buf.data(), 2, 2, 0.0f, 0.4f).empty());
        CHECK(fd.detect_rgb(small_buf.data(), 1, 64, 0.0f, 0.4f).empty());
        CHECK(fd.detect_rgb(small_buf.data(), 64, 1, 0.0f, 0.4f).empty());
        CHECK(fd.detect_rgb(small_buf.data(), 8, 8, 0.0f, 0.4f).empty());
        // Exact 9x9 minimum valid dimension runs cleanly
        (void)fd.detect_rgb(small_buf.data(), 9, 9, 0.0f, 0.4f);
        (void)fd.detect_rgb(rgb64.data(), 64, 64);

        // Bounded EmbeddedModelData overload (using non-NUL-terminated param copy)
        const std::vector<unsigned char> non_nul_param(param_txt.begin(), param_txt.end());
        const EmbeddedModelData bounded_face{
            "RetinaFace_mobile320",
            non_nul_param.data(),
            non_nul_param.size(),
            bin_bytes.data(),
            bin_bytes.size(),
        };
        CHECK(fd.load_from_memory(FaceModelKind::RetinaFace320, bounded_face, false, 2, err));
        CHECK(fd.is_loaded() && fd.model_name() == "RetinaFace_mobile320");
        (void)fd.detect_rgb(rgb64.data(), 64, 64);

        // The kind stays when a model is unloaded, so its boxes are never taken for those of SCRFD
        CHECK(!fd.load_from_memory(FaceModelKind::Scrfd10gKps, EmbeddedModelData{}, false, 2, err));
        CHECK(!fd.is_loaded() && fd.kind() == FaceModelKind::RetinaFace320);

        // Huge cpu_threads -> clamped to 64T on CPU
        CHECK(fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(param_txt.c_str(), bin_bytes.data(), bin_bytes.size()), false, 4096, err));
        CHECK(fd.is_loaded());
        CHECK(fd.backend_label().find("ncnn CPU 64T") != std::string::npos);

        // Failed reload must clear model_name_ as well
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, in_memory(param_txt.c_str(), trunc_bin, sizeof(trunc_bin)), false, 2, err));
        CHECK(!fd.is_loaded() && fd.backend_label().empty() && fd.model_name().empty());
    }

    // FaceDetector SCRFD: short-circuit conf_thres > 1.0f and anchor-free decode safety
    {
        FaceDetector scrfd;
        CHECK(scrfd.load(FaceModelKind::Scrfd2_5gKps,
                         (models_dir / "scrfd_2.5g_kps.ncnn.param").string(),
                         (models_dir / "scrfd_2.5g_kps.ncnn.bin").string(),
                         false, 2, err));
        CHECK(scrfd.is_loaded());
        CHECK(scrfd.detect_rgb(rgb64.data(), 64, 64, 1.01f, 0.4f).empty());
        CHECK(scrfd.detect_rgb(rgb64.data(), 64, 64, 2.5f, 0.4f).empty());
        std::vector<uint8_t> scrfd_1x1(1 * 1 * 3, 128);
        std::vector<uint8_t> scrfd_8x64(8 * 64 * 3, 128);
        std::vector<uint8_t> scrfd_64x8(64 * 8 * 3, 128);
        CHECK(scrfd.detect_rgb(scrfd_1x1.data(), 1, 1).empty());
        CHECK(scrfd.detect_rgb(scrfd_8x64.data(), 8, 64).empty());
        CHECK(scrfd.detect_rgb(scrfd_64x8.data(), 64, 8).empty());
        CHECK(scrfd.detect_rgb(scrfd_1x1.data(), 1, 1, 0.0f, 0.4f).empty());
        CHECK(scrfd.detect_rgb(scrfd_8x64.data(), 8, 64, 0.0f, 0.4f).empty());
        CHECK(scrfd.detect_rgb(scrfd_64x8.data(), 64, 8, 0.0f, 0.4f).empty());

        std::vector<uint8_t> scrfd_small(64 * 9 * 3, 128);
        CHECK(scrfd.detect_rgb(scrfd_small.data(), 1, 64, 0.0f, 0.4f).empty());
        CHECK(scrfd.detect_rgb(scrfd_small.data(), 64, 1, 0.0f, 0.4f).empty());
        CHECK(scrfd.detect_rgb(scrfd_small.data(), 8, 8, 0.0f, 0.4f).empty());
        (void)scrfd.detect_rgb(scrfd_small.data(), 9, 9, 0.0f, 0.4f);
        (void)scrfd.detect_rgb(rgb64.data(), 64, 64, 0.0f, 0.4f);
    }

    // FaceDetector files: any target size is clamped, and a failed reload leaves nothing of the old model
    {
        const auto file = [&](const char* name) { return (models_dir / name).string(); };
        FaceDetector fd;
        CHECK(fd.load(FaceModelKind::Scrfd2_5gKps, file("scrfd_2.5g_kps.ncnn.param"), file("scrfd_2.5g_kps.ncnn.bin"),
                      kAllowVulkan, 0, err, std::numeric_limits<int>::max()));
        CHECK(fd.is_loaded() && !fd.backend_label().empty() && !fd.model_name().empty());
        (void)fd.detect_rgb(rgb64.data(), 64, 64);
        CHECK(!fd.load(FaceModelKind::RetinaFace320, file("missing.param"), file("missing.bin"), false, 2, err));
        CHECK(!fd.is_loaded() && fd.backend_label().empty() && fd.model_name().empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64).empty());
    }

    // FaceDetector SCRFD 10g: exact-sized 1x1, 8x64, and 64x8 inputs cleanly return empty
    {
        FaceDetector scrfd10;
        CHECK(scrfd10.load(FaceModelKind::Scrfd10gKps,
                           (models_dir / "scrfd_10g_kps.ncnn.param").string(),
                           (models_dir / "scrfd_10g_kps.ncnn.bin").string(),
                           false, 2, err));
        CHECK(scrfd10.is_loaded());
        const std::vector<uint8_t> buf_1x1(1 * 1 * 3, 128);
        const std::vector<uint8_t> buf_8x64(8 * 64 * 3, 128);
        const std::vector<uint8_t> buf_64x8(64 * 8 * 3, 128);
        CHECK(scrfd10.detect_rgb(buf_1x1.data(), 1, 1).empty());
        CHECK(scrfd10.detect_rgb(buf_8x64.data(), 8, 64).empty());
        CHECK(scrfd10.detect_rgb(buf_64x8.data(), 64, 8).empty());
        CHECK(scrfd10.detect_rgb(buf_1x1.data(), 1, 1, 0.0f, 0.4f).empty());
        CHECK(scrfd10.detect_rgb(buf_8x64.data(), 8, 64, 0.0f, 0.4f).empty());
        CHECK(scrfd10.detect_rgb(buf_64x8.data(), 64, 8, 0.0f, 0.4f).empty());
    }

    // EmotionClassifier: real param + truncated bin rejected; real load + out-of-bounds & inverted ROIs
    {
        std::string param_txt;
        std::vector<unsigned char> bin_bytes;
        CHECK(read_file_text(models_dir / "mbf_va_mtl.ncnn.param", param_txt));
        CHECK(read_file_bytes(models_dir / "mbf_va_mtl.ncnn.bin", bin_bytes));

        EmotionClassifier ec;
        alignas(16) unsigned char trunc_bin[16] = {};
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(param_txt.c_str(), trunc_bin, sizeof(trunc_bin)), false, 2, err));
        CHECK(!ec.is_loaded());

        // Real in-memory load with negative thread count clamped to 1T
        CHECK(ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(param_txt.c_str(), bin_bytes.data(), bin_bytes.size()), false, -1, err));
        CHECK(ec.is_loaded());
        CHECK(ec.backend_label().find("ncnn CPU 1T") != std::string::npos);

        // Valid ROI
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, 8, 8, 56, 56)));
        // Out-of-bounds ROIs (negative coords, beyond right/bottom, completely outside frame)
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, -40, -40, 20, 20)));
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, 30, 30, 500, 500)));
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, -200, -200, -50, -50)));
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, 200, 200, 300, 300)));
        // Inverted & zero-area ROIs
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, 50, 50, 10, 10)));
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, 32, 32, 32, 32)));
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, 63, 63, 63, 63)));
        // Null / zero / overflow frame dims return default neutral prediction safely
        auto bad0 = ec.predict_roi_rgb(nullptr, 64, 64, 0, 0, 64, 64);
        CHECK(bad0.top_index == 5 && bad0.top_confidence == 0.0f);
        auto bad1 = ec.predict_roi_rgb(rgb64.data(), 0, 64, 0, 0, 64, 64);
        CHECK(bad1.top_index == 5 && bad1.top_confidence == 0.0f);
        auto bad2 = ec.predict_roi_rgb(rgb64.data(), 64, -1, 0, 0, 64, 64);
        CHECK(bad2.top_index == 5 && bad2.top_confidence == 0.0f);
        auto bad3 = ec.predict_roi_rgb(rgb64.data(), 30000, 30000, 0, 0, 64, 64);
        CHECK(bad3.top_index == 5 && bad3.top_confidence == 0.0f);

        // Bounded EmbeddedModelData overload (non-NUL-terminated param) and model_name_ clear on failure
        const std::vector<unsigned char> non_nul_param(param_txt.begin(), param_txt.end());
        const EmbeddedModelData bounded_emo{
            "mbf_va_mtl",
            non_nul_param.data(),
            non_nul_param.size(),
            bin_bytes.data(),
            bin_bytes.size(),
        };
        CHECK(ec.load_from_memory(EmotionModelKind::MbfVaMtl, bounded_emo, false, 2, err));
        CHECK(ec.is_loaded() && ec.model_name() == "mbf_va_mtl");
        CHECK(is_valid_prediction(ec.predict_roi_rgb(rgb64.data(), 64, 64, 8, 8, 56, 56)));
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, in_memory(param_txt.c_str(), trunc_bin, sizeof(trunc_bin)), false, 2, err));
        CHECK(!ec.is_loaded() && ec.backend_label().empty() && ec.model_name().empty());
    }

    // HandDetector: real param + truncated bin rejected; real load + thread clamping + null/zero/1x1 guards
    {
        std::string palm_param, hand_param;
        std::vector<unsigned char> palm_bin, hand_bin;
        CHECK(read_file_text(models_dir / "palm_full.ncnn.param", palm_param));
        CHECK(read_file_bytes(models_dir / "palm_full.ncnn.bin", palm_bin));
        CHECK(read_file_text(models_dir / "hand_full.ncnn.param", hand_param));
        CHECK(read_file_bytes(models_dir / "hand_full.ncnn.bin", hand_bin));

        HandDetector hd;
        alignas(16) unsigned char trunc_bin[16] = {};
        CHECK(!hd.load_from_memory(in_memory(palm_param.c_str(), trunc_bin, sizeof(trunc_bin)),
                                   in_memory(hand_param.c_str(), hand_bin.data(), hand_bin.size()), false, 2, err));
        CHECK(!hd.is_loaded());
        CHECK(!hd.load_from_memory(in_memory(palm_param.c_str(), palm_bin.data(), palm_bin.size()),
                                   in_memory(hand_param.c_str(), trunc_bin, sizeof(trunc_bin)), false, 2, err));
        CHECK(!hd.is_loaded());

        // Real in-memory load with huge cpu_threads clamped to 64T (CPU)
        CHECK(hd.load_from_memory(in_memory(palm_param.c_str(), palm_bin.data(), palm_bin.size()),
                                  in_memory(hand_param.c_str(), hand_bin.data(), hand_bin.size()), false, 999, err));
        CHECK(hd.is_loaded());
        CHECK(hd.backend_label().find("ncnn CPU 64T") != std::string::npos);

        CHECK(hd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(hd.detect_rgb(rgb64.data(), 0, 64).empty());
        CHECK(hd.detect_rgb(rgb64.data(), 64, 0).empty());
        CHECK(hd.detect_rgb(rgb64.data(), 30000, 30000).empty());
        CHECK(hd.detect_rgb(rgb64.data(), 64, 64, 0.5f, 0).empty());
        // Huge max_hands must not OOM in nms_palm_regions() reserve()
        (void)hd.detect_rgb(rgb64.data(), 64, 64, 0.0f, std::numeric_limits<int>::max());
        CHECK(hd.detect_rgb(rgb64.data(), 64, 64, std::numeric_limits<float>::quiet_NaN(), 2).empty());
        CHECK(hd.detect_rgb(rgb64.data(), 64, 64, -std::numeric_limits<float>::infinity(), 2).empty());
        // palm_thres > 1.0f early-returns empty; boundary thresholds 1.0f and < 0.0f remain safe
        CHECK(hd.detect_rgb(rgb64.data(), 64, 64, 1.01f, 2).empty());
        CHECK(hd.detect_rgb(rgb64.data(), 64, 64, 2.5f, 2).empty());
        (void)hd.detect_rgb(rgb64.data(), 64, 64, 1.0f, 2);
        (void)hd.detect_rgb(rgb64.data(), 64, 64, -0.5f, 2);
        std::vector<uint8_t> one_px(3, 128);
        std::vector<uint8_t> two_px(2 * 2 * 3, 180);
        std::vector<uint8_t> three_px(3 * 3 * 3, 180);
        std::vector<uint8_t> four_px(4 * 4 * 3, 180);
        (void)hd.detect_rgb(one_px.data(), 1, 1, 0.0f, 2);
        (void)hd.detect_rgb(two_px.data(), 2, 2, 0.0f, 2);
        (void)hd.detect_rgb(three_px.data(), 3, 3, 0.0f, 2);
        (void)hd.detect_rgb(four_px.data(), 4, 4, 0.0f, 2);
        (void)hd.detect_rgb(rgb64.data(), 64, 64);

        // Exercise both interior branchless and boundary-clamped warp_quad paths on a larger image,
        // plus edge-adjacent hand warp quads right against 0 and width-1 / height-1 (3x192, 192x3,
        // 4x192, 192x4, and 192x192 border strips with palm_thres=0.0f and max_hands=INT_MAX).
        std::vector<uint8_t> rgb320(320 * 240 * 3);
        for (size_t i = 0; i < rgb320.size(); ++i) {
            rgb320[i] = static_cast<uint8_t>((i * 37) & 0xFF);
        }
        const auto many_hands = hd.detect_rgb(rgb320.data(), 320, 240, 0.0f, 16);
        for (const auto& h : many_hands) {
            CHECK(std::isfinite(h.cx) && std::isfinite(h.cy) && std::isfinite(h.size));
            for (const auto& pt : h.points) {
                CHECK(std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z));
            }
        }

        // Edge-adjacent warp quads near x=0, x=width-1, y=0, y=height-1 under ASan/UBSan
        {
            struct EdgeGeom {
                int w;
                int h;
            };
            const EdgeGeom edge_geoms[] = {
                {3, 192},
                {192, 3},
                {4, 192},
                {192, 4},
                {192, 192},
            };
            for (const auto& g : edge_geoms) {
                std::vector<uint8_t> edge_img(static_cast<size_t>(g.w) * static_cast<size_t>(g.h) * 3, 20);
                for (int y = 0; y < g.h; ++y) {
                    for (int x = 0; x < g.w; ++x) {
                        const bool on_edge = (x < 2 || x >= g.w - 2 || y < 2 || y >= g.h - 2);
                        if (on_edge) {
                            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(g.w) +
                                                static_cast<size_t>(x)) * 3;
                            edge_img[idx + 0] = 235;
                            edge_img[idx + 1] = 190;
                            edge_img[idx + 2] = 155;
                        }
                    }
                }
                const int edge_max_hands = (g.w == 3 && g.h == 192)
                                               ? std::numeric_limits<int>::max()
                                               : 16;
                const auto edge_hands = hd.detect_rgb(edge_img.data(), g.w, g.h, 0.0f, edge_max_hands);
                for (const auto& h : edge_hands) {
                    CHECK(std::isfinite(h.cx) && std::isfinite(h.cy) && std::isfinite(h.size));
                    for (const auto& pt : h.points) {
                        CHECK(std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z));
                    }
                }
            }
        }

        // Bounded EmbeddedModelData overload (non-NUL-terminated params) & reentrant concurrent detect_rgb
        const std::vector<unsigned char> non_nul_palm(palm_param.begin(), palm_param.end());
        const std::vector<unsigned char> non_nul_hand(hand_param.begin(), hand_param.end());
        const EmbeddedModelData bounded_palm{
            "palm_full", non_nul_palm.data(), non_nul_palm.size(), palm_bin.data(), palm_bin.size()};
        const EmbeddedModelData bounded_hand{
            "hand_full", non_nul_hand.data(), non_nul_hand.size(), hand_bin.data(), hand_bin.size()};
        CHECK(hd.load_from_memory(bounded_palm, bounded_hand, false, 2, err));
        CHECK(hd.is_loaded());

        // Exercise reentrancy across two concurrent threads (including palm threshold 0.0f to run warp + hand_net)
        std::thread t1([&] { (void)hd.detect_rgb(rgb64.data(), 64, 64, 0.0f, 1); });
        std::thread t2([&] { (void)hd.detect_rgb(rgb64.data(), 64, 64, 0.0f, 1); });
        t1.join();
        t2.join();

        // Also exercise optional Vulkan path in non-ASan Release builds
        if (kAllowVulkan) {
            CHECK(hd.load_from_memory(in_memory(palm_param.c_str(), palm_bin.data(), palm_bin.size()),
                                      in_memory(hand_param.c_str(), hand_bin.data(), hand_bin.size()), true, 2, err));
            CHECK(hd.is_loaded());
            (void)hd.detect_rgb(rgb64.data(), 64, 64);

            // Loading falls back to the CPU when GPU landmarks do not repeat (fp16 made them random on
            // some GPUs), so a usable GPU must still be in use here.
            const bool on_gpu = hd.backend_label().find("Vulkan") != std::string::npos;
            CHECK(on_gpu == resolve_ncnn_backend(true, 2).use_vulkan);
            std::cout << "Hand backend: " << hd.backend_label() << "\n";
        }
    }

    // Golden results: what every model makes of the test photo on the CPU. They are the same with 1, 2 and 8 threads.
    {
        FrameRGB photo;
        CHECK(load_jpeg_file((models_dir / "test.jpg").string(), photo, err));
        const uint8_t* const pixels = photo.data.data();
        const int w = photo.width, h = photo.height;
        const auto file = [&](const std::string& name) { return (models_dir / name).string(); };
        const auto near = [](float value, float expected, float tolerance) {
            if (std::abs(value - expected) <= tolerance) return true;
            std::cerr << "Got " << value << ", expected " << expected << " +/- " << tolerance << "\n";
            return false;
        };

        // Exactly one face, inside the picture, with landmarks inside the picture
        const auto golden_face = [&](FaceModelKind kind, const std::string& name, const std::array<float, 4>& box, float score) {
            FaceDetector detector;
            CHECK(detector.load(kind, file(name + ".ncnn.param"), file(name + ".ncnn.bin"), false, 2, err));
            CHECK(detector.backend_label().find("ncnn CPU 2T") != std::string::npos);
            const auto faces = detector.detect_rgb(pixels, w, h, 0.45f);
            CHECK(faces.size() == 1);
            const FaceBox& f = faces[0];
            std::cout << name << ": (" << f.x1 << ", " << f.y1 << ")-(" << f.x2 << ", " << f.y2 << ") " << f.score << "\n";
            CHECK(near(f.x1, box[0], 6.0f) && near(f.y1, box[1], 6.0f) && near(f.x2, box[2], 6.0f) && near(f.y2, box[3], 6.0f));
            CHECK(near(f.score, score, 0.03f));
            CHECK(f.has_landmarks);
            for (const auto& lm : f.landmarks) CHECK(lm.x >= f.x1 && lm.x <= f.x2 && lm.y >= f.y1 && lm.y <= f.y2);
            // Threshold 0 decodes every proposal of every stride
            for (const auto& d : detector.detect_rgb(pixels, w, h, 0.0f)) {
                CHECK(std::isfinite(d.score) && d.x2 - d.x1 >= 8.0f && d.y2 - d.y1 >= 8.0f);
                CHECK(d.x1 >= 0.0f && d.y1 >= 0.0f && d.x2 <= static_cast<float>(w - 1) && d.y2 <= static_cast<float>(h - 1));
            }
            return f;
        };
        const FaceBox face = golden_face(FaceModelKind::Scrfd10gKps, "scrfd_10g_kps", {309, 82, 481, 307}, 0.840f);
        golden_face(FaceModelKind::Scrfd2_5gKps, "scrfd_2.5g_kps", {307, 83, 478, 305}, 0.799f);
        golden_face(FaceModelKind::RetinaFace320, "RetinaFace_mobile320", {303, 75, 476, 301}, 0.9995f);

        const auto [x1, y1, x2, y2] = compute_emotion_roi(face, true, w, h);
        const auto golden_emotion = [&](EmotionModelKind kind, const std::string& name) {
            EmotionClassifier classifier;
            CHECK(classifier.load(kind, file(name + ".ncnn.param"), file(name + ".ncnn.bin"), false, 2, err));
            const EmotionPrediction p = classifier.predict_roi_rgb(pixels, w, h, x1, y1, x2, y2);
            CHECK(is_valid_prediction(p));
            std::cout << name << ": " << kEmotionNames[p.top_index] << " " << p.top_confidence << ", Neutral "
                      << p.probs[kNeutralEmotionIndex] << ", V " << p.valence << ", A " << p.arousal << "\n";
            return p;
        };
        const EmotionPrediction enet = golden_emotion(EmotionModelKind::EnetB0BestVgaf, "enet_b0_8_best_vgaf");
        CHECK(std::string(kEmotionNames[enet.top_index]) == "Anger" && near(enet.top_confidence, 0.444f, 0.05f));
        // Neutral wins only narrowly here, so its score is checked and not that it wins
        const EmotionPrediction mbf = golden_emotion(EmotionModelKind::MbfVaMtl, "mbf_va_mtl");
        CHECK(near(mbf.probs[kNeutralEmotionIndex], 0.320f, 0.05f));
        CHECK(mbf.has_va && near(mbf.valence, -0.12f, 0.05f) && near(mbf.arousal, 0.13f, 0.05f));

        // No hands in the picture. Threshold 0 takes any palm proposal, which runs the landmark model too.
        HandDetector hands;
        CHECK(hands.load(file("palm_full.ncnn.param"), file("palm_full.ncnn.bin"), file("hand_full.ncnn.param"), file("hand_full.ncnn.bin"),
                         false, 2, err));
        CHECK(hands.detect_rgb(pixels, w, h, 0.42f, 2).empty());
        CHECK(hands.detect_rgb(pixels, w, h, 0.50f, 2).empty());
        const auto forced = hands.detect_rgb(pixels, w, h, 0.0f, 2);
        CHECK(forced.size() <= 2);
        for (const auto& hand : forced) {
            CHECK(hand.palm_score >= 0.0f && hand.palm_score <= 1.0f);
            CHECK(hand.landmark_score >= 0.0f && hand.landmark_score <= 1.0f);
            CHECK(std::isfinite(hand.cx) && std::isfinite(hand.cy) && std::isfinite(hand.size) && hand.size > 0.0f);
            for (const auto& pt : hand.points) CHECK(std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z));
        }

        // Pictures that are too small and parameters that make no sense find nothing
        const std::vector<uint8_t> small(64 * 3, 200);
        CHECK(hands.detect_rgb(small.data(), 1, 1, 0.0f, 2).empty());
        CHECK(hands.detect_rgb(small.data(), 64, 1, 0.0f, 2).empty());
        CHECK(hands.detect_rgb(small.data(), 1, 64, 0.0f, 2).empty());
        CHECK(hands.detect_rgb(small.data(), 2, 2, 0.42f, 2).empty());
        CHECK(hands.detect_rgb(small.data(), 2, 2, 0.0f, 2).empty());
        CHECK(hands.detect_rgb(pixels, w, h, 0.0f, 0).empty());
        CHECK(hands.detect_rgb(pixels, w, h, 0.0f, -1).empty());
        CHECK(hands.detect_rgb(pixels, w, h, 1.01f, 2).empty());
        CHECK(hands.detect_rgb(pixels, w, h, std::numeric_limits<float>::quiet_NaN(), 2).empty());
        CHECK(hands.detect_rgb(pixels, w, h, std::numeric_limits<float>::infinity(), 2).empty());
        CHECK(hands.detect_rgb(pixels, w, h, -std::numeric_limits<float>::infinity(), 2).empty());

        // A failed reload (good palm model, missing hand model) leaves nothing of the old models
        CHECK(!hands.load(file("palm_full.ncnn.param"), file("palm_full.ncnn.bin"), file("missing.param"), file("missing.bin"), false, 2, err));
        CHECK(!hands.is_loaded() && hands.backend_label().empty());
        CHECK(hands.detect_rgb(pixels, w, h, 0.0f, 2).empty());
    }

    // A GPU that keeps failing is replaced by the CPU, so no feature stays off until a restart
    if (kAllowVulkan && resolve_ncnn_backend(true, 2).use_vulkan) {
        FrameRGB photo;
        CHECK(load_jpeg_file((models_dir / "test.jpg").string(), photo, err));
        const auto file = [&](const char* name) { return (models_dir / name).string(); };
        // `works` runs the model once and tells whether it gave a result.
        const auto check_failover = [&](auto& model, const auto& works) {
            const auto on_gpu = [&] { return model.backend_label().find("Vulkan") != std::string::npos; };
            CHECK(on_gpu() && works());
            ModelFaults::fail_next_runs(model, GpuFailover::kMaxFailures - 1);
            for (int i = 1; i < GpuFailover::kMaxFailures; ++i) CHECK(!works());
            CHECK(works() && on_gpu()); // a success in between starts the count again
            ModelFaults::fail_next_runs(model, GpuFailover::kMaxFailures);
            for (int i = 1; i < GpuFailover::kMaxFailures; ++i) CHECK(!works() && on_gpu());
            CHECK(works() && !on_gpu());
            CHECK(works());
        };

        std::string param;
        std::vector<unsigned char> bin;
        for (const auto& [kind, name] : {std::pair{FaceModelKind::Scrfd2_5gKps, "scrfd_2.5g_kps"},
                                         {FaceModelKind::RetinaFace320, "RetinaFace_mobile320"}}) {
            FaceDetector face;
            CHECK(read_file_text(file(name) + ".ncnn.param", param) && read_file_bytes(file(name) + ".ncnn.bin", bin));
            CHECK(face.load_from_memory(kind, in_memory(param.c_str(), bin.data(), bin.size()), true, 2, err));
            param.assign(param.size(), '?'); // only the weights must outlive loading
            check_failover(face, [&] { return !face.detect_rgb(photo.data.data(), photo.width, photo.height).empty(); });
        }

        EmotionClassifier emotion;
        CHECK(emotion.load(EmotionModelKind::MbfVaMtl, file("mbf_va_mtl.ncnn.param"), file("mbf_va_mtl.ncnn.bin"), true, 2, err));
        check_failover(emotion, [&] { return emotion.predict_roi_rgb(photo.data.data(), photo.width, photo.height, 300, 80, 480, 300).top_confidence > 0.0f; });

        // Threshold 0 finds "hands" in any picture
        HandDetector hand;
        CHECK(hand.load(file("palm_full.ncnn.param"), file("palm_full.ncnn.bin"), file("hand_full.ncnn.param"), file("hand_full.ncnn.bin"), true, 2, err));
        check_failover(hand, [&] { return !hand.detect_rgb(photo.data.data(), photo.width, photo.height, 0.0f, 16).empty(); });
    }

    std::cout << "All vision detector, classifier, and ncnn_loader tests passed!\n";
    return 0;
}
