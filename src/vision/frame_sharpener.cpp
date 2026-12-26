#include "vision/frame_sharpener.hpp"

#include "features/sharpen.hpp"
#include "vision/ncnn_loader.hpp"

#if NCNN_VULKAN
#include <command.h>
#include <gpu.h>
#include <pipeline.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ofe {

#if NCNN_VULKAN
namespace {

// Works on packed RGB24 bytes, so no format conversion is needed: each invocation writes one 32-bit
// word, which covers parts of two pixels. ncnn adds the workgroup size declaration itself.
constexpr const char kShader[] = R"GLSL(#version 450
layout (binding = 0) readonly buffer src_blob { uint src[]; };
layout (binding = 1) writeonly buffer dst_blob { uint dst[]; };
layout (push_constant) uniform parameter { int width; int height; float strength; int words; } p;

uint byte_at(int i) { return (src[i >> 2] >> uint((i & 3) * 8)) & 255u; }

vec3 pixel(int x, int y)
{
    int i = (clamp(y, 0, p.height - 1) * p.width + clamp(x, 0, p.width - 1)) * 3;
    return vec3(uvec3(byte_at(i), byte_at(i + 1), byte_at(i + 2))) / 255.0;
}

uvec3 sharpen(int index)
{
    int x = index % p.width;
    int y = index / p.width;
    vec3 a = pixel(x, y - 1);
    vec3 b = pixel(x - 1, y);
    vec3 e = pixel(x, y);
    vec3 c = pixel(x + 1, y);
    vec3 d = pixel(x, y + 1);
    vec3 lo = min(min(a, b), min(c, d));
    vec3 hi = max(max(a, b), max(c, d));
    vec3 hit_min = min(lo, e) / max(4.0 * hi, vec3(1e-5));
    vec3 hit_max = (1.0 - max(hi, e)) / max(4.0 - 4.0 * lo, vec3(1e-5));
    vec3 lobes = -min(hit_min, hit_max);
    float lobe = max(-0.1875, max(lobes.r, max(lobes.g, lobes.b)));
    const vec3 k = vec3(0.5, 1.0, 0.5);
    float la = dot(a, k), lb = dot(b, k), lc = dot(c, k), ld = dot(d, k), le = dot(e, k);
    float range = max(le, max(max(la, lb), max(lc, ld))) - min(le, min(min(la, lb), min(lc, ld)));
    float noise = min(1.0, abs(0.25 * (la + lb + lc + ld) - le) / max(range, 1e-5));
    lobe *= p.strength * (1.0 - 0.5 * noise);
    vec3 v = (lobe * (a + b + c + d) + e) / (4.0 * lobe + 1.0);
    return uvec3(clamp(v, 0.0, 1.0) * 255.0 + 0.5);
}

void main()
{
    int word = int(gl_GlobalInvocationID.y) * 1024 + int(gl_GlobalInvocationID.x);
    if (word >= p.words) return;
    int first = word * 4;
    int total = p.width * p.height;
    int index = first / 3;
    uvec3 one = sharpen(min(index, total - 1));
    uvec3 two = sharpen(min(index + 1, total - 1));
    uint v = 0u;
    for (int i = 0; i < 4; i++)
    {
        int at = first + i - index * 3;
        v |= (at < 3 ? one[at] : two[at - 3]) << uint(i * 8);
    }
    dst[word] = v;
}
)GLSL";

constexpr int kDispatchWidth = 1024; // must match main() above; 2D keeps 4K under the group limit

} // namespace

struct FrameSharpener::Gpu {
    const ncnn::VulkanDevice* device = nullptr;
    std::unique_ptr<ncnn::Pipeline> pipeline;

    static std::unique_ptr<Gpu> create() {
        const NcnnBackendConfig cfg = resolve_ncnn_backend(true, 1);
        if (!cfg.use_vulkan) return nullptr;
        auto gpu = std::make_unique<Gpu>();
        gpu->device = ncnn::get_gpu_device(cfg.gpu_index);
        if (!gpu->device) return nullptr;
        ncnn::Option opt;
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(kShader, static_cast<int>(sizeof(kShader) - 1), opt, spirv) != 0) return nullptr;
        gpu->pipeline = std::make_unique<ncnn::Pipeline>(gpu->device);
        gpu->pipeline->set_local_size_xyz(32, 8, 1);
        if (gpu->pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), {}) != 0) return nullptr;
        return gpu;
    }

    bool run(const uint8_t* src, int width, int height, float strength, uint8_t* dst) const {
        const size_t bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
        const int words = static_cast<int>((bytes + 3) / 4);
        VkAllocatorsGuard allocs(device);
        if (!allocs.blob || !allocs.staging) return false;
        ncnn::Option opt;
        opt.use_vulkan_compute = true;
        opt.blob_vkallocator = allocs.blob;
        opt.workspace_vkallocator = allocs.blob;
        opt.staging_vkallocator = allocs.staging;

        // Whole words, as in all even-sized frames, go straight between the frames and the GPU buffers.
        const bool direct = bytes % 4 == 0;
        ncnn::Mat in = direct ? ncnn::Mat(words, const_cast<uint8_t*>(src), size_t{4}) : ncnn::Mat(words, size_t{4});
        ncnn::Mat out = direct ? ncnn::Mat(words, dst, size_t{4}) : ncnn::Mat(words, size_t{4});
        if (in.empty() || out.empty()) return false;
        if (!direct) std::memcpy(in.data, src, bytes);

        ncnn::VkMat gpu_in, gpu_out;
        ncnn::VkCompute cmd(device);
        cmd.record_clone(in, gpu_in, opt);
        gpu_out.create(words, size_t{4}, allocs.blob);
        if (gpu_in.empty() || gpu_out.empty()) return false;
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = width;
        constants[1].i = height;
        constants[2].f = strength;
        constants[3].i = words;
        ncnn::VkMat dispatch;
        dispatch.w = kDispatchWidth;
        dispatch.h = (words + kDispatchWidth - 1) / kDispatchWidth;
        dispatch.c = 1;
        cmd.record_pipeline(pipeline.get(), {gpu_in, gpu_out}, constants, dispatch);
        cmd.record_clone(gpu_out, out, opt);
        if (cmd.submit_and_wait() != 0 || out.empty()) return false;
        if (out.data != dst) std::memcpy(dst, out.data, bytes);
        return true;
    }

    // Trust the GPU only if it reproduces the CPU result, twice, on an awkward size.
    bool matches_cpu(float strength) const {
        constexpr int kW = 131, kH = 77;
        std::vector<uint8_t> src(kW * kH * 3), want(src.size()), got(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<uint8_t>((i * 37 + (i / 393) * 91) ^ (i >> 5));
        }
        sharpen_rgb(src.data(), kW, kH, strength, want.data());
        for (int pass = 0; pass < 2; ++pass) {
            if (!run(src.data(), kW, kH, strength, got.data())) return false;
            for (size_t i = 0; i < want.size(); ++i) {
                if (std::abs(int{want[i]} - int{got[i]}) > 1) return false;
            }
        }
        return true;
    }
};
#else
struct FrameSharpener::Gpu {
    bool run(const uint8_t*, int, int, float, uint8_t*) const { return false; }
};
#endif

FrameSharpener::FrameSharpener(float strength, bool use_vulkan) : strength_(std::clamp(strength, 0.0f, 1.0f)) {
#if NCNN_VULKAN
    if (use_vulkan) {
        gpu_ = Gpu::create();
        if (gpu_ && !gpu_->matches_cpu(strength_)) {
            std::fprintf(stderr, "Warning: GPU sharpening gave wrong results on this device; using the CPU\n");
            gpu_.reset();
        }
    }
#else
    (void)use_vulkan;
#endif
}

FrameSharpener::~FrameSharpener() = default;

void FrameSharpener::apply(const uint8_t* src, int width, int height, uint8_t* dst) {
    if (gpu_) {
        if (gpu_->run(src, width, height, strength_, dst)) return;
        std::fprintf(stderr, "\nWarning: GPU sharpening failed; continuing on the CPU\n");
        gpu_.reset();
    }
    sharpen_rgb(src, width, height, strength_, dst);
}

std::string FrameSharpener::backend_label() const {
#if NCNN_VULKAN
    if (gpu_) {
        return std::string("Vulkan GPU: ") + gpu_->device->info.device_name();
    }
#endif
    return "CPU";
}

} // namespace ofe
