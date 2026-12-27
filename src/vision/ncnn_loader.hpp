#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "net.h"
#include "vision/embedded_models.hpp"
#include "vision/gpu_failover.hpp"
#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif

namespace ofe {

constexpr size_t kMaxNcnnParamMemBytes = 4 * 1024 * 1024; // 4 MiB safety ceiling for in-memory .param text
constexpr int kVulkanWarmupPasses = 3;

struct NcnnBackendConfig {
    bool use_vulkan = false;
    int gpu_index = -1;
    int cpu_threads = 1;
};

inline int clamp_ncnn_threads(int cpu_threads) {
    return std::clamp(cpu_threads, 1, 64);
}

// Validate RGB24 dimensions so row strides (width * 3) and total byte count
// (width * height * 3) stay within signed 32-bit int limits assumed by ncnn pixel loaders.
inline bool is_valid_rgb24_dims(int width, int height) {
    constexpr int kMaxRgbDim = std::numeric_limits<int>::max() / 3;
    if (width <= 0 || height <= 0 || width > kMaxRgbDim || height > kMaxRgbDim) {
        return false;
    }
    return static_cast<int64_t>(width) * static_cast<int64_t>(height) * 3 <=
           static_cast<int64_t>(std::numeric_limits<int>::max());
}

// Resolve Vulkan vs CPU configuration.
// Picks ncnn's default GPU index and rejects software/CPU Vulkan devices (type() == 3, e.g. llvmpipe).
NcnnBackendConfig resolve_ncnn_backend(bool request_vulkan, int cpu_threads);

void apply_ncnn_options(ncnn::Net& net, const NcnnBackendConfig& cfg);

// Derive a human-readable backend label from the actually loaded ncnn::Net options.
std::string format_ncnn_backend_label(const std::string& prefix, const ncnn::Net& net);

// Validate a bounded EmbeddedModelData descriptor using explicit param_size (no strnlen):
// - param_data must be non-null and 0 < param_size < kMaxNcnnParamMemBytes
// - bin_data must be non-null, bin_size > 0, and 4-byte aligned (ncnn zero-copy weight reference)
bool validate_ncnn_embedded_model(const EmbeddedModelData& model,
                                  const char* label,
                                  std::string& err);

// Validate memory buffer preconditions before passing to ncnn::DataReaderFromMemory:
// - param_mem must be non-null, non-empty, and NUL-terminated within kMaxNcnnParamMemBytes
// - bin_mem must be non-null, non-empty, and 4-byte aligned (ncnn zero-copy weight reference)
bool validate_ncnn_memory_buffers(const char* param_mem,
                                  const unsigned char* bin_mem,
                                  size_t bin_size,
                                  size_t& out_param_len,
                                  const char* label,
                                  std::string& err);

// Validate that an ncnn::Mat contains unpacked float32 elements (elemsize == 4, elempack == 1).
inline bool is_unpacked_fp32_mat(const ncnn::Mat& m) {
    return !m.empty() && m.elemsize == 4 && m.elempack == 1;
}

// Compute the exact logical element count (w * h) of a single-channel, depth-1, unpacked
// float32 ncnn::Mat without alignment padding from Mat::total().
// Returns 0 if the tensor is invalid or does not match c == 1, d == 1, w > 0, h > 0.
inline size_t ncnn_flat_fp32_elements(const ncnn::Mat& m) {
    if (!is_unpacked_fp32_mat(m) || m.c != 1 || m.d != 1 || m.w <= 0 || m.h <= 0) {
        return 0;
    }
    const size_t uw = static_cast<size_t>(m.w);
    const size_t uh = static_cast<size_t>(m.h);
    if (uw > std::numeric_limits<size_t>::max() / uh) {
        return 0;
    }
    return uw * uh;
}

// Pad an ncnn::Mat with a constant border value using a CPU ncnn::Option matching
// net.opt.num_threads. Skips ncnn::copy_make_border when all borders are 0.
ncnn::Mat ncnn_pad_constant(const ncnn::Mat& src,
                            int top, int bottom, int left, int right,
                            float value,
                            const ncnn::Net& net);

bool load_ncnn_net_files(ncnn::Net& net,
                         const std::string& param_path,
                         const std::string& bin_path,
                         const char* label,
                         std::string& err);

bool load_ncnn_net_memory(ncnn::Net& net,
                          const char* param_mem,
                          size_t param_len,
                          const unsigned char* bin_mem,
                          size_t bin_size,
                          const char* label,
                          std::string& err);

// Attempt loading using resolved backend; if Vulkan loading fails, clear all nets and retry once on CPU.
// On final failure, clear all nets before returning false.
template <typename AttemptFn, typename ClearAllFn>
inline bool load_ncnn_with_fallback(bool request_vulkan,
                                    int cpu_threads,
                                    AttemptFn&& attempt_load,
                                    ClearAllFn&& clear_all,
                                    std::string& err) {
    const NcnnBackendConfig cfg = resolve_ncnn_backend(request_vulkan, cpu_threads);
    if (attempt_load(cfg, err)) {
        return true;
    }
    if (cfg.use_vulkan) {
        clear_all();
        NcnnBackendConfig cpu_cfg;
        cpu_cfg.use_vulkan = false;
        cpu_cfg.gpu_index = -1;
        cpu_cfg.cpu_threads = cfg.cpu_threads;
        std::string cpu_err;
        if (attempt_load(cpu_cfg, cpu_err)) {
            err.clear();
            return true;
        }
        err = cpu_err;
    }
    clear_all();
    return false;
}

struct NcnnNetLoadConfig {
    const char* component_label = "ncnn model";
    std::string_view model_name;
    bool use_vulkan = false;
    int cpu_threads = 1;
};

// Load one or more ncnn::Nets with resolved backend, enforce `use_vulkan_compute` parity
// across all nets, run inference/Vulkan warmup probes, and fall back once to CPU on failure.
template <typename LoadNetsFn, typename ProbeFn>
inline bool load_ncnn_net_with_probe(std::initializer_list<ncnn::Net*> nets,
                                     const NcnnNetLoadConfig& load_cfg,
                                     LoadNetsFn&& load_nets,
                                     ProbeFn&& probe,
                                     std::string& err) {
    const char* label = load_cfg.component_label ? load_cfg.component_label : "ncnn model";
    const std::string suffix =
        load_cfg.model_name.empty() ? std::string() : (" for " + std::string(load_cfg.model_name));
    if (nets.size() == 0) {
        err = std::string(label) + " received no ncnn nets" + suffix;
        return false;
    }
    for (ncnn::Net* net : nets) {
        if (!net) {
            err = std::string(label) + " received null ncnn net" + suffix;
            return false;
        }
    }
    auto clear_all = [&]() {
        for (ncnn::Net* net : nets) {
            net->clear();
        }
    };
    return load_ncnn_with_fallback(
        load_cfg.use_vulkan, load_cfg.cpu_threads,
        [&](const NcnnBackendConfig& cfg, std::string& attempt_err) {
            for (ncnn::Net* net : nets) {
                apply_ncnn_options(*net, cfg);
            }
            if (!load_nets(attempt_err)) {
                return false;
            }
            const bool expected_vk = (*nets.begin())->opt.use_vulkan_compute;
            for (ncnn::Net* net : nets) {
                if (net->opt.use_vulkan_compute != expected_vk) {
                    attempt_err = std::string(label) +
                                  " Vulkan backend mismatch across nets" + suffix;
                    return false;
                }
            }
            const int probe_passes = expected_vk ? kVulkanWarmupPasses : 1;
            for (int pass = 0; pass < probe_passes; ++pass) {
                if (!probe()) {
                    attempt_err = std::string(label) +
                                  (pass == 0 ? " inference probe failed"
                                             : " Vulkan warmup probe failed") +
                                  suffix;
                    return false;
                }
            }
            if (expected_vk) {
                // The CPU only pads and converts small tensors now: waking helper threads costs more than it saves.
                for (ncnn::Net* net : nets) net->opt.num_threads = 1;
            }
            return true;
        },
        clear_all,
        err);
}

// Single-net convenience overload delegating to the multi-net loader.
template <typename LoadNetFn, typename ProbeFn>
inline bool load_ncnn_net_with_probe(ncnn::Net& net,
                                     const NcnnNetLoadConfig& load_cfg,
                                     LoadNetFn&& load_net,
                                     ProbeFn&& probe,
                                     std::string& err) {
    return load_ncnn_net_with_probe(
        {&net}, load_cfg,
        std::forward<LoadNetFn>(load_net),
        std::forward<ProbeFn>(probe),
        err);
}

// Call after every load: if `net` ended up on the GPU, `failover` can move it to the CPU with `load_on_cpu`.
inline void arm_failover(GpuFailover& failover, const ncnn::Net& net, GpuFailover::LoadOnCpu load_on_cpu) {
    failover.reset(net.opt.use_vulkan_compute ? std::move(load_on_cpu) : nullptr);
}

struct NcnnOutputSlot {
    const char* name = nullptr;
    ncnn::Mat* dst = nullptr;
    bool required = true;
};

#if NCNN_VULKAN
struct VkAllocatorsGuard {
    const ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::VkAllocator* blob = nullptr;
    ncnn::VkAllocator* staging = nullptr;

    explicit VkAllocatorsGuard(const ncnn::VulkanDevice* dev) : vkdev(dev) {
        if (vkdev) {
            blob = vkdev->acquire_blob_allocator();
            staging = vkdev->acquire_staging_allocator();
        }
    }
    ~VkAllocatorsGuard() {
        if (vkdev) {
            if (blob) vkdev->reclaim_blob_allocator(blob);
            if (staging) vkdev->reclaim_staging_allocator(staging);
        }
    }

    // Declare the guard before the Extractor, the VkCompute and the GPU mats, so that they are gone when it reclaims.
    void use_for(ncnn::Extractor& ex) const {
        ex.set_blob_vkallocator(blob);
        ex.set_workspace_vkallocator(blob);
        ex.set_staging_vkallocator(staging);
    }
    ncnn::Option download_option(const ncnn::Net& net) const {
        ncnn::Option opt = net.opt;
        opt.blob_vkallocator = blob;
        opt.workspace_vkallocator = blob;
        opt.staging_vkallocator = staging;
        opt.use_packing_layout = false;
        return opt;
    }

    VkAllocatorsGuard(const VkAllocatorsGuard&) = delete;
    VkAllocatorsGuard& operator=(const VkAllocatorsGuard&) = delete;
};
#endif

// Extract one or more output blobs from an ncnn::Net.
// When Vulkan compute is active, batches all extractions and downloads into a single
// ncnn::VkCompute submission (one submit_and_wait() instead of N round-trips).
bool extract_ncnn_outputs(const ncnn::Net& net,
                          const char* input_name,
                          const ncnn::Mat& in,
                          const NcnnOutputSlot* slots,
                          size_t count);

// Safe wrapper around ncnn::Mat::from_pixels_roi_resize for 3-channel RGB/BGR inputs.
// ncnn::resize_bilinear_c3 indexes (srcw - 2) and (srch - 2) whenever srcw != dst_w or
// srch != dst_h, which reads before `src` when roiw < 2 or roih < 2.
// For 1px-wide or 1px-tall ROIs, replicate edge pixels into a >=2x2 buffer first.
ncnn::Mat ncnn_from_pixels_roi_resize_c3(const uint8_t* rgb,
                                         int pixel_type,
                                         int frame_w,
                                         int frame_h,
                                         int roix,
                                         int roiy,
                                         int roiw,
                                         int roih,
                                         int dst_w,
                                         int dst_h);

ncnn::Mat ncnn_from_pixels_resize_c3(const uint8_t* rgb,
                                     int pixel_type,
                                     int width,
                                     int height,
                                     int dst_w,
                                     int dst_h);

} // namespace ofe
