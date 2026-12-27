#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#include "datareader.h"

namespace ofe {

NcnnBackendConfig resolve_ncnn_backend(bool request_vulkan, int cpu_threads) {
    NcnnBackendConfig cfg;
    cfg.cpu_threads = clamp_ncnn_threads(cpu_threads);
#if NCNN_VULKAN
    if (request_vulkan) {
        const int gpu_count = ncnn::get_gpu_count();
        if (gpu_count > 0) {
            const int gpu_idx = ncnn::get_default_gpu_index();
            if (gpu_idx >= 0 && gpu_idx < gpu_count &&
                ncnn::get_gpu_info(gpu_idx).type() != 3) {
                cfg.use_vulkan = true;
                cfg.gpu_index = gpu_idx;
            }
        }
    }
#else
    (void)request_vulkan;
#endif
    return cfg;
}

void apply_ncnn_options(ncnn::Net& net, const NcnnBackendConfig& cfg) {
    net.clear();
    net.opt = ncnn::Option();
    net.opt.use_vulkan_compute = cfg.use_vulkan;
#if NCNN_VULKAN
    if (cfg.use_vulkan && cfg.gpu_index >= 0) {
        net.opt.vulkan_device_index = cfg.gpu_index;
    }
#endif
    net.opt.use_fp16_packed = true;
    net.opt.use_fp16_storage = true;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_winograd_convolution = true;
    net.opt.use_sgemm_convolution = true;
    net.opt.num_threads = cfg.cpu_threads;
}

std::string format_ncnn_backend_label(const std::string& prefix, const ncnn::Net& net) {
#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute) {
        std::string dev_name;
        const int gpu_count = ncnn::get_gpu_count();
        const int idx = net.opt.vulkan_device_index;
        if (idx >= 0 && idx < gpu_count) {
            const char* raw = ncnn::get_gpu_info(idx).device_name();
            if (raw && raw[0] != '\0') {
                dev_name = raw;
            }
        }
        if (!dev_name.empty()) {
            return prefix + " (Vulkan GPU: " + dev_name + ")";
        }
        return prefix + " (Vulkan GPU)";
    }
#endif
    return prefix + " (ncnn CPU " + std::to_string(net.opt.num_threads) + "T)";
}

bool validate_ncnn_embedded_model(const EmbeddedModelData& model,
                                  const char* label,
                                  std::string& err) {
    if (!model.param_data || !model.bin_data || model.bin_size == 0) {
        err = std::string("Invalid embedded ") + label + " memory buffer";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(model.bin_data) % 4) != 0) {
        err = std::string("Embedded ") + label + " weight buffer must be 4-byte aligned";
        return false;
    }
    if (model.param_size == 0 || model.param_size >= kMaxNcnnParamMemBytes) {
        err = std::string("Embedded ") + label + " param buffer is empty or exceeds size limit";
        return false;
    }
    return true;
}

bool validate_ncnn_memory_buffers(const char* param_mem,
                                  const unsigned char* bin_mem,
                                  size_t bin_size,
                                  size_t& out_param_len,
                                  const char* label,
                                  std::string& err) {
    if (!param_mem || !bin_mem || bin_size == 0) {
        err = std::string("Invalid embedded ") + label + " memory buffer";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(bin_mem) % 4) != 0) {
        err = std::string("Embedded ") + label + " weight buffer must be 4-byte aligned";
        return false;
    }
    const size_t param_len = ::strnlen(param_mem, kMaxNcnnParamMemBytes);
    if (param_len == 0 || param_len >= kMaxNcnnParamMemBytes) {
        err = std::string("Embedded ") + label + " param buffer is empty or exceeds size limit";
        return false;
    }
    out_param_len = param_len;
    return true;
}

ncnn::Mat ncnn_pad_constant(const ncnn::Mat& src,
                            int top, int bottom, int left, int right,
                            float value,
                            const ncnn::Net& net) {
    if (src.empty()) {
        return {};
    }
    if (top == 0 && bottom == 0 && left == 0 && right == 0) {
        return src;
    }
    ncnn::Option cpu_opt;
    cpu_opt.use_vulkan_compute = false;
    cpu_opt.num_threads = clamp_ncnn_threads(net.opt.num_threads);
    ncnn::Mat dst;
    ncnn::copy_make_border(src, dst, top, bottom, left, right,
                           ncnn::BORDER_CONSTANT, value, cpu_opt);
    return dst;
}

bool load_ncnn_net_files(ncnn::Net& net,
                         const std::string& param_path,
                         const std::string& bin_path,
                         const char* label,
                         std::string& err) {
    if (net.load_param(param_path.c_str()) != 0) {
        err = std::string("Failed to load ") + label + " param: " + param_path;
        net.clear();
        return false;
    }
    if (net.load_model(bin_path.c_str()) != 0) {
        err = std::string("Failed to load ") + label + " bin: " + bin_path;
        net.clear();
        return false;
    }
    return true;
}

bool load_ncnn_net_memory(ncnn::Net& net,
                          const char* param_mem,
                          size_t param_len,
                          const unsigned char* bin_mem,
                          size_t bin_size,
                          const char* label,
                          std::string& err) {
    const unsigned char* param_cursor = reinterpret_cast<const unsigned char*>(param_mem);
    ncnn::DataReaderFromMemory param_dr(param_cursor, param_len);
    if (net.load_param(param_dr) != 0) {
        err = std::string("Failed to load embedded ") + label + " param";
        net.clear();
        return false;
    }
    const unsigned char* bin_cursor = bin_mem;
    ncnn::DataReaderFromMemory bin_dr(bin_cursor, bin_size);
    if (net.load_model(bin_dr) != 0 || bin_cursor == bin_mem) {
        err = std::string("Failed to load embedded ") + label + " weights";
        net.clear();
        return false;
    }
    return true;
}

namespace {

#if NCNN_VULKAN
bool extract_on_gpu(const ncnn::Net& net, const char* input_name, const ncnn::Mat& in, const NcnnOutputSlot* slots, size_t count) {
    const ncnn::VulkanDevice* vkdev = net.vulkan_device();
    // Declare allocators first so GPU Mats, VkCompute, and Extractor are destroyed before reclaim.
    VkAllocatorsGuard allocs(vkdev);
    if (!allocs.blob || !allocs.staging) {
        return false;
    }

    ncnn::Extractor ex = net.create_extractor();
    allocs.use_for(ex);

    if (ex.input(input_name, in) != 0) {
        return false;
    }

    ncnn::VkCompute cmd(vkdev);
    const ncnn::Option opt_dl = allocs.download_option(net);

    struct GpuOutput {
        ncnn::VkMat mat; // empty when a CPU layer produced the output
        bool extracted = false;
    };
    std::vector<GpuOutput> outputs(count);
    bool has_gpu_download = false;

    for (size_t i = 0; i < count; ++i) {
        if (!slots[i].name || !slots[i].dst) {
            if (slots[i].required) return false;
            continue;
        }
        const int ret = ex.extract(slots[i].name, outputs[i].mat, cmd);
        if (ret != 0) {
            if (slots[i].required) return false;
            continue;
        }
        outputs[i].extracted = true;
        if (!outputs[i].mat.empty()) {
            cmd.record_download(outputs[i].mat, *slots[i].dst, opt_dl);
            has_gpu_download = true;
        }
    }

    if (has_gpu_download || cmd.pending_dispatch_total() > 0) {
        if (cmd.submit_and_wait() != 0) {
            return false;
        }
    }

    for (size_t i = 0; i < count; ++i) {
        if (!outputs[i].extracted) continue;
        if (outputs[i].mat.empty()) {
            // Producer layer ran on CPU and already populated host blob_mats.
            if (ex.extract(slots[i].name, *slots[i].dst) != 0 && slots[i].required) {
                return false;
            }
        } else if (!slots[i].dst->empty() && slots[i].dst->elempack != 1) {
            ncnn::Mat unpacked;
            ncnn::convert_packing(*slots[i].dst, unpacked, 1, opt_dl);
            *slots[i].dst = unpacked;
        }
        if (slots[i].required && slots[i].dst->empty()) {
            return false;
        }
    }
    return true;
}
#endif

bool extract_on_cpu(const ncnn::Net& net, const char* input_name, const ncnn::Mat& in, const NcnnOutputSlot* slots, size_t count) {
    ncnn::Extractor ex = net.create_extractor();
    if (ex.input(input_name, in) != 0) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!slots[i].name || !slots[i].dst) {
            if (slots[i].required) return false;
            continue;
        }
        if ((ex.extract(slots[i].name, *slots[i].dst) != 0 || slots[i].dst->empty()) &&
            slots[i].required) {
            return false;
        }
    }
    return true;
}

} // namespace

bool extract_ncnn_outputs(const ncnn::Net& net,
                          const char* input_name,
                          const ncnn::Mat& in,
                          const NcnnOutputSlot* slots,
                          size_t count) {
    if (!input_name || in.empty() || !slots || count == 0) {
        return false;
    }

#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute && net.vulkan_device() != nullptr) {
        return extract_on_gpu(net, input_name, in, slots, count);
    }
#endif
    return extract_on_cpu(net, input_name, in, slots, count);
}

ncnn::Mat ncnn_from_pixels_roi_resize_c3(const uint8_t* rgb,
                                         int pixel_type,
                                         int frame_w,
                                         int frame_h,
                                         int roix,
                                         int roiy,
                                         int roiw,
                                         int roih,
                                         int dst_w,
                                         int dst_h) {
    if (!rgb || !is_valid_rgb24_dims(frame_w, frame_h) ||
        roix < 0 || roiy < 0 || roiw <= 0 || roih <= 0 ||
        roix > frame_w - roiw || roiy > frame_h - roih ||
        dst_w <= 0 || dst_h <= 0) {
        return {};
    }

    const int stride = frame_w * 3;
    if (roiw >= 2 && roih >= 2) {
        if (roix == 0 && roiy == 0 && roiw == frame_w && roih == frame_h) {
            return ncnn::Mat::from_pixels_resize(rgb, pixel_type, frame_w, frame_h, dst_w, dst_h);
        }
        if (static_cast<int64_t>(roiy) * stride + static_cast<int64_t>(roix) * 3 <=
            std::numeric_limits<int>::max()) {
            return ncnn::Mat::from_pixels_roi_resize(
                rgb, pixel_type, frame_w, frame_h, stride,
                roix, roiy, roiw, roih, dst_w, dst_h);
        }
    }

    if (roiw == dst_w && roih == dst_h) {
        const size_t offset = static_cast<size_t>(roiy) * static_cast<size_t>(stride) +
                              static_cast<size_t>(roix) * 3;
        return ncnn::Mat::from_pixels(rgb + offset, pixel_type, roiw, roih, stride);
    }

    const int pad_w = std::max(roiw, 2);
    const int pad_h = std::max(roih, 2);
    if (!is_valid_rgb24_dims(pad_w, pad_h)) {
        return {};
    }
    std::vector<uint8_t> padded(static_cast<size_t>(pad_w) * static_cast<size_t>(pad_h) * 3);
    for (int y = 0; y < pad_h; ++y) {
        const int sy = roiy + std::min(y, roih - 1);
        const uint8_t* src_row = rgb + static_cast<size_t>(sy) * static_cast<size_t>(stride);
        uint8_t* dst_row = padded.data() + static_cast<size_t>(y) * static_cast<size_t>(pad_w) * 3;
        for (int x = 0; x < pad_w; ++x) {
            const int sx = roix + std::min(x, roiw - 1);
            const uint8_t* sp = src_row + static_cast<size_t>(sx) * 3;
            uint8_t* dp = dst_row + static_cast<size_t>(x) * 3;
            dp[0] = sp[0];
            dp[1] = sp[1];
            dp[2] = sp[2];
        }
    }
    return ncnn::Mat::from_pixels_resize(padded.data(), pixel_type, pad_w, pad_h, dst_w, dst_h);
}

ncnn::Mat ncnn_from_pixels_resize_c3(const uint8_t* rgb,
                                     int pixel_type,
                                     int width,
                                     int height,
                                     int dst_w,
                                     int dst_h) {
    return ncnn_from_pixels_roi_resize_c3(rgb, pixel_type, width, height, 0, 0, width, height, dst_w, dst_h);
}

} // namespace ofe
