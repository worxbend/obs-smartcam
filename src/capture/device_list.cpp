#include "capture/device_list.hpp"

#include "capture/v4l2_util.hpp"
#include "scoped_fd.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <linux/videodev2.h>
#include <optional>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <utility>

namespace ofe {

namespace {

constexpr uint32_t kMaxV4L2Formats = 256;

bool parse_video_device_number(std::string_view name, uint64_t& out_num) {
    constexpr std::string_view kPrefix = "video";
    if (!name.starts_with(kPrefix) || name.size() == kPrefix.size()) {
        return false;
    }
    const std::string_view suffix = name.substr(kPrefix.size());
    for (char c : suffix) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    uint64_t num = 0;
    const char* begin = suffix.data();
    const char* end = begin + suffix.size();
    const auto [ptr, res_ec] = std::from_chars(begin, end, num);
    if (res_ec != std::errc{} || ptr != end) {
        return false;
    }
    out_num = num;
    return true;
}

// Describes the node when it can stream pictures; its index is left for the caller.
std::optional<VideoDeviceInfo> probe_video_device(const std::string& dev_path) {
    ScopedFd fd(::open(dev_path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOCTTY));
    if (!fd.valid()) {
        fd.reset(::open(dev_path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY));
        if (!fd.valid()) return std::nullopt;
    }

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0 || !S_ISCHR(st.st_mode)) {
        return std::nullopt;
    }

    v4l2_capability cap{};
    if (xioctl(fd.get(), VIDIOC_QUERYCAP, &cap) != 0 || !has_v4l2_streaming_capture_caps(cap)) {
        return std::nullopt;
    }
    VideoDeviceInfo info;
    info.path = dev_path;
    info.name = v4l2_string(cap.card);
    info.driver = v4l2_string(cap.driver);
    info.bus_info = v4l2_string(cap.bus_info);

    for (uint32_t idx = 0; idx < kMaxV4L2Formats; ++idx) {
        v4l2_fmtdesc fmtdesc{};
        fmtdesc.index = idx;
        fmtdesc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (xioctl(fd.get(), VIDIOC_ENUM_FMT, &fmtdesc) != 0) {
            break;
        }
        info.formats.push_back(fourcc_to_string(fmtdesc.pixelformat));
    }
    if (info.formats.empty()) {
        return std::nullopt;
    }
    return info;
}

} // namespace

std::vector<VideoDeviceInfo> list_video_devices(const std::string& dev_dir) {
    struct VideoNode {
        uint64_t dev_num = 0;
        std::string path;
    };
    std::vector<VideoNode> nodes;
    std::error_code ec;
    std::filesystem::directory_iterator it(dev_dir, ec);
    const std::filesystem::directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        uint64_t dev_num = 0;
        if (parse_video_device_number(name, dev_num)) {
            nodes.push_back({dev_num, it->path().string()});
        }
    }
    std::sort(nodes.begin(), nodes.end(), [](const VideoNode& a, const VideoNode& b) {
        if (a.dev_num != b.dev_num) {
            return a.dev_num < b.dev_num;
        }
        return a.path < b.path;
    });

    std::vector<VideoDeviceInfo> result;
    for (const auto& node : nodes) {
        if (auto info = probe_video_device(node.path)) {
            info->index = static_cast<int>(result.size());
            result.push_back(std::move(*info));
        }
    }
    return result;
}

} // namespace ofe
