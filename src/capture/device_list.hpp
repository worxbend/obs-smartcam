#pragma once

#include <string>
#include <vector>

namespace ofe {

struct VideoDeviceInfo {
    int index = 0;
    std::string path;
    std::string name;
    std::string driver;
    std::string bus_info;
    std::vector<std::string> formats;
};

// Enumerate Linux V4L2 video capture devices (skips metadata-only nodes).
std::vector<VideoDeviceInfo> list_video_devices(const std::string& dev_dir = "/dev");

} // namespace ofe
