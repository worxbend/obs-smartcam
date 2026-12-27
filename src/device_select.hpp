#pragma once

#include "capture/v4l2_camera.hpp"

#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace ofe {

void print_devices(const std::vector<VideoDeviceInfo>& devs, std::ostream& out = std::cout);

enum class InputWaitStatus {
    Ready,
    Interrupted,
    Error,
};

struct DeviceSelectIO {
    std::function<std::vector<VideoDeviceInfo>()> list_devices;
    std::function<bool()> is_interactive;
    std::function<InputWaitStatus()> wait_for_input;
    std::function<bool()> stop_requested;
    std::istream* in = &std::cin;
    std::ostream* out = &std::cout;
};

// Picks the camera from --device (a path or an index); without it, asks on a terminal, else takes the first.
bool select_device(std::string_view device_arg,
                   const DeviceSelectIO& io,
                   std::string& chosen_path,
                   std::string& err);

} // namespace ofe
