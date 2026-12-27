#include "device_select.hpp"

#include "features/format_utils.hpp"

namespace ofe {
namespace {

bool resolve_device_by_index(const std::vector<VideoDeviceInfo>& devs,
                             int idx,
                             std::string& chosen_path) {
    for (const auto& d : devs) {
        if (d.index == idx) {
            chosen_path = d.path;
            return true;
        }
    }
    return false;
}

bool select_device_interactive(const std::vector<VideoDeviceInfo>& devs,
                               const DeviceSelectIO& io,
                               std::string& chosen_path,
                               std::string& err) {
    std::ostream& out = io.out ? *io.out : std::cout;
    auto is_stopped = [&]() -> bool {
        return io.stop_requested && io.stop_requested();
    };

    out << "Select device index [0]: " << std::flush;
    if (is_stopped()) {
        out << "\n" << std::flush;
        err = "Interrupted";
        return false;
    }

    if (io.wait_for_input) {
        const InputWaitStatus wait_status = io.wait_for_input();
        if (wait_status == InputWaitStatus::Interrupted || is_stopped()) {
            out << "\n" << std::flush;
            err = "Interrupted";
            return false;
        }
        if (wait_status == InputWaitStatus::Error) {
            err = "Device selection aborted (poll error on stdin)";
            return false;
        }
    }

    std::string line;
    if (!io.in || !std::getline(*io.in, line)) {
        if (is_stopped()) {
            out << "\n" << std::flush;
            err = "Interrupted";
        } else {
            err = "Device selection aborted (EOF or read error on stdin)";
        }
        return false;
    }
    if (is_stopped()) {
        out << "\n" << std::flush;
        err = "Interrupted";
        return false;
    }

    const std::string trimmed = trim(line);
    if (trimmed.empty()) {
        chosen_path = devs.front().path;
        return true;
    }

    int idx = -1;
    if (!parse_strict_int(trimmed, idx) || idx < 0) {
        err = "Invalid numeric selection: " + trimmed;
        return false;
    }
    if (!resolve_device_by_index(devs, idx, chosen_path)) {
        err = "Invalid selection: " + trimmed;
        return false;
    }
    return true;
}

} // namespace

void print_devices(const std::vector<VideoDeviceInfo>& devs, std::ostream& out) {
    if (devs.empty()) {
        out << "No V4L2 video capture devices found.\n";
        return;
    }
    out << "Available video capture devices:\n";
    for (const auto& d : devs) {
        out << "  [" << d.index << "] " << d.path << " — " << d.name << " (";
        for (size_t i = 0; i < d.formats.size(); ++i) {
            if (i > 0) out << ", ";
            out << d.formats[i];
        }
        out << ") [" << d.bus_info << "]\n";
    }
}

bool select_device(std::string_view device_arg,
                   const DeviceSelectIO& io,
                   std::string& chosen_path,
                   std::string& err) {
    if (device_arg.rfind("/dev/", 0) == 0) {
        chosen_path = std::string(device_arg);
        return true;
    }

    int requested_idx = -1;
    if (!device_arg.empty() &&
        (!parse_strict_int(trim(device_arg), requested_idx) || requested_idx < 0)) {
        err = "Invalid --device argument: " + std::string(device_arg);
        return false;
    }

    const auto devs = io.list_devices ? io.list_devices() : std::vector<VideoDeviceInfo>{};
    if (io.stop_requested && io.stop_requested()) {
        err = "Interrupted";
        return false;
    }
    if (devs.empty()) {
        err = "No V4L2 video capture devices found under /dev/video*";
        return false;
    }

    if (!device_arg.empty()) {
        if (!resolve_device_by_index(devs, requested_idx, chosen_path)) {
            err = "Device index out of range: " + std::string(device_arg);
            return false;
        }
        return true;
    }

    std::ostream& out = io.out ? *io.out : std::cout;
    print_devices(devs, out);
    if (!(io.is_interactive && io.is_interactive())) {
        chosen_path = devs.front().path;
        out << "Non-interactive stdin: auto-selected [0] " << chosen_path << "\n";
        return true;
    }
    return select_device_interactive(devs, io, chosen_path, err);
}

} // namespace ofe
