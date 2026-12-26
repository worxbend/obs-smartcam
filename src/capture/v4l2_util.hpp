#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <linux/videodev2.h>
#include <string>
#include <sys/ioctl.h>
#include <system_error>

namespace ofe {

inline int xioctl(int fd, unsigned long req, void* arg) {
    int r = 0;
    do {
        r = ::ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

inline std::string errno_message(int err_no) {
    return std::generic_category().message(err_no);
}

// Drivers may fill a text field completely, without a terminator.
template <size_t N>
std::string v4l2_string(const uint8_t (&arr)[N]) {
    const char* p = reinterpret_cast<const char*>(arr);
    return std::string(p, ::strnlen(p, N));
}

// What this device node can do; `capabilities` alone also covers its sibling nodes.
inline uint32_t v4l2_node_caps(const v4l2_capability& cap) {
    return (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
}

} // namespace ofe
