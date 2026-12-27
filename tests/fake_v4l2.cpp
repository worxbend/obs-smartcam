#include "fake_v4l2.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstring>
#include <deque>
#include <mutex>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>

extern "C" {
int __real_ioctl(int fd, unsigned long request, ...);
void* __real_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset);
int __real_poll(pollfd* fds, nfds_t count, int timeout_ms);
int __wrap_ioctl(int fd, unsigned long request, ...);
void* __wrap_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset);
int __wrap_poll(pollfd* fds, nfds_t count, int timeout_ms);
}

namespace {

using fake_v4l2::Frame;
using fake_v4l2::Settings;

constexpr uint32_t kOffsetStep = 1 << 20; // buffer i is mapped at offset i * kOffsetStep

struct State {
    std::mutex mu;
    std::condition_variable cv;
    Settings set;
    std::vector<void*> memory;
    std::deque<uint32_t> queued;    // waiting for a picture
    std::deque<v4l2_buffer> filled; // waiting for DQBUF
    bool streaming = false;
    int times_started = 0;
    int pictures_taken = 0;
};

State& state() {
    static State s;
    return s;
}

bool is_fake(int fd) {
    struct stat st{}, null_st{};
    return fd >= 0 && ::fstat(fd, &st) == 0 && S_ISCHR(st.st_mode) &&
           ::stat(fake_v4l2::kDevice, &null_st) == 0 && st.st_rdev == null_st.st_rdev;
}

bool fill_next(State& s, const Frame& frame) {
    if (!s.streaming || s.queued.empty() || frame.bytes.size() > s.set.buffer_length) return false;
    const uint32_t index = s.queued.front();
    s.queued.pop_front();
    std::copy(frame.bytes.begin(), frame.bytes.end(), static_cast<uint8_t*>(s.memory[index]));
    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = frame.index.value_or(index);
    buf.flags = frame.flags;
    buf.bytesused = frame.bytesused.value_or(static_cast<uint32_t>(frame.bytes.size()));
    s.filled.push_back(buf);
    return true;
}

int fail(int error) {
    errno = error;
    return -1;
}

int fake_ioctl(State& s, unsigned long request, void* arg) {
    if (const auto it = s.set.errors.find(request); it != s.set.errors.end()) return fail(it->second);
    const auto accepts = [&](uint32_t format) {
        return std::find(s.set.formats.begin(), s.set.formats.end(), format) != s.set.formats.end();
    };
    switch (request) {
        case VIDIOC_QUERYCAP: {
            auto& cap = *static_cast<v4l2_capability*>(arg);
            cap = {};
            std::memcpy(cap.card, "Fake Cam", 8);
            std::memcpy(cap.driver, "fake", 4);
            std::memcpy(cap.bus_info, "usb-fake", 8);
            cap.capabilities = V4L2_CAP_DEVICE_CAPS | V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING;
            cap.device_caps = s.set.caps;
            return 0;
        }
        case VIDIOC_ENUM_FMT: {
            auto& desc = *static_cast<v4l2_fmtdesc*>(arg);
            if (desc.index >= s.set.formats.size()) return fail(EINVAL);
            desc.pixelformat = s.set.formats[desc.index];
            return 0;
        }
        case VIDIOC_S_FMT:
        case VIDIOC_G_FMT: {
            auto& pix = static_cast<v4l2_format*>(arg)->fmt.pix;
            if (request == VIDIOC_G_FMT || !accepts(pix.pixelformat)) pix.pixelformat = s.set.other_format;
            pix.width = s.set.width;
            pix.height = s.set.height;
            pix.bytesperline = s.set.bytesperline;
            return 0;
        }
        case VIDIOC_S_PARM:
            static_cast<v4l2_streamparm*>(arg)->parm.capture.timeperframe = s.set.frame_time;
            return 0;
        case VIDIOC_REQBUFS:
            static_cast<v4l2_requestbuffers*>(arg)->count = s.set.buffer_count;
            s.memory.assign(s.set.buffer_count, nullptr);
            s.queued.clear();
            s.filled.clear();
            return 0;
        case VIDIOC_QUERYBUF: {
            auto& buf = *static_cast<v4l2_buffer*>(arg);
            buf.length = s.set.buffer_length;
            buf.m.offset = buf.index * kOffsetStep;
            return 0;
        }
        case VIDIOC_QBUF:
            s.queued.push_back(static_cast<v4l2_buffer*>(arg)->index);
            return 0;
        case VIDIOC_DQBUF:
            if (s.filled.empty()) return fail(EAGAIN);
            *static_cast<v4l2_buffer*>(arg) = s.filled.front();
            s.filled.pop_front();
            ++s.pictures_taken;
            return 0;
        case VIDIOC_STREAMON:
            s.streaming = true;
            ++s.times_started;
            return 0;
        case VIDIOC_STREAMOFF:
            s.streaming = false;
            s.queued.clear();
            s.filled.clear();
            return 0;
        default:
            return fail(ENOTTY);
    }
}

} // namespace

int __wrap_ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    void* const arg = va_arg(args, void*);
    va_end(args);
    if (!is_fake(fd)) return __real_ioctl(fd, request, arg);
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    return fake_ioctl(s, request, arg);
}

void* __wrap_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) {
    if (!is_fake(fd)) return __real_mmap(addr, length, prot, flags, fd, offset);
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    if (s.set.mmap_error != 0) {
        errno = s.set.mmap_error;
        return MAP_FAILED;
    }
    void* const memory = __real_mmap(nullptr, length, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    s.memory.at(static_cast<size_t>(offset) / kOffsetStep) = memory;
    return memory;
}

int __wrap_poll(pollfd* fds, nfds_t count, int timeout_ms) {
    if (count != 1 || !is_fake(fds[0].fd)) return __real_poll(fds, count, timeout_ms);
    State& s = state();
    std::unique_lock<std::mutex> lk(s.mu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        if (s.set.poll_error != 0) return fail(s.set.poll_error);
        if (s.set.poll_events) {
            fds[0].revents = *s.set.poll_events;
            return 1;
        }
        if (s.filled.empty() && !s.set.stream.empty()) {
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            lk.lock();
            if (!s.set.stream.empty()) fill_next(s, Frame{s.set.stream});
        }
        if (!s.filled.empty()) {
            fds[0].revents = POLLIN;
            return 1;
        }
        if (s.cv.wait_until(lk, deadline) == std::cv_status::timeout) return 0;
    }
}

namespace fake_v4l2 {

void reset() {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    s.set = Settings{};
    s.streaming = false;
    s.queued.clear();
    s.filled.clear();
    s.times_started = 0;
}

void change(const std::function<void(Settings&)>& edit) {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    edit(s.set);
    s.cv.notify_all();
}

bool push(const Frame& frame) {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const bool filled = fill_next(s, frame);
    s.cv.notify_all();
    return filled;
}

size_t buffers_in_driver() {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    return s.queued.size() + s.filled.size();
}

int pictures_taken() {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    return s.pictures_taken;
}

bool streaming() {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    return s.streaming;
}

int times_started() {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    return s.times_started;
}

} // namespace fake_v4l2
