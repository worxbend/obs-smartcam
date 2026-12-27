#include "capture/v4l2_camera.hpp"

#include "capture/frame_decode.hpp"
#include "capture/v4l2_util.hpp"
#include "features/limits.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <linux/videodev2.h>
#include <poll.h>
#include <span>
#include <sys/mman.h>
#include <sys/stat.h>
#include <turbojpeg.h>
#include <unistd.h>

namespace ofe {

namespace {

constexpr uint32_t kMaxV4L2Buffers = 32;
constexpr int kMinFps = 1;
constexpr int kMaxFps = 1000;

inline bool is_jpeg_pixfmt(uint32_t pixfmt) {
    return pixfmt == V4L2_PIX_FMT_MJPEG || pixfmt == V4L2_PIX_FMT_JPEG;
}

uint32_t round_v4l2_fps(uint32_t numerator, uint32_t denominator) {
    if (numerator == 0 || denominator == 0) {
        return 0;
    }
    const uint64_t num = numerator;
    const uint64_t den = denominator;
    const uint64_t rounded = (den + num / 2) / num;
    return static_cast<uint32_t>(std::clamp<uint64_t>(
        rounded, static_cast<uint64_t>(kMinFps), static_cast<uint64_t>(kMaxFps)));
}

bool is_valid_v4l2_buffer(const v4l2_buffer& buf, size_t mapped_len, std::string& reason) {
    if ((buf.flags & V4L2_BUF_FLAG_ERROR) != 0) {
        reason = "V4L2 buffer flagged with V4L2_BUF_FLAG_ERROR";
        return false;
    }
    if (buf.bytesused == 0) {
        reason = "V4L2 buffer is empty (bytesused == 0)";
        return false;
    }
    if (buf.bytesused > mapped_len) {
        reason = "V4L2 buffer bytesused exceeds mapped buffer length";
        return false;
    }
    return true;
}

inline bool is_disconnect_errno(int e) {
    return e == ENODEV || e == ENXIO || e == ESHUTDOWN;
}

} // namespace

V4L2Camera::~V4L2Camera() {
    close();
}

bool V4L2Camera::negotiate_format(const std::string& device_path, int req_width, int req_height, std::string& err) {
    // Prefer MJPEG/JPEG for high-FPS USB webcams, fallback to YUYV.
    const uint32_t candidates[] = {V4L2_PIX_FMT_MJPEG, V4L2_PIX_FMT_JPEG, V4L2_PIX_FMT_YUYV};
    v4l2_format active_fmt{};
    bool fmt_ok = false;
    for (uint32_t cand : candidates) {
        v4l2_format fmt{};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width = static_cast<uint32_t>(req_width);
        fmt.fmt.pix.height = static_cast<uint32_t>(req_height);
        fmt.fmt.pix.pixelformat = cand;
        fmt.fmt.pix.field = V4L2_FIELD_ANY;
        if (xioctl(fd_, VIDIOC_S_FMT, &fmt) == 0 && fmt.fmt.pix.pixelformat == cand) {
            active_fmt = fmt;
            fmt_ok = true;
            break;
        }
    }
    if (!fmt_ok) {
        v4l2_format fmt{};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (xioctl(fd_, VIDIOC_G_FMT, &fmt) != 0) {
            const int err_no = errno;
            err = "Failed to negotiate V4L2 format on " + device_path + ": " + errno_message(err_no);
            return false;
        }
        active_fmt = fmt;
        if (!is_jpeg_pixfmt(active_fmt.fmt.pix.pixelformat) &&
            active_fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
            err = "Unsupported V4L2 pixel format: " + fourcc_to_string(active_fmt.fmt.pix.pixelformat);
            return false;
        }
    }

    if (active_fmt.fmt.pix.width == 0 || active_fmt.fmt.pix.height == 0 ||
        active_fmt.fmt.pix.width > static_cast<uint32_t>(kMaxFrameDim) ||
        active_fmt.fmt.pix.height > static_cast<uint32_t>(kMaxFrameDim)) {
        err = "Invalid negotiated V4L2 dimensions on " + device_path;
        return false;
    }

    width_ = static_cast<int>(active_fmt.fmt.pix.width);
    height_ = static_cast<int>(active_fmt.fmt.pix.height);
    pixfmt_ = active_fmt.fmt.pix.pixelformat;
    pixfmt_str_ = fourcc_to_string(pixfmt_);
    if (pixfmt_ == V4L2_PIX_FMT_YUYV) {
        bytesperline_ = std::max<size_t>(active_fmt.fmt.pix.bytesperline, static_cast<size_t>(width_) * 2);
    } else {
        bytesperline_ = active_fmt.fmt.pix.bytesperline;
    }
    return true;
}

void V4L2Camera::negotiate_fps(int req_fps) {
    const int clamped_req_fps = std::clamp(req_fps, kMinFps, kMaxFps);
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = static_cast<uint32_t>(clamped_req_fps);
    if (xioctl(fd_, VIDIOC_S_PARM, &parm) == 0 &&
        parm.parm.capture.timeperframe.numerator > 0 &&
        parm.parm.capture.timeperframe.denominator > 0) {
        fps_ = static_cast<int>(round_v4l2_fps(
            parm.parm.capture.timeperframe.numerator,
            parm.parm.capture.timeperframe.denominator));
    } else {
        fps_ = clamped_req_fps;
    }
}

bool V4L2Camera::map_capture_buffers(std::string& err) {
    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) != 0) {
        const int err_no = errno;
        err = "VIDIOC_REQBUFS failed: " + errno_message(err_no);
        return false;
    }
    if (req.count < 2 || req.count > kMaxV4L2Buffers) {
        err = "VIDIOC_REQBUFS allocated invalid buffer count (" + std::to_string(req.count) +
              ", expected 2.." + std::to_string(kMaxV4L2Buffers) + ")";
        return false;
    }

    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) != 0) {
            const int err_no = errno;
            err = "VIDIOC_QUERYBUF failed: " + errno_message(err_no);
            return false;
        }
        if (buf.length == 0) {
            err = "VIDIOC_QUERYBUF returned empty buffer length";
            return false;
        }
        if (pixfmt_ == V4L2_PIX_FMT_YUYV) {
            const size_t uh = static_cast<size_t>(height_);
            if (bytesperline_ == 0 ||
                uh > std::numeric_limits<size_t>::max() / bytesperline_ ||
                static_cast<size_t>(buf.length) < uh * bytesperline_) {
                err = "VIDIOC_QUERYBUF buffer length smaller than YUYV frame size";
                return false;
            }
        }
        void* ptr = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, buf.m.offset);
        if (ptr == MAP_FAILED) {
            const int err_no = errno;
            err = "mmap failed: " + errno_message(err_no);
            return false;
        }
        buffers_[i] = {ptr, buf.length};
    }
    return true;
}

bool V4L2Camera::open(const std::string& device_path, int req_width, int req_height, int req_fps, std::string& err) {
    close();

    if (req_width <= 0 || req_height <= 0 || req_fps <= 0) {
        err = "Invalid requested camera parameters (width, height, and fps must be > 0)";
        return false;
    }

    struct OpenCleanupGuard {
        V4L2Camera* cam = nullptr;
        bool committed = false;
        ~OpenCleanupGuard() {
            if (cam && !committed) {
                cam->close();
            }
        }
    };
    OpenCleanupGuard cleanup{this, false};

    fd_ = ::open(device_path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (fd_ < 0) {
        const int err_no = errno;
        err = "Cannot open " + device_path + ": " + errno_message(err_no);
        return false;
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        const int err_no = errno;
        err = "fstat failed on " + device_path + ": " + errno_message(err_no);
        return false;
    }
    if (!S_ISCHR(st.st_mode)) {
        err = "Device is not a character device: " + device_path;
        return false;
    }

    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) != 0) {
        const int err_no = errno;
        err = "VIDIOC_QUERYCAP failed on " + device_path + ": " + errno_message(err_no);
        return false;
    }
    if (!has_v4l2_streaming_capture_caps(cap)) {
        err = "Device does not support V4L2 streaming video capture: " + device_path;
        return false;
    }

    if (!negotiate_format(device_path, req_width, req_height, err)) {
        return false;
    }
    negotiate_fps(req_fps);
    if (!map_capture_buffers(err)) {
        return false;
    }

    for (uint32_t i = 0; i < static_cast<uint32_t>(buffers_.size()); ++i) {
        int q_err = 0;
        if (!requeue_buffer(i, &q_err)) {
            err = "VIDIOC_QBUF failed: " + errno_message(q_err);
            return false;
        }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) != 0) {
        const int err_no = errno;
        err = "VIDIOC_STREAMON failed: " + errno_message(err_no);
        return false;
    }
    streaming_ = true;

    if (is_jpeg_pixfmt(pixfmt_)) {
        tj_handle_ = tjInitDecompress();
        if (!tj_handle_) {
            err = "tjInitDecompress failed";
            return false;
        }
    }

    cleanup.committed = true;
    return true;
}

bool V4L2Camera::open_replay(const std::string& path, int fps, std::string& err) {
    close();
    auto replay = std::make_unique<MjpegReplay>();
    FrameRGB first;
    if (!replay->open(path, fps, err) || !decode_mjpeg_frame(nullptr, replay->first().data(), replay->first().size(), 0, 0, first, err)) {
        return false;
    }
    tj_handle_ = tjInitDecompress();
    if (!tj_handle_) {
        err = "tjInitDecompress failed";
        return false;
    }
    width_ = first.width;
    height_ = first.height;
    fps_ = fps;
    pixfmt_str_ = "MJPG replay";
    replay_ = std::move(replay);
    return true;
}

void V4L2Camera::close() {
    replay_.reset();
    if (tj_handle_) {
        tjDestroy(tj_handle_);
        tj_handle_ = nullptr;
    }
    if (fd_ >= 0 && streaming_) {
        v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(fd_, VIDIOC_STREAMOFF, &type);
        streaming_ = false;
    }
    for (auto& b : buffers_) {
        if (b.start && b.start != MAP_FAILED) {
            ::munmap(b.start, b.length);
        }
    }
    buffers_.clear();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    width_ = 0;
    height_ = 0;
    fps_ = 30;
    pixfmt_ = 0;
    pixfmt_str_.clear();
    bytesperline_ = 0;
    disconnected_ = false;
    std::vector<uint8_t>{}.swap(decode_scratch_);
}

bool V4L2Camera::requeue_buffer(uint32_t index, int* out_errno) {
    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = index;
    if (xioctl(fd_, VIDIOC_QBUF, &buf) != 0) {
        const int q_err = errno;
        if (out_errno) *out_errno = q_err;
        if (is_disconnect_errno(q_err)) {
            disconnected_ = true;
        }
        return false;
    }
    return true;
}

bool V4L2Camera::decode_mjpeg(const uint8_t* src, size_t len, FrameRGB& out, std::string& err) {
    if (!tj_handle_) {
        err = "MJPEG decompressor not initialized";
        return false;
    }
    return decode_mjpeg_into_scratch(tj_handle_, src, len, width_, height_,
                                     decode_scratch_, out, err);
}

bool V4L2Camera::decode_yuyv(const uint8_t* src, size_t len, FrameRGB& out) const {
    return decode_yuyv_frame(src, len, width_, height_, bytesperline_, out);
}

bool V4L2Camera::wait_for_frame(int timeout_ms, std::string& err) {
    pollfd pfd{};
    pfd.fd = fd_;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, std::max(0, timeout_ms));
    if (pr == 0) {
        err = "Camera poll timeout";
        return false;
    }
    if (pr < 0) {
        const int err_no = errno;
        err = "Camera poll error: " + errno_message(err_no);
        return false;
    }
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        disconnected_ = true;
        err = "Camera disconnected or poll error";
        return false;
    }
    if ((pfd.revents & POLLIN) == 0) {
        err = "Camera poll returned without POLLIN";
        return false;
    }
    return true;
}

V4L2Camera::RequeueGuard::~RequeueGuard() {
    if (cam && armed) {
        if (!cam->requeue_buffer(index)) {
            cam->disconnected_ = true;
        }
    }
}

bool V4L2Camera::drain_latest_buffer(v4l2_buffer& out_latest, std::string& err) {
    // Drain up to buffers_.size() queued buffers to grab the freshest valid frame without livelocking.
    v4l2_buffer latest{};
    RequeueGuard latest_guard(this);
    std::string last_bad_reason;
    const size_t max_drain = buffers_.size();
    for (size_t drained = 0; drained < max_drain; ++drained) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd_, VIDIOC_DQBUF, &buf) != 0) {
            const int dq_err = errno;
            if (dq_err == EAGAIN) break;
            if (is_disconnect_errno(dq_err)) {
                disconnected_ = true;
            }
            err = "VIDIOC_DQBUF failed: " + errno_message(dq_err);
            return false;
        }
        if (buf.index >= buffers_.size()) {
            disconnected_ = true;
            err = "V4L2 returned out-of-range buffer index";
            return false;
        }
        if (latest_guard.armed && buf.index == latest.index) {
            disconnected_ = true;
            err = "V4L2 returned duplicate dequeued buffer index";
            return false;
        }
        // Validate newly dequeued buffer BEFORE requeuing `latest` so a bad newer buffer
        // cannot discard an already-valid `latest` frame.
        if (!is_valid_v4l2_buffer(buf, buffers_[buf.index].length, last_bad_reason)) {
            int q_err = 0;
            if (!requeue_buffer(buf.index, &q_err)) {
                disconnected_ = true;
                err = "VIDIOC_QBUF failed while draining: " + errno_message(q_err);
                return false;
            }
            continue;
        }
        if (latest_guard.armed) {
            int q_err = 0;
            const uint32_t prev_index = latest.index;
            latest_guard.hold(buf.index);
            if (!requeue_buffer(prev_index, &q_err)) {
                disconnected_ = true;
                err = "VIDIOC_QBUF failed while draining: " + errno_message(q_err);
                return false;
            }
        } else {
            latest_guard.hold(buf.index);
        }
        latest = buf;
    }

    if (!latest_guard.armed) {
        err = last_bad_reason.empty() ? "No frame ready" : last_bad_reason;
        return false;
    }

    out_latest = latest;
    latest_guard.release();
    return true;
}

bool V4L2Camera::grab_rgb(FrameRGB& out, int timeout_ms, std::string& err) {
    if (replay_) {
        const std::span<const uint8_t> jpeg = replay_->next(timeout_ms);
        if (jpeg.empty()) {
            err = "Camera poll timeout";
            return false;
        }
        return decode_mjpeg(jpeg.data(), jpeg.size(), out, err);
    }
    if (fd_ < 0 || !streaming_) {
        err = "Camera not open";
        return false;
    }
    if (disconnected_) {
        err = "Camera disconnected; reopen required";
        return false;
    }

    if (!wait_for_frame(timeout_ms, err)) {
        return false;
    }

    v4l2_buffer latest{};
    if (!drain_latest_buffer(latest, err)) {
        return false;
    }
    RequeueGuard guard(this, latest.index);

    const auto& mbuf = buffers_[latest.index];
    const auto* src = static_cast<const uint8_t*>(mbuf.start);
    const size_t bytes = latest.bytesused;
    bool ok = false;
    if (is_jpeg_pixfmt(pixfmt_)) {
        ok = decode_mjpeg(src, bytes, out, err);
    } else {
        ok = decode_yuyv(src, bytes, out);
        if (!ok) {
            err = "Truncated or invalid YUYV frame";
        }
    }

    guard.release();
    int q_err = 0;
    if (!requeue_buffer(latest.index, &q_err)) {
        disconnected_ = true;
        err = "VIDIOC_QBUF failed: " + errno_message(q_err);
        return false;
    }
    return ok;
}

} // namespace ofe
