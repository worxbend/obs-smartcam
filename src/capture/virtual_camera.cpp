#include "capture/virtual_camera.hpp"

#include "capture/v4l2_util.hpp"
#include "features/auto_framer.hpp"
#include "overlay/overlay_renderer.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <linux/videodev2.h>
#include <sys/stat.h>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace ofe {

namespace {

constexpr int kMaxOutputDim = 8192;
constexpr const char* kLoopbackDriver = "v4l2 loopback";

bool looks_like_obs_device(std::string label) {
    std::transform(label.begin(), label.end(), label.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // "obs-smartcam" is the label our own docs recommend, so it is not OBS's device.
    return label.find("obs") != std::string::npos && label.find("smartcam") == std::string::npos;
}

// Mirrors struct v4l2_loopback_config from v4l2loopback.h (0.13+); zero means "driver default".
struct LoopbackConfig {
    int32_t output_nr = -1;
    int32_t capture_nr = -1;
    char card_label[32] = {};
    uint32_t min_width = 0;
    uint32_t max_width = 0;
    uint32_t min_height = 0;
    uint32_t max_height = 0;
    int32_t max_buffers = 0;
    int32_t max_openers = 0;
    int32_t debug = 0;
    int32_t announce_all_caps = 0; // 0 = exclusive_caps, which browsers and Zoom need
};

constexpr const char* kControlPath = "/dev/v4l2loopback";
constexpr unsigned long kCtlAdd = _IOW('~', 1, LoopbackConfig);
constexpr unsigned long kCtlAddLegacy = 0x4C80; // before 0.15

// Create a named loopback device. Returns its path, or empty with `err_no` set.
std::string create_loopback_device(const std::string& name, int& err_no) {
    const int fd = ::open(kControlPath, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        err_no = errno;
        return {};
    }
    LoopbackConfig conf;
    name.copy(conf.card_label, sizeof(conf.card_label) - 1);
    int nr = xioctl(fd, kCtlAdd, &conf);
    if (nr < 0 && (errno == ENOSYS || errno == ENOTTY)) {
        nr = xioctl(fd, kCtlAddLegacy, &conf);
    }
    err_no = nr < 0 ? errno : 0;
    ::close(fd);
    return nr < 0 ? std::string{} : "/dev/video" + std::to_string(nr);
}

class V4l2OutputDevice final : public VideoOutputDevice {
public:
    explicit V4l2OutputDevice(V4l2OutputOptions options) : opt_(std::move(options)) {}

    ~V4l2OutputDevice() override { close(); }

    bool open(int width, int height, int fps, VideoOutputFormat& granted, std::string& err) override {
        close();
        if (!opt_.device_path.empty()) {
            return open_path(opt_.device_path, width, height, fps, granted, err);
        }

        struct Candidate {
            int rank = 0; // 0 = our name, 1 = other, 2 = labelled for OBS
            std::string path;
        };
        std::vector<Candidate> candidates;
        std::string reason;
        std::error_code ec;
        std::filesystem::directory_iterator it("/dev", ec);
        for (const std::filesystem::directory_iterator end; !ec && it != end; it.increment(ec)) {
            if (!it->path().filename().string().starts_with("video")) {
                continue;
            }
            const std::string path = it->path().string();
            const Probe probe = probe_device(path);
            if (!probe.loopback) {
                if (probe.open_errno == EACCES && reason.empty()) {
                    reason = probe.reason + " (is your user in the 'video' group?)";
                }
                continue;
            }
            if (probe.usable()) {
                candidates.push_back({probe.card == opt_.name ? 0 : (looks_like_obs_device(probe.card) ? 2 : 1), path});
            } else {
                reason = probe.reason;
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return std::pair(a.rank, a.path) < std::pair(b.rank, b.path);
        });

        const bool have_named = !candidates.empty() && candidates.front().rank == 0;
        int create_errno = 0;
        // Create at most one device per run, so a device that fails repeatedly cannot pile up copies.
        if (!opt_.name.empty() && !have_named && !created_) {
            const std::string path = create_loopback_device(opt_.name, create_errno);
            if (!path.empty()) {
                created_ = true;
                if (open_new_device(path, width, height, fps, granted, reason)) {
                    return true;
                }
            }
        }
        for (const Candidate& candidate : candidates) {
            if (open_path(candidate.path, width, height, fps, granted, reason)) {
                if (candidate.rank != 0 && create_errno != 0) warn_wrong_name(create_errno);
                return true;
            }
        }

        if (reason.empty()) {
            reason = create_errno == EACCES
                         ? std::string("no permission to create a device through ") + kControlPath + "; see the README"
                         : "v4l2loopback is not loaded; install it, then run: "
                           "sudo modprobe v4l2loopback exclusive_caps=1 card_label=\"" + opt_.name + "\"";
        }
        err = reason;
        return false;
    }

    void set_fps(int fps) override {
        v4l2_streamparm parm{};
        parm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        parm.parm.output.timeperframe.numerator = 1;
        parm.parm.output.timeperframe.denominator = static_cast<uint32_t>(std::max(1, fps));
        (void)xioctl(fd_, VIDIOC_S_PARM, &parm);
    }

    VideoWriteStatus write(const uint8_t* data, size_t len, std::string& err) override {
        ssize_t n = 0;
        do {
            n = ::write(fd_, data, len);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            const int err_no = errno;
            if (err_no == EAGAIN) {
                return VideoWriteStatus::Dropped;
            }
            err = "write to " + label_ + " failed: " + errno_message(err_no);
            return VideoWriteStatus::Failed;
        }
        if (static_cast<size_t>(n) != len) {
            err = "short write to " + label_;
            return VideoWriteStatus::Failed;
        }
        return VideoWriteStatus::Ok;
    }

    void close() override {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    std::string label() const override { return label_; }

private:
    struct Probe {
        int fd = -1;
        int open_errno = 0;
        bool loopback = false;
        std::string card;
        std::string reason;

        Probe() = default;
        Probe(Probe&& o) noexcept
            : fd(std::exchange(o.fd, -1)), open_errno(o.open_errno), loopback(o.loopback),
              card(std::move(o.card)), reason(std::move(o.reason)) {}
        Probe& operator=(Probe&&) = delete;
        ~Probe() {
            if (fd >= 0) {
                ::close(fd);
            }
        }
        bool usable() const { return fd >= 0 && reason.empty(); }
    };

    bool open_path(const std::string& path, int width, int height, int fps,
                   VideoOutputFormat& granted, std::string& err) {
        Probe probe = probe_device(path);
        if (!probe.usable()) {
            err = probe.reason;
            return false;
        }
        return configure(path, probe, width, height, fps, granted, err);
    }

    // udev grants access to a new device node shortly after it appears.
    bool open_new_device(const std::string& path, int width, int height, int fps,
                         VideoOutputFormat& granted, std::string& err) {
        for (int attempt = 0; attempt < 20; ++attempt) {
            if (open_path(path, width, height, fps, granted, err)) return true;
            ::usleep(50 * 1000);
        }
        return false;
    }

    void warn_wrong_name(int create_errno) {
        if (warned_name_ || opt_.name.empty()) return;
        warned_name_ = true;
        std::fprintf(stderr,
                     "\nWarning: using %s because a camera named \"%s\" could not be created (%s: %s); "
                     "see \"Virtual Camera\" in the README\n",
                     label_.c_str(), opt_.name.c_str(), kControlPath, errno_message(create_errno).c_str());
    }

    Probe probe_device(const std::string& path) const {
        Probe p;
        p.fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
        if (p.fd < 0) {
            p.open_errno = errno;
            p.reason = "cannot open " + path + ": " + errno_message(p.open_errno);
            return p;
        }
        struct stat st{};
        v4l2_capability cap{};
        if (::fstat(p.fd, &st) != 0 || !S_ISCHR(st.st_mode) || xioctl(p.fd, VIDIOC_QUERYCAP, &cap) != 0) {
            p.reason = path + " is not a V4L2 device";
            return p;
        }
        p.card = v4l2_string(cap.card);
        p.loopback = v4l2_string(cap.driver) == kLoopbackDriver;

        struct stat input_st{};
        if (!opt_.input_path.empty() && ::stat(opt_.input_path.c_str(), &input_st) == 0 &&
            S_ISCHR(input_st.st_mode) && input_st.st_rdev == st.st_rdev) {
            p.reason = path + " is the input camera";
            return p;
        }
        const uint32_t caps = v4l2_node_caps(cap);
        if ((caps & V4L2_CAP_VIDEO_OUTPUT) == 0 || (caps & V4L2_CAP_READWRITE) == 0) {
            // With exclusive_caps=1, v4l2loopback stops advertising output while a producer is active.
            p.reason = p.loopback ? path + " (" + p.card + ") is in use by another app"
                                  : path + " (" + p.card + ") is not a virtual camera device";
        }
        return p;
    }

    bool configure(const std::string& path, Probe& probe, int width, int height, int fps,
                   VideoOutputFormat& granted, std::string& err) {
        v4l2_format fmt{};
        fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        fmt.fmt.pix.width = static_cast<uint32_t>(width);
        fmt.fmt.pix.height = static_cast<uint32_t>(height);
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
        fmt.fmt.pix.field = V4L2_FIELD_NONE;
        fmt.fmt.pix.bytesperline = static_cast<uint32_t>(width) * 2;
        fmt.fmt.pix.sizeimage = static_cast<uint32_t>(width) * 2 * static_cast<uint32_t>(height);
        fmt.fmt.pix.colorspace = V4L2_COLORSPACE_SRGB;
        if (xioctl(probe.fd, VIDIOC_S_FMT, &fmt) != 0) {
            const int err_no = errno;
            // A viewer that is still connected pins the current format: adopt it and letterbox.
            v4l2_format current{};
            current.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
            if (err_no != EBUSY || xioctl(probe.fd, VIDIOC_G_FMT, &current) != 0 ||
                xioctl(probe.fd, VIDIOC_S_FMT, &current) != 0) {
                err = "cannot set format on " + path + " (" + probe.card + "): " + errno_message(err_no);
                return false;
            }
            fmt = current;
        }

        const v4l2_pix_format& pix = fmt.fmt.pix;
        const size_t stride = std::max<size_t>(pix.bytesperline, static_cast<size_t>(pix.width) * 2);
        if (pix.pixelformat != V4L2_PIX_FMT_YUYV || pix.width < 2 || pix.height < 2 ||
            pix.width % 2 != 0 || pix.width > kMaxOutputDim || pix.height > kMaxOutputDim ||
            stride > static_cast<size_t>(kMaxOutputDim) * 4 || pix.sizeimage < stride * pix.height) {
            err = path + " (" + probe.card + ") is locked to an unsupported format";
            return false;
        }

        granted = {static_cast<int>(pix.width), static_cast<int>(pix.height), stride};
        label_ = path + " (" + probe.card + ")";
        fd_ = std::exchange(probe.fd, -1);
        set_fps(fps);
        return true;
    }

    V4l2OutputOptions opt_;
    bool created_ = false;
    bool warned_name_ = false;
    std::string label_;
    int fd_ = -1;
};

#ifdef __SSE2__
// Converts the first pairs of a row with exactly the arithmetic of rgb_to_yuyv() and returns how many.
// Reads four bytes past them, so it always leaves at least one pair.
size_t rgb_row_to_yuyv_sse2(const uint8_t* src, uint8_t* dst, size_t pairs) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i half = _mm_set1_epi32(128);
    // Weighted sums (x * r + y * g + z * b + 128) >> 8 of the two pixels in `a`, then of the two in `b`.
    const auto weigh = [&](__m128i a, __m128i wa, __m128i b, __m128i wb) {
        const __m128 ma = _mm_castsi128_ps(_mm_madd_epi16(a, wa)), mb = _mm_castsi128_ps(_mm_madd_epi16(b, wb));
        const __m128i sum = _mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(ma, mb, 0x88)),
                                          _mm_castps_si128(_mm_shuffle_ps(ma, mb, 0xDD)));
        return _mm_shuffle_epi32(_mm_srai_epi32(_mm_add_epi32(sum, half), 8), 0xD8); // a0 b0 a1 b1
    };
    const auto weights = [](short r, short g, short b) { return _mm_setr_epi16(r, g, b, 0, r, g, b, 0); };
    const __m128i to_y = weights(66, 129, 25), to_u = weights(-38, -74, 112), to_v = weights(112, -94, -18);
    // Four pixels to Y Y Y Y and U V U V, 32 bits each.
    const auto convert4 = [&](const uint8_t* at, __m128i& y, __m128i& uv) {
        const __m128i in = _mm_loadu_si128(reinterpret_cast<const __m128i*>(at));
        const __m128i even = _mm_unpacklo_epi32(in, _mm_srli_si128(in, 6)); // pixels 0 and 2
        const __m128i odd = _mm_unpacklo_epi32(_mm_srli_si128(in, 3), _mm_srli_si128(in, 9));
        const __m128i mean = _mm_unpacklo_epi8(_mm_avg_epu8(even, odd), zero);
        y = weigh(_mm_unpacklo_epi8(even, zero), to_y, _mm_unpacklo_epi8(odd, zero), to_y);
        uv = weigh(mean, to_u, mean, to_v);
    };
    size_t i = 0;
    for (; i + 4 < pairs; i += 4, src += 24, dst += 16) {
        __m128i y0, y1, uv0, uv1;
        convert4(src, y0, uv0);
        convert4(src + 12, y1, uv1);
        const __m128i y = _mm_add_epi16(_mm_packs_epi32(y0, y1), _mm_set1_epi16(16));
        const __m128i uv = _mm_add_epi16(_mm_packs_epi32(uv0, uv1), _mm_set1_epi16(128));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_or_si128(y, _mm_slli_epi16(uv, 8)));
    }
    return i;
}
#endif

} // namespace

void rgb_to_yuyv(const uint8_t* rgb, int width, int height, uint8_t* dst, size_t dst_stride) {
    const size_t pairs = static_cast<size_t>(width) / 2;
    const size_t src_stride = static_cast<size_t>(width) * 3;
    const auto luma = [](int r, int g, int b) {
        return static_cast<uint8_t>(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
    };
    for (int y = 0; y < height; ++y) {
        const uint8_t* s = rgb + static_cast<size_t>(y) * src_stride;
        uint8_t* d = dst + static_cast<size_t>(y) * dst_stride;
        size_t i = 0;
#ifdef __SSE2__
        i = rgb_row_to_yuyv_sse2(s, d, pairs);
        s += i * 6;
        d += i * 4;
#endif
        for (; i < pairs; ++i, s += 6, d += 4) {
            const int r = (s[0] + s[3] + 1) >> 1;
            const int g = (s[1] + s[4] + 1) >> 1;
            const int b = (s[2] + s[5] + 1) >> 1;
            d[0] = luma(s[0], s[1], s[2]);
            d[1] = static_cast<uint8_t>(((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
            d[2] = luma(s[3], s[4], s[5]);
            d[3] = static_cast<uint8_t>(((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
        }
    }
}

std::string default_virtual_camera_name(const std::string& input_card) {
    constexpr std::string_view kBase = "Worxbend Camera";
    // UVC cameras often report "Name: Name"; the first half is the useful part.
    std::string device = input_card.substr(0, input_card.find(':'));
    const size_t first = device.find_first_not_of(' ');
    if (first == std::string::npos) {
        return std::string(kBase);
    }
    device = device.substr(first, device.find_last_not_of(' ') - first + 1);

    const size_t room = kMaxVirtualCameraName - kBase.size() - 3; // " (" and ")"
    if (device.size() > room) {
        // Brand and model number identify a camera best: "Anker PowerConf C200" -> "Anker C200".
        const size_t head = device.find(' ');
        const size_t tail = device.rfind(' ');
        if (head != std::string::npos && head + device.size() - tail <= room) {
            device = device.substr(0, head) + device.substr(tail);
        } else {
            size_t cut = room;
            while (cut > 0 && (static_cast<unsigned char>(device[cut]) & 0xC0) == 0x80) --cut; // whole UTF-8 chars
            device.resize(cut);
            while (!device.empty() && device.back() == ' ') device.pop_back();
        }
    }
    return std::string(kBase) + " (" + device + ")";
}

std::string v4l2_card_name(const std::string& device_path) {
    const int fd = ::open(device_path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (fd < 0) return {};
    v4l2_capability cap{};
    const bool ok = xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0;
    ::close(fd);
    return ok ? v4l2_string(cap.card) : std::string{};
}

std::unique_ptr<VideoOutputDevice> make_v4l2_output_device(V4l2OutputOptions options) {
    return std::make_unique<V4l2OutputDevice>(std::move(options));
}

VirtualCamera::VirtualCamera(std::unique_ptr<VideoOutputDevice> device, int fps, OverlayRenderer* overlay)
    : device_(std::move(device)), fps_(fps), overlay_(overlay) {}

VirtualCamera::~VirtualCamera() {
    device_->close();
}

bool VirtualCamera::start(int width, int height, int64_t now_ms) {
    try {
        return try_open(width, height, now_ms);
    } catch (const std::exception& e) {
        fail(e.what(), now_ms);
        return false;
    }
}

bool VirtualCamera::wants_frame(int64_t now_ms) const {
    return active() || now_ms >= next_retry_ms_.load(std::memory_order_acquire);
}

bool VirtualCamera::animating(int64_t now_ms) const {
    return active() && overlay_ && overlay_->visible(now_ms);
}

void VirtualCamera::write_rgb(const uint8_t* rgb, int width, int height, int64_t now_ms) {
    if (!rgb || width <= 0 || height <= 0 || !wants_frame(now_ms)) {
        return;
    }
    try {
        if (!active() && !try_open(width, height, now_ms)) {
            return;
        }
        if (const int fps = fps_.load(std::memory_order_relaxed); fps != device_fps_) {
            device_->set_fps(fps);
            device_fps_ = fps;
        }
        if (overlay_ && overlay_->visible(now_ms)) {
            // Draw on a copy: the web feed shares this frame and layers its own browser overlays.
            overlay_rgb_.assign(rgb, rgb + static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
            overlay_->draw(overlay_rgb_.data(), width, height, now_ms);
            rgb = overlay_rgb_.data();
        }
        render(rgb, width, height);
        std::string err;
        switch (device_->write(yuyv_.data(), yuyv_.size(), err)) {
            case VideoWriteStatus::Dropped:
                return;
            case VideoWriteStatus::Failed:
                fail(err, now_ms);
                return;
            case VideoWriteStatus::Ok:
                break;
        }
        // Only a delivered frame proves recovery; a successful open alone keeps the backoff growing.
        backoff_ms_ = kRetryMinMs;
        if (!last_error_.empty()) {
            last_error_.clear();
            std::fprintf(stderr, "\nInfo: virtual camera connected: %s\n", device_->label().c_str());
        }
    } catch (const std::exception& e) {
        fail(e.what(), now_ms);
    }
}

bool VirtualCamera::try_open(int width, int height, int64_t now_ms) {
    std::string err;
    const int fps = fps_.load(std::memory_order_relaxed);
    if (!device_->open(width, height, fps, format_, err)) {
        fail(err, now_ms);
        return false;
    }
    device_fps_ = fps;
    active_.store(true, std::memory_order_release);
    return true;
}

void VirtualCamera::fail(const std::string& reason, int64_t now_ms) noexcept {
    device_->close();
    next_retry_ms_.store(now_ms + backoff_ms_, std::memory_order_release);
    active_.store(false, std::memory_order_release);
    backoff_ms_ = std::min(backoff_ms_ * 2, kRetryMaxMs);
    if (reason != last_error_) {
        std::fprintf(stderr, "\nWarning: virtual camera unavailable (%s); continuing without it and retrying\n",
                     reason.c_str());
        try {
            last_error_ = reason;
        } catch (const std::exception&) {
        }
    }
}

void VirtualCamera::render(const uint8_t* rgb, int width, int height) {
    const size_t bytes = format_.stride * static_cast<size_t>(format_.height);
    yuyv_.resize(bytes);
    if (width == format_.width && height == format_.height) {
        rgb_to_yuyv(rgb, width, height, yuyv_.data(), format_.stride);
        return;
    }

    // Device format differs from the framed output: scale to fit and center on black.
    const double scale = std::min(static_cast<double>(format_.width) / width,
                                  static_cast<double>(format_.height) / height);
    const int fit_w = std::clamp(static_cast<int>(width * scale + 0.5) & ~1, 2, format_.width);
    const int fit_h = std::clamp(static_cast<int>(height * scale + 0.5), 1, format_.height);
    scaled_rgb_.resize(static_cast<size_t>(fit_w) * static_cast<size_t>(fit_h) * 3);
    crop_and_resize_rgb(rgb, width, height,
                        CropRect{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height)},
                        scaled_rgb_.data(), fit_w, fit_h);
    for (size_t i = 0; i < bytes; ++i) {
        yuyv_[i] = (i % 2 == 0) ? uint8_t{16} : uint8_t{128};
    }
    const size_t left = static_cast<size_t>((format_.width - fit_w) / 2) & ~size_t{1};
    const size_t top = static_cast<size_t>((format_.height - fit_h) / 2);
    rgb_to_yuyv(scaled_rgb_.data(), fit_w, fit_h,
                yuyv_.data() + top * format_.stride + left * 2, format_.stride);
}

} // namespace ofe
