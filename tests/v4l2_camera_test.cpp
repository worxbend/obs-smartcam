// V4L2Camera against a fake driver: opening, choosing a format, reading the newest frame, losing the camera.
#include "capture/device_list.hpp"
#include "capture/jpeg_encoder.hpp"
#include "capture/v4l2_camera.hpp"
#include "fake_v4l2.hpp"
#include "test_http_helpers.hpp"

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <poll.h>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace ofe;
using fake_v4l2::Settings;

namespace {

constexpr int kW = 64, kH = 48;

std::vector<uint8_t> gray_jpeg(uint8_t level, int w = kW, int h = kH) {
    JpegEncoder encoder;
    std::vector<uint8_t> jpeg;
    std::string err;
    CHECK(encoder.encode_rgb(std::vector<uint8_t>(static_cast<size_t>(w * h * 3), level).data(), w, h, 90, jpeg, err));
    return jpeg;
}

bool open_fake(V4L2Camera& cam, std::string& err, int fps = 30) {
    return cam.open(fake_v4l2::kDevice, 640, 480, fps, err);
}

// Plugs in a camera with `edit` applied and opens it.
void open_with(V4L2Camera& cam, const std::function<void(Settings&)>& edit) {
    cam.close();
    fake_v4l2::reset();
    fake_v4l2::change(edit);
    std::string err;
    if (!open_fake(cam, err)) {
        std::cerr << "open failed: " << err << "\n";
        CHECK(false);
    }
}

// Every buffer is with the driver again, so frames can go on.
bool all_requeued() {
    return fake_v4l2::buffers_in_driver() == Settings{}.buffer_count;
}

void test_format_choice() {
    V4L2Camera cam;
    const uint32_t mjpg = V4L2_PIX_FMT_MJPEG, jpeg = V4L2_PIX_FMT_JPEG, yuyv = V4L2_PIX_FMT_YUYV;
    const std::pair<std::vector<uint32_t>, const char*> cases[] = {
        {{yuyv, jpeg, mjpg}, "MJPG"}, {{yuyv, jpeg}, "JPEG"}, {{yuyv}, "YUYV"}};
    for (const auto& [formats, chosen] : cases) {
        open_with(cam, [&, f = formats](Settings& s) { s.formats = f; });
        CHECK(cam.pixel_format() == chosen);
        CHECK(cam.width() == kW && cam.height() == kH);
    }

    // S_FMT refuses everything: the camera keeps the format it has, if we can read that
    open_with(cam, [](Settings& s) {
        s.errors[VIDIOC_S_FMT] = EBUSY;
        s.other_format = V4L2_PIX_FMT_YUYV;
    });
    CHECK(cam.pixel_format() == "YUYV" && cam.bytesperline() == kW * 2);
}

void test_frame_rate() {
    V4L2Camera cam;
    for (const auto& [frame_time, fps] : {std::pair{v4l2_fract{1, 30}, 30}, {v4l2_fract{1001, 30000}, 30}, {v4l2_fract{2, 15}, 8},
                                          {v4l2_fract{10, 1}, 1}, {v4l2_fract{1, 5000}, 1000}}) {
        open_with(cam, [&, t = frame_time](Settings& s) { s.frame_time = t; });
        CHECK(cam.fps() == fps);
    }
    // The driver refuses, or answers nonsense: assume the requested rate
    open_with(cam, [](Settings& s) { s.errors[VIDIOC_S_PARM] = EINVAL; });
    CHECK(cam.fps() == 30);
    open_with(cam, [](Settings& s) { s.frame_time = {0, 0}; });
    CHECK(cam.fps() == 30);
}

void test_open_failures() {
    const auto yuyv = [](Settings& s) { s.formats = {V4L2_PIX_FMT_YUYV}; };
    const std::pair<const char*, std::function<void(Settings&)>> cases[] = {
        {"VIDIOC_QUERYCAP failed", [](Settings& s) { s.errors[VIDIOC_QUERYCAP] = ENODEV; }},
        {"does not support V4L2 streaming video capture", [](Settings& s) { s.caps = V4L2_CAP_META_CAPTURE | V4L2_CAP_STREAMING; }},
        {"does not support V4L2 streaming video capture", [](Settings& s) { s.caps = V4L2_CAP_VIDEO_CAPTURE; }},
        {"Failed to negotiate V4L2 format", [](Settings& s) { s.errors[VIDIOC_S_FMT] = s.errors[VIDIOC_G_FMT] = EIO; }},
        {"Unsupported V4L2 pixel format: H264", [](Settings& s) { s.formats = {}; }},
        {"Invalid negotiated V4L2 dimensions", [](Settings& s) { s.width = 0; }},
        {"Invalid negotiated V4L2 dimensions", [](Settings& s) { s.height = 0; }},
        {"Invalid negotiated V4L2 dimensions", [](Settings& s) { s.width = 8193; }},
        {"Invalid negotiated V4L2 dimensions", [](Settings& s) { s.height = 8193; }},
        {"VIDIOC_REQBUFS failed", [](Settings& s) { s.errors[VIDIOC_REQBUFS] = ENOMEM; }},
        {"invalid buffer count (1,", [](Settings& s) { s.buffer_count = 1; }},
        {"invalid buffer count (33,", [](Settings& s) { s.buffer_count = 33; }},
        {"VIDIOC_QUERYBUF failed", [](Settings& s) { s.errors[VIDIOC_QUERYBUF] = EINVAL; }},
        {"empty buffer length", [](Settings& s) { s.buffer_length = 0; }},
        {"smaller than YUYV frame size", [&](Settings& s) { yuyv(s); s.buffer_length = kW * 2 * kH - 1; }},
        {"smaller than YUYV frame size", [&](Settings& s) { yuyv(s); s.bytesperline = 160; s.buffer_length = 160 * kH - 1; }},
        {"mmap failed", [](Settings& s) { s.mmap_error = ENOMEM; }},
        {"VIDIOC_QBUF failed", [](Settings& s) { s.errors[VIDIOC_QBUF] = EIO; }},
        {"VIDIOC_STREAMON failed", [](Settings& s) { s.errors[VIDIOC_STREAMON] = ENOSPC; }},
    };
    const size_t fds = count_open_fds();
    V4L2Camera cam;
    for (const auto& [message, edit] : cases) {
        std::string err;
        open_with(cam, [](Settings&) {}); // an earlier session must not shine through
        fake_v4l2::change(edit);
        CHECK(!open_fake(cam, err));
        if (err.find(message) == std::string::npos) {
            std::cerr << "expected \"" << message << "\", got \"" << err << "\"\n";
            CHECK(false);
        }
        CHECK(cam.width() == 0 && cam.height() == 0 && cam.pixel_format().empty() && !cam.disconnected());
        FrameRGB frame;
        CHECK(!cam.grab_rgb(frame, 0, err) && err == "Camera not open");
        CHECK(!fake_v4l2::streaming() && count_open_fds() == fds);
    }
}

void test_yuyv_stride() {
    // Gray rows followed by bright padding: a wrong stride would mix the padding in
    constexpr uint32_t kStride = 160;
    std::vector<uint8_t> bytes(kStride * kH, 255);
    for (size_t y = 0; y < kH; ++y) {
        for (size_t x = 0; x < kW; ++x) {
            bytes[y * kStride + x * 2] = static_cast<uint8_t>(y * 4);
            bytes[y * kStride + x * 2 + 1] = 128;
        }
    }
    V4L2Camera cam;
    open_with(cam, [&](Settings& s) {
        s.formats = {V4L2_PIX_FMT_YUYV};
        s.bytesperline = kStride;
        s.buffer_length = kStride * kH;
    });
    CHECK(cam.bytesperline() == kStride);
    FrameRGB frame;
    std::string err;
    CHECK(fake_v4l2::push({bytes}) && cam.grab_rgb(frame, 1000, err));
    CHECK(frame.width == kW && frame.height == kH);
    for (size_t i = 0; i < frame.data.size(); ++i) CHECK(frame.data[i] == i / (kW * 3) * 4);

    bytes.pop_back();
    CHECK(fake_v4l2::push({bytes}) && !cam.grab_rgb(frame, 1000, err));
    CHECK(err == "Truncated or invalid YUYV frame" && !cam.disconnected() && all_requeued());
}

void test_newest_frame() {
    const std::vector<uint8_t> dark = gray_jpeg(50), middle = gray_jpeg(120), bright = gray_jpeg(200);
    V4L2Camera cam;
    FrameRGB frame;
    std::string err;
    const auto grab = [&] { return cam.grab_rgb(frame, 1000, err); };
    const auto shows = [&](int level) { return frame.width == kW && std::abs(frame.data[0] - level) <= 3; };
    open_with(cam, [](Settings&) {});

    // The newest of several, more often than there are buffers
    for (int i = 0; i < 10; ++i) {
        CHECK(fake_v4l2::push({dark}) && fake_v4l2::push({middle}) && fake_v4l2::push({bright}));
        CHECK(grab() && shows(200) && all_requeued());
    }

    // Bad newer frames do not discard a good older one
    CHECK(fake_v4l2::push({middle}) && fake_v4l2::push({bright, V4L2_BUF_FLAG_ERROR}) && fake_v4l2::push({{}}));
    CHECK(grab() && shows(120) && all_requeued());

    // Only bad frames: say why, and go on
    const std::pair<fake_v4l2::Frame, const char*> bad[] = {
        {{bright, V4L2_BUF_FLAG_ERROR}, "V4L2_BUF_FLAG_ERROR"},
        {{{}}, "bytesused == 0"},
        {{bright, 0, {}, Settings{}.buffer_length + 1}, "exceeds mapped buffer length"},
        {{{1, 2, 3}}, "JPEG header error"},
        {{gray_jpeg(90, 32, 32)}, "dimensions mismatch"},
    };
    for (const auto& [broken, message] : bad) {
        CHECK(fake_v4l2::push(broken) && !grab());
        CHECK(err.find(message) != std::string::npos && !cam.disconnected() && all_requeued());
    }
    CHECK(fake_v4l2::push({dark}) && grab() && shows(50) && all_requeued());

    // Waiting without a frame is not an error of the camera
    CHECK(!cam.grab_rgb(frame, 10, err) && err == "Camera poll timeout" && !cam.disconnected());
    fake_v4l2::change([](Settings& s) { s.poll_events = POLLIN; }); // poll says ready, DQBUF says EAGAIN
    CHECK(!grab() && err == "No frame ready" && !cam.disconnected());
    fake_v4l2::change([](Settings& s) { s.poll_events = POLLPRI; });
    CHECK(!grab() && err == "Camera poll returned without POLLIN" && !cam.disconnected());
    fake_v4l2::change([](Settings& s) { s.poll_error = EINTR; });
    CHECK(!grab() && err.find("Camera poll error") != std::string::npos && !cam.disconnected());
}

void test_lost_camera() {
    const std::vector<uint8_t> picture = gray_jpeg(120);
    V4L2Camera cam;
    FrameRGB frame;
    std::string err;
    const auto fails_with = [&](const char* message, bool disconnected) {
        const bool ok = !cam.grab_rgb(frame, 1000, err) && err.find(message) != std::string::npos && cam.disconnected() == disconnected;
        if (!ok) std::cerr << "expected \"" << message << "\", got \"" << err << "\"\n";
        return ok;
    };

    for (const int error : {ENODEV, ENXIO, ESHUTDOWN}) {
        open_with(cam, [](Settings&) {});
        CHECK(fake_v4l2::push({picture}));
        fake_v4l2::change([&](Settings& s) { s.errors[VIDIOC_DQBUF] = error; });
        CHECK(fails_with("VIDIOC_DQBUF failed", true));
        CHECK(fails_with("reopen required", true));
    }
    open_with(cam, [](Settings&) {});
    CHECK(fake_v4l2::push({picture}));
    fake_v4l2::change([](Settings& s) { s.errors[VIDIOC_DQBUF] = EIO; });
    CHECK(fails_with("VIDIOC_DQBUF failed", false)); // may recover

    for (const short event : {POLLERR, POLLHUP, POLLNVAL}) {
        open_with(cam, [&](Settings& s) { s.poll_events = event; });
        CHECK(fails_with("disconnected or poll error", true));
    }

    // A driver that hands out buffers it does not have cannot be trusted any more
    open_with(cam, [](Settings&) {});
    CHECK(fake_v4l2::push({picture, 0, 4}));
    CHECK(fails_with("out-of-range buffer index", true));
    open_with(cam, [](Settings&) {});
    CHECK(fake_v4l2::push({picture}) && fake_v4l2::push({picture, 0, 0}));
    CHECK(fails_with("duplicate dequeued buffer index", true));

    // The buffer cannot go back to the driver: after decoding, and while skipping an older or a bad frame
    const fake_v4l2::Frame good{picture}, empty{};
    for (const auto& [frame_in, count] : {std::pair{&good, 1}, {&good, 2}, {&empty, 1}}) {
        open_with(cam, [](Settings&) {});
        for (int i = 0; i < count; ++i) CHECK(fake_v4l2::push(*frame_in));
        fake_v4l2::change([](Settings& s) { s.errors[VIDIOC_QBUF] = EIO; });
        CHECK(fails_with("VIDIOC_QBUF failed", true));
    }

    // Plugged in again, with another picture size
    open_with(cam, [](Settings& s) { s.width = 32, s.height = 24; });
    CHECK(cam.width() == 32 && cam.height() == 24 && !cam.disconnected());
    CHECK(fake_v4l2::push({gray_jpeg(120, 32, 24)}) && cam.grab_rgb(frame, 1000, err) && frame.width == 32);
    cam.close();
    CHECK(!fake_v4l2::streaming());
}

void test_device_list() {
    std::string dir = (std::filesystem::temp_directory_path() / "smartcam_dev_XXXXXX").string();
    CHECK(::mkdtemp(dir.data()) != nullptr);
    for (const char* name : {"video10", "video2", "videoX", "video", "video3x", "media0"}) {
        std::filesystem::create_symlink(fake_v4l2::kDevice, dir + "/" + name);
    }
    std::ofstream(dir + "/video1") << "not a device";

    fake_v4l2::reset();
    fake_v4l2::change([](Settings& s) { s.formats = {V4L2_PIX_FMT_MJPEG, V4L2_PIX_FMT_YUYV}; });
    const auto devices = list_video_devices(dir);
    CHECK(devices.size() == 2);
    CHECK(devices[0].index == 0 && devices[0].path == dir + "/video2"); // by number, not by name
    CHECK(devices[1].index == 1 && devices[1].path == dir + "/video10");
    for (const auto& device : devices) {
        CHECK(device.name == "Fake Cam" && device.driver == "fake" && device.bus_info == "usb-fake");
        CHECK((device.formats == std::vector<std::string>{"MJPG", "YUYV"}));
    }

    fake_v4l2::change([](Settings& s) { s.caps = V4L2_CAP_META_CAPTURE | V4L2_CAP_STREAMING; });
    CHECK(list_video_devices(dir).empty());
    fake_v4l2::change([](Settings& s) { s = Settings{}, s.formats = {}; });
    CHECK(list_video_devices(dir).empty());
    fake_v4l2::change([](Settings& s) { s = Settings{}, s.errors[VIDIOC_QUERYCAP] = ENOTTY; });
    CHECK(list_video_devices(dir).empty());
    std::filesystem::remove_all(dir);
    CHECK(list_video_devices(dir).empty());
}

// Parameters and paths that are refused without the fake driver
void test_open_real_paths() {
    V4L2Camera cam;
    std::string err;
    CHECK(!cam.open("/dev/nonexistent_smartcam_video", 0, 480, 30, err));
    CHECK(!cam.open("/dev/nonexistent_smartcam_video", 640, 0, 30, err));
    CHECK(!cam.open("/dev/nonexistent_smartcam_video", 640, 480, 0, err));
    CHECK(!cam.open("/dev/nonexistent_smartcam_video", 640, 480, 30, err));
    CHECK(err.find("Cannot open /dev/nonexistent_smartcam_video:") != std::string::npos);
    CHECK(!cam.open("/dev/null", 640, 480, 30, err));
    CHECK(err.find("VIDIOC_QUERYCAP") != std::string::npos);
    CHECK(!cam.disconnected());
    CHECK(cam.width() == 0 && cam.height() == 0 && cam.bytesperline() == 0);

    FrameRGB frame;
    CHECK(!cam.grab_rgb(frame, 10, err));
    CHECK(err == "Camera not open");
    CHECK(!cam.disconnected());
}

// Non-character device paths (regular file, directory) must be rejected by S_ISCHR before VIDIOC_QUERYCAP
void test_open_no_character_device() {
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto valid_path = tmp_dir / ("smartcam_no_camera_" + std::to_string(::getpid()));
    std::ofstream(valid_path) << "not a device";
    V4L2Camera non_chr_cam;
    std::string nc_err;
    CHECK(!non_chr_cam.open(valid_path.string(), 640, 480, 30, nc_err));
    CHECK(nc_err.find("not a character device") != std::string::npos);
    CHECK(!non_chr_cam.open(tmp_dir.string(), 640, 480, 30, nc_err));
    CHECK(nc_err.find("Cannot open") != std::string::npos ||
          nc_err.find("not a character device") != std::string::npos);
    std::filesystem::remove(valid_path);
}

} // namespace

int main() {
    test_format_choice();
    test_frame_rate();
    test_open_failures();
    test_yuyv_stride();
    test_newest_frame();
    test_lost_camera();
    test_device_list();
    test_open_real_paths();
    test_open_no_character_device();
    std::cout << "All V4L2 camera tests passed!\n";
    return 0;
}
