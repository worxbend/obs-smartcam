#include "capture/frame_decode.hpp"
#include "capture/video_worker.hpp"
#include "capture/virtual_camera.hpp"
#include "overlay/overlay_renderer.hpp"
#include "server/obs_server.hpp"
#include "test_http_helpers.hpp"
#include "wait_for.hpp"
#include "shared_frame.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <thread>

using namespace ofe;
using namespace test_http;

namespace {

// State is shared with the test because VirtualCamera owns the device.
struct FakeState {
    std::mutex mu;
    bool open_ok = true;
    bool throw_on_open = false;
    VideoWriteStatus write_status = VideoWriteStatus::Ok;
    int force_w = 0;
    int force_h = 0;
    int opens = 0;
    int open_fps = 0;
    std::vector<int> fps_changes;
    int writes = 0;
    bool is_open = false;
    std::vector<uint8_t> last;
};

class FakeDevice : public VideoOutputDevice {
public:
    explicit FakeDevice(FakeState& s) : s_(s) {}
    bool open(int w, int h, int fps, VideoOutputFormat& granted, std::string& err) override {
        std::lock_guard<std::mutex> lk(s_.mu);
        ++s_.opens;
        s_.open_fps = fps;
        if (s_.throw_on_open) throw std::bad_alloc();
        if (!s_.open_ok) {
            err = "fake open failure";
            return false;
        }
        granted.width = s_.force_w ? s_.force_w : w;
        granted.height = s_.force_h ? s_.force_h : h;
        granted.stride = static_cast<size_t>(granted.width) * 2;
        s_.is_open = true;
        return true;
    }
    void set_fps(int fps) override {
        std::lock_guard<std::mutex> lk(s_.mu);
        CHECK(s_.is_open);
        s_.fps_changes.push_back(fps);
    }
    VideoWriteStatus write(const uint8_t* data, size_t len, std::string& err) override {
        std::lock_guard<std::mutex> lk(s_.mu);
        CHECK(s_.is_open);
        ++s_.writes;
        if (s_.write_status == VideoWriteStatus::Failed) err = "fake write failure";
        if (s_.write_status == VideoWriteStatus::Ok) s_.last.assign(data, data + len);
        return s_.write_status;
    }
    void close() override {
        std::lock_guard<std::mutex> lk(s_.mu);
        s_.is_open = false;
    }
    std::string label() const override { return "fake"; }

private:
    FakeState& s_;
};

bool near(int a, int b) { return std::abs(a - b) <= 1; }

void test_color_conversion() {
    const uint8_t rgb[] = {255, 255, 255, 0, 0, 0, 255, 0, 0, 255, 0, 0};
    uint8_t out[8]{};
    rgb_to_yuyv(rgb, 4, 1, out, 8);
    CHECK(near(out[0], 235) && near(out[2], 16));
    CHECK(near(out[1], 128) && near(out[3], 128));
    CHECK(near(out[4], 82) && near(out[5], 90) && near(out[6], 82) && near(out[7], 240));
}

// The fast paths must give exactly the bytes of the plain formula, at every width and without touching
// anything outside the rows (exact-size buffers let the address sanitizer check that).
void test_fast_color_paths_are_exact() {
    std::mt19937 rng(7);
    const auto random_bytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& b : v) b = static_cast<uint8_t>(rng() % 4 == 0 ? (rng() % 2) * 255 : rng());
        return v;
    };
    const int h = 3;
    for (int w = 1; w <= 70; ++w) {
        for (const size_t pad : {size_t{0}, size_t{6}}) {
            const size_t uw = static_cast<size_t>(w), stride = uw * 2 + pad;
            if (w % 2 == 0) {
                const std::vector<uint8_t> rgb = random_bytes(uw * h * 3);
                std::vector<uint8_t> got(stride * h, 0xEE), want = got;
                rgb_to_yuyv(rgb.data(), w, h, got.data(), stride);
                for (size_t y = 0; y < h; ++y) {
                    for (size_t x = 0; x < uw; x += 2) {
                        const uint8_t* s = &rgb[(y * uw + x) * 3];
                        const int r = (s[0] + s[3] + 1) / 2, g = (s[1] + s[4] + 1) / 2, b = (s[2] + s[5] + 1) / 2;
                        uint8_t* d = &want[y * stride + x * 2];
                        d[0] = static_cast<uint8_t>(((66 * s[0] + 129 * s[1] + 25 * s[2] + 128) >> 8) + 16);
                        d[1] = static_cast<uint8_t>(((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
                        d[2] = static_cast<uint8_t>(((66 * s[3] + 129 * s[4] + 25 * s[5] + 128) >> 8) + 16);
                        d[3] = static_cast<uint8_t>(((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
                    }
                }
                CHECK(got == want);
            }

            const std::vector<uint8_t> yuyv = random_bytes(stride * h);
            FrameRGB frame;
            CHECK(decode_yuyv_frame(yuyv.data(), yuyv.size(), w, h, stride, frame));
            for (size_t y = 0; y < h; ++y) {
                for (size_t x = 0; x < uw; ++x) {
                    const uint8_t* pair = &yuyv[y * stride + x / 2 * 4];
                    const int luma = pair[x % 2 * 2], u = pair[1] - 128;
                    const int v = (x + 1 == uw && w % 2 == 1) ? 0 : pair[3] - 128; // cut off with the last pixel
                    const uint8_t* px = &frame.data[(y * uw + x) * 3];
                    CHECK(px[0] == std::clamp(luma + ((359 * v) >> 8), 0, 255));
                    CHECK(px[1] == std::clamp(luma - ((88 * u + 183 * v) >> 8), 0, 255));
                    CHECK(px[2] == std::clamp(luma + ((454 * u) >> 8), 0, 255));
                }
            }
        }
    }
}

void test_recovery() {
    const std::vector<uint8_t> rgb(16 * 8 * 3, 255);
    FakeState st;
    st.open_ok = false;
    VirtualCamera cam(std::make_unique<FakeDevice>(st), 30);

    // Missing at startup: not fatal, and no reopen storm before the backoff elapses.
    CHECK(!cam.start(16, 8, 0));
    CHECK(!cam.active() && !cam.wants_frame(999) && cam.wants_frame(1000));
    cam.write_rgb(rgb.data(), 16, 8, 500);
    CHECK(st.opens == 1);

    // Backoff doubles, then the device appears.
    cam.write_rgb(rgb.data(), 16, 8, 1000);
    CHECK(st.opens == 2 && !cam.wants_frame(2999) && cam.wants_frame(3000));
    st.open_ok = true;
    cam.write_rgb(rgb.data(), 16, 8, 3000);
    CHECK(cam.active() && st.writes == 1 && st.last.size() == 16u * 8u * 2u);

    // Transient drops keep the device open.
    st.write_status = VideoWriteStatus::Dropped;
    cam.write_rgb(rgb.data(), 16, 8, 3033);
    CHECK(cam.active() && st.opens == 3);

    // A failed write closes it; opens that never deliver a frame keep backing off up to the cap.
    st.write_status = VideoWriteStatus::Failed;
    int64_t now = 4000;
    cam.write_rgb(rgb.data(), 16, 8, now);
    CHECK(!cam.active() && !st.is_open);
    for (int64_t delay : {1000, 2000, 4000, 8000, 10000, 10000}) {
        CHECK(!cam.wants_frame(now + delay - 1));
        now += delay;
        CHECK(cam.wants_frame(now));
        cam.write_rgb(rgb.data(), 16, 8, now);
        CHECK(!cam.active());
    }

    // Exceptions (e.g. out of memory) are contained too.
    now += 10000;
    st.throw_on_open = true;
    cam.write_rgb(rgb.data(), 16, 8, now);
    CHECK(!cam.active());
    st.throw_on_open = false;
    st.write_status = VideoWriteStatus::Ok;
    now += 10000;
    cam.write_rgb(rgb.data(), 16, 8, now);
    CHECK(cam.active());

    // Bad input is ignored.
    cam.write_rgb(nullptr, 16, 8, now);
    cam.write_rgb(rgb.data(), 0, 8, now);
    CHECK(cam.active());
}

// A camera may come back from a reconnect with another frame rate.
void test_frame_rate_follows_the_camera() {
    const std::vector<uint8_t> rgb(16 * 8 * 3, 255);
    FakeState st;
    VirtualCamera cam(std::make_unique<FakeDevice>(st), 30);
    CHECK(cam.start(16, 8, 0) && st.open_fps == 30);
    cam.set_fps(30);
    cam.write_rgb(rgb.data(), 16, 8, 33);
    CHECK(st.fps_changes.empty());

    // Told once, without reopening the device under its viewers.
    cam.set_fps(15);
    CHECK(st.fps_changes.empty());
    cam.write_rgb(rgb.data(), 16, 8, 66);
    cam.write_rgb(rgb.data(), 16, 8, 99);
    CHECK(st.fps_changes == std::vector<int>{15} && st.opens == 1 && st.writes == 3);

    // A device that is reopened after a failure gets the current rate from the start.
    st.write_status = VideoWriteStatus::Failed;
    cam.write_rgb(rgb.data(), 16, 8, 132);
    st.write_status = VideoWriteStatus::Ok;
    cam.set_fps(25);
    cam.write_rgb(rgb.data(), 16, 8, 1132);
    CHECK(cam.active() && st.opens == 2 && st.open_fps == 25 && st.fps_changes.size() == 1);
}

void test_letterbox_when_format_is_pinned() {
    const std::vector<uint8_t> rgb(8 * 8 * 3, 255);
    FakeState st;
    st.force_w = 16;
    st.force_h = 8;
    VirtualCamera cam(std::make_unique<FakeDevice>(st), 30);
    CHECK(cam.start(8, 8, 0));
    cam.write_rgb(rgb.data(), 8, 8, 0);
    CHECK(st.last.size() == 16u * 8u * 2u);
    for (size_t x = 0; x < 16; ++x) {
        const bool inside = x >= 4 && x < 12;
        CHECK(near(st.last[x * 2], inside ? 235 : 16));
        CHECK(near(st.last[x * 2 + 1], 128));
    }
}

void test_real_device_errors() {
    VideoOutputFormat granted;
    std::string err;
    CHECK(!make_v4l2_output_device({"/dev/obs-smartcam-missing", "", ""})->open(64, 64, 30, granted, err));
    CHECK(err.find("cannot open") != std::string::npos);
    CHECK(!make_v4l2_output_device({"/dev/null", "", ""})->open(64, 64, 30, granted, err));
    CHECK(err.find("not a V4L2 device") != std::string::npos);
}

void test_names() {
    CHECK(default_virtual_camera_name("Anker PowerConf C200: Anker Pow") == "Worxbend Camera (Anker C200)");
    CHECK(default_virtual_camera_name("C920") == "Worxbend Camera (C920)");
    CHECK(default_virtual_camera_name("  ") == "Worxbend Camera");
    CHECK(default_virtual_camera_name("") == "Worxbend Camera");
    CHECK(default_virtual_camera_name("Supercalifragilistic") == "Worxbend Camera (Supercalifrag)");
    for (const char* card : {"Integrated_Webcam_HD: Integrate", "\u041a\u0430\u043c\u0435\u0440\u0430\u041a\u0430\u043c\u0435\u0440\u0430", "A B", "Logitech BRIO Ultra HD Webcam"}) {
        CHECK(default_virtual_camera_name(card).size() <= kMaxVirtualCameraName);
    }
    CHECK(v4l2_card_name("/dev/null").empty());
}

void test_overlay_is_drawn_on_a_copy() {
    const std::vector<uint8_t> rgb(64 * 64 * 3, 90);
    const std::vector<uint8_t> before = rgb;
    OverlayRenderer overlay({true, false});
    FakeState st;
    VirtualCamera cam(std::make_unique<FakeDevice>(st), 30, &overlay);
    CHECK(cam.start(64, 64, 0));
    cam.write_rgb(rgb.data(), 64, 64, 0);
    const std::vector<uint8_t> plain = st.last;
    ReactionState react;
    react.active = true;
    react.reaction = ReactionKind::Lasers;
    react.trigger_id = 1;
    overlay.update({}, react, {}, 0);
    cam.write_rgb(rgb.data(), 64, 64, 1000);
    CHECK(st.last != plain);
    CHECK(rgb == before);
}

void test_worker_feeds_virtual_camera_and_web() {
    const std::vector<uint8_t> rgb(64 * 48 * 3, 180);
    const CropRect crop{0, 0, 64, 48};

    for (const bool web : {true, false}) {
        ObsServer server;
        ServerConfig scfg;
        scfg.camera_enabled = web;
        scfg.virtual_camera_enabled = true;
        const int port = start_test_server(server, scfg);

        FakeState st;
        VirtualCamera cam(std::make_unique<FakeDevice>(st), 30);
        CHECK(cam.start(64, 48, 0));
        AsyncVideoWorker worker;
        CHECK(worker.start(&server, 64, 48, 85, &cam));
        const auto writes = [&] {
            std::lock_guard<std::mutex> lk(st.mu);
            return st.writes;
        };

        // Fed without any web client.
        worker.submit(shared_frame(rgb, 64, 48), crop);
        CHECK(wait_for([&] { return writes() >= 1; }));

        if (web) {
            // The web feed keeps working even while the virtual camera is failing.
            {
                std::lock_guard<std::mutex> lk(st.mu);
                st.write_status = VideoWriteStatus::Failed;
            }
            std::atomic<bool> done{false};
            std::string resp;
            std::thread client([&] {
                for (int i = 0; i < 5 && resp.find("200 OK") == std::string::npos; ++i) {
                    resp = http_request(port, "GET", "/snapshot.jpg");
                }
                done = true;
            });
            while (!done) {
                worker.submit(shared_frame(rgb, 64, 48), crop);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            client.join();
            CHECK(resp.find("200 OK") != std::string::npos);
            CHECK(!cam.active());
        } else {
            CHECK(http_request(port, "GET", "/video").find("503") != std::string::npos);
            CHECK(http_request(port, "POST", "/api/framing/reset").find("200 OK") != std::string::npos);
        }
        worker.stop();
        server.stop();
    }
}

void test_worker_animates_between_camera_frames() {
    const std::vector<uint8_t> rgb(64 * 48 * 3, 90);
    const auto clock_ms = [] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    ObsServer server;
    ServerConfig scfg;
    start_test_server(server, scfg);
    OverlayRenderer overlay({true, false});
    FakeState st;
    VirtualCamera cam(std::make_unique<FakeDevice>(st), 30, &overlay);
    CHECK(cam.start(64, 48, 0));
    AsyncVideoWorker worker;
    CHECK(worker.start(&server, 64, 48, 85, &cam));
    const auto writes_after = [&](int ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        std::lock_guard<std::mutex> lk(st.mu);
        return st.writes;
    };

    // No overlay: exactly one write per camera frame.
    worker.submit(shared_frame(rgb, 64, 48), CropRect{0, 0, 64, 48});
    CHECK(writes_after(250) == 1);

    // Only a watermark: drawn, but not again and again, as it does not move.
    {
        OverlayRenderer still({.watermark = make_watermark("x")});
        FakeState marked;
        VirtualCamera marked_cam(std::make_unique<FakeDevice>(marked), 30, &still);
        CHECK(marked_cam.start(64, 48, 0));
        CHECK(!marked_cam.animating(0));
        marked_cam.write_rgb(rgb.data(), 64, 48, 0);
        CHECK(marked.last != st.last);
    }

    // Overlay on screen: the same frame is redrawn, then repeats stop once the camera has stalled.
    ReactionState react;
    react.active = true;
    react.reaction = ReactionKind::Hearts;
    react.trigger_id = 1;
    overlay.update({}, react, {}, clock_ms());
    worker.submit(shared_frame(rgb, 64, 48), CropRect{0, 0, 64, 48});
    CHECK(writes_after(300) >= 4);
    const int stalled = writes_after(700);
    CHECK(writes_after(200) == stalled);
    worker.stop();
    server.stop();
}

void test_worker_filter_reaches_the_output() {
    ObsServer server;
    ServerConfig scfg;
    start_test_server(server, scfg);
    FakeState st;
    VirtualCamera cam(std::make_unique<FakeDevice>(st), 30);
    CHECK(cam.start(64, 48, 0));
    AsyncVideoWorker worker;
    worker.set_filter([](const uint8_t* src, int w, int h, uint8_t* dst) {
        CHECK(w == 64 && h == 48 && src != dst);
        std::fill_n(dst, w * h * 3, uint8_t{255});
    });
    // Same size (sent as is) and larger (resized first), across a restart.
    for (const int scale : {1, 2}) {
        CHECK(worker.start(&server, 64, 48, 85, &cam));
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.last.clear();
        }
        const std::vector<uint8_t> black(static_cast<size_t>(64 * scale) * static_cast<size_t>(48 * scale) * 3, 0);
        worker.submit(shared_frame(black, 64 * scale, 48 * scale),
                      CropRect{0, 0, static_cast<float>(64 * scale), static_cast<float>(48 * scale)});
        bool white = false;
        for (int i = 0; i < 300 && !white; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            std::lock_guard<std::mutex> lk(st.mu);
            white = !st.last.empty() && near(st.last[0], 235);
        }
        CHECK(white);
        worker.stop();
    }
    server.stop();
}

// A filter that fails (say, the background remover) must not end the worker, and the unfiltered picture
// must reach neither the virtual camera nor the web.
void test_worker_drops_the_frame_when_the_filter_throws() {
    const auto wait_for = [](auto&& pred) {
        for (int i = 0; i < 300 && !pred(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return pred();
    };
    const auto raw = shared_frame(std::vector<uint8_t>(64 * 48 * 3, 0), 64, 48); // black; filtered is white
    const CropRect crop{0, 0, 64, 48};
    // Without a virtual camera every frame is encoded for the web, watched or not.
    for (const bool with_cam : {true, false}) {
        ObsServer server;
        const int port = start_test_server(server, ServerConfig{});
        FakeState st;
        VirtualCamera cam(std::make_unique<FakeDevice>(st), 30);
        CHECK(cam.start(64, 48, 0));
        std::atomic<bool> fail{true};
        AsyncVideoWorker worker;
        worker.set_filter([&](const uint8_t*, int w, int h, uint8_t* dst) {
            if (fail) throw std::runtime_error("test filter failure");
            std::fill_n(dst, w * h * 3, uint8_t{255});
        });
        CHECK(worker.start(&server, 64, 48, 85, with_cam ? &cam : nullptr));
        const auto writes = [&] {
            std::lock_guard<std::mutex> lk(st.mu);
            return st.writes;
        };

        worker.submit(raw, crop);
        CHECK(wait_for([&] { return worker.encode_error_count() == 1; }));
        CHECK(http_request(port, "GET", "/snapshot.jpg").find("200 OK") == std::string::npos);
        CHECK(writes() == 0);

        fail = false;
        worker.submit(raw, crop);
        if (with_cam) {
            CHECK(wait_for([&] { return writes() == 1; }));
            std::lock_guard<std::mutex> lk(st.mu);
            CHECK(near(st.last[0], 235));
        } else {
            const std::string resp = http_request(port, "GET", "/snapshot.jpg");
            const size_t body = resp.find("\r\n\r\n");
            CHECK(resp.find("200 OK") != std::string::npos && body != std::string::npos);
            FrameRGB shown;
            std::string err;
            CHECK(decode_mjpeg_frame(nullptr, reinterpret_cast<const uint8_t*>(resp.data()) + body + 4,
                                     resp.size() - body - 4, 64, 48, shown, err));
            CHECK(shown.data[0] > 250);
        }
        CHECK(worker.encode_error_count() == 1);
        worker.stop();
        server.stop();
    }
}

} // namespace

int main() {
    test_color_conversion();
    test_fast_color_paths_are_exact();
    test_recovery();
    test_frame_rate_follows_the_camera();
    test_letterbox_when_format_is_pinned();
    test_real_device_errors();
    test_names();
    test_overlay_is_drawn_on_a_copy();
    test_worker_feeds_virtual_camera_and_web();
    test_worker_animates_between_camera_frames();
    test_worker_filter_reaches_the_output();
    test_worker_drops_the_frame_when_the_filter_throws();
    std::cout << "All virtual camera tests passed!\n";
    return 0;
}
