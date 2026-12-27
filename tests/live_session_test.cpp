// run_live_session() with a fake camera and no neural networks, watched over HTTP like OBS does: what
// happens when frames stop, the camera is unplugged, or it comes back with another size.
#include "app_config.hpp"
#include "app_runtime.hpp"
#include "capture/jpeg_encoder.hpp"
#include "fake_v4l2.hpp"
#include "live_session.hpp"
#include "test_live_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <iostream>
#include <poll.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace ofe;
using fake_v4l2::Settings;

namespace {

constexpr uint32_t kW = 128, kH = 96;
constexpr int kMaxFrames = 150; // more than any case shows

std::vector<uint8_t> gray_jpeg(uint8_t level, uint32_t w = kW, uint32_t h = kH) {
    JpegEncoder encoder;
    std::vector<uint8_t> jpeg;
    std::string err;
    CHECK(encoder.encode_rgb(std::vector<uint8_t>(size_t{w} * h * 3, level).data(), static_cast<int>(w), static_cast<int>(h), 90, jpeg, err));
    return jpeg;
}

void plug_in(uint32_t w = kW, uint32_t h = kH) {
    fake_v4l2::change([&](Settings& s) {
        s = Settings{};
        s.width = w;
        s.height = h;
    });
}

// Reading fails with ENODEV, and so does every attempt to open the camera again.
void unplug() {
    fake_v4l2::change([](Settings& s) {
        s.poll_events = POLLIN;
        s.errors[VIDIOC_DQBUF] = s.errors[VIDIOC_QUERYCAP] = ENODEV;
    });
}

class Session {
public:
    Session() {
        fake_v4l2::reset();
        plug_in();
        cfg_.enable_emotion = false;
        cfg_.framing.enabled = false;
        cfg_.max_frames = kMaxFrames;
        cfg_.quiet = true;
        cfg_.reactions.duration_ms = 1000;
        cfg_.port = free_port();
        models_.reactions_active = true;
        thread_ = std::thread([this] {
            exit_code_ = run_live_session(cfg_, device_, models_);
            ended_ = true;
        });
        CHECK(wait_for([&] {
            const int fd = connect_local(cfg_.port);
            if (fd >= 0) ::close(fd);
            return fd >= 0;
        }));
    }

    int port() const { return cfg_.port; }
    bool ended() const { return ended_; }

    // The state overlays see. Its sequence number must never go back, whatever happens to the camera.
    std::string framing() {
        const std::string json = http_body(port(), "/api/framing/state");
        const auto seq = static_cast<int64_t>(json_number(json, "seq"));
        CHECK(seq >= last_seq_);
        last_seq_ = seq;
        return json;
    }
    int64_t seq() {
        framing();
        return last_seq_;
    }
    double motion() { return json_number(framing(), "energy"); }

    bool reaction_active() const {
        return http_body(port(), "/api/reactions/state").find("\"active\":true") != std::string::npos;
    }

    // Shows one picture and waits until the session has used it.
    void show(uint8_t level, uint32_t w = kW, uint32_t h = kH) {
        const int64_t before = seq();
        CHECK(wait_for([&] { return fake_v4l2::push({gray_jpeg(level, w, h)}); }));
        CHECK(wait_for([&] { return seq() > before; }));
    }

    // Lets the camera deliver damaged pictures, and waits until the session has tried each of them.
    void show_broken(int count) {
        for (int i = 0; i < count; ++i) {
            const int taken = fake_v4l2::pictures_taken();
            const size_t buffers = fake_v4l2::buffers_in_driver();
            CHECK(wait_for([] { return fake_v4l2::push({std::vector<uint8_t>(100, 0)}); }));
            CHECK(wait_for([&] { return fake_v4l2::pictures_taken() > taken && fake_v4l2::buffers_in_driver() == buffers; }));
        }
    }

    // Alternates dark and bright pictures until the session reports movement.
    void show_movement() {
        uint8_t level = 20;
        CHECK(wait_for([&] {
            show(level);
            level = static_cast<uint8_t>(250 - level);
            return motion() > 0.1;
        }));
    }

    // Shows pictures until `viewer` gets one of this brightness and size.
    void show_until_seen(VideoViewer& viewer, uint8_t level, uint32_t w = kW, uint32_t h = kH) {
        FrameRGB seen;
        for (int i = 0; i < 20; ++i) {
            show(level, w, h);
            CHECK(viewer.next(seen));
            if (std::abs(seen.data[0] - level) <= 4 && seen.width == static_cast<int>(w) && seen.height == static_cast<int>(h)) return;
        }
        std::cerr << "last picture: " << seen.width << "x" << seen.height << ", brightness " << int{seen.data[0]} << "\n";
        CHECK(false);
    }

    int wait_exit() {
        CHECK(wait_for([&] { return ended(); }));
        thread_.join();
        CHECK(!fake_v4l2::streaming());
        return exit_code_;
    }

    // Lets the camera run until --max-frames ends the session.
    void finish(uint32_t w = kW, uint32_t h = kH) {
        CHECK(!ended());
        fake_v4l2::change([&](Settings& s) { s.stream = gray_jpeg(90, w, h); });
        CHECK(wait_exit() == 0);
    }

private:
    AppConfig cfg_;
    const std::string device_ = fake_v4l2::kDevice;
    LoadedModels models_;
    std::atomic<bool> ended_{false};
    int exit_code_ = -1;
    int64_t last_seq_ = -1;
    std::thread thread_;
};

// Frames stop for a while. Overlays must not keep the last movement, and /video goes on afterwards.
void test_stall() {
    Session session;
    VideoViewer viewer(session.port());
    session.show_until_seen(viewer, 60);
    for (int i = 0; i < 2; ++i) { // a second stall is settled like the first
        session.show_movement();
        const int64_t moving = session.seq();
        CHECK(wait_for([&] { return session.motion() == 0.0; }));
        CHECK(session.seq() > moving);
        const int64_t settled = session.seq();
        std::this_thread::sleep_for(std::chrono::milliseconds(700)); // at least one more failed wait
        CHECK(session.seq() == settled);
        session.show_until_seen(viewer, 200);
    }
    CHECK(fake_v4l2::times_started() == 1); // a short stall does not reopen the camera
    session.finish();
}

// A few damaged pictures are not an outage: overlays hear nothing of them. Several in a row are one.
void test_broken_pictures() {
    Session session;
    bool unnoticed = false;
    for (int i = 0; i < 10 && !unnoticed; ++i) { // again if this test took so long that it was a real stall
        session.show_movement();
        const int64_t before = session.seq();
        session.show_broken(3);
        session.show(60);
        unnoticed = session.seq() == before + 1; // only the good picture
    }
    CHECK(unnoticed);

    session.show_movement();
    const int64_t before = session.seq();
    session.show_broken(4);
    CHECK(wait_for([&] { return session.motion() == 0.0; }));
    CHECK(session.seq() == before + 1);
    CHECK(fake_v4l2::times_started() == 1);
    session.finish();
}

// A framing reset over HTTP also forgets the last picture, so the next one is no movement.
void test_framing_reset() {
    Session session;
    bool forgotten = false;
    for (int i = 0; i < 5 && !forgotten; ++i) { // again if the session was not waiting for a picture
        session.show_movement();
        CHECK(http_request(session.port(), "POST", "/api/framing/reset").starts_with("HTTP/1.1 2"));
        session.show(20); // taken before the session looks at the request
        session.show(230);
        forgotten = session.motion() == 0.0;
    }
    CHECK(forgotten);
    session.finish();
}

// The camera is unplugged: movement and a running reaction end, and the picture returns with the camera.
void test_unplug() {
    Session session;
    VideoViewer viewer(session.port());
    session.show_until_seen(viewer, 60);

    CHECK(http_request(session.port(), "POST", "/api/reactions/trigger?name=fireworks").starts_with("HTTP/1.1 2"));
    CHECK(wait_for([&] { return session.reaction_active(); }));
    session.show_movement();
    unplug();
    CHECK(wait_for([&] { return session.motion() == 0.0; }));
    CHECK(wait_for([&] { return !session.reaction_active(); }));
    CHECK(!fake_v4l2::streaming() && !session.ended());

    plug_in();
    CHECK(wait_for([] { return fake_v4l2::streaming(); }));
    CHECK(fake_v4l2::times_started() == 2);
    session.show_until_seen(viewer, 200);
    session.finish();
}

// The camera comes back with another picture size: the same viewer gets the new size.
void test_other_size() {
    Session session;
    VideoViewer viewer(session.port());
    session.show_until_seen(viewer, 60);
    unplug();
    CHECK(wait_for([] { return !fake_v4l2::streaming(); }));
    plug_in(192, 144);
    CHECK(wait_for([] { return fake_v4l2::streaming(); }));
    session.show_until_seen(viewer, 200, 192, 144);
    session.finish(192, 144);
}

void test_busy_port() {
    ObsServer other;
    AppConfig cfg;
    cfg.enable_emotion = false;
    cfg.port = start_test_server(other, ServerConfig{});
    fake_v4l2::reset();
    CHECK(run_live_session(cfg, fake_v4l2::kDevice, LoadedModels{}) == 1);
    CHECK(!fake_v4l2::streaming());
}

// Last: a stop request cannot be taken back in this process.
void test_stop_while_unplugged() {
    install_signal_handlers();
    Session session;
    session.show(60);
    unplug();
    CHECK(wait_for([] { return !fake_v4l2::streaming(); }));
    CHECK(!session.ended());
    CHECK(::kill(::getpid(), SIGTERM) == 0);
    CHECK(session.wait_exit() == 0);
}

} // namespace

int main() {
    test_stall();
    test_broken_pictures();
    test_framing_reset();
    test_unplug();
    test_other_size();
    test_busy_port();
    test_stop_while_unplugged();
    std::cout << "All live session tests passed!\n";
    return 0;
}
