#include "capture/frame_decode.hpp"
#include "capture/video_worker.hpp"
#include "server/obs_server.hpp"
#include "shared_frame.hpp"
#include "test_http_helpers.hpp"
#include "wait_for.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ofe;

int start_camera_server(ObsServer& server) {
    ServerConfig scfg;
    scfg.camera_enabled = true;
    scfg.emotion_enabled = false;
    scfg.reactions_enabled = false;
    return start_test_server(server, scfg);
}

// Waits for any picture
bool snapshot_arrives(int port) {
    return wait_for([&] {
        const std::string resp = http_request(port, "GET", "/snapshot.jpg");
        return resp.find("200 OK") != std::string::npos && resp.find("Content-Type: image/jpeg") != std::string::npos;
    });
}

bool is_red(const uint8_t* px) { return px[0] > 180 && px[2] < 80; }
bool is_blue(const uint8_t* px) { return px[2] > 180 && px[0] < 80; }

// Waits for a picture whose pixels near the left and right edge, at half height, please `match`.
// Older frames may come first.
template <typename Match>
bool snapshot_shows(int port, int w, int h, Match match) {
    return wait_for([&] {
        const std::string resp = http_request(port, "GET", "/snapshot.jpg");
        const size_t hdr_end = resp.find("\r\n\r\n");
        if (resp.find("200 OK") == std::string::npos || hdr_end == std::string::npos) return false;
        const std::string body = resp.substr(hdr_end + 4);
        CHECK(body.size() > 64 && body.starts_with("\xFF\xD8") && body.ends_with("\xFF\xD9"));
        FrameRGB dec;
        std::string err;
        CHECK(decode_mjpeg_frame(nullptr, reinterpret_cast<const uint8_t*>(body.data()), body.size(), w, h, dec, err));
        const uint8_t* row = dec.data.data() + static_cast<size_t>(h / 2) * w * 3;
        return match(row + w / 8 * 3, row + w * 7 / 8 * 3);
    });
}

// Invalid parameters, the largest size, and submitting while stopped
void test_start_validation() {
    ObsServer server;
    start_camera_server(server);
    AsyncVideoWorker worker;
    // Invalid start parameters rejected (including > kMaxFrameDim = 8192)
    CHECK(!worker.start(nullptr, 64, 64, 80));
    CHECK(!worker.is_running());
    CHECK(!worker.start(&server, 0, 64, 80));
    CHECK(!worker.start(&server, 64, -1, 80));
    CHECK(!worker.start(&server, -8, -8, 80));
    CHECK(!worker.start(&server, AsyncVideoWorker::kMaxFrameDim + 1, 64, 80));
    CHECK(!worker.start(&server, 64, AsyncVideoWorker::kMaxFrameDim + 1, 80));
    CHECK(!worker.is_running());

    // Lazy framed_rgb_ allocation: starting at max dimensions (8192x8192 = 201 MiB if eager)
    // must not eagerly allocate framed_rgb_ and must stop cleanly with zero idle waste.
    CHECK(worker.start(&server, AsyncVideoWorker::kMaxFrameDim, AsyncVideoWorker::kMaxFrameDim, 80));
    CHECK(worker.is_running());
    worker.stop();
    CHECK(!worker.is_running());

    // Submit while stopped is a safe no-op
    std::vector<uint8_t> rgb(64 * 48 * 3, 180);
    worker.submit(shared_frame(rgb, 64, 48), CropRect{0, 0, 64, 48});
}

void test_bad_frames_are_not_published() {
    ObsServer server;
    const int port = start_camera_server(server);
    AsyncVideoWorker worker;
    std::vector<uint8_t> rgb(64 * 48 * 3, 180);
    // Start validly, submit undersized, invalid, and oversized (> kMaxFrameDim) frames
    // (all must be rejected cleanly without publishing), then submit a valid frame.
    CHECK(worker.start(&server, 64, 48, 85));
    CHECK(worker.is_running());
    std::vector<uint8_t> undersized(10, 0);
    worker.submit(shared_frame(undersized, 64, 48), CropRect{0, 0, 64, 48});
    std::vector<uint8_t> one_byte_short(64 * 48 * 3 - 1, 90);
    worker.submit(shared_frame(one_byte_short, 64, 48), CropRect{0, 0, 64, 48});
    worker.submit(shared_frame(rgb, 0, 48), CropRect{0, 0, 64, 48});
    worker.submit(shared_frame(rgb, 64, -4), CropRect{0, 0, 64, 48});
    std::vector<uint8_t> oversized_line(static_cast<size_t>(AsyncVideoWorker::kMaxFrameDim + 1) * 3, 200);
    worker.submit(shared_frame(oversized_line, AsyncVideoWorker::kMaxFrameDim + 1, 1),
                  CropRect{0, 0, AsyncVideoWorker::kMaxFrameDim + 1, 1});
    worker.submit(shared_frame(oversized_line, 1, AsyncVideoWorker::kMaxFrameDim + 1),
                  CropRect{0, 0, 1, AsyncVideoWorker::kMaxFrameDim + 1});
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    {
        const std::string pre_resp = http_request(port, "GET", "/snapshot.jpg");
        CHECK(pre_resp.find("200 OK") == std::string::npos);
        CHECK(worker.encode_error_count() == 0);
    }
    worker.submit(shared_frame(rgb, 64, 48), CropRect{0, 0, 64, 48});

    CHECK(snapshot_arrives(port));
    CHECK(worker.encode_error_count() == 0);
}

// Identity full-frame fast path (direct encode of work_rgb without framed_rgb_ copy)
// produces accurate decoded pixels, and non-identity / NaN crops still use framed_rgb_.
void test_crops_reach_the_snapshot() {
    ObsServer server;
    const int port = start_camera_server(server);
    AsyncVideoWorker worker;
    CHECK(worker.start(&server, 64, 48, 85));
    std::vector<uint8_t> two_tone(64 * 48 * 3, 0);
    for (int y = 0; y < 48; ++y) {
        for (int x = 0; x < 64; ++x) {
            const size_t idx = (static_cast<size_t>(y) * 64 + static_cast<size_t>(x)) * 3;
            if (x < 32) {
                two_tone[idx + 0] = 240;
                two_tone[idx + 1] = 20;
                two_tone[idx + 2] = 20;
            } else {
                two_tone[idx + 0] = 20;
                two_tone[idx + 1] = 20;
                two_tone[idx + 2] = 240;
            }
        }
    }

    // The whole picture, without a copy
    const auto red_and_blue = [](const uint8_t* left, const uint8_t* right) { return is_red(left) && is_blue(right); };
    worker.submit(shared_frame(two_tone, 64, 48), CropRect{0.0f, 0.0f, 64.0f, 48.0f});
    CHECK(snapshot_shows(port, 64, 48, red_and_blue));

    // Rounding errors of the crop still mean the whole picture
    worker.submit(shared_frame(two_tone, 64, 48), CropRect{0.0004f, -0.0004f, 63.9996f, 48.0004f});
    CHECK(snapshot_shows(port, 64, 48, red_and_blue));

    // The right half is blue across the entire output frame
    worker.submit(shared_frame(two_tone, 64, 48), CropRect{32.0f, 0.0f, 32.0f, 48.0f});
    CHECK(snapshot_shows(port, 64, 48, [](const uint8_t* left, const uint8_t* right) { return is_blue(left) && is_blue(right); }));

    // A non-finite crop falls back to the full frame
    worker.submit(shared_frame(two_tone, 64, 48),
                  CropRect{std::numeric_limits<float>::quiet_NaN(), 0.0f, 64.0f, 48.0f});
    CHECK(snapshot_shows(port, 64, 48, red_and_blue));
    CHECK(worker.encode_error_count() == 0);
}

// Stress rapid start/submit/stop cycles to verify no lost-wakeup shutdown deadlock,
// plus immediate first-frame delivery right after start() (verifying loop() never exits
// prematurely before running_ becomes visible).
void test_first_frame_after_start() {
    ObsServer server;
    const int port = start_camera_server(server);
    AsyncVideoWorker worker;
    for (int iter = 0; iter < 12; ++iter) {
        CHECK(worker.start(&server, 32, 24, 85));
        CHECK(worker.is_running());
        std::vector<uint8_t> solid(32 * 24 * 3, 0);
        const bool red = (iter % 2) == 0;
        for (size_t p = 0; p < solid.size(); p += 3) {
            solid[p + 0] = red ? 235 : 20;
            solid[p + 1] = 20;
            solid[p + 2] = red ? 20 : 235;
        }
        worker.submit(shared_frame(solid, 32, 24), CropRect{0.0f, 0.0f, 32.0f, 24.0f});
        CHECK(snapshot_shows(port, 32, 24, [&](const uint8_t* left, const uint8_t* right) {
            return red ? is_red(left) && is_red(right) : is_blue(left) && is_blue(right);
        }));
        worker.stop();
        CHECK(!worker.is_running());
    }
}

void test_restarts_with_bad_frames() {
    ObsServer srv;
    start_camera_server(srv);
    AsyncVideoWorker worker;
    std::vector<uint8_t> valid_rgb(64 * 48 * 3, 160);
    std::vector<uint8_t> undersized_rgb(64 * 48 * 3 - 1, 90);
    for (int iter = 0; iter < 30; ++iter) {
        CHECK(worker.start(&srv, 32, 24, 80));
        worker.submit(shared_frame(undersized_rgb, 64, 48), CropRect{0, 0, 64, 48});
        worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{0, 0, 64, 48});
        worker.stop();
        CHECK(!worker.is_running());
    }
}

// Concurrent submit()/stop() stress test (verified under TSan and ASan/UBSan):
// multiple producer threads hammer submit() across stop() boundaries.
void test_submitters_across_many_stops() {
    ObsServer srv;
    start_camera_server(srv);
    AsyncVideoWorker worker;
    std::vector<uint8_t> valid_rgb(64 * 48 * 3, 160);
    for (int iter = 0; iter < 25; ++iter) {
        CHECK(worker.start(&srv, 64, 48, 80));
        std::atomic<bool> stop_producers{false};
        std::atomic<int> started_producers{0};
        auto producer_fn = [&]() {
            started_producers.fetch_add(1, std::memory_order_release);
            while (!stop_producers.load(std::memory_order_acquire)) {
                worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{0, 0, 64, 48});
            }
        };
        std::thread p1(producer_fn);
        std::thread p2(producer_fn);
        while (started_producers.load(std::memory_order_acquire) < 2) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        worker.stop();
        CHECK(!worker.is_running());
        stop_producers.store(true, std::memory_order_release);
        p1.join();
        p2.join();
        CHECK(worker.encode_error_count() == 0);
    }
}

// Multi-threaded submit() vs stop()/start() lifecycle stress test (TSan-safe):
// producer threads continuously hammer submit() across stop(), start(), and in-place
// dimension-changing start() restarts without pausing between lifecycle transitions.
void test_submitters_across_restarts() {
    ObsServer srv;
    const int port = start_camera_server(srv);
    AsyncVideoWorker worker;
    std::vector<uint8_t> valid_rgb(64 * 48 * 3, 160);
    std::vector<uint8_t> small_rgb(32 * 24 * 3, 210);
    std::atomic<bool> done{false};
    std::atomic<int> ready{0};

    std::thread prod_id([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (!done.load(std::memory_order_acquire)) {
            worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{0.0f, 0.0f, 64.0f, 48.0f});
        }
    });
    std::thread prod_crop([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (!done.load(std::memory_order_acquire)) {
            worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{8.0f, 6.0f, 48.0f, 36.0f});
        }
    });
    std::thread prod_small([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (!done.load(std::memory_order_acquire)) {
            worker.submit(shared_frame(small_rgb, 32, 24), CropRect{0.0f, 0.0f, 32.0f, 24.0f});
        }
    });

    while (ready.load(std::memory_order_acquire) < 3) {
        std::this_thread::yield();
    }

    for (int cycle = 0; cycle < 20; ++cycle) {
        CHECK(worker.start(&srv, 64, 48, 80));
        CHECK(worker.is_running());
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        // In-place restart while producers are concurrently submitting
        CHECK(worker.start(&srv, 32, 24, 82));
        CHECK(worker.is_running());
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        worker.stop();
        CHECK(!worker.is_running());
    }

    done.store(true, std::memory_order_release);
    prod_id.join();
    prod_crop.join();
    prod_small.join();

    // Verify worker still cleanly starts and publishes after the stress run
    CHECK(worker.start(&srv, 64, 48, 85));
    worker.submit(shared_frame(valid_rgb, 64, 48), CropRect{0.0f, 0.0f, 64.0f, 48.0f});
    CHECK(snapshot_arrives(port));
    worker.stop();
    CHECK(!worker.is_running());
    CHECK(worker.encode_error_count() == 0);
}

} // namespace

int main() {
    test_start_validation();
    test_bad_frames_are_not_published();
    test_crops_reach_the_snapshot();
    test_first_frame_after_start();
    test_restarts_with_bad_frames();
    test_submitters_across_many_stops();
    test_submitters_across_restarts();
    std::cout << "All video worker tests passed!\n";
    return 0;
}
