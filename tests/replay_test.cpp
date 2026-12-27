#include "capture/jpeg_encoder.hpp"
#include "capture/v4l2_camera.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace ofe;

// Splitting, camera-like pace, dropping when late, looping
void test_replay() {
    std::vector<std::vector<uint8_t>> pictures(5);
    std::vector<uint8_t> clip = {0x00, 0xFF}; // junk before the first picture is skipped
    JpegEncoder enc;
    std::string err;
    for (size_t i = 0; i < pictures.size(); ++i) {
        CHECK(enc.encode_rgb(std::vector<uint8_t>(64 * 48 * 3, static_cast<uint8_t>(i * 50)).data(), 64, 48, 85, pictures[i], err));
        if (i == 1) { // a comment segment holding a whole (empty) JPEG, like a thumbnail
            const uint8_t comment[] = {0xFF, 0xFE, 0x00, 0x06, 0xFF, 0xD8, 0xFF, 0xD9};
            pictures[i].insert(pictures[i].begin() + 2, comment, comment + sizeof(comment));
        }
        clip.insert(clip.end(), pictures[i].begin(), pictures[i].end());
    }
    clip.insert(clip.end(), pictures[0].begin(), pictures[0].end() - 2); // cut-off last picture
    const auto parts = split_jpeg_stream(clip);
    CHECK(parts.size() == pictures.size());
    for (size_t i = 0; i < parts.size(); ++i) CHECK(parts[i].second == pictures[i].size());
    CHECK(split_jpeg_stream({}).empty());

    const std::string path = (std::filesystem::temp_directory_path() / ("smartcam_replay_" + std::to_string(::getpid()) + ".mjpeg")).string();
    const auto write = [&](const std::vector<uint8_t>& bytes) {
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };
    V4L2Camera cam;
    FrameRGB frame;
    CHECK(!cam.open_replay(path + ".missing", 20, err) && !cam.replay());
    write({1, 2, 3});
    CHECK(!cam.open_replay(path, 20, err) && !cam.grab_rgb(frame, 0, err));
    write(clip);
    CHECK(cam.open_replay(path, 20, err));
    CHECK(cam.width() == 64 && cam.height() == 48 && cam.fps() == 20 && cam.replay()->frame_count() == 5);

    using Clock = MjpegReplay::Clock;
    const auto start = cam.replay()->start();
    const auto since_start_ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
    // Never early, and the picture shown is one that is due (busy machines may skip some).
    const auto check_frame = [&](int64_t at_least) {
        const double before = since_start_ms();
        CHECK(cam.grab_rgb(frame, 1000, err));
        CHECK(since_start_ms() >= static_cast<double>(at_least) * 50.0);
        const int shown = (frame.data[0] + 25) / 50;
        const int64_t oldest = std::max(at_least, static_cast<int64_t>(before / 50.0));
        const int64_t newest = static_cast<int64_t>(since_start_ms() / 50.0);
        bool due = false;
        for (int64_t n = oldest; n <= newest; ++n) due = due || n % 5 == shown;
        CHECK(due);
    };
    for (int64_t n = 0; n < 7; ++n) check_frame(n); // loops after 5
    std::this_thread::sleep_for(std::chrono::milliseconds(230));
    check_frame(static_cast<int64_t>(since_start_ms() / 50.0)); // the newest, not the next
    cam.close();
    CHECK(!cam.replay() && !cam.grab_rgb(frame, 0, err));
    CHECK(cam.open_replay(path, 1, err) && cam.grab_rgb(frame, 0, err));
    CHECK(!cam.grab_rgb(frame, 10, err)); // the next picture is due only after a second
    std::filesystem::remove(path);
}

} // namespace

int main() {
    test_replay();
    std::cout << "All replay tests passed!\n";
    return 0;
}
