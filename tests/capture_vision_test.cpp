#include "capture/jpeg_encoder.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/video_worker.hpp"
#include "features/emotion_trigger.hpp"
#include "server/obs_server.hpp"
#include "shared_frame.hpp"
#include "test_http_helpers.hpp"
#include "vision/emotion.hpp"
#include "vision/face_detector.hpp"
#include "vision/hand_detector.hpp"
#include "vision/ncnn_loader.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <turbojpeg.h>
#include <unistd.h>
#include <vector>

int main() {
    using namespace ofe;

    // 1. JpegEncoder bounds, error preservation, and resize grow/shrink reuse
    {
        JpegEncoder enc;
        std::vector<uint8_t> out = {1, 2, 3};
        const std::vector<uint8_t> sentinel = out;
        std::string err;

        CHECK(!enc.encode_rgb(nullptr, 64, 64, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(out.data(), 0, 64, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(out.data(), 64, -1, 85, out, err));
        CHECK(out == sentinel);
        // Dimensions that exceed 8192 ceiling or overflow tjBufSize / int max preserve `out`
        std::vector<uint8_t> tiny(16, 0);
        CHECK(!enc.encode_rgb(tiny.data(), 8193, 64, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(tiny.data(), 64, 8193, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(tiny.data(), 100000, 100000, 85, out, err));
        CHECK(out == sentinel);

        // Valid encode + resize grow & shrink buffer reuse + error preservation after valid encode
        std::vector<uint8_t> rgb_small(32 * 24 * 3, 128);
        CHECK(enc.encode_rgb(rgb_small.data(), 32, 24, 80, out, err));
        CHECK(out.size() > 100);
        CHECK(out[0] == 0xFF && out[1] == 0xD8);
        CHECK(out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);
        const size_t small_sz = out.size();

        std::vector<uint8_t> rgb_large(320 * 240 * 3, 0);
        for (size_t i = 0; i < rgb_large.size(); ++i) {
            rgb_large[i] = static_cast<uint8_t>((i * 29) & 0xFF);
        }
        CHECK(enc.encode_rgb(rgb_large.data(), 320, 240, 90, out, err));
        CHECK(out.size() > small_sz && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

        CHECK(enc.encode_rgb(rgb_small.data(), 32, 24, 85, out, err));
        CHECK(out.size() > 100 && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

        const std::vector<uint8_t> saved_valid = out;
        CHECK(!enc.encode_rgb(rgb_small.data(), 9000, 24, 85, out, err));
        CHECK(out == saved_valid);

        // JpegEncoder::reset() (idempotent) releases compressor/buffer and permits clean encode_rgb() reuse
        enc.reset();
        enc.reset();
        std::vector<uint8_t> post_reset_jpg;
        std::vector<uint8_t> rgb_color(48 * 32 * 3, 0);
        for (size_t i = 0; i < rgb_color.size(); i += 3) {
            rgb_color[i + 0] = 220;
            rgb_color[i + 1] = 40;
            rgb_color[i + 2] = 30;
        }
        err.clear();
        CHECK(enc.encode_rgb(rgb_color.data(), 48, 32, 92, post_reset_jpg, err));
        CHECK(post_reset_jpg.size() > 100);
        CHECK(post_reset_jpg[0] == 0xFF && post_reset_jpg[1] == 0xD8);
        CHECK(post_reset_jpg[post_reset_jpg.size() - 2] == 0xFF &&
              post_reset_jpg[post_reset_jpg.size() - 1] == 0xD9);
        FrameRGB decoded_after_reset;
        CHECK(decode_mjpeg_frame(nullptr, post_reset_jpg.data(), post_reset_jpg.size(),
                                 48, 32, decoded_after_reset, err));
        CHECK(decoded_after_reset.width == 48 && decoded_after_reset.height == 32);
        CHECK(decoded_after_reset.data[0] > 180 &&
              decoded_after_reset.data[1] < 80 &&
              decoded_after_reset.data[2] < 80);
    }

    // 1b. Replay input: splitting, camera-like pace, dropping when late, looping
    {
        std::vector<std::vector<uint8_t>> pictures(5);
        std::vector<uint8_t> clip = {0x00, 0xFF}; // junk before the first picture is skipped
        JpegEncoder enc;
        std::string err;
        for (size_t i = 0; i < pictures.size(); ++i) {
            CHECK(enc.encode_rgb(std::vector<uint8_t>(64 * 48 * 3, static_cast<uint8_t>(i * 50)).data(), 64, 48, 85, pictures[i], err));
            if (i == 1) { // a comment segment holding an end marker, like a thumbnail does
                const uint8_t comment[] = {0xFF, 0xFE, 0x00, 0x04, 0xFF, 0xD9};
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

    // 2. V4L2Camera open/close validation, decode_yuyv_frame stride/truncation, and load_jpeg_file safety
    {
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

        // list_video_devices() is non-throwing, deterministic across calls, filters strictly to /dev/video<digits>, and sorts numerically
        {
            const auto devs = list_video_devices();
            const auto devs2 = list_video_devices();
            CHECK(devs.size() == devs2.size());
            uint64_t prev_num = 0;
            std::string prev_path;
            for (size_t i = 0; i < devs.size(); ++i) {
                CHECK(devs[i].index == static_cast<int>(i));
                CHECK(devs[i].index == devs2[i].index);
                CHECK(devs[i].path == devs2[i].path);
                CHECK(!devs[i].name.empty());
                const auto fname = std::filesystem::path(devs[i].path).filename().string();
                CHECK(fname.rfind("video", 0) == 0 && fname.size() > 5);
                uint64_t num = 0;
                for (size_t k = 5; k < fname.size(); ++k) {
                    CHECK(fname[k] >= '0' && fname[k] <= '9');
                    num = num * 10 + static_cast<uint64_t>(fname[k] - '0');
                }
                if (i > 0) {
                    CHECK(num > prev_num || (num == prev_num && devs[i].path > prev_path));
                }
                prev_num = num;
                prev_path = devs[i].path;
            }
        }

        FrameRGB frame;
        CHECK(!cam.grab_rgb(frame, 10, err));
        CHECK(err == "Camera not open");
        CHECK(!cam.disconnected());

        // YUYV padded row stride decoding (4x2 image, width*2 = 8 bytes, bytesperline = 16 bytes)
        const int yw = 4, yh = 2;
        const size_t stride = 16;
        std::vector<uint8_t> yuyv(yh * stride, 0xAA); // padding filled with 0xAA
        // Row 0: pure neutral gray Y=200, U=128, V=128
        for (int pair = 0; pair < 2; ++pair) {
            yuyv[pair * 4 + 0] = 200;
            yuyv[pair * 4 + 1] = 128;
            yuyv[pair * 4 + 2] = 200;
            yuyv[pair * 4 + 3] = 128;
        }
        // Row 1 (at byte offset 16): pure neutral dark gray Y=40, U=128, V=128
        for (int pair = 0; pair < 2; ++pair) {
            yuyv[stride + pair * 4 + 0] = 40;
            yuyv[stride + pair * 4 + 1] = 128;
            yuyv[stride + pair * 4 + 2] = 40;
            yuyv[stride + pair * 4 + 3] = 128;
        }

        // Truncated buffer rejected
        CHECK(!decode_yuyv_frame(yuyv.data(), yh * stride - 1, yw, yh, stride, frame));
        CHECK(!decode_yuyv_frame(nullptr, yuyv.size(), yw, yh, stride, frame));
        CHECK(!decode_yuyv_frame(yuyv.data(), yuyv.size(), 0, yh, stride, frame));
        CHECK(!decode_yuyv_frame(yuyv.data(), yuyv.size(), 9000, 2, 18000, frame));

        // Valid padded buffer decodes row-by-row accurately
        CHECK(decode_yuyv_frame(yuyv.data(), yuyv.size(), yw, yh, stride, frame));
        CHECK(frame.width == yw && frame.height == yh);
        CHECK(frame.data.size() == static_cast<size_t>(yw * yh * 3));
        for (int x = 0; x < yw; ++x) {
            CHECK(frame.data[x * 3 + 0] == 200);
            CHECK(frame.data[x * 3 + 1] == 200);
            CHECK(frame.data[x * 3 + 2] == 200);
            const size_t r1 = static_cast<size_t>(yw + x) * 3;
            CHECK(frame.data[r1 + 0] == 40);
            CHECK(frame.data[r1 + 1] == 40);
            CHECK(frame.data[r1 + 2] == 40);
        }

        // Odd-width YUYV (5x2 with compact stride=10 and padded stride=16) & saturated-chroma clamping
        {
            const int ow = 5, oh = 2;
            for (size_t odd_stride : {size_t{10}, size_t{16}}) {
                std::vector<uint8_t> odd_yuyv(oh * odd_stride, 0x55);
                for (int y = 0; y < oh; ++y) {
                    uint8_t* r = odd_yuyv.data() + static_cast<size_t>(y) * odd_stride;
                    // Pair 0 (x=0,1): saturated chroma (Y=180, U=0, V=255 -> R overflows to 255, B underflows to 0)
                    r[0] = 180; r[1] = 0; r[2] = 180; r[3] = 255;
                    // Pair 1 (x=2,3): saturated chroma (Y=0, U=255, V=0 -> R underflows to 0, B rises > 200)
                    r[4] = 0; r[5] = 255; r[6] = 0; r[7] = 0;
                    // Trailing odd pixel (x=4): Y=180, U=128
                    r[8] = 180; r[9] = 128;
                }
                FrameRGB odd_out;
                CHECK(decode_yuyv_frame(odd_yuyv.data(), odd_yuyv.size(), ow, oh, odd_stride, odd_out));
                CHECK(odd_out.width == ow && odd_out.height == oh);
                CHECK(odd_out.data.size() == static_cast<size_t>(ow * oh * 3));
                for (int y = 0; y < oh; ++y) {
                    const uint8_t* row = odd_out.data.data() + static_cast<size_t>(y * ow * 3);
                    // x=0: R clamped to 255, B clamped to 0
                    CHECK(row[0] == 255 && row[2] == 0);
                    // x=2: R clamped to 0, B saturated > 200
                    CHECK(row[6] == 0 && row[8] > 200);
                    // x=4 (odd trailing pixel): neutral Y=180, U=128 -> RGB=(180,180,180)
                    CHECK(row[12] == 180 && row[13] == 180 && row[14] == 180);
                }
            }
            // Extreme chroma corners (0,0,0) and (255,255,255)
            std::vector<uint8_t> sat_yuyv = {
                0, 0, 0, 0,
                255, 255, 255, 255,
            };
            FrameRGB sat_out;
            CHECK(decode_yuyv_frame(sat_yuyv.data(), sat_yuyv.size(), 4, 1, 8, sat_out));
            CHECK(sat_out.data[0] == 0 && sat_out.data[2] == 0);
            CHECK(sat_out.data[6] == 255 && sat_out.data[8] == 255);
        }

        // load_jpeg_file & decode_mjpeg_frame: roundtrip valid file, benign UVC warning,
        // truncated/fatal rejection, non-regular file rejection, and preserve `out` untouched on errors
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const auto valid_path = tmp_dir / ("smartcam_valid_" + std::to_string(::getpid()) + ".jpg");
        const auto empty_path = tmp_dir / ("smartcam_empty_" + std::to_string(::getpid()) + ".jpg");
        const auto bad_path = tmp_dir / ("smartcam_bad_" + std::to_string(::getpid()) + ".jpg");
        const auto fifo_path = tmp_dir / ("smartcam_fifo_" + std::to_string(::getpid()) + ".jpg");

        std::vector<uint8_t> valid_jpg;
        {
            JpegEncoder enc;
            std::vector<uint8_t> rgb(48 * 32 * 3, 210);
            CHECK(enc.encode_rgb(rgb.data(), 48, 32, 95, valid_jpg, err));
            std::ofstream ofs(valid_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(valid_jpg.data()), static_cast<std::streamsize>(valid_jpg.size()));
        }
        {
            std::ofstream ofs(empty_path, std::ios::binary);
        }
        {
            std::ofstream ofs(bad_path, std::ios::binary);
            const char junk[] = "not a jpeg";
            ofs.write(junk, sizeof(junk));
        }

        FrameRGB loaded;
        CHECK(load_jpeg_file(valid_path.string(), loaded, err));
        CHECK(loaded.width == 48 && loaded.height == 32);
        CHECK(loaded.data.size() == 48 * 32 * 3);
        CHECK(loaded.data[0] > 190 && loaded.data[1] > 190 && loaded.data[2] > 190);

        // decode_mjpeg_frame with null handle (creates temporary handle)
        FrameRGB mjpeg_out;
        CHECK(decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 48, 32, mjpeg_out, err));
        CHECK(mjpeg_out.width == 48 && mjpeg_out.height == 32);
        CHECK(mjpeg_out.data.size() == 48 * 32 * 3);

        // Benign UVC TJERR_WARNING (extraneous bytes injected right before EOI 0xFF 0xD9) succeeds
        {
            CHECK(valid_jpg.size() > 4);
            std::vector<uint8_t> padded_jpg(valid_jpg.begin(), valid_jpg.end() - 2);
            padded_jpg.push_back(0x11);
            padded_jpg.push_back(0x22);
            padded_jpg.push_back(0x33);
            padded_jpg.push_back(0x44);
            padded_jpg.push_back(0xFF);
            padded_jpg.push_back(0xD9);
            FrameRGB warn_out;
            CHECK(decode_mjpeg_frame(nullptr, padded_jpg.data(), padded_jpg.size(), 48, 32, warn_out, err));
            CHECK(warn_out.width == 48 && warn_out.height == 32);
        }

        // Truncated JPEG ("Premature end of JPEG file" warning) and corrupt TJERR_FATAL must fail cleanly without corrupting `out`
        {
            const size_t cut_len = valid_jpg.size() * 2 / 3;
            std::vector<uint8_t> trunc_jpg(valid_jpg.begin(), valid_jpg.begin() + static_cast<std::ptrdiff_t>(cut_len));
            const FrameRGB before = mjpeg_out;
            CHECK(!decode_mjpeg_frame(nullptr, trunc_jpg.data(), trunc_jpg.size(), 48, 32, mjpeg_out, err));
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);

            // Corrupt non-JPEG header -> TJERR_FATAL
            const std::vector<uint8_t> garbage = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77};
            CHECK(!decode_mjpeg_frame(nullptr, garbage.data(), garbage.size(), 48, 32, mjpeg_out, err));
            CHECK(!err.empty());
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);

            // Valid SOI + corrupt SOF/Huffman structure -> TJERR_FATAL
            std::vector<uint8_t> corrupt_sof = {0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xD9};
            CHECK(!decode_mjpeg_frame(nullptr, corrupt_sof.data(), corrupt_sof.size(), 48, 32, mjpeg_out, err));
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);
        }

        // Non-allowlisted TJERR_WARNINGs (corrupt Huffman scan data & incomplete scanlines before EOI)
        // must fail closed while extraneous bytes before EOI still decode cleanly.
        {
            JpegEncoder enc;
            std::vector<uint8_t> patterned(64 * 64 * 3);
            for (size_t i = 0; i < patterned.size(); ++i) {
                patterned[i] = static_cast<uint8_t>((i * 73 + (i / 19) * 37) & 0xFF);
            }
            std::vector<uint8_t> pat_jpg;
            CHECK(enc.encode_rgb(patterned.data(), 64, 64, 90, pat_jpg, err));
            CHECK(pat_jpg.size() > 64);

            // Locate SOS (0xFF 0xDA) marker position and entropy-coded scan start right after SOS header.
            size_t sos_pos = 0;
            size_t scan_start = 0;
            for (size_t i = 2; i + 4 < pat_jpg.size(); ++i) {
                if (pat_jpg[i] == 0xFF && pat_jpg[i + 1] == 0xDA) {
                    const size_t sos_len = (static_cast<size_t>(pat_jpg[i + 2]) << 8) | pat_jpg[i + 3];
                    sos_pos = i;
                    scan_start = i + 2 + sos_len;
                    break;
                }
            }
            CHECK(sos_pos > 2 && scan_start > sos_pos && scan_start + 32 < pat_jpg.size() - 2);

            // Extraneous bytes immediately before EOI still decode cleanly (allowlisted UVC padding).
            std::vector<uint8_t> pat_padded(pat_jpg.begin(), pat_jpg.end() - 2);
            pat_padded.insert(pat_padded.end(), {0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9});
            FrameRGB pat_out;
            CHECK(decode_mjpeg_frame(nullptr, pat_padded.data(), pat_padded.size(), 64, 64, pat_out, err));
            CHECK(pat_out.width == 64 && pat_out.height == 64);
            FrameRGB pat_clean;
            CHECK(decode_mjpeg_frame(nullptr, pat_jpg.data(), pat_jpg.size(), 64, 64, pat_clean, err));
            CHECK(pat_out.data == pat_clean.data);

            const FrameRGB pat_before = pat_out;

            // Extraneous bytes before a header marker (e.g. DQT 0xFF 0xDB) must fail fast at
            // header stage without allocating/decoding or mutating `out`.
            std::vector<uint8_t> bad_hdr = pat_jpg;
            {
                size_t dqt_pos = 0;
                for (size_t i = 2; i + 1 < sos_pos; ++i) {
                    if (pat_jpg[i] == 0xFF && pat_jpg[i + 1] == 0xDB) {
                        dqt_pos = i;
                        break;
                    }
                }
                CHECK(dqt_pos >= 2);
                const uint8_t junk_hdr[] = {0x11, 0x22, 0x33, 0x44};
                bad_hdr.insert(bad_hdr.begin() + static_cast<std::ptrdiff_t>(dqt_pos),
                               std::begin(junk_hdr), std::end(junk_hdr));
                err.clear();
                CHECK(!decode_mjpeg_frame(nullptr, bad_hdr.data(), bad_hdr.size(), 64, 64, pat_out, err));
                CHECK(err.find("JPEG header error:") != std::string::npos);
                CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
                CHECK(pat_out.data == pat_before.data);
            }

            // Corrupt Huffman codeword (24+ consecutive 1-bits via stuffed 0xFF 0x00) triggers
            // TJERR_WARNING ("Corrupt JPEG data: bad Huffman code") which must fail closed.
            std::vector<uint8_t> bad_huff = pat_jpg;
            const size_t mid = scan_start + (pat_jpg.size() - 2 - scan_start) / 2;
            const uint8_t ones_run[] = {0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00};
            bad_huff.insert(bad_huff.begin() + static_cast<std::ptrdiff_t>(mid),
                            std::begin(ones_run), std::end(ones_run));
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, bad_huff.data(), bad_huff.size(), 64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(err.find("Huffman") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Corrupt Huffman codeword followed by trailing 0xd9 padding: pass 1 with
            // TJFLAG_STOPONWARNING must catch the earlier Huffman error so trailing 0xd9
            // padding cannot mask earlier scan corruption.
            std::vector<uint8_t> bad_huff_plus_eoi_pad(bad_huff.begin(), bad_huff.end() - 2);
            bad_huff_plus_eoi_pad.insert(bad_huff_plus_eoi_pad.end(), {0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9});
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, bad_huff_plus_eoi_pad.data(), bad_huff_plus_eoi_pad.size(),
                                      64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(err.find("Huffman") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // DRI (Define Restart Interval, 0xFF 0xDD) + restart-marker (0xd0) corruption + truncation
            // must fail closed (both truncated right after RST0 and with trailing 0xd9 padding).
            {
                std::vector<uint8_t> dri_corrupt;
                dri_corrupt.insert(dri_corrupt.end(), pat_jpg.begin(),
                                   pat_jpg.begin() + static_cast<std::ptrdiff_t>(sos_pos));
                // Insert valid DRI segment: restart interval = 1 MCU (0xFF 0xDD 0x00 0x04 0x00 0x01)
                dri_corrupt.insert(dri_corrupt.end(), {0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01});
                // Append SOS header + partial scan bytes + extraneous bytes before RST0 (0xFF 0xD0) + truncation
                dri_corrupt.insert(dri_corrupt.end(),
                                   pat_jpg.begin() + static_cast<std::ptrdiff_t>(sos_pos),
                                   pat_jpg.begin() + static_cast<std::ptrdiff_t>(scan_start + 12));
                dri_corrupt.insert(dri_corrupt.end(), {0xAA, 0xBB, 0xCC, 0xFF, 0xD0});

                err.clear();
                CHECK(!decode_mjpeg_frame(nullptr, dri_corrupt.data(), dri_corrupt.size(),
                                          64, 64, pat_out, err));
                CHECK(err.find("JPEG decode error:") != std::string::npos);
                CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
                CHECK(pat_out.data == pat_before.data);

                // Even with trailing extraneous bytes + EOI (0xd9) appended after the corrupted DRI scan
                std::vector<uint8_t> dri_corrupt_eoi = dri_corrupt;
                dri_corrupt_eoi.insert(dri_corrupt_eoi.end(), {0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9});
                err.clear();
                CHECK(!decode_mjpeg_frame(nullptr, dri_corrupt_eoi.data(), dri_corrupt_eoi.size(),
                                          64, 64, pat_out, err));
                CHECK(err.find("JPEG decode error:") != std::string::npos);
                CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
                CHECK(pat_out.data == pat_before.data);
            }

            // Extraneous bytes before a restart marker (0xd0..0xd7) must fail closed even
            // though extraneous bytes before EOI (0xd9) are allowlisted.
            std::vector<uint8_t> corrupt_marker = pat_jpg;
            corrupt_marker[mid] = 0xFF;
            corrupt_marker[mid + 1] = 0xD0; // unexpected RST0 marker inside non-restart scan
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, corrupt_marker.data(), corrupt_marker.size(), 64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Same unexpected RST0 marker followed by trailing 0xd9 padding must still fail closed.
            std::vector<uint8_t> corrupt_rst_plus_eoi(corrupt_marker.begin(), corrupt_marker.end() - 2);
            corrupt_rst_plus_eoi.insert(corrupt_rst_plus_eoi.end(), {0x11, 0x22, 0x33, 0x44, 0xFF, 0xD9});
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, corrupt_rst_plus_eoi.data(), corrupt_rst_plus_eoi.size(),
                                      64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Incomplete scanlines (premature EOI right after a few scan bytes) must be rejected.
            std::vector<uint8_t> incomplete_scan(pat_jpg.begin(),
                                                 pat_jpg.begin() + static_cast<std::ptrdiff_t>(scan_start + 4));
            incomplete_scan.push_back(0xFF);
            incomplete_scan.push_back(0xD9);
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, incomplete_scan.data(), incomplete_scan.size(), 64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Persistent tjInitDecompress() handle reuse across:
            // valid -> bad-header -> bad-Huffman -> EOI-padded -> valid MJPEG frames
            {
                struct ScopedTjDecompress {
                    tjhandle handle = tjInitDecompress();
                    ScopedTjDecompress() = default;
                    ~ScopedTjDecompress() {
                        if (handle) {
                            tjDestroy(handle);
                        }
                    }
                    ScopedTjDecompress(const ScopedTjDecompress&) = delete;
                    ScopedTjDecompress& operator=(const ScopedTjDecompress&) = delete;
                } persistent_tj;
                CHECK(persistent_tj.handle != nullptr);

                FrameRGB reuse_out;
                // 1. Valid frame
                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, pat_jpg.data(), pat_jpg.size(),
                                         64, 64, reuse_out, err));
                CHECK(reuse_out.width == 64 && reuse_out.height == 64);
                const FrameRGB valid_ref = reuse_out;

                // 2. Bad header fails fast without mutating `reuse_out`
                err.clear();
                CHECK(!decode_mjpeg_frame(persistent_tj.handle, bad_hdr.data(), bad_hdr.size(),
                                          64, 64, reuse_out, err));
                CHECK(err.find("JPEG header error:") != std::string::npos);
                CHECK(reuse_out.width == valid_ref.width && reuse_out.height == valid_ref.height);
                CHECK(reuse_out.data == valid_ref.data);

                // 3. Bad Huffman fails closed without mutating `reuse_out`
                err.clear();
                CHECK(!decode_mjpeg_frame(persistent_tj.handle, bad_huff.data(), bad_huff.size(),
                                          64, 64, reuse_out, err));
                CHECK(err.find("JPEG decode error:") != std::string::npos);
                CHECK(err.find("Huffman") != std::string::npos);
                CHECK(reuse_out.width == valid_ref.width && reuse_out.height == valid_ref.height);
                CHECK(reuse_out.data == valid_ref.data);

                // 4. EOI-padded frame decodes cleanly on the same persistent handle
                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, pat_padded.data(), pat_padded.size(),
                                         64, 64, reuse_out, err));
                CHECK(reuse_out.width == 64 && reuse_out.height == 64);
                CHECK(reuse_out.data == valid_ref.data);

                // 5. Subsequent valid frames (different dimensions & original dimensions) decode cleanly
                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, valid_jpg.data(), valid_jpg.size(),
                                         48, 32, reuse_out, err));
                CHECK(reuse_out.width == 48 && reuse_out.height == 32);
                CHECK(reuse_out.data.size() == 48 * 32 * 3);
                CHECK(reuse_out.data[0] > 190 && reuse_out.data[1] > 190 && reuse_out.data[2] > 190);

                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, pat_jpg.data(), pat_jpg.size(),
                                         64, 64, reuse_out, err));
                CHECK(reuse_out.width == 64 && reuse_out.height == 64);
                CHECK(reuse_out.data == valid_ref.data);
            }
        }

        // Dimension mismatch & invalid expected dims must fail cleanly without corrupting `out`
        {
            const FrameRGB before = mjpeg_out;
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 64, 32, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), -1, 32, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 48, 0, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, nullptr, 16, 48, 32, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), 0, 48, 32, mjpeg_out, err));
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);
        }

        // Failure paths (empty, corrupt, missing, directory, FIFO) must NOT mutate `loaded` or block
        const int orig_w = loaded.width;
        const int orig_h = loaded.height;
        const size_t orig_sz = loaded.data.size();
        CHECK(!load_jpeg_file(empty_path.string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        CHECK(!load_jpeg_file(bad_path.string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        CHECK(!load_jpeg_file((tmp_dir / "does_not_exist.jpg").string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        CHECK(!load_jpeg_file(tmp_dir.string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        if (::mkfifo(fifo_path.c_str(), 0600) == 0) {
            CHECK(!load_jpeg_file(fifo_path.string(), loaded, err));
            CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        }

        // Non-character device paths (regular file, directory) must be rejected by S_ISCHR before VIDIOC_QUERYCAP
        {
            V4L2Camera non_chr_cam;
            std::string nc_err;
            CHECK(!non_chr_cam.open(valid_path.string(), 640, 480, 30, nc_err));
            CHECK(nc_err.find("not a character device") != std::string::npos);
            CHECK(!non_chr_cam.open(tmp_dir.string(), 640, 480, 30, nc_err));
            CHECK(nc_err.find("Cannot open") != std::string::npos ||
                  nc_err.find("not a character device") != std::string::npos);
        }

        std::error_code ec;
        std::filesystem::remove(valid_path, ec);
        std::filesystem::remove(empty_path, ec);
        std::filesystem::remove(bad_path, ec);
        std::filesystem::remove(fifo_path, ec);
    }

    // 3. AsyncVideoWorker lifecycle, validation, undersized submit, and rapid stop/restart (no deadlock)
    {
        ObsServer server;
        ServerConfig scfg;
        scfg.camera_enabled = true;
        scfg.emotion_enabled = false;
        scfg.reactions_enabled = false;
        const int port = start_test_server(server, scfg, 18910);

        AsyncVideoWorker worker;
        // Invalid start parameters rejected (including > kMaxFrameDim = 8192)
        CHECK(!worker.start(nullptr, 64, 64, 80));
        CHECK(!worker.is_running());
        CHECK(!worker.start(&server, 0, 64, 80));
        CHECK(!worker.start(&server, 64, -1, 80));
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

        // Start validly, submit undersized, invalid, and oversized (> kMaxFrameDim) frames
        // (all must be rejected cleanly without publishing), then submit a valid frame.
        CHECK(worker.start(&server, 64, 48, 85));
        CHECK(worker.is_running());
        std::vector<uint8_t> undersized(10, 0);
        worker.submit(shared_frame(undersized, 64, 48), CropRect{0, 0, 64, 48});
        worker.submit(shared_frame(rgb, 0, 48), CropRect{0, 0, 64, 48});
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

        // Wait briefly for snapshot to become available via HTTP
        bool got_snap = false;
        for (int i = 0; i < 40; ++i) {
            const std::string resp = http_request(port, "GET", "/snapshot.jpg");
            if (resp.find("200 OK") != std::string::npos &&
                resp.find("Content-Type: image/jpeg") != std::string::npos) {
                got_snap = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(got_snap);
        CHECK(worker.encode_error_count() == 0);

        // Identity full-frame fast path (direct encode of work_rgb without framed_rgb_ copy)
        // produces accurate decoded pixels, and non-identity / NaN crops still use framed_rgb_.
        {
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

            auto fetch_snapshot_rgb = [&](FrameRGB& decoded) -> bool {
                for (int i = 0; i < 40; ++i) {
                    const std::string resp = http_request(port, "GET", "/snapshot.jpg");
                    const size_t hdr_end = resp.find("\r\n\r\n");
                    if (resp.find("200 OK") != std::string::npos && hdr_end != std::string::npos) {
                        const std::string body = resp.substr(hdr_end + 4);
                        std::string derr;
                        if (decode_mjpeg_frame(nullptr,
                                               reinterpret_cast<const uint8_t*>(body.data()),
                                               body.size(), 64, 48, decoded, derr)) {
                            return true;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                return false;
            };

            // Exact identity full-frame fast path (sw == out_w && sh == out_h, crop == {0, 0, sw, sh})
            // produces valid JPEG markers (SOI/EOI) and accurate decoded pixels
            worker.submit(shared_frame(two_tone, 64, 48), CropRect{0.0f, 0.0f, 64.0f, 48.0f});
            bool matched_exact_identity = false;
            for (int i = 0; i < 40; ++i) {
                const std::string resp = http_request(port, "GET", "/snapshot.jpg");
                const size_t hdr_end = resp.find("\r\n\r\n");
                if (resp.find("200 OK") != std::string::npos && hdr_end != std::string::npos) {
                    const std::string body = resp.substr(hdr_end + 4);
                    CHECK(body.size() > 64 &&
                          static_cast<uint8_t>(body[0]) == 0xFF &&
                          static_cast<uint8_t>(body[1]) == 0xD8 &&
                          static_cast<uint8_t>(body[body.size() - 2]) == 0xFF &&
                          static_cast<uint8_t>(body[body.size() - 1]) == 0xD9);
                    FrameRGB dec;
                    std::string derr;
                    CHECK(decode_mjpeg_frame(nullptr,
                                             reinterpret_cast<const uint8_t*>(body.data()),
                                             body.size(), 64, 48, dec, derr));
                    const size_t left_px = (24 * 64 + 8) * 3;
                    const size_t right_px = (24 * 64 + 56) * 3;
                    if (dec.data[left_px + 0] > 180 && dec.data[left_px + 2] < 80 &&
                        dec.data[right_px + 2] > 180 && dec.data[right_px + 0] < 80) {
                        matched_exact_identity = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(matched_exact_identity);

            // Identity full-frame within 1e-3f epsilon
            worker.submit(shared_frame(two_tone, 64, 48), CropRect{0.0004f, -0.0004f, 63.9996f, 48.0004f});
            FrameRGB id_frame;
            bool matched_identity = false;
            for (int i = 0; i < 40; ++i) {
                if (fetch_snapshot_rgb(id_frame)) {
                    const size_t left_px = (24 * 64 + 8) * 3;
                    const size_t right_px = (24 * 64 + 56) * 3;
                    if (id_frame.data[left_px + 0] > 180 && id_frame.data[left_px + 2] < 80 &&
                        id_frame.data[right_px + 2] > 180 && id_frame.data[right_px + 0] < 80) {
                        matched_identity = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(matched_identity);

            // Non-identity right-half crop (blue across entire output frame)
            worker.submit(shared_frame(two_tone, 64, 48), CropRect{32.0f, 0.0f, 32.0f, 48.0f});
            FrameRGB crop_frame;
            bool matched_crop = false;
            for (int i = 0; i < 40; ++i) {
                if (fetch_snapshot_rgb(crop_frame)) {
                    const size_t left_px = (24 * 64 + 8) * 3;
                    const size_t right_px = (24 * 64 + 56) * 3;
                    if (crop_frame.data[left_px + 2] > 180 && crop_frame.data[left_px + 0] < 80 &&
                        crop_frame.data[right_px + 2] > 180 && crop_frame.data[right_px + 0] < 80) {
                        matched_crop = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(matched_crop);

            // Non-finite crop safely falls through crop_and_resize_rgb clamp to full frame
            worker.submit(shared_frame(two_tone, 64, 48),
                          CropRect{std::numeric_limits<float>::quiet_NaN(), 0.0f, 64.0f, 48.0f});
            FrameRGB nan_frame;
            bool matched_nan_fallback = false;
            for (int i = 0; i < 40; ++i) {
                if (fetch_snapshot_rgb(nan_frame)) {
                    const size_t left_px = (24 * 64 + 8) * 3;
                    const size_t right_px = (24 * 64 + 56) * 3;
                    if (nan_frame.data[left_px + 0] > 180 && nan_frame.data[right_px + 2] > 180) {
                        matched_nan_fallback = true;
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(matched_nan_fallback);
            CHECK(worker.encode_error_count() == 0);
        }

        // Stress rapid start/submit/stop cycles to verify no lost-wakeup shutdown deadlock,
        // plus immediate first-frame delivery right after start() (verifying loop() never exits
        // prematurely before running_ becomes visible).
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
            bool delivered = false;
            for (int poll = 0; poll < 40; ++poll) {
                const std::string resp = http_request(port, "GET", "/snapshot.jpg");
                const size_t hdr_end = resp.find("\r\n\r\n");
                if (resp.find("200 OK") != std::string::npos && hdr_end != std::string::npos) {
                    const std::string body = resp.substr(hdr_end + 4);
                    FrameRGB dec;
                    std::string derr;
                    if (decode_mjpeg_frame(nullptr,
                                           reinterpret_cast<const uint8_t*>(body.data()),
                                           body.size(), 32, 24, dec, derr)) {
                        const size_t center = (12 * 32 + 16) * 3;
                        const bool matches = red
                                                 ? (dec.data[center + 0] > 180 && dec.data[center + 2] < 80)
                                                 : (dec.data[center + 2] > 180 && dec.data[center + 0] < 80);
                        if (matches) {
                            delivered = true;
                            break;
                        }
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(delivered);
            worker.stop();
            CHECK(!worker.is_running());
        }

        for (int iter = 0; iter < 40; ++iter) {
            CHECK(worker.start(&server, 32, 24, 80));
            worker.submit(shared_frame(rgb, 64, 48), CropRect{0, 0, 64, 48});
            worker.stop();
            CHECK(!worker.is_running());
        }

        // Concurrent multi-thread submitters while running and across stop() (lock-order / TSan safety)
        {
            CHECK(worker.start(&server, 64, 48, 80));
            std::atomic<bool> keep_submitting{true};
            std::thread s1([&] {
                while (keep_submitting.load(std::memory_order_relaxed)) {
                    worker.submit(shared_frame(rgb, 64, 48), CropRect{0, 0, 64, 48});
                }
            });
            std::thread s2([&] {
                while (keep_submitting.load(std::memory_order_relaxed)) {
                    worker.submit(shared_frame(rgb, 64, 48), CropRect{8, 8, 48, 32});
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            worker.stop();
            keep_submitting.store(false, std::memory_order_relaxed);
            s1.join();
            s2.join();
            CHECK(!worker.is_running());
            CHECK(worker.encode_error_count() == 0);
        }

        server.stop();
    }

    // 4. ncnn_loader.hpp thread clamping & memory buffer alignment/bounds validation
    {
        CHECK(clamp_ncnn_threads(-5) == 1);
        CHECK(clamp_ncnn_threads(0) == 1);
        CHECK(clamp_ncnn_threads(1) == 1);
        CHECK(clamp_ncnn_threads(8) == 8);
        CHECK(clamp_ncnn_threads(64) == 64);
        CHECK(clamp_ncnn_threads(256) == 64);

        alignas(16) unsigned char bin_buf[32] = {};
        const char* param_ok = "7767517\n0 0\n";
        size_t param_len = 0;
        std::string err;

        CHECK(!validate_ncnn_memory_buffers(nullptr, bin_buf, sizeof(bin_buf), param_len, "test", err));
        CHECK(!validate_ncnn_memory_buffers(param_ok, nullptr, sizeof(bin_buf), param_len, "test", err));
        CHECK(!validate_ncnn_memory_buffers(param_ok, bin_buf, 0, param_len, "test", err));
        CHECK(!validate_ncnn_memory_buffers("", bin_buf, sizeof(bin_buf), param_len, "test", err));
        // Misaligned bin pointer (+1, +2, +3) must be rejected
        CHECK(!validate_ncnn_memory_buffers(param_ok, bin_buf + 1, sizeof(bin_buf) - 1, param_len, "test", err));
        CHECK(!validate_ncnn_memory_buffers(param_ok, bin_buf + 2, sizeof(bin_buf) - 2, param_len, "test", err));
        CHECK(!validate_ncnn_memory_buffers(param_ok, bin_buf + 3, sizeof(bin_buf) - 3, param_len, "test", err));
        // Aligned pointer succeeds
        CHECK(validate_ncnn_memory_buffers(param_ok, bin_buf, sizeof(bin_buf), param_len, "test", err));
        CHECK(param_len == 12);
    }

    // 5. Vision detector/classifier unloaded guards, misaligned memory rejection, and real model tests
    {
        std::vector<uint8_t> rgb(64 * 64 * 3, 128);
        std::string err;

        // Unloaded FaceDetector / HandDetector / EmotionClassifier return safely without crashing
        // (invoked through const refs to verify const-correctness of inference entry points).
        FaceDetector fd;
        const FaceDetector& cfd = fd;
        CHECK(!cfd.is_loaded());
        CHECK(cfd.detect_rgb(rgb.data(), 64, 64).empty());
        CHECK(cfd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(cfd.detect_rgb(rgb.data(), 0, 64).empty());

        HandDetector hd;
        const HandDetector& chd = hd;
        CHECK(!chd.is_loaded());
        CHECK(chd.detect_rgb(rgb.data(), 64, 64).empty());
        CHECK(chd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(chd.detect_rgb(rgb.data(), 1, 1).empty());

        EmotionClassifier ec;
        const EmotionClassifier& cec = ec;
        CHECK(!cec.is_loaded());
        auto p0 = cec.predict_roi_rgb(nullptr, 0, 0, 0, 0, 10, 10);
        CHECK(p0.top_index == 5 && p0.top_confidence == 0.0f);
        auto p1 = cec.predict_roi_rgb(rgb.data(), -10, -10, 0, 0, 10, 10);
        CHECK(p1.top_index == 5 && p1.top_confidence == 0.0f);

        // Misaligned memory load rejected cleanly
        alignas(16) unsigned char fake_bin[32] = {};
        const char* fake_param = "7767517\n0 0\n";
        CHECK(!fd.load_from_memory(FaceModelKind::RetinaFace320, fake_param, fake_bin + 1, 16, false, 2, err));
        CHECK(!fd.is_loaded());
        CHECK(!hd.load_from_memory(fake_param, fake_bin + 1, 16, fake_param, fake_bin, 16, false, 2, err));
        CHECK(!hd.is_loaded());
        CHECK(!ec.load_from_memory(EmotionModelKind::MbfVaMtl, fake_param, fake_bin + 1, 16, false, 2, err));
        CHECK(!ec.is_loaded());

        // Real model inference checks when repository models/ directory is available
        const std::filesystem::path models_dir = SMARTCAM_MODELS_DIR;
#if defined(__SANITIZE_ADDRESS__)
        constexpr bool kTestVulkan = false; // Vulkan ICD drivers dlopen/dlclose can trip LSan
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
        constexpr bool kTestVulkan = false;
#else
        constexpr bool kTestVulkan = true;
#endif
#else
        constexpr bool kTestVulkan = true;
#endif

        if (std::filesystem::exists(models_dir / "RetinaFace_mobile320.ncnn.param")) {
            // Test target_size = INT_MAX (overflow-safe clamping) and cpu_threads clamping
            CHECK(fd.load(FaceModelKind::Scrfd2_5gKps,
                          (models_dir / "scrfd_2.5g_kps.ncnn.param").string(),
                          (models_dir / "scrfd_2.5g_kps.ncnn.bin").string(),
                          kTestVulkan, 0, err, std::numeric_limits<int>::max()));
            CHECK(fd.is_loaded());
            CHECK(!fd.backend_label().empty());
            (void)fd.detect_rgb(rgb.data(), 64, 64);
            CHECK(fd.detect_rgb(rgb.data(), 0, 64).empty());

            // RetinaFace (Vulkan if available & not under ASan, plus CPU)
            CHECK(fd.load(FaceModelKind::RetinaFace320,
                          (models_dir / "RetinaFace_mobile320.ncnn.param").string(),
                          (models_dir / "RetinaFace_mobile320.ncnn.bin").string(),
                          kTestVulkan, 2, err));
            CHECK(fd.is_loaded());
            (void)fd.detect_rgb(rgb.data(), 64, 64);

            CHECK(fd.load(FaceModelKind::RetinaFace320,
                          (models_dir / "RetinaFace_mobile320.ncnn.param").string(),
                          (models_dir / "RetinaFace_mobile320.ncnn.bin").string(),
                          false, 2, err));
            CHECK(fd.is_loaded());
            CHECK(fd.backend_label().find("ncnn CPU 2T") != std::string::npos);
            (void)fd.detect_rgb(rgb.data(), 64, 64);

            // Failed reload must clear loaded_, backend_label_, and model_name_ state
            CHECK(!fd.model_name().empty());
            CHECK(!fd.load(FaceModelKind::RetinaFace320,
                           (models_dir / "nonexistent.param").string(),
                           (models_dir / "nonexistent.bin").string(),
                           false, 2, err));
            CHECK(!fd.is_loaded());
            CHECK(fd.backend_label().empty());
            CHECK(fd.model_name().empty());
            CHECK(fd.detect_rgb(rgb.data(), 64, 64).empty());
        }

        if (std::filesystem::exists(models_dir / "mbf_va_mtl.ncnn.param")) {
            CHECK(ec.load(EmotionModelKind::MbfVaMtl,
                          (models_dir / "mbf_va_mtl.ncnn.param").string(),
                          (models_dir / "mbf_va_mtl.ncnn.bin").string(),
                          kTestVulkan, 2, err));
            CHECK(ec.is_loaded());
            CHECK(!ec.backend_label().empty());
            const auto pred = ec.predict_roi_rgb(rgb.data(), 64, 64, 0, 0, 64, 64);
            CHECK(pred.top_index >= 0 && pred.top_index < kNumEmotions);
            CHECK(std::isfinite(pred.top_confidence) && pred.top_confidence >= 0.0f && pred.top_confidence <= 1.01f);
            // Invalid ROI dimensions still safe after load
            const auto bad_pred = ec.predict_roi_rgb(rgb.data(), 0, 64, 0, 0, 64, 64);
            CHECK(bad_pred.top_index == 5 && bad_pred.top_confidence == 0.0f);
        }

        if (std::filesystem::exists(models_dir / "palm_full.ncnn.param") &&
            std::filesystem::exists(models_dir / "hand_full.ncnn.param")) {
            CHECK(hd.load((models_dir / "palm_full.ncnn.param").string(),
                          (models_dir / "palm_full.ncnn.bin").string(),
                          (models_dir / "hand_full.ncnn.param").string(),
                          (models_dir / "hand_full.ncnn.bin").string(),
                          kTestVulkan, 2, err));
            CHECK(hd.is_loaded());
            CHECK(!hd.backend_label().empty());
            // 1x1 image exercises warp_quad_rgb / resize edge case safely
            std::vector<uint8_t> one_px(3, 128);
            (void)hd.detect_rgb(one_px.data(), 1, 1);
            (void)hd.detect_rgb(rgb.data(), 64, 64);

            // Partial failure (valid palm, missing hand) must clear both nets & loaded_
            CHECK(!hd.load((models_dir / "palm_full.ncnn.param").string(),
                           (models_dir / "palm_full.ncnn.bin").string(),
                           (models_dir / "missing_hand.param").string(),
                           (models_dir / "missing_hand.bin").string(),
                           false, 2, err));
            CHECK(!hd.is_loaded());
            CHECK(hd.backend_label().empty());
            CHECK(hd.detect_rgb(rgb.data(), 64, 64).empty());
        }

        // 6. Real models/test.jpg end-to-end execution of SCRFD, RetinaFace, EmotionClassifier, and HandDetector
        const auto test_jpg = models_dir / "test.jpg";
        if (std::filesystem::exists(test_jpg)) {
            FrameRGB photo;
            CHECK(load_jpeg_file(test_jpg.string(), photo, err));
            CHECK(photo.width > 64 && photo.height > 64);

            std::vector<FaceBox> scrfd_faces;
            if (std::filesystem::exists(models_dir / "scrfd_2.5g_kps.ncnn.param")) {
                FaceDetector scrfd;
                CHECK(scrfd.load(FaceModelKind::Scrfd2_5gKps,
                                 (models_dir / "scrfd_2.5g_kps.ncnn.param").string(),
                                 (models_dir / "scrfd_2.5g_kps.ncnn.bin").string(),
                                 false, 2, err));
                scrfd_faces = scrfd.detect_rgb(photo.data.data(), photo.width, photo.height, 0.45f);
                CHECK(!scrfd_faces.empty());
                const float scrfd_max_x = static_cast<float>(photo.width - 1);
                const float scrfd_max_y = static_cast<float>(photo.height - 1);
                for (const auto& f : scrfd_faces) {
                    CHECK(std::isfinite(f.x1) && std::isfinite(f.y1) &&
                          std::isfinite(f.x2) && std::isfinite(f.y2) &&
                          f.x2 > f.x1 && f.y2 > f.y1);
                    CHECK(f.x1 >= 0.0f && f.y1 >= 0.0f &&
                          f.x2 <= scrfd_max_x && f.y2 <= scrfd_max_y);
                    CHECK(f.has_landmarks);
                    for (const auto& lm : f.landmarks) {
                        CHECK(std::isfinite(lm.x) && std::isfinite(lm.y));
                        CHECK(lm.x >= 0.0f && lm.y >= 0.0f &&
                              lm.x <= scrfd_max_x && lm.y <= scrfd_max_y);
                    }
                }
                // Exercise dense proposal decoding across all SCRFD strides and hoisted pointers
                const auto dense_scrfd = scrfd.detect_rgb(photo.data.data(), photo.width, photo.height, 0.0f);
                for (const auto& f : dense_scrfd) {
                    CHECK(std::isfinite(f.score) && f.x2 - f.x1 >= 8.0f && f.y2 - f.y1 >= 8.0f);
                }
            }

            if (std::filesystem::exists(models_dir / "RetinaFace_mobile320.ncnn.param")) {
                FaceDetector rf;
                CHECK(rf.load(FaceModelKind::RetinaFace320,
                              (models_dir / "RetinaFace_mobile320.ncnn.param").string(),
                              (models_dir / "RetinaFace_mobile320.ncnn.bin").string(),
                              false, 2, err));
                const auto rf_faces = rf.detect_rgb(photo.data.data(), photo.width, photo.height, 0.45f);
                CHECK(!rf_faces.empty());
                const float rf_max_x = static_cast<float>(photo.width - 1);
                const float rf_max_y = static_cast<float>(photo.height - 1);
                for (const auto& f : rf_faces) {
                    CHECK(std::isfinite(f.x1) && std::isfinite(f.y1) &&
                          std::isfinite(f.x2) && std::isfinite(f.y2) &&
                          f.x2 > f.x1 && f.y2 > f.y1);
                    CHECK(f.x1 >= 0.0f && f.y1 >= 0.0f && f.x2 <= rf_max_x && f.y2 <= rf_max_y);
                    if (f.has_landmarks) {
                        for (const auto& lm : f.landmarks) {
                            CHECK(std::isfinite(lm.x) && std::isfinite(lm.y));
                            CHECK(lm.x >= 0.0f && lm.y >= 0.0f && lm.x <= rf_max_x && lm.y <= rf_max_y);
                        }
                    }
                }
            }

            if (!scrfd_faces.empty() &&
                std::filesystem::exists(models_dir / "enet_b0_8_best_vgaf.ncnn.param") &&
                std::filesystem::exists(models_dir / "mbf_va_mtl.ncnn.param")) {
                int rx1 = 0, ry1 = 0, rx2 = 0, ry2 = 0;
                compute_emotion_roi(scrfd_faces[0], true, photo.width, photo.height, rx1, ry1, rx2, ry2);
                CHECK(rx1 >= 0 && ry1 >= 0 && rx2 > rx1 && ry2 > ry1 &&
                      rx2 <= photo.width && ry2 <= photo.height);

                EmotionClassifier emo_enet;
                CHECK(emo_enet.load(EmotionModelKind::EnetB0BestVgaf,
                                    (models_dir / "enet_b0_8_best_vgaf.ncnn.param").string(),
                                    (models_dir / "enet_b0_8_best_vgaf.ncnn.bin").string(),
                                    false, 2, err));
                const auto pe = emo_enet.predict_roi_rgb(photo.data.data(), photo.width, photo.height,
                                                         rx1, ry1, rx2, ry2);
                CHECK(pe.top_index >= 0 && pe.top_index < kNumEmotions);
                CHECK(std::isfinite(pe.top_confidence) && pe.top_confidence > 0.0f && pe.top_confidence <= 1.01f);

                EmotionClassifier emo_mbf;
                CHECK(emo_mbf.load(EmotionModelKind::MbfVaMtl,
                                   (models_dir / "mbf_va_mtl.ncnn.param").string(),
                                   (models_dir / "mbf_va_mtl.ncnn.bin").string(),
                                   false, 2, err));
                const auto pm = emo_mbf.predict_roi_rgb(photo.data.data(), photo.width, photo.height,
                                                        rx1, ry1, rx2, ry2);
                CHECK(pm.top_index >= 0 && pm.top_index < kNumEmotions && pm.has_va);
                CHECK(std::isfinite(pm.top_confidence) && std::isfinite(pm.valence) && std::isfinite(pm.arousal));
            }

            if (std::filesystem::exists(models_dir / "palm_full.ncnn.param") &&
                std::filesystem::exists(models_dir / "hand_full.ncnn.param")) {
                HandDetector hd_real;
                CHECK(hd_real.load((models_dir / "palm_full.ncnn.param").string(),
                                   (models_dir / "palm_full.ncnn.bin").string(),
                                   (models_dir / "hand_full.ncnn.param").string(),
                                   (models_dir / "hand_full.ncnn.bin").string(),
                                   false, 2, err));
                // Normal threshold + palm_thres = 0.0f (exercises full palm->warp->hand_net path on real photo)
                (void)hd_real.detect_rgb(photo.data.data(), photo.width, photo.height, 0.50f, 2);
                const auto forced_hands = hd_real.detect_rgb(photo.data.data(), photo.width, photo.height, 0.0f, 2);
                for (const auto& h : forced_hands) {
                    CHECK(std::isfinite(h.cx) && std::isfinite(h.cy) && std::isfinite(h.size));
                    for (const auto& p : h.points) {
                        CHECK(std::isfinite(p.x) && std::isfinite(p.y));
                    }
                }
                // Edge/tiny-frame and invalid-parameter fail-closed behavior under ASan+UBSan
                std::vector<uint8_t> one_px(3, 128);
                std::vector<uint8_t> thin_row(64 * 3, 128);
                std::vector<uint8_t> two_px(2 * 2 * 3, 200);
                // width < 2 or height < 2 fail closed immediately (guaranteed empty)
                CHECK(hd_real.detect_rgb(one_px.data(), 1, 1, 0.0f, 2).empty());
                CHECK(hd_real.detect_rgb(thin_row.data(), 64, 1, 0.0f, 2).empty());
                CHECK(hd_real.detect_rgb(thin_row.data(), 1, 64, 0.0f, 2).empty());
                CHECK(hd_real.detect_rgb(nullptr, 64, 64, 0.0f, 2).empty());
                // max_hands <= 0 and invalid thresholds (>1, NaN, +/-Inf) fail closed
                CHECK(hd_real.detect_rgb(photo.data.data(), photo.width, photo.height, 0.0f, 0).empty());
                CHECK(hd_real.detect_rgb(photo.data.data(), photo.width, photo.height, 0.0f, -1).empty());
                CHECK(hd_real.detect_rgb(photo.data.data(), photo.width, photo.height, 1.01f, 2).empty());
                CHECK(hd_real.detect_rgb(photo.data.data(), photo.width, photo.height,
                                         std::numeric_limits<float>::quiet_NaN(), 2)
                          .empty());
                CHECK(hd_real.detect_rgb(photo.data.data(), photo.width, photo.height,
                                         std::numeric_limits<float>::infinity(), 2)
                          .empty());
                CHECK(hd_real.detect_rgb(photo.data.data(), photo.width, photo.height,
                                         -std::numeric_limits<float>::infinity(), 2)
                          .empty());
                // Exact 2x2 minimum valid dimensions fail closed (no hand >= min_hand_px=48)
                CHECK(hd_real.detect_rgb(two_px.data(), 2, 2, 0.42f, 2).empty());
                CHECK(hd_real.detect_rgb(two_px.data(), 2, 2, 0.0f, 2).empty());
            }
        }
    }

    std::cout << "All capture, V4L2/TurboJPEG, AsyncVideoWorker, and ncnn vision tests passed!\n";
    return 0;
}
