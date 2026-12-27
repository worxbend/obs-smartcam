#include "capture/jpeg_encoder.hpp"
#include "capture/frame_decode.hpp"
#include "test_macros.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <turbojpeg.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace ofe;

// A small gray picture
std::vector<uint8_t> valid_jpeg() {
    std::vector<uint8_t> valid_jpg;
    std::string err;
    JpegEncoder enc;
    std::vector<uint8_t> rgb(48 * 32 * 3, 210);
    CHECK(enc.encode_rgb(rgb.data(), 48, 32, 95, valid_jpg, err));
    return valid_jpg;
}

// A picture full of detail, so that there is picture data to damage
struct PatternedJpeg {
    std::vector<uint8_t> bytes;
    size_t sos_pos = 0;    // the SOS marker
    size_t scan_start = 0; // the picture data after it
    size_t mid = 0;        // the middle of it
};

PatternedJpeg patterned_jpeg() {
    std::string err;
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
    const size_t mid = scan_start + (pat_jpg.size() - 2 - scan_start) / 2;
    return {pat_jpg, sos_pos, scan_start, mid};
}

FrameRGB decode(const std::vector<uint8_t>& jpeg, int width, int height) {
    FrameRGB out;
    std::string err;
    CHECK(decode_mjpeg_frame(nullptr, jpeg.data(), jpeg.size(), width, height, out, err));
    return out;
}

// Some cameras put extra bytes right before the end marker
std::vector<uint8_t> with_padding(const std::vector<uint8_t>& pat_jpg) {
    std::vector<uint8_t> pat_padded(pat_jpg.begin(), pat_jpg.end() - 2);
    pat_padded.insert(pat_padded.end(), {0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9});
    return pat_padded;
}

std::vector<uint8_t> with_junk_in_header(const PatternedJpeg& pat) {
    const auto& [pat_jpg, sos_pos, scan_start, mid] = pat;
    std::vector<uint8_t> bad_hdr = pat_jpg;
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
    return bad_hdr;
}

// Corrupt Huffman codeword (24+ consecutive 1-bits via stuffed 0xFF 0x00) triggers
// TJERR_WARNING ("Corrupt JPEG data: bad Huffman code") which must fail closed.
std::vector<uint8_t> with_bad_huffman_code(const PatternedJpeg& pat) {
    const auto& [pat_jpg, sos_pos, scan_start, mid] = pat;
    std::vector<uint8_t> bad_huff = pat_jpg;
    const uint8_t ones_run[] = {0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00};
    bad_huff.insert(bad_huff.begin() + static_cast<std::ptrdiff_t>(mid),
                    std::begin(ones_run), std::end(ones_run));
    return bad_huff;
}

// Bounds, error preservation, and resize grow/shrink reuse
void test_encoder() {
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

// Invalid dims, quality clamping, buffer grow & shrink reuse, reset
void test_encoder_edges() {
    JpegEncoder enc;
    std::vector<uint8_t> out;
    std::string jerr;

    CHECK(!enc.encode_rgb(nullptr, 64, 48, 85, out, jerr));
    std::vector<uint8_t> buf16(16, 0);
    CHECK(!enc.encode_rgb(buf16.data(), 0, 48, 85, out, jerr));
    CHECK(!enc.encode_rgb(buf16.data(), 64, 0, 85, out, jerr));
    CHECK(!enc.encode_rgb(buf16.data(), -8, 48, 85, out, jerr));
    CHECK(!enc.encode_rgb(buf16.data(), 100000, 100000, 85, out, jerr));

    std::vector<uint8_t> small_rgb(32 * 24 * 3, 140);
    std::vector<uint8_t> large_rgb(320 * 240 * 3, 90);
    for (size_t i = 0; i < large_rgb.size(); ++i) {
        large_rgb[i] = static_cast<uint8_t>((i * 31) & 0xFF);
    }
    CHECK(enc.encode_rgb(small_rgb.data(), 32, 24, 1, out, jerr));
    CHECK(out.size() > 64 && out[0] == 0xFF && out[1] == 0xD8 &&
          out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);
    const size_t q_low_sz = out.size();

    CHECK(enc.encode_rgb(large_rgb.data(), 320, 240, 100, out, jerr));
    CHECK(out.size() > q_low_sz && out[0] == 0xFF && out[1] == 0xD8 &&
          out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

    CHECK(enc.encode_rgb(small_rgb.data(), 32, 24, 98, out, jerr));
    CHECK(out.size() > 64 && out[0] == 0xFF && out[1] == 0xD8 &&
          out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

    // reset() releases internal compressor/buffer and allows clean subsequent re-encoding
    enc.reset();
    enc.reset();
    CHECK(enc.encode_rgb(small_rgb.data(), 32, 24, 85, out, jerr));
    CHECK(out.size() > 64 && out[0] == 0xFF && out[1] == 0xD8 &&
          out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);
}

// YUYV padded row stride decoding (4x2 image, width*2 = 8 bytes, bytesperline = 16 bytes)
void test_yuyv_stride_and_limits() {
    FrameRGB frame;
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
}

// Odd-width YUYV (5x2 with compact stride=10 and padded stride=16) & saturated-chroma clamping
void test_yuyv_odd_width_and_clamping() {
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

// Failure paths (empty, corrupt, missing, directory, FIFO) must not change the picture of an earlier load, or block
void test_load_jpeg_file() {
    std::string err;
    const std::vector<uint8_t> valid_jpg = valid_jpeg();
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto valid_path = tmp_dir / ("smartcam_valid_" + std::to_string(::getpid()) + ".jpg");
    const auto empty_path = tmp_dir / ("smartcam_empty_" + std::to_string(::getpid()) + ".jpg");
    const auto bad_path = tmp_dir / ("smartcam_bad_" + std::to_string(::getpid()) + ".jpg");
    const auto fifo_path = tmp_dir / ("smartcam_fifo_" + std::to_string(::getpid()) + ".jpg");
    {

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

    std::error_code ec;
    std::filesystem::remove(valid_path, ec);
    std::filesystem::remove(empty_path, ec);
    std::filesystem::remove(bad_path, ec);
    std::filesystem::remove(fifo_path, ec);
}

void test_decode_without_a_handle() {
    std::string err;
    const std::vector<uint8_t> valid_jpg = valid_jpeg();
    // decode_mjpeg_frame with null handle (creates temporary handle)
    FrameRGB mjpeg_out;
    CHECK(decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 48, 32, mjpeg_out, err));
    CHECK(mjpeg_out.width == 48 && mjpeg_out.height == 32);
    CHECK(mjpeg_out.data.size() == 48 * 32 * 3);
}

// Benign UVC TJERR_WARNING (extraneous bytes injected right before EOI 0xFF 0xD9) succeeds
void test_uvc_padding() {
    std::string err;
    const std::vector<uint8_t> valid_jpg = valid_jpeg();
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
void test_cut_off_and_corrupt_jpegs() {
    std::string err;
    const std::vector<uint8_t> valid_jpg = valid_jpeg();
    FrameRGB mjpeg_out = decode(valid_jpg, 48, 32);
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

// Dimension mismatch & invalid expected dims must fail cleanly without corrupting `out`
void test_decode_dimensions() {
    std::string err;
    const std::vector<uint8_t> valid_jpg = valid_jpeg();
    FrameRGB mjpeg_out = decode(valid_jpg, 48, 32);
    const FrameRGB before = mjpeg_out;
    CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 64, 32, mjpeg_out, err));
    CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), -1, 32, mjpeg_out, err));
    CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 48, 0, mjpeg_out, err));
    CHECK(!decode_mjpeg_frame(nullptr, nullptr, 16, 48, 32, mjpeg_out, err));
    CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), 0, 48, 32, mjpeg_out, err));
    CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
    CHECK(mjpeg_out.data == before.data);
}

// Extraneous bytes immediately before EOI still decode cleanly (allowlisted UVC padding).
void test_padding_changes_nothing() {
    std::string err;
    const std::vector<uint8_t> pat_jpg = patterned_jpeg().bytes, pat_padded = with_padding(pat_jpg);
    FrameRGB pat_out;
    CHECK(decode_mjpeg_frame(nullptr, pat_padded.data(), pat_padded.size(), 64, 64, pat_out, err));
    CHECK(pat_out.width == 64 && pat_out.height == 64);
    FrameRGB pat_clean;
    CHECK(decode_mjpeg_frame(nullptr, pat_jpg.data(), pat_jpg.size(), 64, 64, pat_clean, err));
    CHECK(pat_out.data == pat_clean.data);
}

// Extraneous bytes before a header marker (e.g. DQT 0xFF 0xDB) must fail fast at
// header stage without allocating/decoding or mutating `out`.
void test_junk_before_a_header_marker() {
    const PatternedJpeg pat = patterned_jpeg();
    const FrameRGB pat_before = decode(pat.bytes, 64, 64);
    FrameRGB pat_out = pat_before;
    std::string err;
    const std::vector<uint8_t> bad_hdr = with_junk_in_header(pat);

    err.clear();
    CHECK(!decode_mjpeg_frame(nullptr, bad_hdr.data(), bad_hdr.size(), 64, 64, pat_out, err));
    CHECK(err.find("JPEG header error:") != std::string::npos);
    CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
    CHECK(pat_out.data == pat_before.data);
}

void test_bad_huffman_code() {
    const PatternedJpeg pat = patterned_jpeg();
    const FrameRGB pat_before = decode(pat.bytes, 64, 64);
    FrameRGB pat_out = pat_before;
    std::string err;
    const std::vector<uint8_t> bad_huff = with_bad_huffman_code(pat);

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
}

// DRI (Define Restart Interval, 0xFF 0xDD) + restart-marker (0xd0) corruption + truncation
// must fail closed (both truncated right after RST0 and with trailing 0xd9 padding).
void test_damage_with_restart_interval() {
    const PatternedJpeg pat = patterned_jpeg();
    const FrameRGB pat_before = decode(pat.bytes, 64, 64);
    FrameRGB pat_out = pat_before;
    std::string err;
    const auto& [pat_jpg, sos_pos, scan_start, mid] = pat;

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
void test_unexpected_restart_marker() {
    const PatternedJpeg pat = patterned_jpeg();
    const FrameRGB pat_before = decode(pat.bytes, 64, 64);
    FrameRGB pat_out = pat_before;
    std::string err;
    const auto& [pat_jpg, sos_pos, scan_start, mid] = pat;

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
}

// Incomplete scanlines (premature EOI right after a few scan bytes) must be rejected.
void test_missing_scan_lines() {
    const PatternedJpeg pat = patterned_jpeg();
    const FrameRGB pat_before = decode(pat.bytes, 64, 64);
    FrameRGB pat_out = pat_before;
    std::string err;
    const auto& [pat_jpg, sos_pos, scan_start, mid] = pat;

    std::vector<uint8_t> incomplete_scan(pat_jpg.begin(),
                                         pat_jpg.begin() + static_cast<std::ptrdiff_t>(scan_start + 4));
    incomplete_scan.push_back(0xFF);
    incomplete_scan.push_back(0xD9);
    err.clear();
    CHECK(!decode_mjpeg_frame(nullptr, incomplete_scan.data(), incomplete_scan.size(), 64, 64, pat_out, err));
    CHECK(err.find("JPEG decode error:") != std::string::npos);
    CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
    CHECK(pat_out.data == pat_before.data);
}

// Persistent tjInitDecompress() handle reuse across:
// valid -> bad-header -> bad-Huffman -> EOI-padded -> valid MJPEG frames
void test_reused_handle() {
    const PatternedJpeg pat = patterned_jpeg();
    const std::vector<uint8_t>& pat_jpg = pat.bytes;
    const std::vector<uint8_t> valid_jpg = valid_jpeg(), pat_padded = with_padding(pat_jpg);
    const std::vector<uint8_t> bad_hdr = with_junk_in_header(pat), bad_huff = with_bad_huffman_code(pat);
    std::string err;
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

} // namespace

int main() {
    test_encoder();
    test_encoder_edges();
    test_yuyv_stride_and_limits();
    test_yuyv_odd_width_and_clamping();
    test_load_jpeg_file();
    test_decode_without_a_handle();
    test_uvc_padding();
    test_cut_off_and_corrupt_jpegs();
    test_decode_dimensions();
    test_padding_changes_nothing();
    test_junk_before_a_header_marker();
    test_bad_huffman_code();
    test_damage_with_restart_interval();
    test_unexpected_restart_marker();
    test_missing_scan_lines();
    test_reused_handle();
    std::cout << "All JPEG and YUYV tests passed!\n";
    return 0;
}
