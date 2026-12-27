#include "capture/frame_decode.hpp"

#include "capture/v4l2_util.hpp"
#include "features/limits.hpp"
#include "scoped_fd.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
#include <fcntl.h>
#include <limits>
#include <new>
#include <string_view>
#include <sys/stat.h>
#include <turbojpeg.h>
#include <unistd.h>

namespace ofe {

namespace {

constexpr off_t kMaxJpegFileBytes = 64 * 1024 * 1024; // 64 MiB

struct TjDecompressGuard {
    tjhandle handle = nullptr;
    explicit TjDecompressGuard(tjhandle h) : handle(h) {}
    ~TjDecompressGuard() {
        if (handle) {
            tjDestroy(handle);
        }
    }
    TjDecompressGuard(const TjDecompressGuard&) = delete;
    TjDecompressGuard& operator=(const TjDecompressGuard&) = delete;
};

bool contains_icase(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (std::tolower(static_cast<unsigned char>(haystack[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

bool is_tj_eoi_padding_warning(tjhandle handle, std::string& msg_out) {
    const int code = tjGetErrorCode(handle);
    const char* raw = tjGetErrorStr2(handle);
    msg_out = raw ? raw : "unknown TurboJPEG error";
    // Decode-stage: allowlist ONLY trailing UVC padding immediately before EOI (0xd9);
    // fail closed on restart markers (0xd0..0xd7) or any other warning.
    return code == TJERR_WARNING &&
           contains_icase(msg_out, "extraneous bytes before marker 0xd9");
}

// True for the usual camera picture: one scan with all colors and no restart markers. The decoder has
// written every row of it before it looks for the next marker.
bool is_single_scan_jpeg(const uint8_t* src, size_t len) {
    int colors = 0;
    for (size_t at = 2; at + 10 <= len && src[at] == 0xFF;) {
        const uint8_t marker = src[at + 1];
        const uint8_t* body = src + at + 4;
        if (marker == 0xDA) return colors != 0 && body[0] == colors;
        if (marker == 0xC0 || marker == 0xC1) colors = body[5];
        if (marker == 0xDD && (body[0] | body[1]) != 0) return false; // restart markers
        if (marker < 0xC0 || marker == 0xC2 || marker == 0xFF) return false; // progressive or unusual
        at += 2 + (static_cast<size_t>(src[at + 2]) << 8 | src[at + 3]);
    }
    return false;
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

} // namespace

bool decode_mjpeg_into_scratch(void* tj_handle, const uint8_t* src, size_t len,
                               int expected_w, int expected_h,
                               std::vector<uint8_t>& scratch,
                               FrameRGB& out, std::string& err) {
    if (!src || len == 0 ||
        len > static_cast<size_t>(std::numeric_limits<unsigned long>::max())) {
        err = "Empty or invalid MJPEG buffer";
        return false;
    }
    if (expected_w < 0 || expected_h < 0 ||
        (expected_w == 0) != (expected_h == 0) ||
        expected_w > kMaxFrameDim || expected_h > kMaxFrameDim) {
        err = "Invalid expected MJPEG frame dimensions";
        return false;
    }

    TjDecompressGuard temp_tj(tj_handle ? nullptr : tjInitDecompress());
    tjhandle active_tj = tj_handle ? static_cast<tjhandle>(tj_handle) : temp_tj.handle;
    if (!active_tj) {
        err = "tjInitDecompress failed";
        return false;
    }

    int jw = 0, jh = 0, subsamp = 0, colorspace = 0;
    if (tjDecompressHeader3(active_tj, src, static_cast<unsigned long>(len),
                            &jw, &jh, &subsamp, &colorspace) != 0) {
        const char* raw = tjGetErrorStr2(active_tj);
        err = std::string("JPEG header error: ") + (raw ? raw : "unknown TurboJPEG error");
        return false;
    }
    if (jw <= 0 || jh <= 0 || jw > kMaxFrameDim || jh > kMaxFrameDim) {
        err = "JPEG dimensions out of supported range (1..8192)";
        return false;
    }
    if (expected_w > 0 && (jw != expected_w || jh != expected_h)) {
        err = "MJPEG frame dimensions mismatch";
        return false;
    }

    try {
        scratch.resize(static_cast<size_t>(jw) * static_cast<size_t>(jh) * 3);
    } catch (const std::bad_alloc&) {
        err = "JPEG decode OOM";
        return false;
    }
    int decode_flags = TJFLAG_FASTDCT;
#ifdef TJFLAG_LIMITSCANS
    decode_flags |= TJFLAG_LIMITSCANS;
#endif
    int strict_flags = decode_flags;
#ifdef TJFLAG_STOPONWARNING
    strict_flags |= TJFLAG_STOPONWARNING;
#endif
    // Pass 1 stops on the first warning so earlier scan corruption cannot be masked
    // by trailing 0xd9 padding. Only retry when pass 1 stops specifically on 0xd9 padding.
    if (tjDecompress2(active_tj, src, static_cast<unsigned long>(len),
                      scratch.data(), jw, 0, jh, TJPF_RGB, strict_flags) != 0) {
        std::string tj_msg;
        if (!is_tj_eoi_padding_warning(active_tj, tj_msg)) {
            err = "JPEG decode error: " + tj_msg;
            return false;
        }
        // Some cameras pad every frame, so do not decode twice when the picture is already complete.
        if (!is_single_scan_jpeg(src, len)) {
            // Zero-fill scratch before retry to prevent stale-frame pixel carry-over.
            std::fill(scratch.begin(), scratch.end(), uint8_t{0});
            if (tjDecompress2(active_tj, src, static_cast<unsigned long>(len),
                              scratch.data(), jw, 0, jh, TJPF_RGB, decode_flags) != 0) {
                std::string retry_msg;
                if (!is_tj_eoi_padding_warning(active_tj, retry_msg)) {
                    err = "JPEG decode error: " + retry_msg;
                    return false;
                }
            }
        }
    }
    out.width = jw;
    out.height = jh;
    out.data.swap(scratch);
    return true;
}

bool decode_mjpeg_frame(void* tj_handle, const uint8_t* src, size_t len,
                        int expected_w, int expected_h, FrameRGB& out, std::string& err) {
    std::vector<uint8_t> scratch;
    return decode_mjpeg_into_scratch(tj_handle, src, len, expected_w, expected_h,
                                     scratch, out, err);
}

bool load_jpeg_file(const std::string& path, FrameRGB& out, std::string& err) {
    const ScopedFd fd(::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY));
    if (!fd.valid()) {
        const int err_no = errno;
        err = "Failed to open JPEG file: " + path + " (" + errno_message(err_no) + ")";
        return false;
    }
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        const int err_no = errno;
        err = "Failed to stat JPEG file: " + path + " (" + errno_message(err_no) + ")";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "JPEG path is not a regular file: " + path;
        return false;
    }
    if (st.st_size <= 0) {
        err = "Empty or unreadable JPEG file: " + path;
        return false;
    }
    if (st.st_size > kMaxJpegFileBytes) {
        err = "JPEG file exceeds 64 MiB limit: " + path;
        return false;
    }

    std::vector<uint8_t> buf;
    try {
        buf.resize(static_cast<size_t>(st.st_size));
    } catch (const std::bad_alloc&) {
        err = "JPEG read OOM";
        return false;
    }
    size_t total_read = 0;
    while (total_read < buf.size()) {
        const ssize_t n = ::read(fd.get(), buf.data() + total_read, buf.size() - total_read);
        if (n < 0) {
            const int err_no = errno;
            if (err_no == EINTR) continue;
            err = "Failed to read JPEG file: " + path + " (" + errno_message(err_no) + ")";
            return false;
        }
        if (n == 0) {
            err = "Failed to read complete JPEG file: " + path;
            return false;
        }
        total_read += static_cast<size_t>(n);
    }

    return decode_mjpeg_frame(nullptr, buf.data(), buf.size(), 0, 0, out, err);
}

namespace {

#ifdef __SSE2__
// Decodes the first pairs of a YUYV row with exactly the arithmetic of decode_yuyv_frame() and returns
// how many. Writes two bytes past them, so it always leaves at least one pair.
size_t yuyv_row_to_rgb_sse2(const uint8_t* src, uint8_t* dst, size_t pairs) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i low_byte = _mm_set1_epi16(0x00FF);
    const __m128i first_pixel = _mm_set1_epi64x(0x0000000000FFFFFF);
    const __m128i second_pixel = _mm_set1_epi64x(0x0000FFFFFF000000);
    // Four RGB0 pixels, stored without the zeros.
    const auto store4 = [&](__m128i px, uint8_t* to) {
        const __m128i rgb = _mm_or_si128(_mm_and_si128(px, first_pixel),
                                         _mm_and_si128(_mm_srli_epi64(px, 8), second_pixel));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(to), rgb);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(to + 6), _mm_srli_si128(rgb, 8));
    };
    size_t i = 0;
    for (; i + 4 < pairs; i += 4, src += 16, dst += 24) {
        const __m128i in = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
        const __m128i y = _mm_and_si128(in, low_byte);
        const __m128i uv = _mm_sub_epi16(_mm_srli_epi16(in, 8), _mm_set1_epi16(128));
        const __m128i u = _mm_shufflehi_epi16(_mm_shufflelo_epi16(uv, 0xA0), 0xA0); // once per pixel
        const __m128i v = _mm_shufflehi_epi16(_mm_shufflelo_epi16(uv, 0xF5), 0xF5);
        // The high half of (x << 8) * c is (x * c) >> 8, without overflowing 16 bits.
        const __m128i r_off = _mm_mulhi_epi16(_mm_slli_epi16(v, 8), _mm_set1_epi16(359));
        const __m128i b_off = _mm_mulhi_epi16(_mm_slli_epi16(u, 8), _mm_set1_epi16(454));
        const __m128i g_sum = _mm_srai_epi32(_mm_madd_epi16(uv, _mm_set1_epi32(183 << 16 | 88)), 8);
        const __m128i g_half = _mm_packs_epi32(g_sum, g_sum);
        const __m128i g_off = _mm_unpacklo_epi16(g_half, g_half);

        const __m128i r = _mm_packus_epi16(_mm_add_epi16(y, r_off), zero);
        const __m128i g = _mm_packus_epi16(_mm_sub_epi16(y, g_off), zero);
        const __m128i b = _mm_packus_epi16(_mm_add_epi16(y, b_off), zero);
        const __m128i rg = _mm_unpacklo_epi8(r, g), b0 = _mm_unpacklo_epi8(b, zero);
        store4(_mm_unpacklo_epi16(rg, b0), dst);
        store4(_mm_unpackhi_epi16(rg, b0), dst + 12);
    }
    return i;
}
#endif

} // namespace

bool decode_yuyv_frame(const uint8_t* src, size_t len, int width, int height,
                       size_t bytesperline, FrameRGB& out) {
    if (!src || width <= 0 || height <= 0 || width > kMaxFrameDim || height > kMaxFrameDim) {
        return false;
    }
    const size_t min_row_bytes = static_cast<size_t>(width) * 2;
    const size_t stride = std::max(bytesperline, min_row_bytes);
    const size_t uh = static_cast<size_t>(height);
    if (uh > std::numeric_limits<size_t>::max() / stride) {
        return false;
    }
    const size_t required = uh * stride;
    if (len < required) {
        return false;
    }

    try {
        out.data.resize(static_cast<size_t>(width) * uh * 3);
    } catch (const std::bad_alloc&) {
        return false;
    }
    out.width = width;
    out.height = height;

    const size_t pairs_per_row = static_cast<size_t>(width) / 2;
    const size_t dst_row_bytes = static_cast<size_t>(width) * 3;
    for (int y = 0; y < height; ++y) {
        const uint8_t* row_src = src + static_cast<size_t>(y) * stride;
        uint8_t* row_dst = out.data.data() + static_cast<size_t>(y) * dst_row_bytes;
        size_t i = 0;
#ifdef __SSE2__
        i = yuyv_row_to_rgb_sse2(row_src, row_dst, pairs_per_row);
#endif
        for (; i < pairs_per_row; ++i) {
            const int y0 = row_src[4 * i + 0];
            const int u = row_src[4 * i + 1] - 128;
            const int y1 = row_src[4 * i + 2];
            const int v = row_src[4 * i + 3] - 128;

            const int r_off = (359 * v) >> 8;
            const int g_off = (88 * u + 183 * v) >> 8;
            const int b_off = (454 * u) >> 8;

            row_dst[6 * i + 0] = clamp_u8(y0 + r_off);
            row_dst[6 * i + 1] = clamp_u8(y0 - g_off);
            row_dst[6 * i + 2] = clamp_u8(y0 + b_off);
            row_dst[6 * i + 3] = clamp_u8(y1 + r_off);
            row_dst[6 * i + 4] = clamp_u8(y1 - g_off);
            row_dst[6 * i + 5] = clamp_u8(y1 + b_off);
        }
        if ((width & 1) != 0) {
            const size_t x = pairs_per_row * 2;
            const int y0 = row_src[2 * x];
            const int u = row_src[2 * x + 1] - 128;
            const int g_off = (88 * u) >> 8;
            const int b_off = (454 * u) >> 8;
            row_dst[3 * x + 0] = clamp_u8(y0);
            row_dst[3 * x + 1] = clamp_u8(y0 - g_off);
            row_dst[3 * x + 2] = clamp_u8(y0 + b_off);
        }
    }
    return true;
}

} // namespace ofe
