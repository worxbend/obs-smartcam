#pragma once

#include "capture/frame_decode.hpp"
#include "test_http_helpers.hpp"
#include "wait_for.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>

// For tests that watch a running session over HTTP.

inline std::string http_body(int port, const std::string& path) {
    const std::string resp = http_request(port, "GET", path);
    const size_t head_end = resp.find("\r\n\r\n");
    return resp.starts_with("HTTP/1.1 200") && head_end != std::string::npos ? resp.substr(head_end + 4) : "";
}

// The number after "key": in our own compact JSON, looking behind `section` first. -1 if it is missing.
inline double json_number(std::string_view json, const std::string& key, std::string_view section = "") {
    const size_t from = json.find(section);
    if (from == std::string_view::npos) return -1.0;
    const std::string quoted = "\"" + key + "\":";
    const size_t at = json.find(quoted, from);
    return at == std::string_view::npos ? -1.0 : std::strtod(std::string(json.substr(at + quoted.size(), 32)).c_str(), nullptr);
}

inline bool decode_jpeg(std::string_view jpeg, ofe::FrameRGB& out) {
    std::string err;
    return ofe::decode_mjpeg_frame(nullptr, reinterpret_cast<const uint8_t*>(jpeg.data()), jpeg.size(), 0, 0, out, err);
}

// A client that stays connected to /video.
class VideoViewer {
public:
    explicit VideoViewer(int port) : fd_(connect_local(port, 10)) {
        CHECK(fd_ >= 0);
        const std::string req = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(fd_, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
        CHECK(read_more()); // the server answers once the viewer counts, so no later picture is missed
    }
    ~VideoViewer() { ::close(fd_); }
    VideoViewer(const VideoViewer&) = delete;
    VideoViewer& operator=(const VideoViewer&) = delete;

    // Waits for the next picture; false if the stream ends or stays silent for 10 s.
    bool next(ofe::FrameRGB& out) {
        static constexpr std::string_view kPartHead = "Content-Type: image/jpeg\r\n\r\n", kPartEnd = "\r\n--frame";
        for (;;) {
            const size_t head = data_.find(kPartHead);
            const size_t end = head == std::string::npos ? head : data_.find(kPartEnd, head + kPartHead.size());
            if (end != std::string::npos) {
                const std::string jpeg = data_.substr(head + kPartHead.size(), end - head - kPartHead.size());
                data_.erase(0, end);
                return decode_jpeg(jpeg, out);
            }
            if (!read_more()) return false;
        }
    }

private:
    bool read_more() {
        char buf[16384];
        const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
        if (n > 0) data_.append(buf, static_cast<size_t>(n));
        return n > 0;
    }

    int fd_;
    std::string data_;
};
