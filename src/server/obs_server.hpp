#pragma once

#include "features/auto_framer.hpp"
#include "features/emotion_trigger.hpp"
#include "features/gesture_reactions.hpp"
#include "server/http_protocol.hpp"
#include "server/mjpeg_channel.hpp"
#include "server/socket_io.hpp"
#include "server/sse_channel.hpp"
#include "server/svg_file_writer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ofe {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8787;
    std::string out_svg_path;
    std::string watermark_svg; // for /watermark.svg; empty = no watermark
    bool emotion_enabled = true;
    bool camera_enabled = true;
    bool auto_frame_enabled = true;
    bool reactions_enabled = true;
    bool virtual_camera_enabled = false; // keeps /api/framing/reset available without the web feed

    // Not command-line options: tests change them to tell "did not wait" from "timed out".
    std::chrono::milliseconds first_byte_timeout{500};
    std::chrono::milliseconds request_timeout{2000}; // whole request header
    std::chrono::milliseconds snapshot_timeout{500}; // /snapshot.jpg waiting for a frame
};

inline bool is_allowed_origin_for_request(const OriginHeader& origin, std::string_view sec_fetch_site,
                                          std::string_view host_header, const ServerConfig& cfg) {
    return is_allowed_origin_for_request(origin, sec_fetch_site, host_header, cfg.host, cfg.port);
}

class ObsServer {
public:
    ObsServer() = default;
    ~ObsServer();

    ObsServer(const ObsServer&) = delete;
    ObsServer& operator=(const ObsServer&) = delete;

    bool start(const ServerConfig& cfg, std::string& err);
    void stop();

    // Independent publishers for each module
    void publish_emotion(const EmotionState& state);
    void publish_framing(const FramingState& state);
    void publish_reaction(const ReactionState& state);
    void publish_video(std::vector<uint8_t> jpeg);

    // True when camera streaming is enabled and at least one /video client or /snapshot.jpg caller needs a frame.
    bool wants_video_frame() const;

    // Poll live control requests from HTTP endpoints
    bool take_calibrate_request();
    bool take_calibrate_reset_request();
    bool take_framing_reset_request();
    ReactionKind take_manual_reaction_request();

    int video_client_count() const { return mjpeg_.client_count(); }
    size_t sse_client_count() const;
    std::string base_url() const;

private:
    enum class HttpReadStatus {
        Ok,
        ClosedOrTimeout,
        Malformed,
        HeadersTooLarge,
    };

    struct HttpResponseSpec {
        const char* status = "200 OK";
        const char* content_type = "text/plain";
        std::string_view body{};
        std::string_view origin{};
        std::string_view extra_headers{};
        bool head_only = false;
    };

    struct HttpRequestContext {
        HttpRequestLine line{};
        std::string_view cors_origin{};
        bool origin_allowed = false;
        bool is_get = false;
        bool is_head = false;
        bool is_post = false;
    };

    enum class RouteOutcome {
        NotMatched,
        Responded,
        OwnershipTransferred,
    };

    bool open_listen_socket(const ServerConfig& cfg, ScopedFd& out_sock, std::string& err);
    void accept_loop();
    void run_maintenance(); // drops connections that have ended
    // Waits a moment; true if a client can be accepted. Clears `poll_wake_fd` if the wake descriptor fails.
    bool wait_for_client(bool& poll_wake_fd) const;
    ScopedFd accept_client(); // empty if there is none
    void enqueue_client(ScopedFd client); // closes it if too many are waiting
    void http_worker_loop();
    HttpReadStatus read_http_request(int client_fd, std::string& out) const;
    void handle_client(ScopedFd fd);
    void send_http_response(int fd, const HttpResponseSpec& resp) const;
    void send_options_response(int fd, std::string_view origin) const;
    void send_method_not_allowed(int fd, std::string_view allow_header,
                                 std::string_view origin, bool head_only,
                                 std::string_view extra_headers = {}) const;
    void send_cross_origin_forbidden(int fd,
                                     std::string_view extra_headers = {},
                                     bool head_only = false) const;
    RouteOutcome handle_page_route(int fd, const HttpRequestContext& req) const;
    RouteOutcome handle_video_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_snapshot_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_api_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_control_api_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_sse_route(int fd, const HttpRequestContext& req, SseChannel& channel);
    RouteOutcome handle_emoji_route(int fd, const HttpRequestContext& req) const;
    RouteOutcome handle_watermark_route(int fd, const HttpRequestContext& req) const;
    std::string status_json() const;

    ServerConfig cfg_{};
    SvgFileWriter svg_writer_;

    int listen_fd_ = -1;
    int wake_fd_ = -1;
    std::atomic<bool> running_{false};
    enum class CalibrationRequest { None, Start, Reset };
    std::atomic<CalibrationRequest> calibration_req_{CalibrationRequest::None}; // the last one wins
    std::atomic<bool> framing_reset_req_{false};
    std::atomic<int> manual_reaction_req_{0};
    std::thread accept_thread_;

    // Bounded worker pool for short HTTP requests (prevents accept_loop HOL blocking)
    std::mutex http_queue_mu_;
    std::condition_variable http_queue_cv_;
    std::deque<ScopedFd> http_client_queue_;
    bool http_stopping_ = false;
    std::vector<std::thread> http_workers_;

    // Independent SSE & MJPEG channels
    SseChannel emotion_sse_;
    SseChannel framing_sse_;
    SseChannel reaction_sse_;
    MjpegChannel mjpeg_;
};

} // namespace ofe
