#include "server/obs_server.hpp"
#include "server/socket_io.hpp"
#include "server/web_pages.hpp"
#include "overlay/flat_face.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <exception>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <new>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace ofe {

namespace {

constexpr size_t kMaxHttpHeaderBytes = 8192;
constexpr size_t kHttpWorkerCount = 8;
constexpr size_t kMaxPendingHttpClients = 32;

bool is_ipv4_loopback(in_addr addr) {
    return (ntohl(addr.s_addr) & 0xFF000000u) == 0x7F000000u;
}

bool probe_ipv4_bindable(in_addr addr, const ServerConfig& cfg, std::string& err) {
    ScopedFd probe_sock(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    if (!probe_sock.valid()) {
        const int err_no = errno;
        err = "socket() failed: " + std::generic_category().message(err_no);
        return false;
    }
    sockaddr_in probe_addr{};
    probe_addr.sin_family = AF_INET;
    probe_addr.sin_addr = addr;
    probe_addr.sin_port = 0;
    if (::bind(probe_sock.get(), reinterpret_cast<sockaddr*>(&probe_addr), sizeof(probe_addr)) != 0) {
        const int err_no = errno;
        err = "bind(" + cfg.host + ":" + std::to_string(cfg.port) + ") failed: " +
              std::generic_category().message(err_no);
        return false;
    }
    return true;
}

bool is_head_request_prefix(std::string_view raw) {
    return raw.starts_with("HEAD ");
}

} // namespace

// --- ObsServer ---

ObsServer::~ObsServer() {
    stop();
}

bool ObsServer::open_listen_socket(const ServerConfig& cfg, ScopedFd& out_sock, std::string& err) {
    out_sock.reset();
    if (cfg.port < 1 || cfg.port > 65535) {
        err = "Invalid port (expected 1..65535): " + std::to_string(cfg.port);
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (cfg.host.find('\0') != std::string::npos ||
        ::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        err = "Invalid bind IPv4 address: " + cfg.host;
        return false;
    }

    const bool was_running = (listen_fd_ >= 0 || running_.load(std::memory_order_acquire));
    in_addr running_addr{};
    const bool has_running_addr =
        was_running && (::inet_pton(AF_INET, cfg_.host.c_str(), &running_addr) == 1);
    const bool overlapping_running_endpoint =
        has_running_addr && cfg.port == cfg_.port &&
        (addr.sin_addr.s_addr == running_addr.s_addr ||
         addr.sin_addr.s_addr == htonl(INADDR_ANY) ||
         running_addr.s_addr == htonl(INADDR_ANY));
    if (overlapping_running_endpoint) {
        // Probe unassignable non-loopback targets before tearing down a live 0.0.0.0 listener.
        if (running_addr.s_addr == htonl(INADDR_ANY) &&
            addr.sin_addr.s_addr != htonl(INADDR_ANY) &&
            !is_ipv4_loopback(addr.sin_addr) &&
            !probe_ipv4_bindable(addr.sin_addr, cfg, err)) {
            return false;
        }
        stop();
    }

    ScopedFd listen_sock(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    if (!listen_sock.valid()) {
        const int err_no = errno;
        err = "socket() failed: " + std::generic_category().message(err_no);
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_sock.get(), SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    if (::bind(listen_sock.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int err_no = errno;
        err = "bind(" + cfg.host + ":" + std::to_string(cfg.port) + ") failed: " +
              std::generic_category().message(err_no);
        return false;
    }

    if (::listen(listen_sock.get(), 32) != 0) {
        const int err_no = errno;
        err = "listen() failed: " + std::generic_category().message(err_no);
        return false;
    }

    if (!overlapping_running_endpoint) {
        stop();
    }

    out_sock = std::move(listen_sock);
    return true;
}

bool ObsServer::start(const ServerConfig& cfg, std::string& err) {
    ScopedFd listen_sock;
    if (!open_listen_socket(cfg, listen_sock, err)) {
        return false;
    }

    cfg_ = cfg;
    svg_writer_.reset(cfg_.out_svg_path);
    calibration_req_.store(CalibrationRequest::None);
    framing_reset_req_.store(false);
    manual_reaction_req_.store(0);

    EmotionState init_emo{};
    init_emo.enabled = cfg_.emotion_enabled;
    emotion_sse_.reset(emotion_state_to_json(init_emo));

    FramingState init_frame{};
    init_frame.camera_enabled = cfg_.camera_enabled;
    init_frame.auto_frame = cfg_.camera_enabled && cfg_.auto_frame_enabled;
    framing_sse_.reset(framing_state_to_json(init_frame));

    ReactionState init_react{};
    init_react.enabled = cfg_.reactions_enabled;
    reaction_sse_.reset(reaction_state_to_json(init_react));

    mjpeg_.reset();

    listen_fd_ = listen_sock.release();
    wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);

    {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        http_stopping_ = false;
    }
    running_.store(true, std::memory_order_release);

    try {
        http_workers_.reserve(kHttpWorkerCount);
        for (size_t i = 0; i < kHttpWorkerCount; ++i) {
            http_workers_.emplace_back(&ObsServer::http_worker_loop, this);
        }
        accept_thread_ = std::thread(&ObsServer::accept_loop, this);
    } catch (const std::exception& e) {
        stop();
        try {
            err = std::string("Failed to start server threads: ") + e.what();
        } catch (const std::bad_alloc&) {
            err.clear();
        }
        return false;
    }

    if (cfg_.emotion_enabled && !cfg_.out_svg_path.empty()) {
        svg_writer_.write(init_emo);
    }
    return true;
}

void ObsServer::stop() {
    // 1. Signal shutdown, close SSE channels immediately so in-flight workers
    // cannot attach new SSE clients, and wake HTTP queue workers.
    running_.store(false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        http_stopping_ = true;
    }
    http_queue_cv_.notify_all();

    emotion_sse_.close_all();
    framing_sse_.close_all();
    reaction_sse_.close_all();

    // 2. Wake accept_thread_, HTTP workers, and MJPEG workers waiting in poll() BEFORE closing FDs.
    if (wake_fd_ >= 0) {
        const uint64_t one = 1;
        const ssize_t wr = ::write(wake_fd_, &one, sizeof(one));
        (void)wr;
    }
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
    }

    // 3. Close MJPEG channel (unblocks snapshot waiters, rejects new streams, and joins + closes
    // all MJPEG workers while wake_fd_ is still open).
    mjpeg_.close_all();

    // 4. Join accept_thread_ and short-request HTTP workers before closing listen_fd_ and wake_fd_.
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    for (auto& w : http_workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    http_workers_.clear();

    {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        http_client_queue_.clear();
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }

    // 5. Close wake_fd_ only after every thread polling it has been joined.
    if (wake_fd_ >= 0) {
        ::close(wake_fd_);
        wake_fd_ = -1;
    }
}

bool ObsServer::wants_video_frame() const {
    return running_.load(std::memory_order_acquire) &&
           cfg_.camera_enabled &&
           mjpeg_.wants_frame();
}

size_t ObsServer::sse_client_count() const {
    return emotion_sse_.client_count() + framing_sse_.client_count() + reaction_sse_.client_count();
}

void ObsServer::publish_video(std::vector<uint8_t> jpeg) {
    if (!running_.load(std::memory_order_acquire) || !cfg_.camera_enabled || jpeg.empty()) {
        return;
    }
    mjpeg_.publish(std::move(jpeg));
}

void ObsServer::publish_emotion(const EmotionState& state) {
    if (!running_.load(std::memory_order_acquire) || !cfg_.emotion_enabled) {
        return;
    }
    emotion_sse_.publish(emotion_state_to_json(state));
    if (!cfg_.out_svg_path.empty()) {
        svg_writer_.write(state);
    }
}

void ObsServer::publish_framing(const FramingState& state) {
    if (!running_.load(std::memory_order_acquire)) {
        return;
    }
    framing_sse_.publish(framing_state_to_json(state));
}

void ObsServer::publish_reaction(const ReactionState& state) {
    if (!running_.load(std::memory_order_acquire) || !cfg_.reactions_enabled) {
        return;
    }
    reaction_sse_.publish(reaction_state_to_json(state));
}

bool ObsServer::take_calibrate_request() {
    auto expected = CalibrationRequest::Start;
    return calibration_req_.compare_exchange_strong(expected, CalibrationRequest::None);
}

bool ObsServer::take_calibrate_reset_request() {
    auto expected = CalibrationRequest::Reset;
    return calibration_req_.compare_exchange_strong(expected, CalibrationRequest::None);
}

bool ObsServer::take_framing_reset_request() {
    return framing_reset_req_.exchange(false);
}

ReactionKind ObsServer::take_manual_reaction_request() {
    return static_cast<ReactionKind>(manual_reaction_req_.exchange(0));
}

std::string ObsServer::base_url() const {
    return "http://" + cfg_.host + ":" + std::to_string(cfg_.port) + "/";
}

std::string ObsServer::status_json() const {
    return std::string("{\"ok\":true,\"features\":{\"emotion\":") +
           (cfg_.emotion_enabled ? "true" : "false") +
           ",\"camera\":" + (cfg_.camera_enabled ? "true" : "false") +
           ",\"auto_frame\":" + ((cfg_.camera_enabled && cfg_.auto_frame_enabled) ? "true" : "false") +
           ",\"reactions\":" + (cfg_.reactions_enabled ? "true" : "false") +
           "}}";
}

void ObsServer::accept_loop() {
    auto last_maintenance = std::chrono::steady_clock::now();
    bool poll_wake_fd = (wake_fd_ >= 0);

    while (running_.load(std::memory_order_acquire)) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_maintenance >= std::chrono::milliseconds(150)) {
            run_maintenance();
            last_maintenance = now;
        }
        if (!wait_for_client(poll_wake_fd)) {
            continue;
        }
        ScopedFd client = accept_client();
        if (client.valid()) {
            enqueue_client(std::move(client));
        }
    }
}

void ObsServer::run_maintenance() {
    auto prune_sse = [](SseChannel& ch) {
        try {
            ch.prune_disconnected();
        } catch (const std::exception& e) {
            log_first_request_error(e);
        }
    };
    try {
        mjpeg_.reap_finished();
    } catch (const std::exception& e) {
        log_first_request_error(e);
    }
    prune_sse(emotion_sse_);
    prune_sse(framing_sse_);
    prune_sse(reaction_sse_);
}

bool ObsServer::wait_for_client(bool& poll_wake_fd) const {
    pollfd pfds[2]{};
    pfds[0].fd = listen_fd_;
    pfds[0].events = POLLIN;
    nfds_t nfds = 1;
    if (poll_wake_fd && wake_fd_ >= 0) {
        pfds[1].fd = wake_fd_;
        pfds[1].events = POLLIN;
        nfds = 2;
    }

    const int pr = ::poll(pfds, nfds, 150);
    if (pr < 0) {
        if (errno == EINTR) return false;
        if (!running_.load(std::memory_order_acquire)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return false;
    }
    if (pr == 0) {
        return false;
    }
    if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
        if (!running_.load(std::memory_order_acquire)) return false;
        if (pfds[1].revents & (POLLERR | POLLHUP | POLLNVAL)) {
            poll_wake_fd = false;
        }
    }
    if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) {
        if (!running_.load(std::memory_order_acquire)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return false;
    }
    return (pfds[0].revents & POLLIN) != 0;
}

ScopedFd ObsServer::accept_client() {
    sockaddr_in cli{};
    socklen_t len = sizeof(cli);
    ScopedFd client(::accept4(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &len, SOCK_CLOEXEC));
    if (client.valid() || errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED) {
        return client;
    }
    if (errno == EMFILE || errno == ENFILE) {
        run_maintenance(); // may close connections that ended
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    } else if (running_.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return client;
}

void ObsServer::enqueue_client(ScopedFd client) {
    bool queued = false;
    try {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        if (!http_stopping_ && http_client_queue_.size() < kMaxPendingHttpClients) {
            http_client_queue_.push_back(std::move(client));
            queued = true;
        }
    } catch (const std::exception& e) {
        log_first_request_error(e);
    }
    if (queued) {
        http_queue_cv_.notify_one();
    }
}

void ObsServer::http_worker_loop() {
    while (true) {
        ScopedFd client_fd;
        {
            std::unique_lock<std::mutex> lk(http_queue_mu_);
            http_queue_cv_.wait(lk, [&] {
                return http_stopping_ || !http_client_queue_.empty();
            });
            if (http_stopping_) {
                break;
            }
            client_fd = std::move(http_client_queue_.front());
            http_client_queue_.pop_front();
        }

        int nodelay = 1;
        ::setsockopt(client_fd.get(), IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        try {
            handle_client(std::move(client_fd));
        } catch (const std::exception& e) {
            log_first_request_error(e);
        }
    }
}

ObsServer::HttpReadStatus ObsServer::read_http_request(int client_fd, std::string& out) const {
    out.clear();
    out.reserve(1024);

    const auto start = std::chrono::steady_clock::now();
    const auto first_byte_deadline = start + cfg_.first_byte_timeout;
    const auto total_deadline = start + cfg_.request_timeout;

    char chunk[1024];
    while (running_.load(std::memory_order_acquire)) {
        const auto active_deadline = out.empty() ? first_byte_deadline : total_deadline;
        const SendContext read_ctx{wake_fd_, running_, active_deadline};
        const PollWaitStatus wait_status = wait_fd_until(client_fd, POLLIN, read_ctx);
        if (wait_status == PollWaitStatus::Retry) {
            continue;
        }
        if (wait_status != PollWaitStatus::Ready) {
            return HttpReadStatus::ClosedOrTimeout;
        }

        const size_t space = kMaxHttpHeaderBytes - out.size();
        const size_t to_read = std::min(space, sizeof(chunk));
        ssize_t n = 0;
        do {
            n = ::recv(client_fd, chunk, to_read, MSG_DONTWAIT);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return HttpReadStatus::ClosedOrTimeout;
        }
        if (n == 0) {
            return out.empty() ? HttpReadStatus::ClosedOrTimeout : HttpReadStatus::Malformed;
        }

        const size_t prev_len = out.size();
        out.append(chunk, static_cast<size_t>(n));
        const size_t search_from = (prev_len >= 3) ? (prev_len - 3) : 0;
        if (out.find("\r\n\r\n", search_from) != std::string::npos) {
            return HttpReadStatus::Ok;
        }
        if (out.size() >= kMaxHttpHeaderBytes) {
            return HttpReadStatus::HeadersTooLarge;
        }
    }
    return HttpReadStatus::ClosedOrTimeout;
}

void ObsServer::send_http_response(int fd, const HttpResponseSpec& resp) const {
    std::string hdr;
    hdr.reserve(320);
    hdr += "HTTP/1.1 ";
    hdr += resp.status;
    hdr += "\r\nContent-Type: ";
    hdr += resp.content_type;
    hdr += "\r\nContent-Length: ";
    hdr += std::to_string(resp.body.size());
    hdr += "\r\nCache-Control: no-store, no-cache\r\n";
    hdr += kNoSniffHeader;
    hdr += kVaryOriginHeader;
    append_loopback_cors_header(hdr, resp.origin);
    if (!resp.extra_headers.empty()) {
        hdr.append(resp.extra_headers.data(), resp.extra_headers.size());
    }
    hdr += "Connection: close\r\n\r\n";

    const SendContext ctx{wake_fd_, running_, std::chrono::steady_clock::now() + kSocketSendTimeout};
    iovec iov[2]{
        {const_cast<char*>(hdr.data()), hdr.size()},
        {const_cast<char*>(resp.body.data()), (resp.head_only ? 0 : resp.body.size())},
    };
    const size_t iov_count = (!resp.head_only && !resp.body.empty()) ? 2 : 1;
    if (send_iov_all_until(fd, iov, iov_count, ctx)) {
        graceful_close_http_socket(fd, running_);
    }
}

void ObsServer::send_options_response(int fd, std::string_view origin) const {
    std::string hdr;
    hdr.reserve(256);
    hdr += "HTTP/1.1 204 No Content\r\n"
           "Allow: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Cache-Control: no-store, no-cache\r\n";
    hdr += kNoSniffHeader;
    hdr += kVaryOriginHeader;
    append_loopback_cors_header(hdr, origin);
    hdr += "Connection: close\r\n\r\n";
    if (send_all_cancellable(fd, hdr, wake_fd_, running_)) {
        graceful_close_http_socket(fd, running_);
    }
}

void ObsServer::send_method_not_allowed(int fd, std::string_view allow_header,
                                        std::string_view origin, bool head_only,
                                        std::string_view extra_headers) const {
    std::string extra = "Allow: ";
    extra.append(allow_header.data(), allow_header.size());
    extra += "\r\n";
    if (!extra_headers.empty()) {
        extra.append(extra_headers.data(), extra_headers.size());
    }
    send_http_response(fd, {.status = "405 Method Not Allowed",
                            .content_type = "text/plain",
                            .body = "Method Not Allowed",
                            .origin = origin,
                            .extra_headers = extra,
                            .head_only = head_only});
}

void ObsServer::send_cross_origin_forbidden(int fd,
                                            std::string_view extra_headers,
                                            bool head_only) const {
    send_http_response(fd, {.status = "403 Forbidden",
                            .content_type = "application/json",
                            .body = R"({"ok":false,"error":"cross_origin_forbidden"})",
                            .origin = {},
                            .extra_headers = extra_headers,
                            .head_only = head_only});
}

ObsServer::RouteOutcome ObsServer::handle_page_route(int fd, const HttpRequestContext& req) const {
    const std::string_view target = req.line.target;
    std::string_view html;
    std::string_view security = kPageSecurityHeaders;
    if (target == "/emotion" || target == "/emotion.html" || target == "/" || target == "/index.html") {
        html = emotion_page_html();
    } else if (target == "/camera" || target == "/frame" || target == "/cam" || target == "/camera.html") {
        html = camera_page_html();
    } else if (target == "/reactions" || target == "/reactions.html") {
        html = reactions_page_html();
    } else if (target == "/mask" || target == "/mask.html") {
        html = mask_page_html();
    } else if (target == "/all") {
        html = all_page_html();
        security = kFramingPageSecurityHeaders;
    } else {
        return RouteOutcome::NotMatched;
    }

    if (!req.is_get && !req.is_head) {
        send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head);
        return RouteOutcome::Responded;
    }
    send_http_response(fd, {.status = "200 OK",
                            .content_type = "text/html; charset=utf-8",
                            .body = html,
                            .origin = req.cors_origin,
                            .extra_headers = security,
                            .head_only = req.is_head});
    return RouteOutcome::Responded;
}

ObsServer::RouteOutcome ObsServer::handle_video_route(int fd, const HttpRequestContext& req) {
    const std::string_view target = req.line.target;
    if (target != "/video" && target != "/stream" && target != "/camera.mjpg") {
        return RouteOutcome::NotMatched;
    }
    if (!req.is_get) {
        send_method_not_allowed(fd, "GET", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, false);
        return RouteOutcome::Responded;
    }
    if (!cfg_.camera_enabled) {
        send_http_response(fd, {.status = "503 Service Unavailable",
                                .content_type = "text/plain",
                                .body = "Camera streaming disabled (--no-camera)",
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite});
        return RouteOutcome::Responded;
    }

    const auto attach = mjpeg_.attach_stream(fd, req.cors_origin, wake_fd_);
    if (attach == MjpegChannel::AttachResult::Attached) {
        return RouteOutcome::OwnershipTransferred;
    }
    if (attach == MjpegChannel::AttachResult::Closed) {
        return RouteOutcome::Responded;
    }
    send_http_response(fd, {.status = "503 Service Unavailable",
                            .content_type = "text/plain",
                            .body = (attach == MjpegChannel::AttachResult::TooManyClients)
                                        ? "Too many video clients"
                                        : "Unable to start video stream",
                            .origin = req.cors_origin,
                            .extra_headers = kCorpSameSite});
    return RouteOutcome::Responded;
}

ObsServer::RouteOutcome ObsServer::handle_snapshot_route(int fd, const HttpRequestContext& req) {
    if (req.line.target != "/snapshot.jpg") {
        return RouteOutcome::NotMatched;
    }
    if (!req.is_get && !req.is_head) {
        send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, req.is_head);
        return RouteOutcome::Responded;
    }
    if (!cfg_.camera_enabled) {
        send_http_response(fd, {.status = "503 Service Unavailable",
                                .content_type = "text/plain",
                                .body = "Camera streaming disabled (--no-camera)",
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite,
                                .head_only = req.is_head});
        return RouteOutcome::Responded;
    }

    const auto jpg = mjpeg_.wait_snapshot(cfg_.snapshot_timeout);
    if (!running_.load(std::memory_order_acquire)) {
        return RouteOutcome::Responded;
    }

    if (jpg && !jpg->empty()) {
        const std::string_view jpg_view(reinterpret_cast<const char*>(jpg->data()), jpg->size());
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "image/jpeg",
                                .body = jpg_view,
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite,
                                .head_only = req.is_head});
    } else {
        send_http_response(fd, {.status = "503 Service Unavailable",
                                .content_type = "text/plain",
                                .body = "No video frame available yet",
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite,
                                .head_only = req.is_head});
    }
    return RouteOutcome::Responded;
}

ObsServer::RouteOutcome ObsServer::handle_sse_route(int fd, const HttpRequestContext& req,
                                                    SseChannel& channel) {
    if (!req.is_get) {
        send_method_not_allowed(fd, "GET", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, false);
        return RouteOutcome::Responded;
    }
    return channel.attach(fd, req.cors_origin, wake_fd_, running_)
               ? RouteOutcome::OwnershipTransferred
               : RouteOutcome::Responded;
}

ObsServer::RouteOutcome ObsServer::handle_api_route(int fd, const HttpRequestContext& req) {
    const std::string_view target = req.line.target;

    if (target == "/health" || target == "/api/status") {
        if (!req.is_get && !req.is_head) {
            send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head);
            return RouteOutcome::Responded;
        }
        const std::string body = status_json();
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "application/json",
                                .body = body,
                                .origin = req.cors_origin,
                                .head_only = req.is_head});
        return RouteOutcome::Responded;
    }

    auto respond_sse_state = [&](const SseChannel& channel) -> RouteOutcome {
        if (!req.is_get && !req.is_head) {
            send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head, kCorpSameSite);
            return RouteOutcome::Responded;
        }
        if (!req.origin_allowed) {
            send_cross_origin_forbidden(fd, kCorpSameSite, req.is_head);
            return RouteOutcome::Responded;
        }
        const std::string body = channel.snapshot();
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "application/json",
                                .body = body,
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite,
                                .head_only = req.is_head});
        return RouteOutcome::Responded;
    };

    if (target == "/api/framing/state") {
        return respond_sse_state(framing_sse_);
    }
    if (target == "/api/reactions/state") {
        return respond_sse_state(reaction_sse_);
    }
    if (target == "/api/emotion/state" || target == "/api/state") {
        return respond_sse_state(emotion_sse_);
    }

    if (target == "/api/framing/events") {
        return handle_sse_route(fd, req, framing_sse_);
    }
    if (target == "/api/reactions/events") {
        return handle_sse_route(fd, req, reaction_sse_);
    }
    if (target == "/api/emotion/events" || target == "/events") {
        return handle_sse_route(fd, req, emotion_sse_);
    }

    return handle_control_api_route(fd, req);
}

ObsServer::RouteOutcome ObsServer::handle_control_api_route(int fd, const HttpRequestContext& req) {
    const std::string_view target = req.line.target;

    auto guard_post_feature = [&](bool feature_enabled, std::string_view disabled_body) -> bool {
        if (!req.is_post) {
            send_method_not_allowed(fd, "POST", req.cors_origin, req.is_head, kCorpSameSite);
            return false;
        }
        if (!req.origin_allowed) {
            send_cross_origin_forbidden(fd, kCorpSameSite, false);
            return false;
        }
        if (!feature_enabled) {
            send_http_response(fd, {.status = "409 Conflict",
                                    .content_type = "application/json",
                                    .body = disabled_body,
                                    .origin = req.cors_origin,
                                    .extra_headers = kCorpSameSite});
            return false;
        }
        return true;
    };

    auto respond_post_flag = [&](bool feature_enabled, std::string_view disabled_body,
                                 auto& request, auto value, std::string_view ok_body) -> RouteOutcome {
        if (!guard_post_feature(feature_enabled, disabled_body)) {
            return RouteOutcome::Responded;
        }
        request.store(value);
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "application/json",
                                .body = ok_body,
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite});
        return RouteOutcome::Responded;
    };

    if (target == "/api/framing/reset") {
        return respond_post_flag(cfg_.camera_enabled || cfg_.virtual_camera_enabled,
                                 R"({"ok":false,"error":"camera_disabled"})",
                                 framing_reset_req_, true,
                                 R"({"ok":true,"action":"framing_reset"})");
    }
    if (target == "/api/calibrate") {
        return respond_post_flag(cfg_.emotion_enabled,
                                 R"({"ok":false,"error":"emotion_disabled"})",
                                 calibration_req_, CalibrationRequest::Start,
                                 R"({"ok":true,"action":"calibrate"})");
    }
    if (target == "/api/calibrate/reset") {
        return respond_post_flag(cfg_.emotion_enabled,
                                 R"({"ok":false,"error":"emotion_disabled"})",
                                 calibration_req_, CalibrationRequest::Reset,
                                 R"({"ok":true,"action":"reset"})");
    }
    if (target == "/api/reactions/trigger") {
        if (!guard_post_feature(cfg_.reactions_enabled,
                                R"({"ok":false,"error":"reactions_disabled"})")) {
            return RouteOutcome::Responded;
        }
        const auto name_param = find_query_param(req.line.query, "name");
        const std::string_view name = name_param.value_or(std::string_view{});
        ReactionKind rk = ReactionKind::None;
        if (!parse_reaction_name(name, rk)) {
            std::string body = R"({"ok":false,"error":"invalid_reaction","valid":[)";
            for (const std::string_view id : reaction_ids()) {
                if (body.back() != '[') body += ',';
                body.append("\"").append(id).append("\"");
            }
            body += "]}";
            send_http_response(
                fd, {.status = "400 Bad Request",
                     .content_type = "application/json",
                     .body = body,
                     .origin = req.cors_origin,
                     .extra_headers = kCorpSameSite});
            return RouteOutcome::Responded;
        }
        manual_reaction_req_.store(static_cast<int>(rk));
        const std::string body = std::string(R"({"ok":true,"reaction":")") + reaction_id_str(rk) + "\"}";
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "application/json",
                                .body = body,
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite});
        return RouteOutcome::Responded;
    }

    return RouteOutcome::NotMatched;
}

ObsServer::RouteOutcome ObsServer::handle_emoji_route(int fd, const HttpRequestContext& req) const {
    const std::string_view target = req.line.target;
    const bool is_art = target == "/emoji/art.json";
    if (!is_art && (target.rfind("/emoji/", 0) != 0 || target.size() <= 11 ||
                    target.substr(target.size() - 4) != ".svg")) {
        return RouteOutcome::NotMatched;
    }
    if (!req.is_get && !req.is_head) {
        send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head);
        return RouteOutcome::Responded;
    }
    if (is_art) {
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "application/json; charset=utf-8",
                                .body = flat_art_json(),
                                .origin = req.cors_origin,
                                .extra_headers = {},
                                .head_only = req.is_head});
        return RouteOutcome::Responded;
    }
    const std::string_view name = target.substr(7, target.size() - 11);
    const std::string_view svg = emotion_svg(name);
    send_http_response(fd, {.status = "200 OK",
                            .content_type = "image/svg+xml; charset=utf-8",
                            .body = svg,
                            .origin = req.cors_origin,
                            .extra_headers = kSvgSecurityHeaders,
                            .head_only = req.is_head});
    return RouteOutcome::Responded;
}

ObsServer::RouteOutcome ObsServer::handle_watermark_route(int fd, const HttpRequestContext& req) const {
    if (req.line.target != "/watermark.svg") return RouteOutcome::NotMatched;
    if (!req.is_get && !req.is_head) {
        send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head);
        return RouteOutcome::Responded;
    }
    // Other sites must not learn the distribution from the size of the picture.
    static const std::string headers = std::string(kSvgSecurityHeaders) + std::string(kCorpSameSite);
    send_http_response(fd, {.status = "200 OK",
                            .content_type = "image/svg+xml; charset=utf-8",
                            .body = cfg_.watermark_svg.empty() ? emotion_svg("") : std::string_view(cfg_.watermark_svg),
                            .origin = req.cors_origin,
                            .extra_headers = headers,
                            .head_only = req.is_head});
    return RouteOutcome::Responded;
}

void ObsServer::handle_client(ScopedFd fd) {
    std::string raw_req;
    const HttpReadStatus read_status = read_http_request(fd.get(), raw_req);
    if (read_status == HttpReadStatus::ClosedOrTimeout) {
        return;
    }

    // Refusals before routing: plain text, and no CORS header because the origin is not checked yet.
    auto refuse = [&](const char* status, std::string_view body) {
        send_http_response(fd.get(), {.status = status,
                                      .content_type = "text/plain",
                                      .body = body,
                                      .head_only = is_head_request_prefix(raw_req)});
    };
    if (read_status == HttpReadStatus::HeadersTooLarge) {
        refuse("431 Request Header Fields Too Large", "Request Header Fields Too Large");
        return;
    }
    const size_t hdr_end = raw_req.find("\r\n\r\n");
    if (read_status == HttpReadStatus::Malformed || hdr_end == std::string::npos) {
        refuse("400 Bad Request", "Bad Request");
        return;
    }
    const std::string_view header_block(raw_req.data(), hdr_end + 2);

    HttpRequestContext req{};
    if (!parse_http_request_line(header_block, req.line) ||
        !validate_http_header_block(header_block)) {
        refuse("400 Bad Request", "Bad Request");
        return;
    }

    const HostHeader host = extract_host_header(header_block);
    const OriginHeader origin = extract_origin_header(header_block);
    const std::string_view sec_fetch_site = extract_sec_fetch_site(header_block);
    req.is_get = (req.line.method == "GET");
    req.is_head = (req.line.method == "HEAD");
    req.is_post = (req.line.method == "POST");

    if (host.duplicate || (!host.present && req.line.version == "HTTP/1.1")) {
        refuse("400 Bad Request", "Bad Request");
        return;
    }
    if (host.present && !is_allowed_host(host.value, cfg_.host, cfg_.port)) {
        refuse("403 Forbidden", "Forbidden");
        return;
    }

    req.origin_allowed = is_allowed_origin_for_request(origin, sec_fetch_site, host.value, cfg_);
    req.cors_origin = req.origin_allowed ? origin.value : std::string_view{};

    if (req.line.method == "OPTIONS") {
        send_options_response(fd.get(), req.cors_origin);
        return;
    }

    auto dispatch = [&](RouteOutcome outcome) -> bool {
        if (outcome == RouteOutcome::OwnershipTransferred) {
            fd.release();
            return true;
        }
        return outcome == RouteOutcome::Responded;
    };

    if (dispatch(handle_page_route(fd.get(), req))) return;
    if (dispatch(handle_video_route(fd.get(), req))) return;
    if (dispatch(handle_snapshot_route(fd.get(), req))) return;
    if (dispatch(handle_api_route(fd.get(), req))) return;
    if (dispatch(handle_emoji_route(fd.get(), req))) return;
    if (dispatch(handle_watermark_route(fd.get(), req))) return;

    send_http_response(fd.get(), {.status = "404 Not Found",
                                  .content_type = "text/plain",
                                  .body = "Not Found",
                                  .origin = req.cors_origin,
                                  .head_only = req.is_head});
}

} // namespace ofe
